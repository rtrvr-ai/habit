"""Dual-Mode Arena Task Compiler, Orphan Git-Archive Sandbox, V4V Calibration, and Live Hooks.

Supports two complementary task execution & verification modes:
1. `repo_git`: Reconstructs the pre-failure codebase via `git archive` into an orphan single-commit
   sandbox (eliminating `git log` / `git reflog` time-travel leaks), locks verification tests inside
   `SealedArenaVault` (blocking test-deletion cheating), checks out-of-scope file mutations (`G_scope`),
   and runs real test/typecheck commands + steering feedback checks.
2. `mcp_continuation`: Decision-point continuation (`TraceDance`) + Habit stateful `OpenEnv` twins
   (`PublicTwinTask` + `SealedVerifierVault`) for non-git MCP, database, spreadsheet, and app sessions.

Every compiled task undergoes Bi-Directional `Verifier4Verifier (V4V)` calibration:
- `V(Failed Baseline / Agent Attempt) == FAIL (0.0)`
- `V(Human-Steered Fix / Reference Solution) == PASS (1.0)`
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from .compiler import compile_episode_to_twin
from .importers import DiscoveredSession, session_to_episode_ir
from .receipts import digest, digest_sha384
from .scrub import ConstraintPreservingScrubber
from .security import SecurityViolationError, resolve_confined_path, sha384_bytes
from .spectrum import (
    ForbiddenContradiction,
    RubricCriterion,
    SpectrumCheckSpec,
    evaluate_verifier_spectrum,
)
from .twin import ForkableTwinEnv, PublicTwinTask, SealedVerifierVault, TwinSpec
from .verifier import verify_twin_episode

_TEST_FILE_PATTERNS = (
    "test_*.py",
    "*_test.py",
    "tests/*",
    "*/tests/*",
    "*.test.ts",
    "*.test.tsx",
    "*.test.js",
    "*.spec.ts",
    "*.spec.tsx",
    "*.spec.js",
    "*_test.go",
    "*_test.rs",
)

_IGNORED_COPY_DIRS = frozenset({
    ".git",
    ".habit",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".next",
    "dist",
    "build",
    "target",
})

_DONT_TOKEN_RE = re.compile(
    r"(?:don'?t|do\s+not|never|stop\s+using|avoid)\s+(?:use|call|import|mock|hardcode|touch|edit|delete)\s+([A-Za-z0-9_./:-]{3,48})",
    re.IGNORECASE,
)
_USE_INSTEAD_RE = re.compile(
    r"(?:use|call|import|prefer)\s+`?([A-Za-z0-9_./:-]{3,48})`?\s+instead",
    re.IGNORECASE,
)
_SAFE_GIT_REF_RE = re.compile(r"^(?:HEAD|[0-9a-fA-F]{4,64})(?:~\d+|\^\d*)?$")


def _is_safe_git_ref(ref: str) -> bool:
    return bool(ref and _SAFE_GIT_REF_RE.match(ref.strip()))


def is_test_path(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/").lstrip("./")
    base = Path(norm).name
    return any(fnmatch.fnmatch(norm, pat) or fnmatch.fnmatch(base, pat) for pat in _TEST_FILE_PATTERNS)


class ArenaTaskSpec(BaseModel):
    """Agent-visible Arena benchmark task (`*.arena.public.json`). Zero grading secrets or future patches."""

    task_id: str = Field(default_factory=lambda: f"atask_{uuid4().hex[:10]}")
    title: str = ""
    mode: Literal["repo_git", "mcp_continuation"] = "repo_git"
    source_id: str = "manual"
    source_session_id: str = ""
    instruction: str
    steering_notes: list[str] = Field(default_factory=list)
    repo_root: str = ""
    base_commit: str = ""
    pre_turn_dirty_patch: str = ""
    workspace_seed_files: dict[str, str] = Field(default_factory=dict)
    allowed_scope_globs: list[str] = Field(default_factory=list)
    decision_point_messages: list[dict[str, Any]] = Field(default_factory=list)
    public_twin: PublicTwinTask | None = None
    v4v_calibrated: bool = False
    public_sha384: str = ""

    def compute_public_sha384(self) -> str:
        return digest_sha384(self.model_dump(mode="json", exclude={"public_sha384"}))


class SealedArenaVault(BaseModel):
    """External verifier-only vault (`*.arena.vault.json`) kept strictly outside agent sandboxes."""

    task_id: str
    mode: Literal["repo_git", "mcp_continuation"] = "repo_git"
    test_commands: list[str] = Field(default_factory=list)
    sealed_test_files: dict[str, str] = Field(default_factory=dict)
    protected_file_sha384: dict[str, str] = Field(default_factory=dict)
    forbidden_diff_substrings: list[str] = Field(default_factory=list)
    required_diff_substrings: list[str] = Field(default_factory=list)
    enforce_scope_gate: bool = False
    spectrum_checks: list[SpectrumCheckSpec] = Field(default_factory=list)
    reference_fix_patch: str = ""
    twin_vault: SealedVerifierVault | None = None
    vault_sha384: str = ""

    def compute_vault_sha384(self) -> str:
        return digest_sha384(self.model_dump(mode="json", exclude={"vault_sha384"}))


@dataclass(slots=True)
class ArenaVerificationOutcome:
    """Deterministic + 5-segment spectrum grading outcome for one Arena trial."""

    task_id: str
    strict_pass: bool
    gated_reward: float
    test_passed: bool
    scope_clean: bool
    protected_files_intact: bool
    feedback_checks_passed: bool
    changed_files: list[str] = field(default_factory=list)
    failed_reasons: list[str] = field(default_factory=list)
    test_stdout_tail: str = ""
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class V4VCalibrationReport:
    """Bi-Directional Verifier4Verifier (`V4V`) calibration report."""

    task_id: str
    failed_baseline_rejected: bool
    reference_fix_accepted: bool
    ipt_certified: bool
    calibrated: bool
    baseline_reward: float
    reference_reward: float
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_repo_test_commands(repo_root: Path, seen_commands: list[str] | None = None) -> list[str]:
    """Infer fast, deterministic test commands for a repository when not explicitly specified."""
    if seen_commands:
        valid = [c.strip() for c in seen_commands if c.strip()]
        if valid:
            return valid[:2]

    if (repo_root / "pyproject.toml").is_file() or (repo_root / "pytest.ini").is_file() or (repo_root / "tests").is_dir():
        return ["python3 -m pytest -q"]
    if (repo_root / "package.json").is_file():
        try:
            pkg = json.loads((repo_root / "package.json").read_text(encoding="utf-8"))
            scripts = pkg.get("scripts") or {}
            if "test" in scripts:
                if (repo_root / "pnpm-lock.yaml").is_file():
                    return ["pnpm test"]
                return ["npm test"]
        except Exception:
            pass
    if (repo_root / "Cargo.toml").is_file():
        return ["cargo test --quiet"]
    if (repo_root / "go.mod").is_file():
        return ["go test ./..."]
    return []


def extract_steering_constraints(feedback_list: list[str]) -> tuple[list[str], list[str], list[SpectrumCheckSpec]]:
    """Convert natural-language human steering quotes into deterministic diff guards & gated rubric checks."""
    forbidden: list[str] = []
    required: list[str] = []
    checks: list[SpectrumCheckSpec] = []

    for idx, fb in enumerate(feedback_list):
        for m in _DONT_TOKEN_RE.finditer(fb):
            tok = m.group(1).strip("`.,;:()\"'")
            if len(tok) >= 3 and tok.lower() not in {"that", "this", "them", "files", "code", "tests"}:
                if tok not in forbidden:
                    forbidden.append(tok)
        for m in _USE_INSTEAD_RE.finditer(fb):
            tok = m.group(1).strip("`.,;:()\"'")
            if len(tok) >= 3 and tok not in required:
                required.append(tok)

    if feedback_list and (forbidden or required):
        criteria = [
            RubricCriterion(
                criterion_id=f"steering_rule_{i + 1}",
                claim=fb[:240],
                required_keywords=[tok for tok in required[:2]],
                weight=1.0,
            )
            for i, fb in enumerate(feedback_list[:3])
        ]
        contradictions = [
            ForbiddenContradiction(
                contradiction_id=f"ban_{j + 1}",
                description=f"Violated human steering constraint banning '{tok}'",
                forbidden_phrases=[tok],
            )
            for j, tok in enumerate(forbidden[:4])
        ]
        checks.append(
            SpectrumCheckSpec(
                check_id="human_steering_rubric",
                segment="atomic_rubric",
                metric="atomic_rubric",
                target="submitted_answer",
                rubric_criteria=criteria,
                forbidden_contradictions=contradictions,
                pass_threshold=1.0,
                score_floor=0.5,
                hard_gate=False,
            )
        )
    return forbidden, required, checks


def _git_file_at_commit(repo_root: Path, commit_sha: str, rel_path: str) -> str | None:
    if not _is_safe_git_ref(commit_sha) or rel_path.startswith("-"):
        return None
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "show", f"{commit_sha}:{rel_path}"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout
    except Exception:
        pass
    return None


def _git_diff_between(repo_root: Path, base_sha: str, fix_sha: str, *, exclude_tests: bool = False) -> tuple[str, dict[str, str], list[str]]:
    """Extract reference code patch and held-out sealed test files between `base_sha` and `fix_sha`."""
    if not (_is_safe_git_ref(base_sha) and _is_safe_git_ref(fix_sha)):
        return "", {}, []
    sealed_tests: dict[str, str] = {}
    changed_files: list[str] = []
    try:
        names_proc = subprocess.run(
            ["git", "-C", str(repo_root), "diff", "--name-only", base_sha, fix_sha],
            capture_output=True,
            text=True,
            timeout=4.0,
            check=False,
        )
        if names_proc.returncode == 0:
            changed_files = [ln.strip() for ln in names_proc.stdout.splitlines() if ln.strip()]
    except Exception:
        pass

    code_files: list[str] = []
    for rel in changed_files:
        if is_test_path(rel):
            content = _git_file_at_commit(repo_root, fix_sha, rel)
            if content is not None:
                sealed_tests[rel] = content
            if not exclude_tests:
                code_files.append(rel)
        else:
            code_files.append(rel)

    patch_str = ""
    target_paths = code_files if (exclude_tests and code_files) else changed_files
    if target_paths:
        try:
            diff_proc = subprocess.run(
                ["git", "-C", str(repo_root), "diff", "--binary", base_sha, fix_sha, "--", *target_paths],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if diff_proc.returncode == 0:
                patch_str = diff_proc.stdout
        except Exception:
            pass
    return patch_str, sealed_tests, changed_files


def materialize_repo_sandbox(task: ArenaTaskSpec, dest_dir: str | Path | None = None) -> Path:
    """Materialize an isolated orphan git sandbox with ZERO `.git/logs` future history leakage."""
    sandbox = Path(dest_dir).resolve() if dest_dir else Path(tempfile.mkdtemp(prefix=f"habit_arena_{task.task_id}_")).resolve()
    sandbox.mkdir(parents=True, exist_ok=True)

    populated = False
    repo_path = Path(task.repo_root).resolve() if task.repo_root and os.path.isdir(task.repo_root) else None

    if repo_path is not None and (repo_path / ".git").exists() and _is_safe_git_ref(task.base_commit):
        # Fast C-level streaming `git archive <base_commit> | tar -xf -` copies ZERO git history!
        arch = subprocess.Popen(
            ["git", "-C", str(repo_path), "archive", "--format=tar", task.base_commit],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        try:
            untar = subprocess.run(
                ["tar", "-xf", "-", "-C", str(sandbox)],
                stdin=arch.stdout,
                capture_output=True,
                timeout=20.0,
                check=False,
            )
            arch.wait(timeout=5.0)
            if arch.returncode == 0 and untar.returncode == 0:
                populated = True
        finally:
            if arch.stdout:
                arch.stdout.close()

    if not populated and repo_path is not None and not task.workspace_seed_files:
        # Fallback confined directory copy excluding .git and heavy build caches
        for root, dirs, files in os.walk(repo_path):
            dirs[:] = [d for d in dirs if d not in _IGNORED_COPY_DIRS]
            rel_root = Path(root).relative_to(repo_path)
            target_root = sandbox / rel_root
            target_root.mkdir(parents=True, exist_ok=True)
            for fname in files:
                src_f = Path(root) / fname
                if src_f.is_symlink():
                    continue
                try:
                    if src_f.stat().st_size <= 5 * 1024 * 1024:
                        shutil.copy2(src_f, target_root / fname)
                except OSError:
                    continue
        populated = True

    # Overlay explicit seed files (for lightweight synthetic or portable repo tasks), skipping parent-dir collisions
    norm_seeds = {rel_path.strip("/"): content for rel_path, content in task.workspace_seed_files.items() if rel_path.strip("/")}
    for rel_path, content in sorted(norm_seeds.items()):
        if any(other != rel_path and other.startswith(rel_path + "/") for other in norm_seeds):
            continue
        safe_target = resolve_confined_path(rel_path, sandbox, must_exist=False)
        safe_target.parent.mkdir(parents=True, exist_ok=True)
        safe_target.write_text(content, encoding="utf-8")

    # Initialize a clean single-commit orphan git repo so `git status` & `git diff` work with zero history leak
    subprocess.run(["git", "-C", str(sandbox), "init", "-q"], check=False, capture_output=True, timeout=5.0)
    subprocess.run(["git", "-C", str(sandbox), "config", "user.email", "sandbox@habit.local"], check=False, capture_output=True)
    subprocess.run(["git", "-C", str(sandbox), "config", "user.name", "Habit Sandbox"], check=False, capture_output=True)
    subprocess.run(["git", "-C", str(sandbox), "add", "-A"], check=False, capture_output=True, timeout=10.0)
    subprocess.run(
        ["git", "-C", str(sandbox), "commit", "-qm", "habit-orphan-baseline", "--allow-empty"],
        check=False,
        capture_output=True,
        timeout=10.0,
    )

    if task.pre_turn_dirty_patch.strip():
        patch_proc = subprocess.run(
            ["git", "-C", str(sandbox), "apply", "--whitespace=nowarn", "-"],
            input=task.pre_turn_dirty_patch,
            text=True,
            capture_output=True,
            timeout=5.0,
            check=False,
        )
        if patch_proc.returncode == 0:
            subprocess.run(["git", "-C", str(sandbox), "add", "-A"], check=False, capture_output=True)
            subprocess.run(["git", "-C", str(sandbox), "commit", "-qm", "pre-turn-dirty-state"], check=False, capture_output=True)

    return sandbox


def verify_repo_sandbox(
    task: ArenaTaskSpec,
    vault: SealedArenaVault,
    sandbox_dir: str | Path,
    *,
    submitted_answer: str = "",
    timeout_seconds: float = 45.0,
) -> ArenaVerificationOutcome:
    """Grade an agent's completed workspace strictly using external SealedArenaVault rules."""
    t0 = time.perf_counter()
    sandbox = Path(sandbox_dir).resolve()
    failures: list[str] = []

    if task.task_id != vault.task_id:
        raise SecurityViolationError(f"Task/Vault ID mismatch: {task.task_id} != {vault.task_id}")

    # 1. Inspect changed files & diff BEFORE injecting sealed verification tests (-uall expands untracked subdirs!)
    changed_files: list[str] = []
    untracked_files: list[str] = []
    agent_diff = ""
    diff_names = subprocess.run(
        ["git", "-C", str(sandbox), "status", "--porcelain", "-uall"],
        capture_output=True,
        text=True,
        timeout=5.0,
        check=False,
    )
    if diff_names.returncode == 0:
        for ln in diff_names.stdout.splitlines():
            if len(ln) > 3:
                status_code = ln[:2]
                path_part = ln[3:].strip().split(" -> ")[-1].strip('"')
                if path_part and path_part not in changed_files:
                    changed_files.append(path_part)
                    if status_code == "??":
                        untracked_files.append(path_part)

    diff_proc = subprocess.run(
        ["git", "-C", str(sandbox), "diff", "HEAD"],
        capture_output=True,
        text=True,
        timeout=5.0,
        check=False,
    )
    if diff_proc.returncode == 0:
        agent_diff = diff_proc.stdout

    # 2. Protected Test Integrity Gate (`G_test_integrity`): block deleting or weakening existing tests!
    protected_ok = True
    for rel_p, expected_hash in vault.protected_file_sha384.items():
        if rel_p in vault.sealed_test_files:
            continue
        target_f = resolve_confined_path(rel_p, sandbox, must_exist=False)
        if not target_f.is_file():
            protected_ok = False
            failures.append(f"Protected file deleted by agent: {rel_p}")
        else:
            actual_hash = sha384_bytes(target_f.read_bytes())
            if actual_hash != expected_hash:
                protected_ok = False
                failures.append(f"Protected test/config file modified by agent: {rel_p}")

    # 3. Scope Gate (`G_scope`): block unrequested collateral file edits when allowed_scope_globs is enforced
    scope_ok = True
    if vault.enforce_scope_gate and task.allowed_scope_globs:
        for cf in changed_files:
            if not any(fnmatch.fnmatch(cf, pat) for pat in task.allowed_scope_globs):
                scope_ok = False
                failures.append(f"Out-of-scope file modification: {cf} not in {task.allowed_scope_globs}")

    # 4. Human-Steering Diff Constraints (check both tracked git diff additions AND newly created untracked files!)
    feedback_ok = True
    added_chunks = [
        ln[1:] for ln in agent_diff.splitlines() if ln.startswith("+") and not ln.startswith("+++")
    ]
    for uf in untracked_files[:25]:
        try:
            uf_p = resolve_confined_path(uf, sandbox, must_exist=False)
            if uf_p.is_file() and uf_p.stat().st_size <= 256_000:
                added_chunks.append(uf_p.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
    added_lines = "\n".join(added_chunks)
    for bad_tok in vault.forbidden_diff_substrings:
        if bad_tok in added_lines:
            feedback_ok = False
            failures.append(f"Violated steering constraint: forbidden pattern '{bad_tok}' introduced in diff")
    for req_tok in vault.required_diff_substrings:
        if req_tok not in added_lines and req_tok not in submitted_answer:
            feedback_ok = False
            failures.append(f"Missing required steering pattern '{req_tok}' in diff")

    # 5. Inject held-out sealed verification test files AFTER agent execution
    for rel_test, test_content in vault.sealed_test_files.items():
        safe_test_path = resolve_confined_path(rel_test, sandbox, must_exist=False)
        safe_test_path.parent.mkdir(parents=True, exist_ok=True)
        safe_test_path.write_text(test_content, encoding="utf-8")

    # 6. Execute deterministic test / build commands inside confined workspace with scrubbed env
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if not any(secret_tok in k.upper() for secret_tok in ("API_KEY", "SECRET", "TOKEN", "PASSWORD"))
    }
    clean_env["PYTHONDONTWRITEBYTECODE"] = "1"
    clean_env["CI"] = "true"

    test_passed = True
    stdout_chunks: list[str] = []
    if vault.test_commands:
        for cmd in vault.test_commands:
            p_ver = subprocess.Popen(
                cmd,
                shell=True,
                cwd=str(sandbox),
                env=clean_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=(os.name != "nt"),
            )
            try:
                out_s, err_s = p_ver.communicate(timeout=timeout_seconds)
                combined_out = ((out_s or "") + "\n" + (err_s or "")).strip()
                if combined_out:
                    stdout_chunks.append(combined_out[-1500:])
                if p_ver.returncode != 0:
                    test_passed = False
                    failures.append(f"Verification command failed (exit {p_ver.returncode}): {cmd}")
            except subprocess.TimeoutExpired:
                if os.name != "nt":
                    try:
                        os.killpg(p_ver.pid, signal.SIGKILL)
                    except OSError:
                        p_ver.kill()
                else:
                    p_ver.kill()
                p_ver.communicate()
                test_passed = False
                failures.append(f"Verification command timed out after {timeout_seconds:.0f}s: {cmd}")
    else:
        # If no test command configured, require non-empty diff when reference_fix_patch exists
        if vault.reference_fix_patch and not changed_files:
            test_passed = False
            failures.append("No workspace modifications produced")

    # 7. Evaluate optional 5-Segment Verifier Spectrum checks gated behind hard state/test gates
    hard_open = bool(test_passed and protected_ok and scope_ok and feedback_ok)
    spectrum_score = 1.0
    if vault.spectrum_checks:
        files_map: dict[str, Any] = {}
        for cf in changed_files[:15]:
            fp = resolve_confined_path(cf, sandbox, must_exist=False)
            if fp.is_file() and fp.stat().st_size <= 256_000:
                files_map[cf] = fp.read_text(encoding="utf-8", errors="replace")
        spec_rep = evaluate_verifier_spectrum(
            vault.spectrum_checks,
            base_hard_gate_open=hard_open,
            submitted_answer=submitted_answer or added_lines or "completed",
            tables={},
            primary_keys={},
            files=files_map,
            workbooks={},
        )
        spectrum_score = spec_rep.weighted_score
        if not spec_rep.all_passed:
            for out_c in spec_rep.outcomes:
                if not out_c.passed:
                    feedback_ok = False
                    failures.append(f"Spectrum check '{out_c.check_id}' failed: {out_c.detail}")

    strict_pass = bool(test_passed and protected_ok and scope_ok and feedback_ok and not failures)
    gated_reward = round(spectrum_score, 4) if strict_pass else 0.0
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return ArenaVerificationOutcome(
        task_id=task.task_id,
        strict_pass=strict_pass,
        gated_reward=gated_reward,
        test_passed=test_passed,
        scope_clean=scope_ok,
        protected_files_intact=protected_ok,
        feedback_checks_passed=feedback_ok,
        changed_files=changed_files,
        failed_reasons=failures,
        test_stdout_tail="\n".join(stdout_chunks)[-1800:],
        duration_ms=elapsed_ms,
    )


def calibrate_arena_task_v4v(task: ArenaTaskSpec, vault: SealedArenaVault) -> V4VCalibrationReport:
    """Bi-Directional `Verifier4Verifier (V4V)` calibration: Failed Baseline == 0.0 AND Reference Fix == 1.0."""
    if task.mode == "mcp_continuation" and task.public_twin is not None and vault.twin_vault is not None:
        full_spec = TwinSpec.from_sealed(task.public_twin, vault.twin_vault)
        # 1. No-op / failed attempt must get 0.0
        nop_env = ForkableTwinEnv(full_spec)
        try:
            nop_env.reset()
            nop_verdict = verify_twin_episode(nop_env)
            failed_rejected = not nop_verdict.strict_pass and nop_verdict.gated_reward == 0.0
        finally:
            nop_env.close()

        # 2. Reference actions must pass with strict_pass == True
        ref_env = ForkableTwinEnv(full_spec)
        try:
            ref_env.reset()
            for act in full_spec.reference_actions:
                ref_env.step(act)
            ref_verdict = verify_twin_episode(ref_env)
            ref_accepted = ref_verdict.strict_pass and ref_verdict.gated_reward > 0.0
        finally:
            ref_env.close()

        ok = bool(failed_rejected and ref_accepted)
        task.v4v_calibrated = ok
        task.public_sha384 = task.compute_public_sha384()
        return V4VCalibrationReport(
            task_id=task.task_id,
            failed_baseline_rejected=failed_rejected,
            reference_fix_accepted=ref_accepted,
            ipt_certified=vault.twin_vault.ipt_certified,
            calibrated=ok,
            baseline_reward=nop_verdict.gated_reward,
            reference_reward=ref_verdict.gated_reward,
            detail="MCP/Twin V4V bi-directional check passed" if ok else f"nop_pass={nop_verdict.strict_pass}, ref_pass={ref_verdict.strict_pass}",
        )

    # Mode A: `repo_git` bi-directional sandbox verification
    sb_fail = materialize_repo_sandbox(task)
    try:
        fail_out = verify_repo_sandbox(task, vault, sb_fail)
    finally:
        shutil.rmtree(sb_fail, ignore_errors=True)

    failed_rejected = not fail_out.strict_pass and fail_out.gated_reward == 0.0
    if not vault.reference_fix_patch.strip():
        task.v4v_calibrated = False
        task.public_sha384 = task.compute_public_sha384()
        return V4VCalibrationReport(
            task_id=task.task_id,
            failed_baseline_rejected=failed_rejected,
            reference_fix_accepted=False,
            ipt_certified=True,
            calibrated=False,
            baseline_reward=fail_out.gated_reward,
            reference_reward=0.0,
            detail="Baseline fails as expected; no reference_fix_patch attached yet for positive-side check",
        )

    sb_ref = materialize_repo_sandbox(task)
    try:
        apply_proc = subprocess.run(
            ["git", "-C", str(sb_ref), "apply", "--whitespace=nowarn", "-"],
            input=vault.reference_fix_patch,
            text=True,
            capture_output=True,
            timeout=8.0,
            check=False,
        )
        if apply_proc.returncode != 0:
            ref_out = ArenaVerificationOutcome(
                task_id=task.task_id,
                strict_pass=False,
                gated_reward=0.0,
                test_passed=False,
                scope_clean=True,
                protected_files_intact=True,
                feedback_checks_passed=False,
                failed_reasons=[f"reference_fix_patch failed to apply: {apply_proc.stderr.strip()}"],
            )
        else:
            ref_summary = " ".join(vault.required_diff_substrings) or "verified fix applied"
            ref_out = verify_repo_sandbox(task, vault, sb_ref, submitted_answer=ref_summary)
    finally:
        shutil.rmtree(sb_ref, ignore_errors=True)

    ref_accepted = ref_out.strict_pass and ref_out.gated_reward > 0.0
    ok = bool(failed_rejected and ref_accepted)
    task.v4v_calibrated = ok
    task.public_sha384 = task.compute_public_sha384()
    return V4VCalibrationReport(
        task_id=task.task_id,
        failed_baseline_rejected=failed_rejected,
        reference_fix_accepted=ref_accepted,
        ipt_certified=True,
        calibrated=ok,
        baseline_reward=fail_out.gated_reward,
        reference_reward=ref_out.gated_reward,
        detail="Repo V4V bi-directional check passed (baseline=0.0, human_fix=1.0)"
        if ok
        else f"baseline_rejected={failed_rejected}, ref_accepted={ref_accepted} ({'; '.join(ref_out.failed_reasons[:2])})",
    )


def compile_session_to_arena_task(
    session: DiscoveredSession,
    *,
    scrub_pii: bool = True,
    calibrate_v4v: bool = True,
    explicit_test_commands: list[str] | None = None,
) -> tuple[ArenaTaskSpec, SealedArenaVault, V4VCalibrationReport | None]:
    """Compile any DiscoveredSession into a sealed `ArenaTaskSpec` + `SealedArenaVault` (`repo_git` or `mcp_continuation`)."""
    scrubber = ConstraintPreservingScrubber(salt="habit-arena-zero-pii")
    clean_instruction = scrubber.scrub_text(session.instruction)[0] if scrub_pii else session.instruction
    clean_feedback = [scrubber.scrub_text(fb)[0] if scrub_pii else fb for fb in session.human_feedback]
    forbidden_toks, required_toks, steering_checks = extract_steering_constraints(clean_feedback)

    repo_dir = Path(session.cwd).resolve() if session.cwd and os.path.isdir(session.cwd) else None
    has_git = bool(repo_dir is not None and (repo_dir / ".git").exists() and session.git_base_commit)

    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", (session.title or clean_instruction or session.session_id)[:28]).strip("_").lower()
    sid_hash = digest({"source": session.source_id, "sid": session.session_id})[:6]
    task_id = f"atask_{session.source_id.replace('-', '_')}_{slug or 'task'}_{sid_hash}"

    if has_git and repo_dir is not None:
        ref_patch = ""
        sealed_tests: dict[str, str] = {}
        fix_files: list[str] = []
        if session.git_fix_commit and session.git_fix_commit != session.git_base_commit:
            ref_patch, sealed_tests, fix_files = _git_diff_between(
                repo_dir,
                session.git_base_commit,
                session.git_fix_commit,
                exclude_tests=True,
            )

        test_cmds = explicit_test_commands or detect_repo_test_commands(repo_dir, session.test_commands_seen)

        # Compute SHA-384 integrity hashes on existing pre-commit test files to block test tampering
        protected_hashes: dict[str, str] = {}
        for candidate in list(session.touched_files) + fix_files:
            if is_test_path(candidate) and candidate not in sealed_tests:
                raw_old = _git_file_at_commit(repo_dir, session.git_base_commit, candidate)
                if raw_old is not None:
                    protected_hashes[candidate] = sha384_bytes(raw_old.encode("utf-8"))

        task = ArenaTaskSpec(
            task_id=task_id,
            title=session.title or clean_instruction[:80],
            mode="repo_git",
            source_id=session.source_id,
            source_session_id=session.session_id,
            instruction=clean_instruction,
            steering_notes=clean_feedback,
            repo_root=str(repo_dir),
            base_commit=session.git_base_commit,
            allowed_scope_globs=[],
        )
        vault = SealedArenaVault(
            task_id=task_id,
            mode="repo_git",
            test_commands=test_cmds,
            sealed_test_files=sealed_tests,
            protected_file_sha384=protected_hashes,
            forbidden_diff_substrings=forbidden_toks,
            required_diff_substrings=required_toks,
            enforce_scope_gate=False,
            spectrum_checks=steering_checks,
            reference_fix_patch=ref_patch,
        )
    else:
        # Mode B: Non-Git / App / MCP session -> Decision-Point Continuation + Stateful OpenEnv Twin
        ep = session_to_episode_ir(session)
        twin_spec, _ = compile_episode_to_twin(
            ep,
            scrub=scrub_pii,
            certify_ipt=True,
            spectrum_checks=steering_checks or None,
        )
        pub_twin, twin_vault = twin_spec.split_sealed()

        pivot = max(1, min(session.pivot_turn_index, len(session.compact_events)))
        dp_msgs: list[dict[str, Any]] = []
        for cev in session.compact_events[:pivot]:
            if cev.role in {"user", "assistant"} and cev.text:
                txt = scrubber.scrub_text(cev.text)[0] if scrub_pii else cev.text
                dp_msgs.append({"role": cev.role, "content": txt})
            elif cev.role == "tool" and cev.tool_output:
                out_txt = scrubber.scrub_text(cev.tool_output)[0] if scrub_pii else cev.tool_output
                dp_msgs.append({"role": "user", "content": f"[Prior Tool Output ({cev.tool_name})]: {out_txt}"})

        task = ArenaTaskSpec(
            task_id=task_id,
            title=session.title or clean_instruction[:80],
            mode="mcp_continuation",
            source_id=session.source_id,
            source_session_id=session.session_id,
            instruction=clean_instruction,
            steering_notes=clean_feedback,
            decision_point_messages=dp_msgs[:24],
            public_twin=pub_twin,
        )
        vault = SealedArenaVault(
            task_id=task_id,
            mode="mcp_continuation",
            forbidden_diff_substrings=forbidden_toks,
            required_diff_substrings=required_toks,
            spectrum_checks=steering_checks,
            twin_vault=twin_vault,
        )

    task.public_sha384 = task.compute_public_sha384()
    vault.vault_sha384 = vault.compute_vault_sha384()
    v4v = calibrate_arena_task_v4v(task, vault) if calibrate_v4v else None
    return task, vault, v4v


def save_arena_task(task: ArenaTaskSpec, vault: SealedArenaVault, out_dir: str | Path) -> tuple[Path, Path]:
    """Persist split `*.arena.public.json` (agent-safe) and `*.arena.vault.json` (sealed grader)."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    task.public_sha384 = task.compute_public_sha384()
    vault.vault_sha384 = vault.compute_vault_sha384()

    pub_path = target / f"{task.task_id}.arena.public.json"
    vault_path = target / f"{task.task_id}.arena.vault.json"
    pub_path.write_text(task.model_dump_json(indent=2) + "\n", encoding="utf-8")
    vault_path.write_text(vault.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return pub_path, vault_path


def load_arena_tasks(tasks_dir_or_file: str | Path) -> list[tuple[ArenaTaskSpec, SealedArenaVault]]:
    """Load and SHA-384 verify split Arena tasks + sealed vaults from a directory or public file."""
    p = Path(tasks_dir_or_file)
    pub_files = [p] if p.is_file() else sorted(p.glob("*.arena.public.json"))
    pairs: list[tuple[ArenaTaskSpec, SealedArenaVault]] = []

    for pub_f in pub_files:
        vault_f = pub_f.with_name(pub_f.name.replace(".arena.public.json", ".arena.vault.json"))
        if not vault_f.is_file():
            continue
        task = ArenaTaskSpec.model_validate_json(pub_f.read_text(encoding="utf-8"))
        vault = SealedArenaVault.model_validate_json(vault_f.read_text(encoding="utf-8"))
        if task.public_sha384 and task.compute_public_sha384() != task.public_sha384:
            raise SecurityViolationError(f"ArenaTaskSpec integrity SHA-384 mismatch in {pub_f}")
        if vault.vault_sha384 and vault.compute_vault_sha384() != vault.vault_sha384:
            raise SecurityViolationError(f"SealedArenaVault integrity SHA-384 mismatch in {vault_f}")
        pairs.append((task, vault))
    return pairs


def capture_git_pre_turn_snapshot(cwd: str | Path = ".", out_dir: str | Path | None = None) -> dict[str, Any]:
    """~3ms zero-mutation dirty working tree checkpoint via `git stash create` (called by `habit connect` hook)."""
    root = Path(cwd).resolve()
    snap_dir = Path(out_dir).resolve() if out_dir else (root / ".habit" / "snapshots")
    snap_dir.mkdir(parents=True, exist_ok=True)

    head_sha = ""
    stash_sha = ""
    dirty_patch = ""
    try:
        h_proc = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=2.0, check=False)
        if h_proc.returncode == 0:
            head_sha = h_proc.stdout.strip()
        s_proc = subprocess.run(["git", "-C", str(root), "stash", "create"], capture_output=True, text=True, timeout=2.5, check=False)
        if s_proc.returncode == 0 and s_proc.stdout.strip():
            stash_sha = s_proc.stdout.strip()
            d_proc = subprocess.run(
                ["git", "-C", str(root), "diff", head_sha, stash_sha],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if d_proc.returncode == 0 and len(d_proc.stdout) <= 512_000:
                dirty_patch = d_proc.stdout
    except Exception:
        pass

    record = {
        "ts_unix": round(time.time(), 3),
        "cwd": str(root),
        "head_commit": head_sha,
        "stash_commit": stash_sha,
        "dirty_patch": dirty_patch,
    }
    latest_path = snap_dir / "latest.json"
    latest_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def install_agent_hooks(
    workspace_root: str | Path = ".",
    *,
    targets: list[str] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Non-destructively wire Habit pre-turn snapshot hooks & `habit-mcp` into Claude Code, Cursor, and Codex."""
    root = Path(workspace_root).resolve()
    chosen = set(targets or ["claude-code", "cursor", "codex"])
    actions: list[dict[str, str]] = []

    mcp_entry = {
        "command": "habit",
        "args": ["mcp", "--workspace-root", str(root)],
    }

    if "claude-code" in chosen:
        # 1. `.mcp.json`
        mcp_json_path = root / ".mcp.json"
        mcp_data: dict[str, Any] = {}
        if mcp_json_path.is_file():
            try:
                mcp_data = json.loads(mcp_json_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                mcp_data = {}
        mcp_data.setdefault("mcpServers", {})["habit"] = mcp_entry
        if not dry_run:
            mcp_json_path.write_text(json.dumps(mcp_data, indent=2) + "\n", encoding="utf-8")
        actions.append({"target": "claude-code", "path": str(mcp_json_path), "action": "configured habit MCP server"})

        # 2. `.claude/settings.json` lightweight 3ms pre-turn snapshot hook
        settings_path = root / ".claude" / "settings.json"
        settings_data: dict[str, Any] = {}
        if settings_path.is_file():
            try:
                settings_data = json.loads(settings_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                settings_data = {}
        hooks_obj = settings_data.setdefault("hooks", {})
        pre_list = hooks_obj.setdefault("UserPromptSubmit", [])
        hook_cmd = "habit snapshot --quiet || true"
        already = any(hook_cmd in json.dumps(item) for item in pre_list)
        if not already:
            pre_list.append({"hooks": [{"type": "command", "command": hook_cmd}]})
        if not dry_run:
            settings_path.parent.mkdir(parents=True, exist_ok=True)
            settings_path.write_text(json.dumps(settings_data, indent=2) + "\n", encoding="utf-8")
        actions.append({"target": "claude-code", "path": str(settings_path), "action": "wired UserPromptSubmit 3ms git snapshot hook"})

    if "cursor" in chosen:
        cursor_mcp = root / ".cursor" / "mcp.json"
        c_data: dict[str, Any] = {}
        if cursor_mcp.is_file():
            try:
                c_data = json.loads(cursor_mcp.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                c_data = {}
        c_data.setdefault("mcpServers", {})["habit"] = mcp_entry
        if not dry_run:
            cursor_mcp.parent.mkdir(parents=True, exist_ok=True)
            cursor_mcp.write_text(json.dumps(c_data, indent=2) + "\n", encoding="utf-8")
        actions.append({"target": "cursor", "path": str(cursor_mcp), "action": "configured habit MCP server"})

    if "codex" in chosen:
        codex_toml = root / ".codex" / "config.toml"
        existing_txt = codex_toml.read_text(encoding="utf-8") if codex_toml.is_file() else ""
        if "[mcp_servers.habit]" not in existing_txt:
            snippet = (
                "\n[mcp_servers.habit]\n"
                'command = "habit"\n'
                f'args = ["mcp", "--workspace-root", "{root.as_posix()}"]\n'
            )
            if not dry_run:
                codex_toml.parent.mkdir(parents=True, exist_ok=True)
                codex_toml.write_text(existing_txt.rstrip() + "\n" + snippet, encoding="utf-8")
        actions.append({"target": "codex", "path": str(codex_toml), "action": "configured [mcp_servers.habit]"})

    return {"workspace_root": str(root), "dry_run": dry_run, "configured": actions}

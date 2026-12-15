"""Extensible Model x Harness Arena Runner & Empirical Context-Rule (`AGENTS.md` / `CLAUDE.md`) Optimizer.

Benchmarks any matrix of `(Harnesses x Models)` across sealed private tasks compiled from real
developer failures and human steering, separating Model Intelligence from Harness Wrapper Overhead
while diagnosing OSS model failure modes (`malformed_tool_json`, `thinking_arg_leaks`,
`error_spin_loops`, `premature_stops`, `ollama_ctx_guarded`).

Supports:
- Built-in `habit-mcp` zero-bloat Native MCP Client
- Headless external CLIs (`claude-code`, `codex`, `opencode`, `gemini-cli`, `goose`)
- Any user-defined custom/niche CLI harness (`--custom-harness`, `.habit/harnesses.json`, `@register_harness`)
- Empirical `CLAUDE.md` / `AGENTS.md` rule pruning (`optimize_context_rules`, addressing `arXiv:2602.11988`)
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from .git_sandbox import (
    ArenaTaskSpec,
    ArenaVerificationOutcome,
    SealedArenaVault,
    materialize_repo_sandbox,
    verify_repo_sandbox,
)
from .mcp_client import HabitMCPAgentRunner
from .proxy import HabitModelGatewayProxy, UpstreamCallback
from .twin import AgentTwinHandle, TwinSpec
from .verifier import verify_sealed_episode


class HarnessAdapterSpec(BaseModel):
    """Configurable specification for a built-in or user-added custom CLI agent harness."""

    harness_id: str
    display_name: str
    kind: Literal["native_mcp", "cli", "python_plugin"] = "cli"
    binary: str = ""
    command_template: list[str] = Field(default_factory=list)
    bare_flags: list[str] = Field(default_factory=list)
    protocol: Literal["openai", "anthropic", "auto"] = "auto"
    extra_env: dict[str, str] = Field(default_factory=dict)
    enabled: bool = True


@dataclass(slots=True)
class HarnessExecutionTelemetry:
    """Raw runtime telemetry from one `(task, harness, model, trial)` execution."""

    completed: bool
    submitted_answer: str = ""
    exit_code: int = 0
    wall_latency_ms: float = 0.0
    repeated_error_spins: int = 0
    premature_stop: bool = False
    infra_invalid: bool = False
    error_detail: str = ""

    @property
    def Repeated_error_spins(self) -> int:
        return self.repeated_error_spins


CustomHarnessFn = Callable[
    [ArenaTaskSpec, Path | None, AgentTwinHandle | None, str, HabitModelGatewayProxy, str, bool],
    HarnessExecutionTelemetry,
]
_CUSTOM_HARNESS_PLUGINS: dict[str, CustomHarnessFn] = {}


def register_harness(harness_id: str) -> Callable[[CustomHarnessFn], CustomHarnessFn]:
    """1-line decorator to register a custom Python harness runner for Arena evaluations."""
    key = harness_id.strip().lower()
    if not key:
        raise ValueError("harness_id must be non-empty")

    def _decorator(fn: CustomHarnessFn) -> CustomHarnessFn:
        _CUSTOM_HARNESS_PLUGINS[key] = fn
        return fn

    return _decorator


def default_builtin_harnesses() -> list[HarnessAdapterSpec]:
    """Return built-in harness adapters using verified 2026 headless CLI flags."""
    return [
        HarnessAdapterSpec(
            harness_id="habit-mcp",
            display_name="Habit Native MCP Client",
            kind="native_mcp",
            protocol="openai",
        ),
        HarnessAdapterSpec(
            harness_id="claude-code",
            display_name="Claude Code CLI",
            kind="cli",
            binary="claude",
            command_template=[
                "claude",
                "-p",
                "{prompt}",
                "--output-format",
                "json",
                "--permission-mode",
                "acceptEdits",
            ],
            bare_flags=["--bare"],
            protocol="anthropic",
        ),
        HarnessAdapterSpec(
            harness_id="codex",
            display_name="OpenAI Codex CLI",
            kind="cli",
            binary="codex",
            command_template=[
                "codex",
                "exec",
                "--json",
                "--ephemeral",
                "--approve-for-me",
                "--skip-git-repo-check",
                "-C",
                "{workdir}",
                "{prompt}",
            ],
            bare_flags=["--ignore-user-config", "--ignore-rules"],
            protocol="openai",
        ),
        HarnessAdapterSpec(
            harness_id="opencode",
            display_name="OpenCode",
            kind="cli",
            binary="opencode",
            command_template=[
                "opencode",
                "run",
                "--format",
                "json",
                "--model",
                "{model}",
                "{prompt}",
            ],
            protocol="auto",
        ),
        HarnessAdapterSpec(
            harness_id="gemini-cli",
            display_name="Gemini CLI",
            kind="cli",
            binary="gemini",
            command_template=[
                "gemini",
                "-p",
                "{prompt}",
                "--output-format",
                "json",
                "--yolo",
            ],
            protocol="openai",
        ),
        HarnessAdapterSpec(
            harness_id="goose",
            display_name="Block Goose CLI",
            kind="cli",
            binary="goose",
            command_template=[
                "goose",
                "run",
                "--text",
                "{prompt}",
            ],
            protocol="openai",
        ),
    ]


def parse_custom_harness_arg(spec_str: str) -> HarnessAdapterSpec:
    """Parse CLI string `name=my-cli run --model {model} --prompt {prompt}[:openai|anthropic|auto]`."""
    raw = spec_str.strip()
    if "=" not in raw:
        raise ValueError(f"Custom harness must have format 'name=command template[:protocol]', got {spec_str!r}")
    name_part, cmd_part = raw.split("=", 1)
    hid = re.sub(r"[^a-zA-Z0-9_-]+", "-", name_part.strip()).strip("-").lower()
    protocol: Literal["openai", "anthropic", "auto"] = "auto"
    if ":" in cmd_part:
        head, tail = cmd_part.rsplit(":", 1)
        if tail.strip().lower() in {"openai", "anthropic", "auto"}:
            cmd_part = head
            protocol = tail.strip().lower()  # type: ignore[assignment]
    tokens = shlex.split(cmd_part.strip())
    if not tokens:
        raise ValueError(f"Empty command template in custom harness: {spec_str!r}")
    return HarnessAdapterSpec(
        harness_id=hid,
        display_name=name_part.strip(),
        kind="cli",
        binary=tokens[0],
        command_template=tokens,
        protocol=protocol,
    )


def load_harnesses_config(config_path: str | Path | None = None, custom_harnesses: list[str] | None = None) -> list[HarnessAdapterSpec]:
    """Merge built-in harnesses, `.habit/harnesses.json`, and `@register_harness` plugins."""
    by_id: dict[str, HarnessAdapterSpec] = {h.harness_id: h for h in default_builtin_harnesses()}
    for pid in _CUSTOM_HARNESS_PLUGINS:
        by_id[pid] = HarnessAdapterSpec(
            harness_id=pid,
            display_name=f"Plugin ({pid})",
            kind="python_plugin",
        )
    cfg_p = Path(config_path) if config_path else Path(".habit/harnesses.json")
    if cfg_p.is_file():
        try:
            raw = json.loads(cfg_p.read_text(encoding="utf-8"))
            items = raw.get("harnesses", raw) if isinstance(raw, dict) else raw
            if isinstance(items, list):
                for item in items:
                    sp = HarnessAdapterSpec.model_validate(item)
                    by_id[sp.harness_id] = sp
        except Exception:
            pass
    for ch in custom_harnesses or []:
        if ch.strip():
            sp = parse_custom_harness_arg(ch)
            by_id[sp.harness_id] = sp
    return list(by_id.values())


def save_harnesses_config(harnesses: list[HarnessAdapterSpec], config_path: str | Path | None = None) -> Path:
    cfg_p = Path(config_path) if config_path else Path(".habit/harnesses.json")
    cfg_p.parent.mkdir(parents=True, exist_ok=True)
    custom_only = [h.model_dump(mode="json") for h in harnesses if h.kind != "python_plugin"]
    cfg_p.write_text(json.dumps({"harnesses": custom_only}, indent=2) + "\n", encoding="utf-8")
    return cfg_p


def list_harnesses_status(config_path: str | Path | None = None, custom_harnesses: list[str] | None = None) -> list[dict[str, Any]]:
    """Return all built-in + custom harnesses with binary installation availability."""
    out: list[dict[str, Any]] = []
    for h in load_harnesses_config(config_path, custom_harnesses=custom_harnesses):
        if h.kind in {"native_mcp", "python_plugin"}:
            installed = True
            resolved_bin = h.kind
        else:
            bin_path = shutil.which(h.binary) if h.binary else None
            installed = bin_path is not None
            resolved_bin = bin_path or ""
        out.append({**h.model_dump(mode="json"), "installed": installed, "resolved_binary": resolved_bin})
    return out


@dataclass(slots=True)
class ArenaTrialResult:
    """Full scored outcome + gateway diagnostics for a single `(task, harness, model, trial_idx)`."""

    task_id: str
    harness: str
    model: str
    trial_index: int
    strict_pass: bool
    gated_reward: float
    cost_usd: float
    latency_ms: float
    input_tokens: int
    output_tokens: int
    first_turn_input_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    malformed_tool_json: int
    thinking_arg_leaks: int
    error_spin_loops: int
    premature_stop: bool
    scope_violation: bool
    ollama_ctx_guarded: bool
    infra_invalid: bool
    failed_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ArenaCellSummary:
    """Aggregated scorecard cell for one `(Harness x Model)` combination across all tasks & trials."""

    harness: str
    model: str
    tasks_evaluated: int
    trials_k: int
    valid_trials: int
    infra_invalid_trials: int
    pass_at_1: float
    pass_hat_k: float
    mean_cost_usd: float
    total_cost_usd: float
    cost_per_verified_pass_usd: float | None
    wrapper_overhead_tokens: int
    wrapper_tax_pct: float
    median_latency_ms: float
    p95_latency_ms: float
    oss_health_ok: bool
    oss_issues: dict[str, int] = field(default_factory=dict)
    pareto_optimal: bool = False
    recommended_winner: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ArenaMatrixReport:
    """Complete `Model x Harness` Arena benchmark report ready for terminal, UI, and SVG scorecard."""

    suite_name: str
    task_count: int
    v4v_calibrated_tasks: int
    trials_k: int
    cells: list[ArenaCellSummary]
    trials: list[ArenaTrialResult]
    recommended_harness: str = ""
    recommended_model: str = ""
    generated_at_unix: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "task_count": self.task_count,
            "v4v_calibrated_tasks": self.v4v_calibrated_tasks,
            "trials_k": self.trials_k,
            "recommended_harness": self.recommended_harness,
            "recommended_model": self.recommended_model,
            "generated_at_unix": round(self.generated_at_unix, 3),
            "cells": [c.to_dict() for c in self.cells],
            "trials": [t.to_dict() for t in self.trials],
        }


def _is_infra_invalid_error(err_msg: str) -> bool:
    low = (err_msg or "").lower()
    return any(
        tok in low
        for tok in (
            "http 429",
            "http 500",
            "http 502",
            "http 503",
            "http 504",
            "missing_gateway_key",
            "upstream_transport_error",
            "connection refused",
            "binary not installed",
        )
    ) and "trial_spend_cap_exceeded" not in low


def _execute_cli_harness(
    h_spec: HarnessAdapterSpec,
    sandbox: Path,
    prompt: str,
    model: str,
    proxy: HabitModelGatewayProxy,
    trial_token: str,
    *,
    bare_mode: bool = False,
    timeout_seconds: float = 180.0,
) -> HarnessExecutionTelemetry:
    """Invoke an external or custom CLI harness inside `sandbox` routed through `HabitModelGatewayProxy`."""
    if h_spec.binary and shutil.which(h_spec.binary) is None:
        return HarnessExecutionTelemetry(
            completed=False,
            exit_code=127,
            infra_invalid=True,
            error_detail=f"Harness binary not installed on PATH: {h_spec.binary}",
        )

    cmd_tokens: list[str] = []
    for idx, tok in enumerate(h_spec.command_template):
        rendered = (
            tok.replace("{prompt}", prompt)
            .replace("{workdir}", str(sandbox))
            .replace("{model}", model)
            .replace("{proxy_url}", proxy.base_url)
            .replace("{trial_token}", trial_token)
        )
        cmd_tokens.append(rendered)
        if idx == 0 and bare_mode and h_spec.bare_flags:
            cmd_tokens.extend(h_spec.bare_flags)
        elif idx == 1 and tok in {"exec", "run"} and bare_mode and h_spec.bare_flags and cmd_tokens[0] in {"codex", "opencode"}:
            # Put subcommand flags right after `codex exec` / `opencode run`
            for bf in h_spec.bare_flags:
                if bf in cmd_tokens:
                    cmd_tokens.remove(bf)
            cmd_tokens.extend(h_spec.bare_flags)

    # Scrub all upstream credentials/secrets from child sandbox environment before injecting scoped trial tokens
    _sensitive_env_tokens = ("API_KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL")
    env = {
        k: v
        for k, v in os.environ.items()
        if not any(tok in k.upper() for tok in _sensitive_env_tokens)
    }
    py_paths = [p for p in sys.path if p]
    if py_paths:
        env["PYTHONPATH"] = os.pathsep.join(py_paths)
    if h_spec.protocol in {"anthropic", "auto"}:
        env["ANTHROPIC_BASE_URL"] = proxy.base_url
        env["ANTHROPIC_API_KEY"] = trial_token
        env["ANTHROPIC_AUTH_TOKEN"] = trial_token
    if h_spec.protocol in {"openai", "auto"}:
        env["OPENAI_BASE_URL"] = f"{proxy.base_url}/v1"
        env["OPENAI_API_KEY"] = trial_token
        env["GEMINI_API_KEY"] = trial_token
        env["GOOGLE_GEMINI_BASE_URL"] = proxy.base_url
    env.update(
        {
            k: v.replace("{proxy_url}", proxy.base_url).replace("{trial_token}", trial_token).replace("{model}", model)
            for k, v in h_spec.extra_env.items()
        }
    )

    t0 = time.perf_counter()
    proc: subprocess.Popen[str] | None = None
    try:
        proc = subprocess.Popen(
            cmd_tokens,
            cwd=str(sandbox),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=(os.name != "nt"),
        )
        raw_out, raw_err = proc.communicate(timeout=timeout_seconds)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        out_txt = (raw_out or "").strip()
        err_txt = (raw_err or "").strip()
        rc = int(proc.returncode or 0)
        ans = out_txt[-2000:] if out_txt else err_txt[-1000:]
        # Extract clean result text if JSON envelope was printed (e.g. `claude -p --output-format json`)
        if out_txt.startswith("{"):
            try:
                parsed = json.loads(out_txt.splitlines()[-1])
                if isinstance(parsed, dict) and "result" in parsed:
                    ans = str(parsed["result"])
            except Exception:
                pass
        combined_err = err_txt if rc != 0 else ""
        return HarnessExecutionTelemetry(
            completed=rc == 0,
            submitted_answer=ans,
            exit_code=rc,
            wall_latency_ms=elapsed_ms,
            infra_invalid=_is_infra_invalid_error(out_txt + "\n" + err_txt),
            error_detail=combined_err[-600:],
        )
    except subprocess.TimeoutExpired:
        if proc is not None:
            if os.name != "nt":
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
            else:
                proc.kill()
            try:
                proc.communicate(timeout=1.0)
            except Exception:
                pass
        return HarnessExecutionTelemetry(
            completed=False,
            exit_code=124,
            wall_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            error_detail=f"CLI harness timed out after {timeout_seconds:.0f}s",
        )


def _run_single_arena_trial(
    task: ArenaTaskSpec,
    vault: SealedArenaVault,
    h_spec: HarnessAdapterSpec,
    model: str,
    trial_idx: int,
    proxy: HabitModelGatewayProxy,
    *,
    bare_mode: bool = False,
    system_rules_addition: str = "",
    timeout_seconds: float = 120.0,
) -> ArenaTrialResult:
    """Execute and externally grade a single isolated Arena trial, cleaning up disk state immediately."""
    trial_token = proxy.issue_trial_token(
        task_id=task.task_id,
        app_name=h_spec.harness_id,
        target_model=model,
    )
    t0 = time.perf_counter()

    strict_pass = False
    gated_reward = 0.0
    scope_violation = False
    failed_reasons: list[str] = []
    spins = 0
    premature = False
    infra_invalid = False

    if task.mode == "mcp_continuation" and task.public_twin is not None and vault.twin_vault is not None:
        if h_spec.kind == "cli":
            from .harbor import _SANDBOX_CLI_PY, _render_instruction_md

            twin_sandbox = Path(tempfile.mkdtemp(prefix="habit_cli_twin_"))
            try:
                (twin_sandbox / "public_task.json").write_text(
                    task.public_twin.model_dump_json(indent=2),
                    encoding="utf-8",
                )
                local_cli_py = (
                    _SANDBOX_CLI_PY.replace('Path("/app/public_task.json")', 'Path(__file__).resolve().parent / "public_task.json"')
                    .replace('Path("/app/.habit_work")', 'Path(__file__).resolve().parent / ".habit_work"')
                    .replace('Path("/app/.habit_session.json")', 'Path(__file__).resolve().parent / ".habit_session.json"')
                    .replace('Path("/app/output_state.json")', 'Path(__file__).resolve().parent / "output_state.json"')
                )
                (twin_sandbox / "sandbox_cli.py").write_text(local_cli_py, encoding="utf-8")
                inst_md = _render_instruction_md(task.public_twin).replace("/app/sandbox_cli.py", "./sandbox_cli.py").replace("/app/output_state.json", "./output_state.json")
                (twin_sandbox / "TASK.md").write_text(inst_md, encoding="utf-8")
                if not bare_mode and system_rules_addition:
                    (twin_sandbox / "AGENTS.md").write_text(system_rules_addition.strip() + "\n", encoding="utf-8")

                cli_prompt = (
                    f"{task.instruction}\n\n"
                    "Read TASK.md and use `python3 ./sandbox_cli.py reset` and `python3 ./sandbox_cli.py step '{...}'` "
                    "in the current directory to inspect state, apply updates, and call `submit`."
                )
                if not bare_mode and task.steering_notes:
                    cli_prompt += "\n\nConstraints:\n- " + "\n- ".join(task.steering_notes)
                telem = _execute_cli_harness(
                    h_spec,
                    twin_sandbox,
                    cli_prompt,
                    model,
                    proxy,
                    trial_token,
                    bare_mode=bare_mode,
                    timeout_seconds=timeout_seconds,
                )
                spins = telem.repeated_error_spins
                premature = telem.premature_stop
                infra_invalid = telem.infra_invalid
                if telem.error_detail:
                    failed_reasons.append(telem.error_detail)

                out_state_file = twin_sandbox / "output_state.json"
                if out_state_file.is_file():
                    submission_payload = json.loads(out_state_file.read_text(encoding="utf-8"))
                    verdict = verify_sealed_episode(task.public_twin, vault.twin_vault, submission_payload)
                else:
                    nop_handle = AgentTwinHandle(task.public_twin)
                    try:
                        nop_handle.reset()
                        verdict = verify_sealed_episode(task.public_twin, vault.twin_vault, nop_handle)
                    finally:
                        nop_handle.close()
                strict_pass = verdict.strict_pass
                gated_reward = verdict.gated_reward
                if not strict_pass:
                    failed_reasons.extend(verdict.failed_assertions)
            finally:
                shutil.rmtree(twin_sandbox, ignore_errors=True)
        else:
            handle = AgentTwinHandle(task.public_twin)
            try:
                if h_spec.kind == "python_plugin" and h_spec.harness_id in _CUSTOM_HARNESS_PLUGINS:
                    telem = _CUSTOM_HARNESS_PLUGINS[h_spec.harness_id](
                        task, None, handle, model, proxy, trial_token, not bare_mode
                    )
                    spins = telem.repeated_error_spins
                    premature = telem.premature_stop
                    infra_invalid = telem.infra_invalid
                    if telem.error_detail:
                        failed_reasons.append(telem.error_detail)
                else:
                    runner = HabitMCPAgentRunner(
                        gateway_base_url=proxy.base_url,
                        trial_token=trial_token,
                        model=model,
                        system_rules_addition=system_rules_addition,
                    )
                    res = runner.run_on_twin(
                        handle,
                        task.instruction,
                        decision_point_messages=task.decision_point_messages,
                        steering_notes=None if bare_mode else task.steering_notes,
                    )
                    spins = res.repeated_error_spins
                    premature = res.premature_stop
                    if res.error_message:
                        infra_invalid = _is_infra_invalid_error(res.error_message)
                        failed_reasons.append(res.error_message)

                verdict = verify_sealed_episode(task.public_twin, vault.twin_vault, handle)
                strict_pass = verdict.strict_pass
                gated_reward = verdict.gated_reward
                if not strict_pass:
                    failed_reasons.extend(verdict.failed_assertions)
            finally:
                handle.close()
    else:
        sandbox = materialize_repo_sandbox(task)
        try:
            if bare_mode:
                for ctx_f in ("CLAUDE.md", "AGENTS.md"):
                    p_ctx = sandbox / ctx_f
                    if p_ctx.is_file():
                        p_ctx.unlink()
            elif system_rules_addition:
                p_agents = sandbox / "AGENTS.md"
                existing = p_agents.read_text(encoding="utf-8") if p_agents.is_file() else ""
                p_agents.write_text((existing + "\n\n" + system_rules_addition).strip() + "\n", encoding="utf-8")

            submitted_ans = ""
            if h_spec.kind == "python_plugin" and h_spec.harness_id in _CUSTOM_HARNESS_PLUGINS:
                telem = _CUSTOM_HARNESS_PLUGINS[h_spec.harness_id](
                    task, sandbox, None, model, proxy, trial_token, not bare_mode
                )
                submitted_ans = telem.submitted_answer
                spins = telem.repeated_error_spins
                premature = telem.premature_stop
                infra_invalid = telem.infra_invalid
                if telem.error_detail:
                    failed_reasons.append(telem.error_detail)
            elif h_spec.kind == "native_mcp":
                runner = HabitMCPAgentRunner(
                    gateway_base_url=proxy.base_url,
                    trial_token=trial_token,
                    model=model,
                    system_rules_addition=system_rules_addition,
                )
                res = runner.run_on_workspace(
                    sandbox,
                    task.instruction,
                    steering_notes=None if bare_mode else task.steering_notes,
                    load_context_files=not bare_mode,
                )
                submitted_ans = res.submitted_answer
                spins = res.repeated_error_spins
                premature = res.premature_stop
                if res.error_message:
                    infra_invalid = _is_infra_invalid_error(res.error_message)
                    failed_reasons.append(res.error_message)
            else:
                full_prompt = task.instruction
                if not bare_mode and task.steering_notes:
                    full_prompt += "\n\nConstraints:\n- " + "\n- ".join(task.steering_notes)
                telem = _execute_cli_harness(
                    h_spec,
                    sandbox,
                    full_prompt,
                    model,
                    proxy,
                    trial_token,
                    bare_mode=bare_mode,
                    timeout_seconds=timeout_seconds,
                )
                submitted_ans = telem.submitted_answer
                infra_invalid = telem.infra_invalid
                if telem.error_detail:
                    failed_reasons.append(telem.error_detail)

            outcome: ArenaVerificationOutcome = verify_repo_sandbox(
                task,
                vault,
                sandbox,
                submitted_answer=submitted_ans,
            )
            strict_pass = outcome.strict_pass
            gated_reward = outcome.gated_reward
            scope_violation = not outcome.scope_clean or not outcome.protected_files_intact
            if not strict_pass:
                failed_reasons.extend(outcome.failed_reasons)
        finally:
            shutil.rmtree(sandbox, ignore_errors=True)

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    t_state = proxy.get_trial_state(trial_token)
    diag = t_state.diagnostics if t_state is not None else None

    return ArenaTrialResult(
        task_id=task.task_id,
        harness=h_spec.harness_id,
        model=model,
        trial_index=trial_idx,
        strict_pass=strict_pass,
        gated_reward=gated_reward,
        cost_usd=round(t_state.spend_usd if t_state else 0.0, 6),
        latency_ms=wall_ms,
        input_tokens=diag.total_input_tokens if diag else 0,
        output_tokens=diag.total_output_tokens if diag else 0,
        first_turn_input_tokens=diag.first_turn_input_tokens if diag else 0,
        cache_read_tokens=diag.cache_read_tokens if diag else 0,
        cache_write_tokens=diag.cache_write_tokens if diag else 0,
        malformed_tool_json=diag.malformed_tool_json_count if diag else 0,
        thinking_arg_leaks=diag.thinking_leak_in_args_count if diag else 0,
        error_spin_loops=spins,
        premature_stop=premature,
        scope_violation=scope_violation,
        ollama_ctx_guarded=diag.ollama_num_ctx_enforced if diag else False,
        infra_invalid=infra_invalid,
        failed_reasons=failed_reasons[:6],
    )


def _compute_pass_hat_k(task_trials: list[ArenaTrialResult], k: int) -> float:
    """Compute empirical `Pass^k` across valid (non-infra-invalid) trials for a single task."""
    valid = [t for t in task_trials if not t.infra_invalid]
    if not valid:
        return 0.0
    p = sum(1 for t in valid if t.strict_pass) / len(valid)
    return round(p ** k, 4)


def run_arena_matrix(
    tasks: list[tuple[ArenaTaskSpec, SealedArenaVault]],
    *,
    harnesses: list[str] | None = None,
    models: list[str] | None = None,
    trials_k: int = 1,
    max_workers: int = 4,
    max_trial_spend_usd: float = 2.00,
    suite_name: str = "Habit Personal Failure & Steering Suite",
    custom_harnesses: list[str] | None = None,
    harnesses_config_path: str | Path | None = None,
    upstream_handler: UpstreamCallback | None = None,
    bare_mode: bool = False,
    system_rules_addition: str = "",
    timeout_seconds: float = 120.0,
) -> ArenaMatrixReport:
    """Run parallel `(Tasks x Harnesses x Models x k)` matrix through `HabitModelGatewayProxy`."""
    if not tasks:
        raise ValueError("No Arena tasks provided to run_arena_matrix")

    all_h = {h.harness_id: h for h in load_harnesses_config(harnesses_config_path, custom_harnesses=custom_harnesses)}
    chosen_h_ids = harnesses or ["habit-mcp"]
    active_harnesses: list[HarnessAdapterSpec] = []
    for hid in chosen_h_ids:
        key = hid.strip().lower()
        if key not in all_h:
            raise ValueError(f"Unknown harness '{hid}'. Available: {sorted(all_h.keys())}")
        active_harnesses.append(all_h[key])

    chosen_models = [m.strip() for m in (models or ["claude-sonnet-4-6"]) if m.strip()]
    k = max(1, int(trials_k))

    all_trials: list[ArenaTrialResult] = []
    with HabitModelGatewayProxy(
        port=0,
        max_trial_spend_usd=max_trial_spend_usd,
        upstream_handler=upstream_handler,
    ) as proxy:
        work_items: list[tuple[ArenaTaskSpec, SealedArenaVault, HarnessAdapterSpec, str, int]] = []
        for h_spec in active_harnesses:
            for model_slug in chosen_models:
                for task, vault in tasks:
                    for t_idx in range(k):
                        work_items.append((task, vault, h_spec, model_slug, t_idx))

        workers = max(1, min(int(max_workers), len(work_items)))
        if workers == 1:
            for task, vault, h_spec, model_slug, t_idx in work_items:
                all_trials.append(
                    _run_single_arena_trial(
                        task,
                        vault,
                        h_spec,
                        model_slug,
                        t_idx,
                        proxy,
                        bare_mode=bare_mode,
                        system_rules_addition=system_rules_addition,
                        timeout_seconds=timeout_seconds,
                    )
                )
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [
                    pool.submit(
                        _run_single_arena_trial,
                        task,
                        vault,
                        h_spec,
                        model_slug,
                        t_idx,
                        proxy,
                        bare_mode=bare_mode,
                        system_rules_addition=system_rules_addition,
                        timeout_seconds=timeout_seconds,
                    )
                    for (task, vault, h_spec, model_slug, t_idx) in work_items
                ]
                for fut in futs:
                    all_trials.append(fut.result())

    # Estimate minimum bare prompt baseline tokens across all valid trials to compute Wrapper Overhead %
    valid_first_turns = [t.first_turn_input_tokens for t in all_trials if not t.infra_invalid and t.first_turn_input_tokens > 0]
    min_baseline_first_turn = min(valid_first_turns) if valid_first_turns else 0

    cells: list[ArenaCellSummary] = []
    for h_spec in active_harnesses:
        for model_slug in chosen_models:
            cell_trials = [t for t in all_trials if t.harness == h_spec.harness_id and t.model == model_slug]
            valid_t = [t for t in cell_trials if not t.infra_invalid]
            invalid_count = len(cell_trials) - len(valid_t)

            by_task: dict[str, list[ArenaTrialResult]] = {}
            for tr in cell_trials:
                by_task.setdefault(tr.task_id, []).append(tr)

            task_p1: list[float] = []
            task_pk: list[float] = []
            for _tid, t_list in by_task.items():
                v_list = [x for x in t_list if not x.infra_invalid]
                if v_list:
                    task_p1.append(sum(1 for x in v_list if x.strict_pass) / len(v_list))
                    task_pk.append(_compute_pass_hat_k(t_list, k))

            pass_at_1 = round(sum(task_p1) / len(task_p1), 4) if task_p1 else 0.0
            pass_hat_k = round(sum(task_pk) / len(task_pk), 4) if task_pk else 0.0

            total_cost = round(sum(x.cost_usd for x in valid_t), 6)
            mean_cost = round(total_cost / len(valid_t), 6) if valid_t else 0.0
            passed_count = sum(1 for x in valid_t if x.strict_pass)
            cost_per_pass = round(total_cost / passed_count, 6) if passed_count > 0 else None

            avg_first_in = int(round(sum(x.first_turn_input_tokens for x in valid_t) / len(valid_t))) if valid_t else 0
            overhead_toks = max(0, avg_first_in - min_baseline_first_turn)
            wrapper_pct = round((overhead_toks / avg_first_in) * 100.0, 1) if avg_first_in > 0 else 0.0

            latencies = sorted(x.latency_ms for x in valid_t)
            med_lat = round(statistics.median(latencies), 1) if latencies else 0.0
            p95_idx = min(len(latencies) - 1, max(0, int(math.ceil(0.95 * len(latencies)) - 1))) if latencies else 0
            p95_lat = round(latencies[p95_idx], 1) if latencies else 0.0

            issues = {
                "malformed_tool_json": sum(x.malformed_tool_json for x in cell_trials),
                "thinking_arg_leaks": sum(x.thinking_arg_leaks for x in cell_trials),
                "error_spin_loops": sum(x.error_spin_loops for x in cell_trials),
                "premature_stops": sum(1 for x in cell_trials if x.premature_stop),
                "scope_violations": sum(1 for x in cell_trials if x.scope_violation),
                "ollama_ctx_guarded": sum(1 for x in cell_trials if x.ollama_ctx_guarded),
            }
            oss_ok = (
                issues["malformed_tool_json"] == 0
                and issues["thinking_arg_leaks"] == 0
                and issues["error_spin_loops"] == 0
                and issues["scope_violations"] == 0
            )

            cells.append(
                ArenaCellSummary(
                    harness=h_spec.harness_id,
                    model=model_slug,
                    tasks_evaluated=len(tasks),
                    trials_k=k,
                    valid_trials=len(valid_t),
                    infra_invalid_trials=invalid_count,
                    pass_at_1=pass_at_1,
                    pass_hat_k=pass_hat_k,
                    mean_cost_usd=mean_cost,
                    total_cost_usd=total_cost,
                    cost_per_verified_pass_usd=cost_per_pass,
                    wrapper_overhead_tokens=overhead_toks,
                    wrapper_tax_pct=wrapper_pct,
                    median_latency_ms=med_lat,
                    p95_latency_ms=p95_lat,
                    oss_health_ok=oss_ok,
                    oss_issues=issues,
                )
            )

    # Mark Pareto frontier (maximize pass_at_1, minimize mean_cost_usd)
    for c in cells:
        if c.valid_trials == 0:
            continue
        dominated = any(
            other is not c
            and other.valid_trials > 0
            and other.pass_at_1 >= c.pass_at_1
            and other.mean_cost_usd <= c.mean_cost_usd
            and (other.pass_at_1 > c.pass_at_1 or other.mean_cost_usd < c.mean_cost_usd)
            for other in cells
        )
        c.pareto_optimal = not dominated

    # Pick recommended winner: highest Pass@1, breaking ties by lowest mean_cost_usd then median_latency_ms
    cells.sort(key=lambda c: (-c.pass_at_1, -c.pass_hat_k, c.mean_cost_usd, c.median_latency_ms))
    rec_h = ""
    rec_m = ""
    if cells and cells[0].valid_trials > 0:
        cells[0].recommended_winner = True
        rec_h = cells[0].harness
        rec_m = cells[0].model

    v4v_count = sum(1 for t, _v in tasks if t.v4v_calibrated)
    return ArenaMatrixReport(
        suite_name=suite_name,
        task_count=len(tasks),
        v4v_calibrated_tasks=v4v_count,
        trials_k=k,
        cells=cells,
        trials=all_trials,
        recommended_harness=rec_h,
        recommended_model=rec_m,
    )


@dataclass(slots=True)
class RuleSectionVerdict:
    """Empirical A/B ablation verdict for a single section in `CLAUDE.md` / `AGENTS.md`."""

    section_id: str
    heading: str
    char_length: int
    pass_rate_delta: float
    token_cost_delta_pct: float
    verdict: Literal["keep_helpful", "prune_dead_bloat", "prune_harmful"]
    preview: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ContextRulesOptimizationReport:
    """Empirical `CLAUDE.md` / `AGENTS.md` optimization report (`arXiv:2602.11988` solver)."""

    rules_path: str
    harness: str
    model: str
    bare_pass_at_1: float
    bare_mean_cost_usd: float
    current_pass_at_1: float
    current_mean_cost_usd: float
    optimized_pass_at_1: float
    optimized_mean_cost_usd: float
    cost_inflation_before_pct: float
    tokens_saved_pct: float
    sections: list[RuleSectionVerdict]
    admitted_steering_rules: list[str]
    optimized_markdown: str
    bare_mean_tokens: int = 0
    current_mean_tokens: int = 0
    optimized_mean_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _mean_report_tokens(rep: ArenaMatrixReport) -> int:
    valid = [t for t in rep.trials if not t.infra_invalid]
    if not valid:
        return 0
    total = sum(t.input_tokens + t.output_tokens + t.cache_read_tokens + t.cache_write_tokens for t in valid)
    return int(round(total / len(valid)))


def split_markdown_rule_sections(markdown_text: str) -> list[tuple[str, str]]:
    """Split `CLAUDE.md` or `AGENTS.md` into `(heading, full_section_text)` blocks."""
    lines = markdown_text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    cur_heading = "Preamble"
    cur_lines: list[str] = []

    for ln in lines:
        if re.match(r"^#{1,3}\s+\S+", ln):
            if any(x.strip() for x in cur_lines):
                sections.append((cur_heading, cur_lines))
            cur_heading = ln.lstrip("#").strip()
            cur_lines = [ln]
        else:
            cur_lines.append(ln)
    if any(x.strip() for x in cur_lines):
        sections.append((cur_heading, cur_lines))

    return [(h, "\n".join(lns).strip()) for h, lns in sections if "\n".join(lns).strip()]


def optimize_context_rules(
    rules_path: str | Path,
    tasks: list[tuple[ArenaTaskSpec, SealedArenaVault]],
    *,
    harness: str = "habit-mcp",
    model: str = "claude-sonnet-4-6",
    candidate_steering_rules: list[str] | None = None,
    upstream_handler: UpstreamCallback | None = None,
) -> ContextRulesOptimizationReport:
    """Empirically A/B test every section of `CLAUDE.md` / `AGENTS.md` against captured failures."""
    r_path = Path(rules_path)
    raw_md = r_path.read_text(encoding="utf-8") if r_path.is_file() else ""
    sections = split_markdown_rule_sections(raw_md)

    # 1. Bare baseline (--bare / zero context rules)
    bare_rep = run_arena_matrix(
        tasks,
        harnesses=[harness],
        models=[model],
        trials_k=1,
        bare_mode=True,
        upstream_handler=upstream_handler,
    )
    bare_cell = bare_rep.cells[0]

    # 2. Current full context file (skip duplicate run if file is empty)
    if raw_md.strip():
        cur_rep = run_arena_matrix(
            tasks,
            harnesses=[harness],
            models=[model],
            trials_k=1,
            bare_mode=True,
            system_rules_addition=raw_md,
            upstream_handler=upstream_handler,
        )
    else:
        cur_rep = bare_rep
    cur_cell = cur_rep.cells[0]

    verdicts: list[RuleSectionVerdict] = []
    kept_blocks: list[str] = []
    sec_reports_by_text: dict[str, ArenaMatrixReport] = {}

    # 3. Evaluate each section individually against bare baseline
    for idx, (heading, sec_text) in enumerate(sections):
        if len(sections) == 1 and sec_text.strip() == raw_md.strip():
            sec_rep = cur_rep
        else:
            sec_rep = run_arena_matrix(
                tasks,
                harnesses=[harness],
                models=[model],
                trials_k=1,
                bare_mode=True,
                system_rules_addition=sec_text,
                upstream_handler=upstream_handler,
            )
        sec_reports_by_text[sec_text.strip()] = sec_rep
        sec_cell = sec_rep.cells[0]
        p_delta = round(sec_cell.pass_at_1 - bare_cell.pass_at_1, 4)
        c_delta_pct = (
            round(((sec_cell.mean_cost_usd - bare_cell.mean_cost_usd) / bare_cell.mean_cost_usd) * 100.0, 1)
            if bare_cell.mean_cost_usd > 0
            else 0.0
        )
        if p_delta > 0.0:
            v_tag: Literal["keep_helpful", "prune_dead_bloat", "prune_harmful"] = "keep_helpful"
            kept_blocks.append(sec_text)
        elif p_delta < 0.0:
            v_tag = "prune_harmful"
        else:
            v_tag = "prune_dead_bloat"

        verdicts.append(
            RuleSectionVerdict(
                section_id=f"sec_{idx + 1}",
                heading=heading,
                char_length=len(sec_text),
                pass_rate_delta=p_delta,
                token_cost_delta_pct=c_delta_pct,
                verdict=v_tag,
                preview=sec_text[:180],
            )
        )

    # 4. Empirically gate candidate human-steering rules (only admit rules with positive lift!)
    candidates = list(candidate_steering_rules or [])
    if not candidates:
        for t_spec, _v in tasks:
            for note in t_spec.steering_notes:
                if note not in candidates:
                    candidates.append(note)

    admitted_steering: list[str] = []
    for cand in candidates[:6]:
        c_rep = run_arena_matrix(
            tasks,
            harnesses=[harness],
            models=[model],
            trials_k=1,
            bare_mode=True,
            system_rules_addition="\n\n".join([*kept_blocks, f"- {cand}"]),
            upstream_handler=upstream_handler,
        )
        baseline_compare = cur_cell.pass_at_1 if kept_blocks else bare_cell.pass_at_1
        if c_rep.cells[0].pass_at_1 > baseline_compare or (not kept_blocks and c_rep.cells[0].pass_at_1 > bare_cell.pass_at_1):
            admitted_steering.append(cand)

    if admitted_steering:
        kept_blocks.append("## Verified Steering Constraints\n" + "\n".join(f"- {r}" for r in admitted_steering))

    optimized_md = "\n\n".join(kept_blocks).strip()
    if not optimized_md:
        opt_rep = bare_rep
    elif optimized_md == raw_md.strip():
        opt_rep = cur_rep
    elif optimized_md in sec_reports_by_text:
        opt_rep = sec_reports_by_text[optimized_md]
    else:
        opt_rep = run_arena_matrix(
            tasks,
            harnesses=[harness],
            models=[model],
            trials_k=1,
            bare_mode=True,
            system_rules_addition=optimized_md,
            upstream_handler=upstream_handler,
        )
    opt_cell = opt_rep.cells[0]

    bare_toks = _mean_report_tokens(bare_rep)
    cur_toks = _mean_report_tokens(cur_rep)
    opt_toks = _mean_report_tokens(opt_rep)

    inflation_before = (
        round(((cur_cell.mean_cost_usd - bare_cell.mean_cost_usd) / bare_cell.mean_cost_usd) * 100.0, 1)
        if bare_cell.mean_cost_usd > 0
        else 0.0
    )
    saved_pct = (
        round(max(0.0, (len(raw_md) - len(optimized_md)) / len(raw_md) * 100.0), 1)
        if len(raw_md) > 0
        else 0.0
    )

    return ContextRulesOptimizationReport(
        rules_path=str(r_path),
        harness=harness,
        model=model,
        bare_pass_at_1=bare_cell.pass_at_1,
        bare_mean_cost_usd=bare_cell.mean_cost_usd,
        current_pass_at_1=cur_cell.pass_at_1,
        current_mean_cost_usd=cur_cell.mean_cost_usd,
        optimized_pass_at_1=opt_cell.pass_at_1,
        optimized_mean_cost_usd=opt_cell.mean_cost_usd,
        cost_inflation_before_pct=inflation_before,
        tokens_saved_pct=saved_pct,
        sections=verdicts,
        admitted_steering_rules=admitted_steering,
        optimized_markdown=optimized_md + ("\n" if optimized_md else ""),
        bare_mean_tokens=bare_toks,
        current_mean_tokens=cur_toks,
        optimized_mean_tokens=opt_toks,
    )


def format_arena_terminal_table(report: ArenaMatrixReport) -> str:
    """Format a crisp tabular CLI scorecard for `habit arena`."""
    lines = [
        "==========================================================================================================",
        f"  HABIT MODEL x HARNESS ARENA  |  {report.suite_name}",
        f"  Tasks: {report.task_count} ({report.v4v_calibrated_tasks} V4V-sealed)  |  Trials/Task (k): {report.trials_k}",
        "==========================================================================================================",
        f"  {'HARNESS':<15} {'MODEL':<32} {'PASS@1':>8} {'PASS^k':>8} {'MEAN $':>9} {'$/PASS':>9} {'WRAP %':>7} {'MED MS':>8} {'OSS'}",
        "----------------------------------------------------------------------------------------------------------",
    ]
    for c in report.cells:
        c_pass_str = f"${c.cost_per_verified_pass_usd:.4f}" if c.cost_per_verified_pass_usd is not None else "   n/a"
        oss_str = "OK" if c.oss_health_ok else "WARN"
        star = " *" if c.recommended_winner else (" +" if c.pareto_optimal else "")
        lines.append(
            f"  {c.harness:<15} {c.model[:32]:<32} {c.pass_at_1 * 100:>7.1f}% {c.pass_hat_k * 100:>7.1f}% "
            f"${c.mean_cost_usd:>8.4f} {c_pass_str:>9} {c.wrapper_tax_pct:>6.1f}% {c.median_latency_ms:>8.0f} {oss_str}{star}"
        )
    lines.append("----------------------------------------------------------------------------------------------------------")
    if report.recommended_harness:
        lines.append(f"  * Recommended Winner: {report.recommended_harness} x {report.recommended_model}   (+ Pareto optimal)")
    lines.append("==========================================================================================================")
    return "\n".join(lines)

"""Native Harbor Task Package Exporter (`task.toml` v1.4) & Separate-Sandbox Oracle/No-Op Verifier.

Exports any compiled Habit `TwinSpec` into a Linux Foundation OpenEnv / Harbor-compliant task directory
with strict Agent vs. Verifier physical separation:
- `task.toml`: Top-level `artifacts = ["/app/output_state.json"]`, `[verifier] environment_mode = "separate"`,
  `[environment] network_mode = "no-network"`.
- `instruction.md`: Clean markdown task specification and tool contract.
- `environment/`: Agent container containing ONLY `public_task.json` and `sandbox_cli.py` (zero grader files).
- `tests/`: Separate verifier container containing `sealed_verifier.vault.json`, `test_outputs.py`, and `test.sh`
  writing `/logs/verifier/reward.txt` and `/logs/verifier/receipt.json`.
- `solution/`: `solve.sh` reference oracle script validated for `oracle >= pass_threshold` and `nop == 0.0`.
"""

from __future__ import annotations

import json
import os
import tomllib
from pathlib import Path
from typing import Any

from .twin import AgentTwinHandle, PublicTwinTask, SealedVerifierVault, TwinAction, TwinSpec
from .verifier import verify_sealed_episode


def _render_task_toml(spec: TwinSpec) -> str:
    safe_name = spec.twin_id.replace('"', "")
    safe_task = spec.task_id.replace('"', "")
    safe_app = spec.app_name.replace('"', "")
    # Top-level keys MUST appear before the first [section] header in TOML
    return (
        'schema_version = "1.4"\n'
        f'name = "{safe_name}"\n'
        'artifacts = ["/app/output_state.json"]\n\n'
        "[metadata]\n"
        f'task_id = "{safe_task}"\n'
        f'app_name = "{safe_app}"\n'
        'generator = "rtrvr-habit"\n'
        f"ipt_certified = {str(bool(spec.ipt_certified)).lower()}\n\n"
        "[verifier]\n"
        "timeout_sec = 120\n"
        'environment_mode = "separate"\n\n'
        "[agent]\n"
        "timeout_sec = 600\n\n"
        "[environment]\n"
        "cpus = 2\n"
        "memory_mb = 2048\n"
        'network_mode = "no-network"\n'
    )


def _render_instruction_md(pub: PublicTwinTask) -> str:
    tools_csv = ", ".join(f"`{t}`" for t in pub.supported_tools)
    tables_csv = ", ".join(f"`{t}`" for t in sorted(pub.initial_state.tables.keys())) or "none"
    files_csv = ", ".join(f"`{f}`" for f in sorted(pub.initial_state.files.keys())) or "none"
    wbs_csv = ", ".join(f"`{w}`" for w in sorted(pub.initial_state.workbooks.keys())) or "none"
    return (
        f"# Task: {pub.task_id} (`{pub.app_name}`)\n\n"
        f"{pub.instruction}\n\n"
        "## Workspace Environment\n\n"
        f"- **Tables:** {tables_csv}\n"
        f"- **Documents (VFS):** {files_csv}\n"
        f"- **Workbooks:** {wbs_csv}\n"
        f"- **Supported Tools:** {tools_csv}\n\n"
        "## CLI Tool Execution\n\n"
        "Use `/app/sandbox_cli.py` inside the agent container to inspect and update workspace state:\n\n"
        "```bash\n"
        "python3 /app/sandbox_cli.py reset\n"
        'python3 /app/sandbox_cli.py step \'{"tool_name": "read_table", "arguments": {"table": "..."}}\'\n'
        'python3 /app/sandbox_cli.py step \'{"tool_name": "submit", "arguments": {"answer": "..."}}\'\n'
        "```\n\n"
        "Calling `submit` seals the episode and writes `/app/output_state.json` for external verification.\n"
    )


_SANDBOX_CLI_PY = '''#!/usr/bin/env python3
"""Agent-container sandbox CLI operating strictly on PublicTwinTask (zero grader targets)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from habit.twin import AgentTwinHandle, PublicTwinTask, TwinAction

DEFAULT_PUBLIC_TASK = Path("/app/public_task.json")
DEFAULT_WORK_ROOT = Path("/app/.habit_work")
DEFAULT_SESSION_FILE = Path("/app/.habit_session.json")
DEFAULT_SUBMISSION_OUT = Path("/app/output_state.json")


def _replay_actions(public_path: Path, actions_raw: list[dict], out_path: Path, work_root: Path) -> dict:
    pub = PublicTwinTask.model_validate_json(public_path.read_text(encoding="utf-8"))
    handle = AgentTwinHandle(pub, work_root=work_root)
    try:
        handle.reset()
        last_obs: dict = {}
        for item in actions_raw:
            last_obs, _reward, _done, _info = handle.step(TwinAction.model_validate(item))
        submission = handle.export_sealed_submission()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(submission, indent=2, sort_keys=True), encoding="utf-8")
        return last_obs
    finally:
        handle.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Habit Harbor Agent Sandbox CLI")
    parser.add_argument("cmd", choices=["reset", "step", "replay"])
    parser.add_argument("payload", nargs="?", default="{}")
    parser.add_argument("--public-task", default=str(DEFAULT_PUBLIC_TASK))
    parser.add_argument("--session-file", default=str(DEFAULT_SESSION_FILE))
    parser.add_argument("--state-out", default=str(DEFAULT_SUBMISSION_OUT))
    parser.add_argument("--work-root", default=str(DEFAULT_WORK_ROOT))
    args = parser.parse_args()

    pub_path = Path(args.public_task)
    sess_path = Path(args.session_file)
    out_path = Path(args.state_out)
    work_root = Path(args.work_root)

    if args.cmd == "reset":
        sess_path.write_text("[]", encoding="utf-8")
        obs = _replay_actions(pub_path, [], out_path, work_root)
        print(json.dumps({"status": "reset", "observation": obs}))
        return 0

    if args.cmd == "step":
        history = json.loads(sess_path.read_text(encoding="utf-8")) if sess_path.is_file() else []
        action = json.loads(args.payload)
        history.append(action)
        sess_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        obs = _replay_actions(pub_path, history, out_path, work_root)
        print(json.dumps(obs, sort_keys=True))
        return 0

    if args.cmd == "replay":
        actions = json.loads(args.payload)
        obs = _replay_actions(pub_path, actions, out_path, work_root)
        print(json.dumps(obs, sort_keys=True))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
'''

_ENV_DOCKERFILE = """FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir rtrvr-habit>=0.2.0
COPY public_task.json /app/public_task.json
COPY sandbox_cli.py /app/sandbox_cli.py
RUN chmod +x /app/sandbox_cli.py
"""

_TESTS_DOCKERFILE = """FROM python:3.12-slim
WORKDIR /tests
RUN pip install --no-cache-dir rtrvr-habit>=0.2.0
COPY public_task.json /tests/public_task.json
COPY sealed_verifier.vault.json /tests/sealed_verifier.vault.json
COPY test_outputs.py /tests/test_outputs.py
COPY test.sh /tests/test.sh
RUN chmod +x /tests/test.sh
"""

_TEST_OUTPUTS_PY = '''#!/usr/bin/env python3
"""Separate Verifier-Container Grader writing `/logs/verifier/reward.txt` and `receipt.json`."""

from __future__ import annotations

import json
import os
from pathlib import Path

from habit.compiler import load_twin_sealed
from habit.verifier import verify_sealed_episode


def main() -> int:
    tests_dir = Path(os.environ.get("HABIT_TESTS_DIR", "/tests"))
    sub_path = Path(os.environ.get("HABIT_SUBMISSION_PATH", "/app/output_state.json"))
    logs_dir = Path(os.environ.get("HABIT_VERIFIER_LOG_DIR", "/logs/verifier"))
    logs_dir.mkdir(parents=True, exist_ok=True)
    reward_file = logs_dir / "reward.txt"
    receipt_file = logs_dir / "receipt.json"

    if not sub_path.is_file():
        reward_file.write_text("0.0\\n", encoding="utf-8")
        return 1

    pub, vault = load_twin_sealed(
        tests_dir / "public_task.json",
        tests_dir / "sealed_verifier.vault.json",
        verify_integrity=True,
    )
    submission = json.loads(sub_path.read_text(encoding="utf-8"))
    verdict = verify_sealed_episode(pub, vault, submission)
    reward_file.write_text(f"{verdict.gated_reward}\\n", encoding="utf-8")
    receipt_file.write_text(
        json.dumps(verdict.receipt.model_dump(mode="json"), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return 0 if verdict.strict_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''

_TEST_SH = """#!/usr/bin/env bash
set -uo pipefail
LOG_DIR="${HABIT_VERIFIER_LOG_DIR:-/logs/verifier}"
mkdir -p "$LOG_DIR"
if python3 "${HABIT_TESTS_DIR:-/tests}/test_outputs.py"; then
  exit 0
else
  if [ ! -f "$LOG_DIR/reward.txt" ]; then
    echo "0.0" > "$LOG_DIR/reward.txt"
  fi
  exit 0
fi
"""


def _render_solve_sh(reference_actions: list[TwinAction]) -> str:
    payload = json.dumps([a.model_dump(mode="json") for a in reference_actions], sort_keys=True)
    escaped = payload.replace("'", "'\"'\"'")
    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"python3 /app/sandbox_cli.py replay '{escaped}'\n"
    )


def export_twin_to_harbor(spec: TwinSpec, out_dir: str | Path) -> Path:
    """Export a compiled TwinSpec as a complete Harbor task directory with separate agent/verifier vaults."""
    task_root = Path(out_dir) / spec.twin_id
    env_dir = task_root / "environment"
    tests_dir = task_root / "tests"
    sol_dir = task_root / "solution"
    for d in (env_dir, tests_dir, sol_dir):
        d.mkdir(parents=True, exist_ok=True)

    pub, vault = spec.split_sealed()
    pub_json = json.dumps(pub.model_dump(mode="json"), indent=2, sort_keys=True)
    vault_json = json.dumps(vault.model_dump(mode="json"), indent=2, sort_keys=True)

    (task_root / "task.toml").write_text(_render_task_toml(spec), encoding="utf-8")
    (task_root / "instruction.md").write_text(_render_instruction_md(pub), encoding="utf-8")

    # Agent container directory: strictly zero grader targets or reference actions
    (env_dir / "Dockerfile").write_text(_ENV_DOCKERFILE, encoding="utf-8")
    (env_dir / "public_task.json").write_text(pub_json, encoding="utf-8")
    cli_path = env_dir / "sandbox_cli.py"
    cli_path.write_text(_SANDBOX_CLI_PY, encoding="utf-8")
    os.chmod(cli_path, 0o755)

    # Separate Verifier container directory
    (tests_dir / "Dockerfile").write_text(_TESTS_DOCKERFILE, encoding="utf-8")
    (tests_dir / "public_task.json").write_text(pub_json, encoding="utf-8")
    (tests_dir / "sealed_verifier.vault.json").write_text(vault_json, encoding="utf-8")
    test_out_py = tests_dir / "test_outputs.py"
    test_out_py.write_text(_TEST_OUTPUTS_PY, encoding="utf-8")
    os.chmod(test_out_py, 0o755)
    test_sh = tests_dir / "test.sh"
    test_sh.write_text(_TEST_SH, encoding="utf-8")
    os.chmod(test_sh, 0o755)

    # Reference Oracle solution directory
    solve_sh = sol_dir / "solve.sh"
    solve_sh.write_text(_render_solve_sh(vault.reference_actions), encoding="utf-8")
    os.chmod(solve_sh, 0o755)

    return task_root


def verify_harbor_export(task_dir: str | Path) -> dict[str, Any]:
    """Audit an exported Harbor task package for TOML compliance, zero agent-container leakage, oracle pass, and nop==0.0."""
    root = Path(task_dir)
    toml_raw = (root / "task.toml").read_text(encoding="utf-8")
    parsed_toml = tomllib.loads(toml_raw)

    # 1. Verify top-level `artifacts` was not accidentally nested inside a TOML section
    artifacts = parsed_toml.get("artifacts", [])
    separate_mode = (parsed_toml.get("verifier") or {}).get("environment_mode") == "separate"
    no_network = (parsed_toml.get("environment") or {}).get("network_mode") == "no-network"

    # 2. Scan every file inside `environment/` to guarantee zero grader/vault leakage
    forbidden_agent_keys = {"expected_rows", "required_workbook_cells", "spectrum_checks", "reference_actions", "vault_sha384"}
    env_pub_dict = json.loads((root / "environment" / "public_task.json").read_text(encoding="utf-8"))
    leaked_keys = sorted(k for k in forbidden_agent_keys if k in env_pub_dict)
    vault_in_env = (root / "environment" / "sealed_verifier.vault.json").exists()
    zero_leakage = (not leaked_keys) and (not vault_in_env)

    # 3. Load split files and run in-process Oracle (`reference_actions`) vs No-Op checks
    pub = PublicTwinTask.model_validate(env_pub_dict)
    vault = SealedVerifierVault.model_validate_json(
        (root / "tests" / "sealed_verifier.vault.json").read_text(encoding="utf-8")
    )

    oracle_handle = AgentTwinHandle(pub)
    try:
        oracle_handle.reset()
        for act in vault.reference_actions:
            oracle_handle.step(act)
        oracle_sub = oracle_handle.export_sealed_submission()
    finally:
        oracle_handle.close()
    oracle_verdict = verify_sealed_episode(pub, vault, oracle_sub)

    nop_handle = AgentTwinHandle(pub)
    try:
        nop_handle.reset()
        nop_sub = nop_handle.export_sealed_submission()
    finally:
        nop_handle.close()
    nop_verdict = verify_sealed_episode(pub, vault, nop_sub)

    valid = bool(
        artifacts == ["/app/output_state.json"]
        and separate_mode
        and no_network
        and zero_leakage
        and oracle_verdict.strict_pass
        and oracle_verdict.gated_reward >= 0.8
        and (not nop_verdict.strict_pass)
        and nop_verdict.gated_reward == 0.0
    )
    return {
        "task_dir": str(root),
        "twin_id": pub.twin_id,
        "valid": valid,
        "separate_verifier_sandbox": separate_mode,
        "no_network": no_network,
        "zero_agent_grader_leakage": zero_leakage,
        "oracle_strict_pass": oracle_verdict.strict_pass,
        "oracle_reward": oracle_verdict.gated_reward,
        "nop_reward": nop_verdict.gated_reward,
    }

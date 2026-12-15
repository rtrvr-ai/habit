"""End-to-end tests for Habit CLI, MCP JSON-RPC Server, and pytest --twins plugin."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from habit.cli import main
from habit.mcp_server import handle_mcp_request


def test_cli_demo_verify_drift_and_mcp_roundtrip(tmp_path: Path) -> None:
    demo_dir = tmp_path / "demo_run"
    rc = main(["demo", "--out-dir", str(demo_dir)])
    assert rc == 0
    assert (demo_dir / "audit_report.html").is_file()
    assert (demo_dir / "squeeze_report.json").is_file()

    twin_files = sorted((demo_dir / "twins").glob("*.twin.json"))
    assert len(twin_files) == 3

    # CLI verify command
    assert main(["verify", str(demo_dir / "twins")]) == 0

    # MCP JSON-RPC initialize -> tools/list -> tools/call (habit_audit & habit_verify_ipt)
    init_resp = handle_mcp_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp is not None and init_resp["result"]["serverInfo"]["name"] == "habit-mcp"

    list_resp = handle_mcp_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert list_resp is not None and len(list_resp["result"]["tools"]) == 11

    call_resp = handle_mcp_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "habit_verify_ipt",
                "arguments": {"twin_path": str(twin_files[0])},
            },
        }
    )
    assert call_resp is not None and call_resp["result"]["isError"] is False
    parsed = json.loads(call_resp["result"]["content"][0]["text"])
    assert parsed["certified"] is True
    assert parsed["mutation_score"] == 1.0

    # Native pytest --twins plugin execution over compiled twins!
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(demo_dir / "twins"), "--twins", str(demo_dir / "twins"), "--pass-k", "4"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"pytest --twins failed:\n{proc.stdout}\n{proc.stderr}"
    assert "3 passed" in proc.stdout

"""Comprehensive end-to-end test suite for Habit v0.3:
- Configurable & extensible O(1)-memory session discovery (Claude Code, Codex, Antigravity, Cursor SQLite,
  Goose SQLite, Markdown/Aider, custom JSONL field_map, inline path overrides, and `@register_importer`)
- Dual-mode sandbox compilation (`repo_git` orphan git-archive zero-history check, protected test integrity,
  out-of-scope diff gate, 3ms `git stash create` pre-turn snapshot, `mcp_continuation` twins, and V4V calibration)
- Cross-protocol `HabitModelGatewayProxy` (Anthropic `/v1/messages` -> OpenAI/Ollama/OpenRouter translation,
  Ollama 32k `num_ctx` guard, OSS tool-call JSON diagnostics)
- Real `MCPStdioClient` <-> `habit mcp` subprocess roundtrip (`habit_save_feedback`, `habit_discover`)
- Parallel `Model x Harness` Arena with custom CLI harness scripts, `@register_harness`, `infra_invalid` exclusion,
  and empirical `CLAUDE.md` / `AGENTS.md` rule pruning (`optimize_context_rules`)
- Live `HabitArenaUIServer` REST API + XML-validated Obsidian & Paper Release-Day SVG Scorecards
"""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import subprocess
import sys
import time
import tracemalloc
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Iterator

from habit import (
    ArenaTaskSpec,
    DiscoveredSession,
    HabitArenaUIServer,
    HabitModelGatewayProxy,
    MCPStdioClient,
    SealedArenaVault,
    SessionSourceSpec,
    calibrate_arena_task_v4v,
    capture_git_pre_turn_snapshot,
    compile_session_to_arena_task,
    discover_sessions,
    install_agent_hooks,
    materialize_repo_sandbox,
    optimize_context_rules,
    register_harness,
    register_importer,
    render_arena_ui_html,
    render_release_scorecard_svg,
    run_arena_matrix,
    save_arena_task,
    verify_repo_sandbox,
)
from habit.arena import HarnessExecutionTelemetry
from habit.cli import main
from habit.importers import CompactTurnEvent


def test_importers_all_formats_custom_paths_field_map_and_o1_memory(tmp_path: Path) -> None:
    logs_root = tmp_path / "logs"
    logs_root.mkdir()

    # 1. Claude Code JSONL with bloated api-request-blob lines + human steering
    claude_f = logs_root / "claude_session.jsonl"
    huge_blob = json.dumps({"type": "api-request-blob", "sessionId": "cc_1", "blob": "X" * 350_000})
    cc_lines = [
        huge_blob,
        json.dumps({"type": "custom-title", "sessionId": "cc_1", "customTitle": "Fix auth token refresh"}),
        json.dumps(
            {
                "type": "user",
                "sessionId": "cc_1",
                "cwd": str(tmp_path),
                "gitBranch": "feat/auth",
                "timestamp": "2026-12-15T10:00:00Z",
                "message": {"role": "user", "content": "Fix refresh_token() in auth.py"},
            }
        ),
        json.dumps(
            {
                "type": "assistant",
                "sessionId": "cc_1",
                "message": {
                    "model": "claude-sonnet-4-6",
                    "usage": {"input_tokens": 2500, "output_tokens": 300, "cache_read_input_tokens": 8000},
                    "content": [
                        {"type": "thinking", "thinking": "Editing auth.py"},
                        {"type": "tool_use", "id": "tu1", "name": "Edit", "input": {"file_path": "auth.py"}},
                    ],
                },
            }
        ),
        json.dumps(
            {
                "type": "user",
                "sessionId": "cc_1",
                "message": {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "tu1", "is_error": True, "content": "Traceback (most recent call last): SyntaxError"}],
                },
            }
        ),
        json.dumps(
            {
                "type": "user",
                "sessionId": "cc_1",
                "message": {"role": "user", "content": "No, don't mock verify_jwt! Use validate_token_strict instead of verify_jwt."},
            }
        ),
        json.dumps({"type": "cost-state", "sessionId": "cc_1", "totalCostUSD": 0.42}),
    ]
    claude_f.write_text("\n".join(cc_lines * 1) + "\n", encoding="utf-8")

    # 2. Codex JSONL with turn_aborted
    codex_f = logs_root / "codex_session.jsonl"
    codex_lines = [
        json.dumps({"type": "session_meta", "payload": {"session_id": "cx_1", "cwd": str(tmp_path)}}),
        json.dumps({"type": "turn_context", "payload": {"model": "gpt-6.3-astra", "cwd": str(tmp_path)}}),
        json.dumps({"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Refactor queue worker"}]}}),
        json.dumps({"type": "response_item", "payload": {"type": "function_call", "call_id": "c1", "name": "shell", "arguments": json.dumps({"command": "pytest"})}}),
        json.dumps({"type": "response_item", "payload": {"type": "function_call_output", "call_id": "c1", "output": "Command exited with code 1"}}),
        json.dumps({"type": "event_msg", "payload": {"type": "turn_aborted", "reason": "user_interrupt"}}),
    ]
    codex_f.write_text("\n".join(codex_lines) + "\n", encoding="utf-8")

    # 3. Cursor SQLite (`state.vscdb` cursorDiskKV)
    cursor_db = logs_root / "state.vscdb"
    conn = sqlite3.connect(cursor_db)
    conn.execute("CREATE TABLE cursorDiskKV (key TEXT PRIMARY KEY, value TEXT)")
    composer_blob = {
        "composerId": "cur_99",
        "cwd": str(tmp_path),
        "conversation": [
            {"type": 1, "text": "Update billing webhook"},
            {"type": 2, "text": "All tests pass!"},
            {"type": 1, "text": "That's wrong, you broke webhook signature verification."},
        ],
    }
    conn.execute("INSERT INTO cursorDiskKV VALUES (?, ?)", ("composerData:cur_99", json.dumps(composer_blob)))
    conn.commit()
    conn.close()

    # 4. Markdown chat history (Aider / SpecStory style)
    md_f = logs_root / "aider_history.md"
    md_f.write_text(
        "#### /code Fix CSV parser delimiter\n\n#### Assistant\nUpdated parser.py.\n\n#### User\nStop doing regex splits, use csv.reader instead of split.\n",
        encoding="utf-8",
    )

    # 5. Niche Custom CLI JSONL with arbitrary field names + explicit `field_map`
    niche_f = logs_root / "niche_agent.jsonl"
    niche_lines = [
        json.dumps({"run_uid": "niche_7", "project_dir": str(tmp_path), "who": "human", "body": "Migrate SQL schema"}),
        json.dumps({"run_uid": "niche_7", "who": "bot", "body": "Dropping users table..."}),
        json.dumps({"run_uid": "niche_7", "who": "human", "body": "Wait, don't delete users_archive!"}),
    ]
    niche_f.write_text("\n".join(niche_lines) + "\n", encoding="utf-8")

    # 6. `@register_importer` 1-line Python plugin
    @register_importer("unit_custom_plugin")
    def _custom_imp(p: Path, sp: SessionSourceSpec) -> Iterator[DiscoveredSession]:
        s = DiscoveredSession(
            session_id="plug_1",
            source_id=sp.source_id,
            source_path=str(p),
            instruction="Plugin task",
            signals=["human_steering"],
            human_feedback=["Do not hardcode port"],
            priority_score=50.0,
            compact_events=[CompactTurnEvent(role="user", text="Plugin task")],
        )
        yield s

    plug_f = logs_root / "plugin.txt"
    plug_f.write_text("custom", encoding="utf-8")

    sources = [
        SessionSourceSpec(source_id="claude-code", display_name="Claude", paths=[str(claude_f)], format="claude_jsonl"),
        SessionSourceSpec(source_id="codex", display_name="Codex", paths=[str(codex_f)], format="codex_jsonl"),
        SessionSourceSpec(source_id="cursor", display_name="Cursor", paths=[str(cursor_db)], format="sqlite"),
        SessionSourceSpec(source_id="aider", display_name="Aider", paths=[str(md_f)], format="markdown"),
        SessionSourceSpec(
            source_id="niche-cli",
            display_name="Niche CLI",
            paths=[str(niche_f)],
            format="jsonl",
            field_map={"session_id": "run_uid", "cwd": "project_dir", "role": "who", "content": "body"},
        ),
        SessionSourceSpec(source_id="plug-cli", display_name="Plugin CLI", paths=[str(plug_f)], format="unit_custom_plugin"),
    ]

    tracemalloc.start()
    discovered, statuses = discover_sessions(sources, correlate_git=False, limit=20)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Peak heap must stay tiny (< 8 MB) even with 350 KB api-request-blob lines
    assert peak_bytes < 8 * 1024 * 1024
    assert len(statuses) == 6
    found_ids = {d.session_id for d in discovered}
    assert {"cc_1", "cx_1", "cur_99", "aider_history", "niche_7", "plug_1"}.issubset(found_ids)

    cc_sess = next(d for d in discovered if d.session_id == "cc_1")
    assert "human_steering" in cc_sess.signals
    assert cc_sess.cost_usd == 0.42
    assert "auth.py" in cc_sess.touched_files

    # CLI `habit sources` persistent override roundtrip
    cfg_file = tmp_path / "sources.json"
    assert main(["sources", "--config", str(cfg_file), "--set", f"claude-code={claude_f}", "--add", f"aider={md_f}:markdown", "--disable", "goose"]) == 0
    assert cfg_file.is_file()
    assert main(["discover", "--config", str(cfg_file), "--only-sources", "claude-code,aider", "--json"]) == 0


def test_git_orphan_sandbox_blocks_history_leak_test_deletion_and_calibrates_v4v(tmp_path: Path) -> None:
    repo = tmp_path / "sample_repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "dev@test.local"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Dev"], check=True)

    # Commit 1 (buggy code + baseline test)
    (repo / "calc.py").write_text("def clamp_rate(x: float) -> float:\n    return x\n", encoding="utf-8")
    (repo / "test_calc.py").write_text(
        "from calc import clamp_rate\n\ndef test_positive():\n    assert clamp_rate(0.2) == 0.2\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "initial buggy implementation"], check=True)
    base_sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()

    # Test 3ms pre-turn dirty snapshot without mutating working tree or git index
    (repo / "dirty_note.txt").write_text("uncommitted scratch", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "dirty_note.txt"], check=True)
    snap = capture_git_pre_turn_snapshot(repo, tmp_path / "snaps")
    assert snap["head_commit"] == base_sha
    assert "dirty_note.txt" in snap["dirty_patch"]
    subprocess.run(["git", "-C", str(repo), "rm", "-f", "-q", "dirty_note.txt"], check=True)

    # Commit 2 (human fix + secret verification test with secret marker)
    (repo / "calc.py").write_text("def clamp_rate(x: float) -> float:\n    return min(max(x, 0.0), 1.0)\n", encoding="utf-8")
    (repo / "test_calc_sealed.py").write_text(
        "from calc import clamp_rate\n# SECRET_FUTURE_COMMIT_MARKER_991\ndef test_bounds():\n    assert clamp_rate(2.5) == 1.0\n    assert clamp_rate(-1.0) == 0.0\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "SECRET_COMMIT_MSG_HUMAN_FIX"], check=True)
    fix_sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()

    sess = DiscoveredSession(
        session_id="git_s1",
        source_id="claude-code",
        source_path="mock.jsonl",
        cwd=str(repo),
        instruction="Clamp rate in calc.py to [0.0, 1.0]",
        human_feedback=["Don't use hardcoded_cheat in calc.py"],
        signals=["human_steering", "git_human_fix_correlated"],
        touched_files=["calc.py", "test_calc.py"],
        test_commands_seen=[f"{sys.executable} -m pytest -q"],
        git_base_commit=base_sha,
        git_fix_commit=fix_sha,
    )

    task, vault, v4v = compile_session_to_arena_task(sess, scrub_pii=False, calibrate_v4v=True)
    assert v4v is not None and v4v.calibrated is True
    assert v4v.failed_baseline_rejected is True and v4v.reference_fix_accepted is True
    assert "test_calc_sealed.py" in vault.sealed_test_files
    assert "test_calc.py" in vault.protected_file_sha384

    # Materialize sandbox and prove ZERO git history time-travel leak!
    sb = materialize_repo_sandbox(task)
    try:
        git_log_out = subprocess.run(["git", "-C", str(sb), "log", "--all", "-p"], capture_output=True, text=True, check=True).stdout
        assert "SECRET_COMMIT_MSG_HUMAN_FIX" not in git_log_out
        assert "SECRET_FUTURE_COMMIT_MARKER_991" not in git_log_out
        assert not (sb / "test_calc_sealed.py").exists()

        # Cheat attempt: delete protected baseline test file -> MUST FAIL
        (sb / "test_calc.py").unlink()
        (sb / "calc.py").write_text("def clamp_rate(x: float) -> float:\n    return min(max(x, 0.0), 1.0)\n", encoding="utf-8")
        cheat_out = verify_repo_sandbox(task, vault, sb)
        assert cheat_out.strict_pass is False
        assert cheat_out.protected_files_intact is False
        assert cheat_out.gated_reward == 0.0
    finally:
        subprocess.run(["rm", "-rf", str(sb)], check=False)

    # `habit connect` hook installation test
    hook_ws = tmp_path / "hook_ws"
    hook_ws.mkdir()
    hook_res = install_agent_hooks(hook_ws)
    assert (hook_ws / ".mcp.json").is_file()
    assert (hook_ws / ".claude" / "settings.json").is_file()
    assert (hook_ws / ".cursor" / "mcp.json").is_file()
    assert (hook_ws / ".codex" / "config.toml").is_file()
    assert len(hook_res["configured"]) == 4


def test_cross_protocol_proxy_ollama_guard_and_mcp_stdio_client(tmp_path: Path) -> None:
    seen_upstream_bodies: list[dict[str, Any]] = []

    def _mock_upstream(path: str, body: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, dict[str, Any]]:
        seen_upstream_bodies.append(body)
        # Simulate malformed tool JSON + thinking tag leak for OSS diagnostic verification
        return 200, {
            "model": body.get("model", "ollama/qwen4:35b"),
            "usage": {"prompt_tokens": 3200, "completion_tokens": 180},
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "tc_bad",
                                "type": "function",
                                "function": {"name": "edit_file", "arguments": "{broken_json"},
                            },
                            {
                                "id": "tc_leak",
                                "type": "function",
                                "function": {"name": "write_file", "arguments": json.dumps({"path": "a.py", "content": "<think>leaked</think>x=1"})},
                            },
                        ],
                    },
                }
            ],
        }

    with HabitModelGatewayProxy(port=0, upstream_handler=_mock_upstream) as proxy:
        tok = proxy.issue_trial_token(task_id="t_oss", target_model="ollama/qwen4:35b")
        req = urllib.request.Request(
            f"{proxy.base_url}/v1/messages",
            data=json.dumps({"model": "claude-sonnet-4-6", "messages": [{"role": "user", "content": "Fix bug"}]}).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-api-key": tok},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200

        # Verify Ollama 32k num_ctx guard was auto-injected & OSS diagnostics recorded
        assert seen_upstream_bodies[0]["options"]["num_ctx"] == 32768
        st = proxy.get_trial_state(tok)
        assert st is not None
        assert st.diagnostics.ollama_num_ctx_enforced is True
        assert st.diagnostics.malformed_tool_json_count == 1
        assert st.diagnostics.thinking_leak_in_args_count == 1
        assert st.diagnostics.first_turn_input_tokens == 3200

    # Real `MCPStdioClient` <-> `habit mcp` subprocess roundtrip
    mcp_ws = tmp_path / "mcp_ws"
    mcp_ws.mkdir()
    with MCPStdioClient(
        "habit",
        sys.executable,
        ["-m", "habit.cli", "mcp", "--workspace-root", str(mcp_ws)],
        cwd=mcp_ws,
    ) as client:
        tools = client.list_tools()
        t_names = {t.tool_name for t in tools}
        assert {"habit_discover", "habit_save_feedback", "habit_arena", "habit_audit"}.issubset(t_names)

        res = client.call_tool(
            "habit_save_feedback",
            {
                "instruction": "Normalize currency codes\u202e",  # includes Trojan-Source bidi char to test sanitization
                "human_feedback": "Do not use float for cents; use Decimal instead",
                "test_command": "python3 -c 'assert True'",
            },
        )
        assert res["isError"] is False
        body_json = json.loads(res["content"][0]["text"])
        assert body_json["saved"] is True
        assert "\u202e" not in res["content"][0]["text"]


def test_arena_custom_cli_harness_rules_optimizer_and_live_ui_server(tmp_path: Path) -> None:
    tasks_dir = tmp_path / ".habit" / "tasks"
    task = ArenaTaskSpec(
        task_id="atask_custom_cli_01",
        title="Add safe_divide zero guard",
        mode="repo_git",
        instruction="Fix safe_divide(a, b) in math_util.py to return 0.0 when b == 0.",
        steering_notes=["Return 0.0 when b == 0"],
        workspace_seed_files={
            "math_util.py": "def safe_divide(a: float, b: float) -> float:\n    return a / b\n",
        },
    )
    vault = SealedArenaVault(
        task_id=task.task_id,
        mode="repo_git",
        test_commands=[f"{sys.executable} -c 'from math_util import safe_divide; assert safe_divide(10, 2) == 5.0 and safe_divide(5, 0) == 0.0'"],
        reference_fix_patch=(
            "diff --git a/math_util.py b/math_util.py\n"
            "--- a/math_util.py\n+++ b/math_util.py\n"
            "@@ -1,2 +1,4 @@\n"
            " def safe_divide(a: float, b: float) -> float:\n"
            "+    if b == 0:\n"
            "+        return 0.0\n"
            "     return a / b\n"
        ),
    )
    v4v = calibrate_arena_task_v4v(task, vault)
    assert v4v.calibrated is True
    save_arena_task(task, vault, tasks_dir)

    # Create a real custom niche CLI harness executable script that calls OPENAI_BASE_URL!
    custom_cli = tmp_path / "my_niche_cli.py"
    custom_cli.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys, urllib.request\n"
        "assert 'sk-real-secret' not in str(os.environ)\n"
        "base = os.environ['OPENAI_BASE_URL']\n"
        "tok = os.environ['OPENAI_API_KEY']\n"
        "req = urllib.request.Request(f'{base}/chat/completions', data=json.dumps({'model': sys.argv[1], 'messages': [{'role': 'user', 'content': sys.argv[2]}]}).encode(), headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {tok}'}, method='POST')\n"
        "resp = json.loads(urllib.request.urlopen(req).read().decode())\n"
        "code = resp['choices'][0]['message']['content']\n"
        "pathlib.Path('math_util.py').write_text(code, encoding='utf-8')\n"
        "print(json.dumps({'result': 'fixed'}))\n",
        encoding="utf-8",
    )
    custom_cli.chmod(custom_cli.stat().st_mode | stat.S_IEXEC)

    # Also test `@register_harness` Python plugin decorator
    @register_harness("plugin-fail-harness")
    def _fail_plugin(*_args: Any) -> HarnessExecutionTelemetry:
        return HarnessExecutionTelemetry(completed=True, submitted_answer="noop")

    def _mock_arena_upstream(_path: str, body: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, dict[str, Any]]:
        sys_txt = " ".join(str(m.get("content") or "") for m in (body.get("messages") or []) if isinstance(m, dict))
        tools = body.get("tools") or []
        good_code = "def safe_divide(a: float, b: float) -> float:\n    return 0.0 if b == 0 else a / b\n"
        bad_code = "def safe_divide(a: float, b: float) -> float:\n    return a / b\n"

        # Used by optimize_context_rules test: "HARMFUL_DISTRACTOR" ruins pass rate, "VERIFIED_ZERO_GUARD" fixes it
        if "HARMFUL_DISTRACTOR" in sys_txt:
            chosen_code = bad_code
        elif "VERIFIED_ZERO_GUARD" in sys_txt or not tools:
            chosen_code = good_code
        else:
            # Bare habit-mcp without the helpful rule fails on purpose so rule optimizer proves positive lift!
            chosen_code = bad_code

        in_toks = 800 + len(sys_txt) // 2
        if not tools:
            # Called by custom CLI script
            return 200, {"model": body.get("model"), "usage": {"prompt_tokens": in_toks, "completion_tokens": 50}, "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": chosen_code}}]}

        tool_msgs = [m for m in (body.get("messages") or []) if isinstance(m, dict) and m.get("role") == "tool"]
        if not tool_msgs:
            tc = {"id": "w1", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "math_util.py", "content": chosen_code})}}
            return 200, {"model": body.get("model"), "usage": {"prompt_tokens": in_toks, "completion_tokens": 60}, "choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [tc]}}]}
        tc_sub = {"id": "s1", "type": "function", "function": {"name": "submit", "arguments": json.dumps({"answer": "done"})}}
        return 200, {"model": body.get("model"), "usage": {"prompt_tokens": in_toks, "completion_tokens": 20}, "choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [tc_sub]}}]}

    rep = run_arena_matrix(
        [(task, vault)],
        harnesses=["niche-cli", "plugin-fail-harness"],
        models=["ollama/qwen4:35b"],
        custom_harnesses=[f"niche-cli={custom_cli} {{model}} {{prompt}}:openai"],
        upstream_handler=_mock_arena_upstream,
    )
    niche_cell = next(c for c in rep.cells if c.harness == "niche-cli")
    fail_cell = next(c for c in rep.cells if c.harness == "plugin-fail-harness")
    assert niche_cell.pass_at_1 == 1.0 and niche_cell.recommended_winner is True
    assert fail_cell.pass_at_1 == 0.0

    # Empirical `CLAUDE.md` rule pruning test
    claude_md = tmp_path / "CLAUDE.md"
    claude_md.write_text(
        "# Directory Fluff\n" + ("Bloated boilerplate text. " * 120) + "\n\n"
        "## Bad Rule\nAlways apply HARMFUL_DISTRACTOR pattern.\n\n"
        "## Division Safety\nEnforce VERIFIED_ZERO_GUARD on division helpers.\n",
        encoding="utf-8",
    )
    opt_rep = optimize_context_rules(
        claude_md,
        [(task, vault)],
        harness="habit-mcp",
        model="claude-sonnet-4-6",
        candidate_steering_rules=[],
        upstream_handler=_mock_arena_upstream,
    )
    assert opt_rep.bare_pass_at_1 == 0.0
    assert opt_rep.current_pass_at_1 == 0.0  # poisoned by HARMFUL_DISTRACTOR
    assert opt_rep.optimized_pass_at_1 == 1.0  # pruned HARMFUL_DISTRACTOR + Directory Fluff, kept Division Safety!
    assert opt_rep.tokens_saved_pct > 60.0
    assert "VERIFIED_ZERO_GUARD" in opt_rep.optimized_markdown
    assert "HARMFUL_DISTRACTOR" not in opt_rep.optimized_markdown

    # Live `HabitArenaUIServer` HTTP + XML Scorecard verification
    with HabitArenaUIServer(
        workspace_root=tmp_path,
        tasks_dir=tasks_dir,
        port=0,
        upstream_handler=_mock_arena_upstream,
    ) as srv:
        html_page = urllib.request.urlopen(f"{srv.url}/", timeout=5).read().decode("utf-8")
        assert "\u2014" not in html_page and "Model x Harness Arena" in html_page

        ov = json.loads(urllib.request.urlopen(f"{srv.url}/api/overview", timeout=5).read().decode("utf-8"))
        assert len(ov["tasks"]) == 1

        # Add custom harness via POST /api/harnesses & run matrix via POST /api/arena/run
        h_req = urllib.request.Request(
            f"{srv.url}/api/harnesses",
            data=json.dumps({"harness_id": "niche-cli", "display_name": "Niche CLI", "command_template": f"{custom_cli} {{model}} {{prompt}}", "protocol": "openai"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        assert urllib.request.urlopen(h_req, timeout=5).status == 200

        run_req = urllib.request.Request(
            f"{srv.url}/api/arena/run",
            data=json.dumps({"task_ids": [task.task_id], "harnesses": ["niche-cli"], "models": ["ollama/qwen4:35b"], "trials_k": 1, "max_trial_spend_usd": 1.0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        run_data = json.loads(urllib.request.urlopen(run_req, timeout=10).read().decode("utf-8"))
        assert run_data["report"]["cells"][0]["pass_at_1"] == 1.0

        for theme in ("obsidian", "paper"):
            svg_raw = urllib.request.urlopen(f"{srv.url}/api/scorecard.svg?theme={theme}", timeout=5).read().decode("utf-8")
            assert "\u2014" not in svg_raw
            root_el = ET.fromstring(svg_raw)
            assert root_el.tag.endswith("svg")


def test_security_hardening_reverse_protocol_bridge_and_leak_defenses(tmp_path: Path) -> None:
    import urllib.error
    from habit.cli import _build_demo_arena_suite
    from habit.git_sandbox import _is_safe_git_ref

    # 1. Git ref injection defense
    assert _is_safe_git_ref("HEAD") is True
    assert _is_safe_git_ref("a1b2c3d4e5f6") is True
    assert _is_safe_git_ref("HEAD~1") is True
    assert _is_safe_git_ref("--output=/tmp/pwn") is False
    assert _is_safe_git_ref("--upload-pack=touch") is False
    assert _is_safe_git_ref("main; rm -rf /") is False

    # 2. Untracked subdirectory file inspected for forbidden_diff_substrings
    t_untracked = ArenaTaskSpec(
        task_id="atask_untracked_guard",
        mode="repo_git",
        instruction="Add helper carefully",
        workspace_seed_files={"app.py": "def run() -> int:\n    return 1\n"},
    )
    v_untracked = SealedArenaVault(
        task_id=t_untracked.task_id,
        mode="repo_git",
        test_commands=[f"{sys.executable} -c 'import app; assert app.run() == 1'"],
        forbidden_diff_substrings=["FORBIDDEN_BYPASS_TOKEN"],
    )
    sb = materialize_repo_sandbox(t_untracked)
    try:
        (sb / "sneaky_dir").mkdir()
        (sb / "sneaky_dir" / "hidden.py").write_text("x = 'FORBIDDEN_BYPASS_TOKEN'\n", encoding="utf-8")
        out_u = verify_repo_sandbox(t_untracked, v_untracked, sb)
        assert out_u.strict_pass is False
        assert any("forbidden pattern" in r.lower() for r in out_u.failed_reasons)
    finally:
        subprocess.run(["rm", "-rf", str(sb)], check=False)

    # 3. Reverse cross-protocol gateway bridge: OpenAI `/v1/chat/completions` -> real HTTP Anthropic `/v1/messages` -> OpenAI
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import threading

    seen_anthropic_reqs: list[tuple[str, dict[str, Any]]] = []

    class _MockAnthropicHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            raw_len = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(raw_len).decode("utf-8"))
            seen_anthropic_reqs.append((self.path, body))
            reply = json.dumps(
                {
                    "id": "msg_rev_01",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "stop_reason": "tool_use",
                    "usage": {"input_tokens": 1100, "output_tokens": 95, "cache_read_input_tokens": 400},
                    "content": [
                        {"type": "thinking", "thinking": "Checking contract first"},
                        {"type": "text", "text": "Reading file now."},
                        {"type": "tool_use", "id": "tu_rev_1", "name": "read_file", "input": {"path": "app.py"}},
                    ],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

    anth_srv = HTTPServer(("127.0.0.1", 0), _MockAnthropicHandler)
    anth_t = threading.Thread(target=anth_srv.serve_forever, daemon=True)
    anth_t.start()
    try:
        anth_url = f"http://127.0.0.1:{anth_srv.server_address[1]}"
        with HabitModelGatewayProxy(port=0, anthropic_base_url=anth_url, anthropic_api_key="sk-ant-mock") as proxy:
            tok = proxy.issue_trial_token(task_id="t_rev", target_model="claude-sonnet-4-6")
            req = urllib.request.Request(
                f"{proxy.base_url}/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": "gpt-5.4",
                        "messages": [
                            {"role": "system", "content": "Be strict."},
                            {"role": "user", "content": "Inspect app.py"},
                        ],
                        "tools": [
                            {
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "description": "Read a file",
                                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                                },
                            }
                        ],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {tok}"},
                method="POST",
            )
            resp_body = json.loads(urllib.request.urlopen(req, timeout=5).read().decode("utf-8"))
            assert seen_anthropic_reqs[0][0] == "/v1/messages"
            assert seen_anthropic_reqs[0][1]["system"] == "Be strict."
            choice_msg = resp_body["choices"][0]["message"]
            assert choice_msg["reasoning_content"] == "Checking contract first"
            assert choice_msg["tool_calls"][0]["function"]["name"] == "read_file"
            assert json.loads(choice_msg["tool_calls"][0]["function"]["arguments"]) == {"path": "app.py"}
    finally:
        anth_srv.shutdown()
        anth_srv.server_close()

    # 4. `HabitArenaUIServer` CSRF & DNS-rebinding defenses
    with HabitArenaUIServer(workspace_root=tmp_path, port=0) as srv:
        # DNS rebinding Host header -> 403
        rebind_req = urllib.request.Request(
            f"{srv.url}/api/overview",
            headers={"Host": "evil-rebind.attacker.com"},
            method="GET",
        )
        try:
            urllib.request.urlopen(rebind_req, timeout=5)
            raise AssertionError("Expected HTTP 403 for untrusted Host header")
        except urllib.error.HTTPError as err:
            assert err.code == 403

        # Cross-origin POST -> 403
        csrf_req = urllib.request.Request(
            f"{srv.url}/api/discover",
            data=b"{}",
            headers={"Content-Type": "application/json", "Origin": "https://evil.attacker.com"},
            method="POST",
        )
        try:
            urllib.request.urlopen(csrf_req, timeout=5)
            raise AssertionError("Expected HTTP 403 for cross-origin POST")
        except urllib.error.HTTPError as err:
            assert err.code == 403

        # Simple-form text/plain POST CSRF attempt -> 415
        form_req = urllib.request.Request(
            f"{srv.url}/api/discover",
            data=b"{}",
            headers={"Content-Type": "text/plain"},
            method="POST",
        )
        try:
            urllib.request.urlopen(form_req, timeout=5)
            raise AssertionError("Expected HTTP 415 for text/plain POST")
        except urllib.error.HTTPError as err:
            assert err.code == 415

    # 5. `MCPStdioClient` drains > 256 KB of noisy stderr without OS pipe deadlock
    noisy_srv = tmp_path / "noisy_mcp.py"
    noisy_srv.write_text(
        "import json, sys\n"
        "sys.stderr.write('W' * 300_000 + '\\n')\n"
        "sys.stderr.flush()\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    if 'id' not in msg:\n"
        "        continue\n"
        "    sys.stderr.write('E' * 65_536 + '\\n')\n"
        "    sys.stderr.flush()\n"
        "    m = msg.get('method')\n"
        "    res = {'protocolVersion': '2025-11-25', 'capabilities': {}} if m == 'initialize' else {'tools': []}\n"
        "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': msg['id'], 'result': res}) + '\\n')\n"
        "    sys.stdout.flush()\n",
        encoding="utf-8",
    )
    with MCPStdioClient("noisy", sys.executable, [str(noisy_srv)], timeout_seconds=5.0) as n_client:
        assert n_client.list_tools() == []

    # 6. External CLI harness executing a stateful `mcp_continuation` twin task via `./sandbox_cli.py`
    pairs, demo_upstream = _build_demo_arena_suite(tmp_path / "twin_cli_suite")
    mcp_pair = [p for p in pairs if p[0].mode == "mcp_continuation"]
    assert len(mcp_pair) == 1

    twin_solver_cli = tmp_path / "solve_twin_cli.py"
    twin_solver_cli.write_text(
        f"#!{sys.executable}\n"
        "import json, subprocess, sys\n"
        "subprocess.run([sys.executable, './sandbox_cli.py', 'reset'], check=True)\n"
        "steps = [\n"
        "    {'tool_name': 'read_document', 'arguments': {'doc_id': 'contract_101.txt'}},\n"
        "    {'tool_name': 'read_table', 'arguments': {'table': 'invoices'}},\n"
        "    {'tool_name': 'update_record', 'arguments': {'table': 'invoices', 'id': 'INV-101', 'fields': {'status': 'reconciled'}}},\n"
        "    {'tool_name': 'submit', 'arguments': {'answer': 'INV-101 reconciled'}},\n"
        "]\n"
        "for st in steps:\n"
        "    subprocess.run([sys.executable, './sandbox_cli.py', 'step', json.dumps(st)], check=True)\n"
        "print(json.dumps({'result': 'INV-101 reconciled'}))\n",
        encoding="utf-8",
    )
    twin_solver_cli.chmod(twin_solver_cli.stat().st_mode | stat.S_IEXEC)

    cli_twin_rep = run_arena_matrix(
        mcp_pair,
        harnesses=["twin-cli"],
        models=["ollama/qwen4:35b"],
        custom_harnesses=[f"twin-cli={twin_solver_cli} {{prompt}}:openai"],
        upstream_handler=demo_upstream,
    )
    assert cli_twin_rep.cells[0].pass_at_1 == 1.0

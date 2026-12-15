"""Tests for Canonical Event-Sourced IR, multi-format trace ingestion, SDK rescue hooks, and Zero-Raw-Leaf PII scrubbing."""

from __future__ import annotations

import json
import math
from pathlib import Path

from habit.ingest import load_traces
from habit.ir import StateSnapshot
from habit.scrub import ConstraintPreservingScrubber, verify_zero_pii_leak
from habit.sdk import TraceRecorder, trace_agent


def test_multi_format_ingestion_otel_openai_and_mcp(tmp_path: Path) -> None:
    # 1. OpenAI / LangSmith format
    openai_file = tmp_path / "openai.jsonl"
    openai_file.write_text(
        json.dumps(
            {
                "id": "run_oai_1",
                "model": "claude-sonnet-4-6",
                "initial_tables": {"orders": [{"id": "ORD-1", "status": "pending"}]},
                "messages": [
                    {"role": "user", "content": "Approve order ORD-1"},
                    {
                        "role": "assistant",
                        "content": "<think>Checking order</think>Calling get_record",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "function": {"name": "get_record", "arguments": '{"table":"orders","id":"ORD-1"}'},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": '{"id":"ORD-1","status":"pending"}'},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    oai_eps = load_traces(openai_file)
    assert len(oai_eps) == 1
    assert oai_eps[0].source_protocol == "openai"
    assert oai_eps[0].events[0].thought == "Checking order"

    # 2. OpenTelemetry GenAI spans format
    otel_file = tmp_path / "otel.json"
    otel_file.write_text(
        json.dumps(
            [
                {
                    "trace_id": "abcd1234efgh5678",
                    "start_time": 10,
                    "attributes": {
                        "gen_ai.request.model": "gpt-5",
                        "gen_ai.prompt": "Reconcile ledger",
                        "gen_ai.completion": "<think>Reasoning</think>Done",
                        "gen_ai.usage.input_tokens": 500,
                        "gen_ai.usage.output_tokens": 100,
                    },
                },
                {
                    "trace_id": "abcd1234efgh5678",
                    "start_time": 20,
                    "attributes": {
                        "gen_ai.tool.name": "read_document",
                        "gen_ai.tool.arguments": '{"doc_id":"policy.txt"}',
                        "gen_ai.tool.output": "Approved",
                        "habit.source_doc_id": "policy.txt",
                    },
                },
            ]
        ),
        encoding="utf-8",
    )
    otel_eps = load_traces(otel_file)
    assert len(otel_eps) == 1
    assert otel_eps[0].source_protocol == "otel"
    assert len(otel_eps[0].events) == 2

    # 3. MCP JSON-RPC transcript
    mcp_file = tmp_path / "mcp.json"
    mcp_file.write_text(
        json.dumps(
            {
                "episode_id": "mcp_99",
                "jsonrpc_frames": [
                    {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "read_table", "arguments": {"table": "leads"}}},
                    {"jsonrpc": "2.0", "id": 1, "result": {"rows": [{"id": "L1"}]}},
                ],
            }
        ),
        encoding="utf-8",
    )
    mcp_eps = load_traces(mcp_file)
    assert len(mcp_eps) == 1
    assert mcp_eps[0].source_protocol == "mcp"
    assert len(mcp_eps[0].events) == 2


def test_zero_raw_leaf_scrubber_preserves_linear_accounting_equality() -> None:
    rec = TraceRecorder(
        task_id="wire_audit",
        instruction="Audit wire for Alice Chang (alice.chang@megabank.com, 415-332-9182, SSN 551-23-9876) using Bearer sk-prod-1234567890abcdefghij",
        initial_state=StateSnapshot(
            tables={
                "invoices": [
                    {
                        "invoice_id": "INV-9",
                        "customer_name": "Alice Chang",
                        "subtotal": 1482913.47,
                        "tax": 122340.36,
                        "total": 1605253.83,
                        "notes": "VIP client private phone 415-332-9182",
                        "status": "pending",
                    }
                ]
            }
        ),
    )
    scrubber = ConstraintPreservingScrubber(salt="unit-test-salt")
    clean_ep, report = scrubber.scrub_episode(rec.episode)

    # Zero-Leak Canary Gate must pass and raw strings/numbers must be completely absent
    verify_zero_pii_leak(clean_ep, report.scrubbed_tokens)
    dumped = clean_ep.model_dump_json()
    assert "alice.chang@megabank.com" not in dumped
    assert "Alice Chang" not in dumped
    assert "551-23-9876" not in dumped
    assert "sk-prod-1234567890abcdefghij" not in dumped
    assert "1482913.47" not in dumped

    row = clean_ep.initial_state.tables["invoices"][0]
    assert row["status"] == "pending"
    assert math.isclose(row["subtotal"] + row["tax"], row["total"], abs_tol=1e-2)
    assert report.preserved_linear_equalities >= 1

    # Also verify metadata, human_rescue.reason, and MCP {"name": "read_file"} tool identifiers scrub cleanly
    rec.episode.metadata = {"recorded_tool_outputs": {"git_remote": "origin\tgit@github.com:org/repo.git"}, "tool": {"name": "read_file"}}
    rec.record_tool_step("read_file", {"name": "read_file"}, "ok")
    rec.begin_human_rescue("Contact dev@corp.internal before retrying")
    rec.finish_human_rescue(rec.episode.initial_state)
    clean_ep2, report2 = ConstraintPreservingScrubber(salt="unit-test-salt-2").scrub_episode(rec.episode)
    verify_zero_pii_leak(clean_ep2, report2.scrubbed_tokens)
    dumped2 = clean_ep2.model_dump_json()
    assert "git@github.com" not in dumped2
    assert "dev@corp.internal" not in dumped2
    assert clean_ep2.metadata["tool"]["name"] == "read_file"


def test_sdk_human_rescue_hook_and_decorator(tmp_path: Path) -> None:
    out_file = tmp_path / "recorded.jsonl"

    @trace_agent("crm_ticket_fix", out_jsonl=out_file, model="qwen3.5-9b")
    def run_workflow(_habit_recorder: TraceRecorder) -> str:
        _habit_recorder.record_model_turn(thought="Stuck on validation", output_tokens=120, cost_usd=0.002)
        pivot = _habit_recorder.begin_human_rescue("http_422_form_error")
        assert pivot == 0
        _habit_recorder.record_tool_step(
            "update_record",
            {"table": "tickets", "id": "T-1", "fields": {"status": "closed"}},
            {"ok": True},
        )
        _habit_recorder.finish_human_rescue(
            StateSnapshot(tables={"tickets": [{"id": "T-1", "status": "closed"}]})
        )
        return "rescued"

    assert run_workflow() == "rescued"
    loaded = load_traces(out_file)
    assert len(loaded) == 1
    assert loaded[0].human_rescue is not None
    assert loaded[0].human_rescue.pivot_step_index == 0
    assert len(loaded[0].human_rescue.corrective_events) == 1

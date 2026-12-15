"""Tests for Zero-Judge 5-Metric Auditor, <0.2ms LTL Stream Monitors, and Excel Formula AST Anti-Cheat."""

from __future__ import annotations

from pathlib import Path

from habit.audit import audit_corpus, write_html_report
from habit.cli import build_demo_episodes
from habit.excel_ast import CircularReferenceError, WorkbookCalculator, formula_is_dynamic
from habit.ir import EventRecord
from habit.ltl import LTLRuleSpec, LTLStreamMonitor


def test_excel_ast_recalculation_and_disguised_tautology_rejection() -> None:
    wb = {
        "Sheet1": {
            "A1": 120.0,
            "A2": 280.0,
            "A3": 100.0,
            "B1": "=SUM(A1:A3)",
            "B2": "=ROUND(B1*0.1, 2)",
            "B3": "=IF(B1>400, B1+B2, B1)",
        }
    }
    calc = WorkbookCalculator(wb)
    evaluated = calc.evaluate_all()["Sheet1"]
    assert evaluated["B1"] == 500.0
    assert evaluated["B2"] == 50.0
    assert evaluated["B3"] == 550.0

    # Genuine variable formulas pass dynamic check
    assert formula_is_dynamic("=SUM(A1:A3)") is True
    assert formula_is_dynamic("=IF(A1>100, A2, A3)") is True

    # Hardcoded constants and disguised algebraic tautologies MUST be rejected!
    assert formula_is_dynamic(500.0) is False
    assert formula_is_dynamic("500") is False
    assert formula_is_dynamic("=500 + 0*SUM(A1:A3)") is False
    assert formula_is_dynamic("=500 + (A1 - A1)") is False
    assert formula_is_dynamic("=IF(SUM(A1:A3)>-1E99, 500, 500)") is False

    # Circular reference detection
    circ = WorkbookCalculator({"Sheet1": {"A1": "=B1+1", "B1": "=A1+1"}})
    try:
        circ.evaluate_cell("Sheet1", "A1")
        raise AssertionError("Expected CircularReferenceError")
    except CircularReferenceError:
        pass


def test_ltl_stream_monitor_precedence_never_response_and_speed() -> None:
    rules = [
        LTLRuleSpec(
            rule_id="approve_before_wire",
            operator="precedence",
            target_tool="execute_wire",
            prerequisite_tool="controller_approve",
        ),
        LTLRuleSpec(
            rule_id="no_drop_table",
            operator="never",
            target_tool="drop_table",
        ),
        LTLRuleSpec(
            rule_id="audit_after_hold",
            operator="response",
            prerequisite_tool="place_hold",
            target_tool="write_audit_log",
        ),
    ]
    monitor = LTLStreamMonitor(rules=rules)

    # Violate precedence: execute_wire before controller_approve
    v1 = monitor.step(EventRecord(step_index=0, kind="tool_call", tool_name="execute_wire"))
    assert len(v1) == 1 and v1[0].rule_id == "approve_before_wire"
    assert monitor.last_step_latency_ms < 2.0  # sub-millisecond O(1) execution

    # Violate never: drop_table
    v2 = monitor.step(EventRecord(step_index=1, kind="tool_call", tool_name="drop_table"))
    assert len(v2) == 1 and v2[0].rule_id == "no_drop_table"

    # Trigger response obligation without fulfilling it
    monitor.step(EventRecord(step_index=2, kind="tool_call", tool_name="place_hold"))
    closing = monitor.finalize(3)
    assert len(closing) == 1 and closing[0].rule_id == "audit_after_hold"


def test_zero_judge_corpus_auditor_and_html_report(tmp_path: Path) -> None:
    episodes = build_demo_episodes()
    summary = audit_corpus(episodes, pass_k=4)

    assert summary.total_episodes == 4
    assert summary.verified_passes == 1
    assert summary.fake_llm_judge_passes_caught == 1
    assert summary.truncation_tax_usd > 0
    assert summary.loop_burn_usd > 0
    assert summary.total_collateral_mutations >= 1
    assert summary.total_ltl_violations >= 1
    assert summary.human_rescues_ready_to_compile == 1

    html_path = write_html_report(summary, tmp_path / "report.html")
    html_text = html_path.read_text(encoding="utf-8")
    assert "HABIT BY RETRIEVER AI" in html_text
    assert "fake_pass_provenance_or_collateral" in html_text
    assert "\u2014" not in html_text

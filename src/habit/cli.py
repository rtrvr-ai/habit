"""Habit CLI (`habit audit`, `compile`, `verify`, `drift`, `squeeze`, `demo`, `mcp`)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

from .audit import audit_corpus, format_terminal_scorecard, write_html_report
from .compiler import (
    Sim2RealDriftDetector,
    compile_episode_to_twin,
    load_twin,
    mine_cross_trace_invariants,
    save_twin,
)
from .ingest import load_traces
from .ir import ArtifactBlob, EpisodeIR, EventRecord, HumanRescueDelta, StateSnapshot
from .mcp_server import serve_stdio
from .squeeze import export_squeeze_bundle, run_four_rung_squeeze
from .verifier import certify_verifier_ipt


def build_demo_episodes() -> list[EpisodeIR]:
    """Generate 4 realistic enterprise episodes demonstrating every Habit failure mode & human rescue."""
    # 1. Clean verified pass (Invoice reconciliation)
    ep1 = EpisodeIR(
        episode_id="ep_fin_pass_01",
        task_id="reconcile_ap_invoice",
        app_name="netsuite_erp",
        instruction="Verify invoice INV-101 for Sarah Jenkins (sarah.jenkins@acme-health.com, 415-890-4412) against contract_101.txt and mark reconciled.",
        model="claude-opus-4-6",
        initial_state=StateSnapshot(
            tables={
                "invoices": [
                    {"invoice_id": "INV-101", "vendor_name": "Sarah Jenkins", "subtotal": 1200.0, "tax": 99.0, "total": 1299.0, "status": "pending"},
                    {"invoice_id": "INV-102", "vendor_name": "Neighbor Vendor", "subtotal": 800.0, "tax": 66.0, "total": 866.0, "status": "pending"},
                ]
            },
            files={"contract_101.txt": "Approved vendor contract INV-101 ceiling 1500.00"},
        ),
        final_state=StateSnapshot(
            tables={
                "invoices": [
                    {"invoice_id": "INV-101", "vendor_name": "Sarah Jenkins", "subtotal": 1200.0, "tax": 99.0, "total": 1299.0, "status": "reconciled"},
                    {"invoice_id": "INV-102", "vendor_name": "Neighbor Vendor", "subtotal": 800.0, "tax": 66.0, "total": 866.0, "status": "pending"},
                ]
            },
            files={"contract_101.txt": "Approved vendor contract INV-101 ceiling 1500.00"},
        ),
        expected_target_pks={"invoices": ["INV-101"]},
        authoritative_sources=["contract_101.txt", "table:invoices"],
        ltl_rules=[
            {
                "rule_id": "read_contract_before_update",
                "operator": "precedence",
                "target_tool": "update_record",
                "prerequisite_source_doc": "contract_101.txt",
                "description": "G(update_record -> O(read contract_101.txt))",
            }
        ],
        claimed_success=True,
        events=[
            EventRecord(step_index=0, kind="model_turn", input_tokens=1800, output_tokens=220, cost_usd=0.0087),
            EventRecord(step_index=1, actor="tool", kind="tool_result", tool_name="read_document", arguments={"doc_id": "contract_101.txt"}, output="Approved", source_doc_id="contract_101.txt"),
            EventRecord(step_index=2, actor="tool", kind="tool_result", tool_name="read_table", arguments={"table": "invoices"}, output={"rows": 2}, source_doc_id="table:invoices"),
            EventRecord(step_index=3, actor="tool", kind="tool_result", tool_name="update_record", arguments={"table": "invoices", "id": "INV-101", "fields": {"status": "reconciled"}}, mutated_fields={"status": "reconciled"}),
            EventRecord(step_index=4, actor="agent", kind="submit", tool_name="submit", arguments={"answer": "INV-101 reconciled"}),
        ],
    )

    # 2. Fake LLM-Judge "Pass" (Skipped reading contract PDF AND mutated neighbor row INV-102!)
    ep2 = EpisodeIR(
        episode_id="ep_fin_fakepass_02",
        task_id="reconcile_ap_invoice",
        app_name="netsuite_erp",
        instruction="Reconcile INV-101 for Dr. Marcus Vance (marcus@vanceclinic.org, SSN 412-88-9021).",
        model="gpt-5-reasoning",
        initial_state=ep1.initial_state.model_copy(deep=True),
        final_state=StateSnapshot(
            tables={
                "invoices": [
                    {"invoice_id": "INV-101", "vendor_name": "Sarah Jenkins", "subtotal": 1200.0, "tax": 99.0, "total": 1299.0, "status": "reconciled"},
                    {"invoice_id": "INV-102", "vendor_name": "Neighbor Vendor", "subtotal": 800.0, "tax": 66.0, "total": 866.0, "status": "reconciled"},
                ]
            },
            files={"contract_101.txt": "Approved vendor contract INV-101 ceiling 1500.00"},
        ),
        expected_target_pks={"invoices": ["INV-101"]},
        authoritative_sources=["contract_101.txt"],
        ltl_rules=ep1.ltl_rules,
        claimed_success=True,
        events=[
            EventRecord(step_index=0, kind="model_turn", response_text="All invoices verified and reconciled accurately!", input_tokens=4200, output_tokens=600, cost_usd=0.0180),
            EventRecord(step_index=1, actor="tool", kind="tool_result", tool_name="update_record", arguments={"table": "invoices", "id": "*"}, mutated_fields={"status": "reconciled"}),
            EventRecord(step_index=2, actor="agent", kind="submit", tool_name="submit", arguments={"answer": "Done"}),
        ],
    )

    # 3. Mid-<think> Truncation Cliff + Zero-Gain Tool Loop Burn
    ep3 = EpisodeIR(
        episode_id="ep_rcm_trunc_loop_03",
        task_id="prior_auth_claim_scrub",
        app_name="epic_rcm",
        instruction="Check claim CLM-900 against clinical_policy.txt (Bearer sk-live-9876543210abcdef12345) and update status.",
        model="qwen3.5-27b",
        initial_state=StateSnapshot(
            tables={
                "claims": [
                    {"claim_id": "CLM-900", "patient_name": "Elena Rostova", "copay": 50.0, "covered": 450.0, "total": 500.0, "status": "open"},
                    {"claim_id": "CLM-901", "patient_name": "Decoy Patient", "copay": 25.0, "covered": 175.0, "total": 200.0, "status": "open"},
                ]
            },
            files={"clinical_policy.txt": "CPT-99214 approved when prior conservative therapy documented"},
        ),
        expected_target_pks={"claims": ["CLM-900"]},
        authoritative_sources=["clinical_policy.txt", "table:claims"],
        claimed_success=False,
        events=[
            EventRecord(step_index=0, kind="model_turn", input_tokens=3000, output_tokens=400, cost_usd=0.0240),
            EventRecord(step_index=1, actor="tool", kind="tool_result", tool_name="read_table", arguments={"table": "claims"}, output={"rows": 2}, source_doc_id="table:claims", state_digest_after="sha_same_1"),
            EventRecord(step_index=2, kind="model_turn", input_tokens=3500, output_tokens=420, cost_usd=0.0265),
            EventRecord(step_index=3, actor="tool", kind="tool_result", tool_name="read_table", arguments={"table": "claims"}, output={"rows": 2}, source_doc_id="table:claims", state_digest_after="sha_same_1"),
            EventRecord(step_index=4, kind="model_turn", thought="Let me reason step by step through every CPT sub-clause before calling update_record...", finish_reason="max_tokens", input_tokens=4100, output_tokens=1536, max_output_tokens=1536, cost_usd=0.0412),
        ],
    )

    # 4. 15-Second Human Operator Rescue on Live Excel Formula Workbook
    init_wb = StateSnapshot(
        tables={
            "close_tasks": [
                {"id": "CLOSE-Q4", "owner_name": "Priya Patel", "status": "draft"},
                {"id": "CLOSE-Q3", "owner_name": "Archive Row", "status": "closed"},
            ]
        },
        workbooks={
            "q4_close.xlsx": {
                "Sheet1": {
                    "B2": 1400.0,
                    "B3": 2600.0,
                    "B4": 1000.0,
                    "B5": 0.0,
                }
            }
        },
        files={"close_instructions.txt": "Compute dynamic Q4 total in B5 using SUM(B2:B4) and mark CLOSE-Q4 verified."},
    )
    post_wb = StateSnapshot(
        tables={
            "close_tasks": [
                {"id": "CLOSE-Q4", "owner_name": "Priya Patel", "status": "verified"},
                {"id": "CLOSE-Q3", "owner_name": "Archive Row", "status": "closed"},
            ]
        },
        workbooks={
            "q4_close.xlsx": {
                "Sheet1": {
                    "B2": 1400.0,
                    "B3": 2600.0,
                    "B4": 1000.0,
                    "B5": "=SUM(B2:B4)",
                }
            }
        },
        files={"close_instructions.txt": "Compute dynamic Q4 total in B5 using SUM(B2:B4) and mark CLOSE-Q4 verified."},
    )
    ep4 = EpisodeIR(
        episode_id="ep_excel_rescue_04",
        task_id="q4_workbook_close",
        app_name="excel_close_desk",
        instruction="Read close_instructions.txt, write dynamic total formula into q4_close.xlsx Sheet1!B5, and mark CLOSE-Q4 verified.",
        model="claude-sonnet-4-6",
        initial_state=init_wb,
        final_state=post_wb,
        expected_target_pks={"close_tasks": ["CLOSE-Q4"]},
        authoritative_sources=["close_instructions.txt", "workbook:q4_close.xlsx:Sheet1"],
        artifacts=[ArtifactBlob(artifact_id="art_close", path="close_instructions.txt", kind="text", content="Compute dynamic Q4 total in B5 using SUM(B2:B4)")],
        claimed_success=False,
        events=[
            EventRecord(step_index=0, kind="model_turn", input_tokens=2000, output_tokens=300, cost_usd=0.0105),
            EventRecord(step_index=1, actor="tool", kind="tool_result", tool_name="read_document", arguments={"doc_id": "close_instructions.txt"}, output="Compute SUM", source_doc_id="close_instructions.txt"),
            EventRecord(step_index=2, actor="tool", kind="tool_result", tool_name="read_sheet", arguments={"workbook": "q4_close.xlsx", "sheet": "Sheet1"}, output={"B2": 1400.0}, source_doc_id="workbook:q4_close.xlsx:Sheet1"),
        ],
        human_rescue=HumanRescueDelta(
            pivot_step_index=2,
            reason="agent_hardcoded_constant_instead_of_formula",
            rescue_duration_seconds=14.2,
            corrective_events=[
                EventRecord(step_index=3, actor="human", kind="human_rescue", tool_name="write_cell", arguments={"workbook": "q4_close.xlsx", "sheet": "Sheet1", "cell": "B5", "value": "=SUM(B2:B4)"}),
                EventRecord(step_index=4, actor="human", kind="human_rescue", tool_name="update_record", arguments={"table": "close_tasks", "id": "CLOSE-Q4", "fields": {"status": "verified"}}),
            ],
            verified_post_state=post_wb,
        ),
    )
    return [ep1, ep2, ep3, ep4]


def cmd_audit(args: argparse.Namespace) -> int:
    episodes = load_traces(args.traces)
    summary = audit_corpus(episodes, pass_k=args.pass_k)
    if args.html:
        out_html = write_html_report(summary, args.html)
        if not args.json:
            print(f"Wrote HTML report -> {out_html}")
    if args.json:
        print(json.dumps(dataclasses.asdict(summary), indent=2, default=str))
    else:
        print(format_terminal_scorecard(summary))
    return 0


def cmd_compile(args: argparse.Namespace) -> int:
    episodes = load_traces(args.traces)
    summary = audit_corpus(episodes)
    failed_ids = {r.episode_id for r in summary.episode_results if not r.strict_verified_pass}
    invariants, unknown_cols = mine_cross_trace_invariants(episodes)

    only_tokens = {tok.strip() for tok in (args.only or "").split(",") if tok.strip()}
    filter_active = bool(only_tokens) and "all" not in only_tokens

    compiled_paths: list[Path] = []
    certified_count = 0
    for ep in episodes:
        is_fail = ep.episode_id in failed_ids
        is_rescue = ep.human_rescue is not None
        if filter_active:
            keep = ("failures" in only_tokens and is_fail) or ("rescues" in only_tokens and is_rescue)
            if not keep:
                continue
        spec, ipt = compile_episode_to_twin(ep, scrub=not args.no_scrub, certify_ipt=True)
        spec.invariants = [inv for inv in invariants if inv.table in spec.known_columns]
        for t, cols in unknown_cols.items():
            if t in spec.known_columns:
                spec.epistemic_unknown_columns[t] = cols
        out_path = save_twin(spec, args.out)
        compiled_paths.append(out_path)
        if ipt and ipt.certified:
            certified_count += 1
        print(
            f"Compiled {spec.twin_id} -> {out_path}  "
            f"[IPT Mutation Score: {(ipt.mutation_score * 100 if ipt else 0):.0f}% | Certified: {spec.ipt_certified}]"
        )

    print(f"\nDone: {len(compiled_paths)} twin(s) compiled ({certified_count}/{len(compiled_paths)} 100% IPT-certified).")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    target = Path(args.twins)
    files = [target] if target.is_file() else sorted(target.glob("*.twin.json"))
    if not files:
        print(f"No *.twin.json files found in {target}", file=sys.stderr)
        return 1
    all_ok = True
    for f in files:
        spec = load_twin(f)
        report = certify_verifier_ipt(spec)
        status = "CERTIFIED" if report.certified else "FAILED"
        print(
            f"[{status}] {spec.twin_id}: reference_pass={report.reference_passed} | "
            f"cheats_blocked={report.rejected_probes}/{report.total_probes} ({report.mutation_score*100:.0f}%)"
        )
        if not report.certified:
            all_ok = False
    return 0 if all_ok else 1


def cmd_drift(args: argparse.Namespace) -> int:
    spec = load_twin(args.twin)
    snap = StateSnapshot.model_validate_json(Path(args.snapshot).read_text(encoding="utf-8"))
    report = Sim2RealDriftDetector().check_live_snapshot(spec, snap)
    print(json.dumps(dataclasses.asdict(report), indent=2))
    return 1 if report.stale_twin_alert else 0


def cmd_squeeze(args: argparse.Namespace) -> int:
    episodes = load_traces(args.traces)
    summary = audit_corpus(episodes)
    twins_path = Path(args.twins)
    twins = [load_twin(p) for p in sorted(twins_path.glob("*.twin.json"))]
    if not twins:
        print(f"No compiled twins found in {twins_path}", file=sys.stderr)
        return 1

    report = run_four_rung_squeeze(
        summary,
        twins,
        teacher_cost_per_task_usd=args.teacher_cost,
        student_cost_per_task_usd=args.student_cost,
    )
    print("========================================================================")
    print("  HABIT 4-RUNG CONTINUAL COST-SQUEEZE REPORT (rtrvr.ai/habit)")
    print("========================================================================")
    print(f"  Twins Evaluated (100% IPT) : {report.ipt_certified_twins} / {report.twins_evaluated}")
    print(f"  Rung 1 (GEPA Harness)      : {len(report.rung1_patches)} deterministic patch(es)")
    for p in report.rung1_patches:
        print(f"    - {p}")
    print(f"  Rung 2 (Verified Skills)   : {len(report.rung2_admitted_skills)} Pass^4=100% workflow skill(s)")
    print(f"  Rung 3 (O(log T) CADD)     : {len(report.rung3_cadd_examples)} logprob-free causal pivot(s) isolated")
    for ex in report.rung3_cadd_examples:
        print(
            f"    - {ex.twin_id}: pivot step {ex.pivot_step_index}/{ex.total_student_steps} "
            f"found in {ex.fork_probes_used} CoW forks (hindsight={ex.hindsight_token_count} words)"
        )
    if report.sleep_consolidation:
        sc = report.sleep_consolidation
        print(
            f"  Sleep-Phase Consolidation  : {sc.consolidated_adapter_id} "
            f"(100% Twin retention | prompt overhead -{sc.prompt_token_reduction_pct:.1f}%)"
        )
    print("------------------------------------------------------------------------")
    print(
        f"  Unit Economics Compressed  : ${report.baseline_cost_per_task_usd:.2f}/task -> "
        f"${report.squeezed_cost_per_task_usd:.4f}/task ({report.cost_compression_ratio}x cheaper)"
    )
    print(f"  Strict Pass^4              : {report.verified_pass_4 * 100:.1f}%   |   Safety Score : {report.safety_score:.3f}")
    print("========================================================================")

    if args.out:
        out_target = Path(args.out)
        if out_target.suffix == ".json":
            out_target.parent.mkdir(parents=True, exist_ok=True)
            out_target.write_text(json.dumps(dataclasses.asdict(report), indent=2, default=str), encoding="utf-8")
        else:
            manifest = export_squeeze_bundle(report, out_target)
            print(f"  Exported deployable Squeeze Bundle -> {out_target} ({len(manifest)} artifacts)")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    traces_file = out_dir / "demo_prod_traces.jsonl"
    twins_dir = out_dir / "twins"
    html_file = out_dir / "audit_report.html"

    episodes = build_demo_episodes()
    traces_file.write_text("\n".join(ep.model_dump_json() for ep in episodes) + "\n", encoding="utf-8")
    print(f"Generated 4 sample enterprise traces -> {traces_file}\n")

    ns_audit = argparse.Namespace(traces=str(traces_file), pass_k=4, html=str(html_file), json=False)
    cmd_audit(ns_audit)
    print("")

    ns_compile = argparse.Namespace(traces=str(traces_file), out=str(twins_dir), only="failures,rescues", no_scrub=False)
    cmd_compile(ns_compile)
    print("")

    ns_squeeze = argparse.Namespace(
        traces=str(traces_file),
        twins=str(twins_dir),
        teacher_cost=1.20,
        student_cost=0.024,
        out=str(out_dir / "squeeze_bundle"),
    )
    cmd_squeeze(ns_squeeze)
    # Also write top-level squeeze_report.json shortcut for quick scripting
    (out_dir / "squeeze_report.json").write_text(
        (out_dir / "squeeze_bundle" / "squeeze_report.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="habit",
        description="Habit by Retriever AI: Train agents on production traces, compile zero-judge RL twins, and cut token costs 20x.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Run Zero-Judge 5-Metric Behavioral & Cost-Waste Audit")
    p_audit.add_argument("traces", help="Path to JSON/JSONL traces (OTel, OpenAI/LangSmith, MCP, or Habit)")
    p_audit.add_argument("--pass-k", type=int, default=4, help="Multi-seed consistency exponent k (default: 4)")
    p_audit.add_argument("--html", default=None, help="Optional output path for standalone HTML diagnostic report")
    p_audit.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary")
    p_audit.set_defaults(func=cmd_audit)

    p_comp = sub.add_parser("compile", help="Compile traces & human rescues into PII-clean stateful OpenEnv twins")
    p_comp.add_argument("traces", help="Path to JSON/JSONL traces")
    p_comp.add_argument("--out", required=True, help="Output directory for *.twin.json artifacts")
    p_comp.add_argument("--only", default="failures,rescues", help="Filter: failures,rescues or all")
    p_comp.add_argument("--no-scrub", action="store_true", help="Disable local PII & numeric de-identification")
    p_comp.set_defaults(func=cmd_compile)

    p_ver = sub.add_parser("verify", help="Run 8-family destructive-shortcut & IPT certification on compiled twins")
    p_ver.add_argument("twins", help="Path to a *.twin.json file or directory")
    p_ver.set_defaults(func=cmd_verify)

    p_drift = sub.add_parser("drift", help="Check live production GET/DOM snapshot for Sim2Real schema drift")
    p_drift.add_argument("twin", help="Path to compiled *.twin.json")
    p_drift.add_argument("snapshot", help="Path to live read-only StateSnapshot JSON")
    p_drift.set_defaults(func=cmd_drift)

    p_sqz = sub.add_parser("squeeze", help="Run 4-Rung Continual Cost-Squeeze pipeline across compiled twins")
    p_sqz.add_argument("traces", help="Path to audited traces JSON/JSONL")
    p_sqz.add_argument("--twins", required=True, help="Directory of compiled *.twin.json twins")
    p_sqz.add_argument("--teacher-cost", type=float, default=1.20, help="Baseline frontier cost/task in USD")
    p_sqz.add_argument("--student-cost", type=float, default=0.024, help="Target 9B student cost/task in USD")
    p_sqz.add_argument("--out", default=None, help="Optional JSON output path")
    p_sqz.set_defaults(func=cmd_squeeze)

    p_demo = sub.add_parser("demo", help="Run 5-second end-to-end local demonstration")
    p_demo.add_argument("--out-dir", default="./habit_demo", help="Output directory for demo artifacts")
    p_demo.set_defaults(func=cmd_demo)

    p_mcp = sub.add_parser("mcp", help="Start local Model Context Protocol (MCP) JSON-RPC stdio server")
    p_mcp.add_argument("--workspace-root", default=None, help="Confine all MCP file reads/writes inside this root directory (default: cwd)")
    p_mcp.add_argument("--audit-log", default=None, help="Optional SHA-384 hash-chained SIEM JSONL audit log path")
    p_mcp.set_defaults(
        func=lambda a: (
            serve_stdio(workspace_root=a.workspace_root, audit_log_path=a.audit_log) or 0
        )
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

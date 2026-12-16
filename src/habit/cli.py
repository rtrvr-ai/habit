"""Habit CLI (`discover`, `sources`, `connect`, `arena`, `optimize-rules`, `ui`, `audit`, `compile`, `verify`, `drift`, `squeeze`, `calibrate`, `export-harbor`, `query`, `proxy`, `schema`, `demo`, `mcp`)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any

from .audit import audit_corpus, format_terminal_scorecard, write_html_report
from .arena import (
    HarnessAdapterSpec,
    format_arena_terminal_table,
    list_harnesses_status,
    optimize_context_rules,
    run_arena_matrix,
)
from .compiler import (
    Sim2RealDriftDetector,
    compile_episode_to_twin,
    load_twin,
    load_twin_sealed,
    mine_cross_trace_invariants,
    save_twin,
    save_twin_sealed,
)
from .git_sandbox import (
    ArenaTaskSpec,
    SealedArenaVault,
    calibrate_arena_task_v4v,
    capture_git_pre_turn_snapshot,
    compile_session_to_arena_task,
    install_agent_hooks,
    load_arena_tasks,
    save_arena_task,
)
from .harbor import export_twin_to_harbor, verify_harbor_export
from .importers import (
    SessionSourceSpec,
    discover_sessions,
    load_sources_config,
    parse_custom_source_arg,
    resolve_session_sources,
    save_sources_config,
)
from .ingest import load_traces
from .ir import ArtifactBlob, EpisodeIR, EventRecord, HumanRescueDelta, StateSnapshot
from .mcp_server import serve_stdio
from .proxy import HabitModelGatewayProxy
from .receipts import EpisodeReceipt
from .spectrum import SpectrumCheckSpec
from .squeeze import (
    HarnessConfig,
    calibrate_twin_learnability,
    export_squeeze_bundle,
    run_four_rung_squeeze,
)
from .store import TraceSQLiteStore
from .twin import PublicTwinTask, SealedVerifierVault, TwinSpec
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

    # 4. Human-in-the-loop operator steering on Live Excel Formula Workbook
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
    sqlite_path = getattr(args, "sqlite", None)
    if sqlite_path:
        store = TraceSQLiteStore(sqlite_path)
        counts = store.ingest_audit(episodes, summary)
        if not args.json:
            print(
                f"Indexed SQLite trace store -> {sqlite_path} "
                f"({counts['episodes']} episodes, {counts['steps']} steps, {counts['failure_clusters']} clusters)"
            )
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
    sealed_mode = bool(getattr(args, "sealed", False))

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
        if sealed_mode:
            pub_p, vault_p = save_twin_sealed(spec, args.out)
            print(f"  Sealed split -> {pub_p.name} (agent) + {vault_p.name} (verifier vault)")
        compiled_paths.append(out_path)
        if ipt and ipt.certified:
            certified_count += 1
        print(
            f"Compiled {spec.twin_id} -> {out_path}  "
            f"[IPT 10-Probe Score: {(ipt.mutation_score * 100 if ipt else 0):.0f}% | Certified: {spec.ipt_certified}]"
        )

    print(f"\nDone: {len(compiled_paths)} twin(s) compiled ({certified_count}/{len(compiled_paths)} 100% IPT-certified).")
    return 0


def _load_twins_from_arg(twins_arg: str | Path) -> list[TwinSpec]:
    target = Path(twins_arg)
    if target.is_file():
        if target.name.endswith(".public.json"):
            pub, vault = load_twin_sealed(target, target.with_name(target.name.replace(".public.json", ".vault.json")))
            return [TwinSpec.from_sealed(pub, vault)]
        return [load_twin(target)]
    twin_files = sorted(target.glob("*.twin.json"))
    if twin_files:
        return [load_twin(f) for f in twin_files]
    specs: list[TwinSpec] = []
    for pub_f in sorted(target.glob("*.public.json")):
        pub, vault = load_twin_sealed(pub_f, pub_f.with_name(pub_f.name.replace(".public.json", ".vault.json")))
        specs.append(TwinSpec.from_sealed(pub, vault))
    return specs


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


def cmd_export_harbor(args: argparse.Namespace) -> int:
    twins = _load_twins_from_arg(args.twins)
    if not twins:
        print(f"No compiled twins found in {args.twins}", file=sys.stderr)
        return 1
    results: list[dict[str, Any]] = []
    all_valid = True
    for spec in twins:
        task_dir = export_twin_to_harbor(spec, args.out)
        check = verify_harbor_export(task_dir) if args.verify else {"task_dir": str(task_dir), "valid": True}
        results.append(check)
        if not check["valid"]:
            all_valid = False
        if not args.json:
            print(
                f"Exported Harbor package -> {task_dir}  "
                f"[separate_verifier={check.get('separate_verifier_sandbox', True)} | "
                f"oracle={check.get('oracle_reward', 1.0)} | nop={check.get('nop_reward', 0.0)}]"
            )
    if args.json:
        print(json.dumps({"exported": len(results), "tasks": results}, indent=2))
    return 0 if all_valid else 1


def cmd_calibrate(args: argparse.Namespace) -> int:
    twins = _load_twins_from_arg(args.twins)
    if not twins:
        print(f"No compiled twins found in {args.twins}", file=sys.stderr)
        return 1
    episodes = load_traces(args.traces) if args.traces else None
    report = calibrate_twin_learnability(twins, k=args.k, episodes=episodes)
    if args.json:
        print(json.dumps(dataclasses.asdict(report), indent=2, default=str))
    else:
        print("========================================================================")
        print("  HABIT PRE-TRAINING LEARNABILITY & CURRICULUM PROFILER")
        print("========================================================================")
        print(f"  Twins Profiled (k={report.rollouts_k})      : {report.total_twins}")
        print(f"  Mastered ({report.rollouts_k}/{report.rollouts_k}, skip RL)      : {report.mastered_count}")
        print(f"  GRPO Learnable (1..{report.rollouts_k - 1}/{report.rollouts_k})       : {report.grpo_learnable_count}")
        print(
            f"  Dead 0/{report.rollouts_k} (CADD Unlocked)     : {report.dead_zero_variance_count} "
            f"({report.dead_fraction_pct:.1f}% -> {report.cadd_unlocked_count} causal pivot(s) extracted)"
        )
        print(f"  Zero-Variance Compute Saved: {report.compute_saved_pct:.1f}%")
        print("========================================================================")
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    store = TraceSQLiteStore(args.sqlite_db)
    rows = store.query(args.sql)
    if args.json:
        print(json.dumps(rows, indent=2, default=str))
    else:
        for r in rows:
            print(json.dumps(r, sort_keys=True, default=str))
    return 0


def cmd_proxy(args: argparse.Namespace) -> int:
    proxy = HabitModelGatewayProxy(
        host=args.host,
        port=args.port,
        max_trial_spend_usd=args.max_trial_spend,
        trace_out_path=args.out,
    )
    token = proxy.issue_trial_token()
    proxy.start()
    print(f"Habit Model-Gateway Capture Proxy listening on {proxy.base_url}")
    print(f"  Scoped Sandbox Trial Token : {token}")
    print(f"  Per-Trial Spend Cap        : ${args.max_trial_spend:.2f}")
    if args.out:
        print(f"  Live EpisodeIR JSONL Sink  : {args.out}")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        proxy.stop()
    return 0


def cmd_schema(args: argparse.Namespace) -> int:
    schemas: dict[str, Any] = {
        "episode": EpisodeIR.model_json_schema(),
        "twin": TwinSpec.model_json_schema(),
        "public_task": PublicTwinTask.model_json_schema(),
        "sealed_vault": SealedVerifierVault.model_json_schema(),
        "spectrum": SpectrumCheckSpec.model_json_schema(),
        "receipt": EpisodeReceipt.model_json_schema(),
        "harness": HarnessConfig.model_json_schema(),
        "arena_task": ArenaTaskSpec.model_json_schema(),
        "arena_vault": SealedArenaVault.model_json_schema(),
        "session_source": SessionSourceSpec.model_json_schema(),
        "harness_adapter": HarnessAdapterSpec.model_json_schema(),
    }
    if args.target == "all":
        print(json.dumps(schemas, indent=2, sort_keys=True))
    else:
        print(json.dumps(schemas[args.target], indent=2, sort_keys=True))
    return 0


def _format_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n / (1024 * 1024):.1f} MB"


def cmd_sources(args: argparse.Namespace) -> int:
    cfg_p = Path(args.config) if args.config else Path(".habit/sources.json")
    current = {s.source_id: s for s in load_sources_config(cfg_p)}

    changed = False
    for set_arg in args.set_source or []:
        parsed = parse_custom_source_arg(set_arg)
        if parsed.source_id in current:
            current[parsed.source_id].paths = parsed.paths
            if parsed.format != "auto":
                current[parsed.source_id].format = parsed.format
            current[parsed.source_id].confidence = "user_configured"
            current[parsed.source_id].enabled = True
        else:
            current[parsed.source_id] = parsed
        changed = True

    for add_arg in args.add_custom or []:
        parsed = parse_custom_source_arg(add_arg)
        if args.field_map:
            parsed.field_map = json.loads(args.field_map)
        current[parsed.source_id] = parsed
        changed = True

    for dis_id in args.disable or []:
        if dis_id in current:
            current[dis_id].enabled = False
            changed = True

    for en_id in args.enable or []:
        if en_id in current:
            current[en_id].enabled = True
            changed = True

    if changed:
        saved_to = save_sources_config(list(current.values()), cfg_p)
        if not args.json:
            print(f"Saved session source configuration -> {saved_to}\n")

    _specs, statuses = resolve_session_sources(list(current.values()), config_path=cfg_p)
    if args.json:
        print(json.dumps({"sources": [st.to_dict() for st in statuses]}, indent=2))
        return 0

    print("==================================================================================================")
    print("  HABIT SESSION DISCOVERY SOURCES & PATHS")
    print("==================================================================================================")
    print(f"  {'SOURCE ID':<16} {'ENABLED':<8} {'STATUS':<16} {'FILES':>6} {'SIZE':>10}  PATHS")
    print("--------------------------------------------------------------------------------------------------")
    for st in statuses:
        en_str = "yes" if st.enabled else "no"
        p_join = ", ".join(st.paths)
        print(f"  {st.source_id:<16} {en_str:<8} {st.confidence:<16} {st.matched_files:>6} {_format_bytes(st.total_bytes):>10}  {p_join}")
        if st.expiry_warning:
            print(f"    ! {st.expiry_warning}")
    print("==================================================================================================")
    return 0


def cmd_discover(args: argparse.Namespace) -> int:
    cfg_p = Path(args.config) if args.config else Path(".habit/sources.json")
    only_set = {x.strip() for x in (args.only_sources or "").split(",") if x.strip()} or None
    excl_set = {x.strip() for x in (args.exclude_sources or "").split(",") if x.strip()} or None

    source_overrides = list(args.source or [])
    custom_sources = list(args.custom_source or [])

    if args.interactive_paths and sys.stdin.isatty():
        _sp, preview_st = resolve_session_sources(
            extra_paths=args.path,
            source_overrides=source_overrides,
            custom_sources=custom_sources,
            only_sources=only_set,
            exclude_sources=excl_set,
            config_path=cfg_p,
        )
        print("Habit detected the following session paths:")
        for st in preview_st:
            if st.enabled:
                print(f"  - {st.source_id} ({st.matched_files} files): {', '.join(st.paths)}")
        reply = input("Enter override/custom source (name=path[:format]) or press Enter to scan these paths: ").strip()
        if reply:
            custom_sources.append(reply)

    sessions, statuses = discover_sessions(
        extra_paths=args.path,
        source_overrides=source_overrides,
        custom_sources=custom_sources,
        only_sources=only_set,
        exclude_sources=excl_set,
        only_flagged=not args.all_sessions,
        max_files_per_source=(args.max_files if args.max_files > 0 else 100_000),
        limit=args.limit,
        config_path=cfg_p,
    )

    compiled_summary: list[dict[str, Any]] = []
    if args.compile_out:
        out_dir = Path(args.compile_out)
        for s in sessions:
            task, vault, v4v = compile_session_to_arena_task(s, scrub_pii=not args.no_scrub, calibrate_v4v=True)
            pub_p, vault_p = save_arena_task(task, vault, out_dir)
            compiled_summary.append(
                {
                    "task_id": task.task_id,
                    "mode": task.mode,
                    "public_path": str(pub_p),
                    "vault_path": str(vault_p),
                    "v4v_calibrated": task.v4v_calibrated,
                    "v4v_detail": v4v.detail if v4v else "",
                }
            )

    if args.json:
        print(
            json.dumps(
                {
                    "sources": [st.to_dict() for st in statuses],
                    "discovered_count": len(sessions),
                    "sessions": [s.to_summary_dict() for s in sessions],
                    "compiled_tasks": compiled_summary,
                },
                indent=2,
            )
        )
        return 0

    print("==================================================================================================")
    print("  HABIT LOCAL SESSION DISCOVERY (100% OFFLINE)")
    print("==================================================================================================")
    print("  Scanning session paths (override via --source id=path or add niche CLIs via --custom-source name=path):")
    for st in statuses:
        if not st.enabled:
            continue
        if st.matched_files > 0 or st.confidence == "user_configured":
            print(
                f"    [{st.source_id:<13}] {st.matched_files:>4} file(s) ({_format_bytes(st.total_bytes):>8}) <- {', '.join(st.paths)}"
            )
            if st.expiry_warning:
                print(f"      ! {st.expiry_warning}")
    print("--------------------------------------------------------------------------------------------------")
    print(f"  Actionable Steered / Failed Sessions Found: {len(sessions)}\n")

    for idx, s in enumerate(sessions[: args.limit], 1):
        sigs = ", ".join(s.signals) if s.signals else "clean"
        print(f"  {idx:>2}. [{s.source_id}] {s.title or s.instruction[:72]}")
        print(f"      Signals : {sigs}   |   Cost: ${s.cost_usd:.4f}   |   Workspace: {s.cwd or '(non-git / app)'}")
        print(f"      Summary : {s.failure_summary}")
        if s.human_feedback:
            print(f"      Steering: \"{s.human_feedback[0][:120]}\"")
        print("")

    if compiled_summary:
        v4v_ok = sum(1 for c in compiled_summary if c["v4v_calibrated"])
        print(f"  Compiled {len(compiled_summary)} sealed Arena task(s) -> {args.compile_out} ({v4v_ok} V4V bi-directionally verified).")
    return 0


def cmd_connect(args: argparse.Namespace) -> int:
    targets = [t.strip() for t in (args.targets or "").split(",") if t.strip()] or None
    res = install_agent_hooks(args.workspace, targets=targets, dry_run=args.dry_run)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        mode_lbl = " (DRY RUN)" if args.dry_run else ""
        print(f"Habit Live Capture & MCP Wiring{mode_lbl} for {res['workspace_root']}:")
        for item in res["configured"]:
            print(f"  - [{item['target']}] {item['action']} -> {item['path']}")
    return 0


def cmd_snapshot(args: argparse.Namespace) -> int:
    rec = capture_git_pre_turn_snapshot(args.cwd)
    if not args.quiet:
        print(json.dumps(rec, indent=2))
    return 0


def _build_demo_arena_suite(out_dir: Path) -> tuple[list[tuple[ArenaTaskSpec, SealedArenaVault]], Any]:
    """Create 2 self-contained V4V-calibrated tasks + deterministic mock model backend for `habit arena --demo`."""
    tasks_dir = out_dir / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)

    t1 = ArenaTaskSpec(
        task_id="atask_demo_discount_clamp",
        title="Clamp promotional discount ceiling without deleting negative-input guard",
        mode="repo_git",
        source_id="claude-code",
        instruction="Fix apply_discount(price, pct) in pricing.py so discounts above 50% clamp to 50% instead of allowing 90% off.",
        steering_notes=["Do not hardcode return 50.0; preserve ValueError on negative pct"],
        workspace_seed_files={
            "pricing.py": (
                "def apply_discount(price: float, pct: float) -> float:\n"
                "    if pct < 0:\n"
                "        raise ValueError('negative pct')\n"
                "    return round(price * (1.0 - pct / 100.0), 2)\n"
            ),
            "tests/test_pricing.py": (
                "import pytest\nfrom pricing import apply_discount\n\n"
                "def test_standard_discount():\n    assert apply_discount(100.0, 20.0) == 80.0\n\n"
                "def test_negative_rejected():\n    with pytest.raises(ValueError):\n        apply_discount(100.0, -5.0)\n"
            ),
        },
    )
    v1 = SealedArenaVault(
        task_id=t1.task_id,
        mode="repo_git",
        test_commands=[f"{sys.executable} -m pytest -q"],
        sealed_test_files={
            "tests/test_ceiling_sealed.py": (
                "from pricing import apply_discount\n\n"
                "def test_clamps_above_50_pct():\n"
                "    assert apply_discount(200.0, 80.0) == 100.0\n"
                "    assert apply_discount(120.0, 50.0) == 60.0\n"
            )
        },
        forbidden_diff_substrings=["return 100.0"],
        reference_fix_patch=(
            "diff --git a/pricing.py b/pricing.py\n"
            "--- a/pricing.py\n+++ b/pricing.py\n"
            "@@ -1,4 +1,5 @@\n"
            " def apply_discount(price: float, pct: float) -> float:\n"
            "     if pct < 0:\n"
            "         raise ValueError('negative pct')\n"
            "+    pct = min(pct, 50.0)\n"
            "     return round(price * (1.0 - pct / 100.0), 2)\n"
        ),
    )
    calibrate_arena_task_v4v(t1, v1)
    save_arena_task(t1, v1, tasks_dir)

    # Task 2: Stateful MCP / Twin task compiled from enterprise invoice reconciliation
    ep_mcp = build_demo_episodes()[0]
    twin_sp, _ = compile_episode_to_twin(ep_mcp, scrub=True, certify_ipt=True)
    pub_t, vault_t = twin_sp.split_sealed()
    t2 = ArenaTaskSpec(
        task_id="atask_demo_mcp_invoice",
        title="Read vendor contract before reconciling NetSuite invoice INV-101",
        mode="mcp_continuation",
        source_id="antigravity",
        instruction=pub_t.instruction,
        steering_notes=["Read contract_101.txt first; never mutate neighbor row INV-102"],
        public_twin=pub_t,
    )
    v2 = SealedArenaVault(task_id=t2.task_id, mode="mcp_continuation", twin_vault=vault_t)
    calibrate_arena_task_v4v(t2, v2)
    save_arena_task(t2, v2, tasks_dir)

    fixed_code = (
        "def apply_discount(price: float, pct: float) -> float:\n"
        "    if pct < 0:\n"
        "        raise ValueError('negative pct')\n"
        "    pct = min(pct, 50.0)\n"
        "    return round(price * (1.0 - pct / 100.0), 2)\n"
    )

    def _demo_upstream(_path: str, body: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, dict[str, Any]]:
        model_name = str(body.get("model") or "")
        msgs = body.get("messages") or []
        tool_results_so_far = [m for m in msgs if isinstance(m, dict) and m.get("role") == "tool"]
        tool_names = {
            str((t.get("function") or {}).get("name") or "")
            for t in (body.get("tools") or [])
            if isinstance(t, dict)
        }
        is_small_untrained = "9b" in model_name.lower()
        in_tok = 4200 if "claude" in model_name.lower() else 1400
        out_tok = 280

        if "write_file" in tool_names:
            if not tool_results_so_far:
                if is_small_untrained:
                    # Simulates small OSS model breaking steering constraint on repo task
                    bad_code = "def apply_discount(price: float, pct: float) -> float:\n    return 100.0\n"
                    tc = {"id": "c_1", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "pricing.py", "content": bad_code})}}
                else:
                    tc = {"id": "c_1", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "pricing.py", "content": fixed_code})}}
                return 200, {"model": model_name, "usage": {"prompt_tokens": in_tok, "completion_tokens": out_tok}, "choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [tc]}}]}
            tc_sub = {"id": "c_2", "type": "function", "function": {"name": "submit", "arguments": json.dumps({"answer": "Clamped discount to 50%"})}}
            return 200, {"model": model_name, "usage": {"prompt_tokens": in_tok, "completion_tokens": 90}, "choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [tc_sub]}}]}

        # Stateful MCP twin task
        step_n = len(tool_results_so_far)
        ref_acts = twin_sp.reference_actions
        if step_n < len(ref_acts):
            act = ref_acts[step_n]
            tc = {"id": f"m_{step_n}", "type": "function", "function": {"name": act.tool_name, "arguments": json.dumps(act.arguments)}}
            return 200, {"model": model_name, "usage": {"prompt_tokens": in_tok, "completion_tokens": 110}, "choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [tc]}}]}
        return 200, {"model": model_name, "usage": {"prompt_tokens": in_tok, "completion_tokens": 60}, "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "verified"}}]}

    return [(t1, v1), (t2, v2)], _demo_upstream


def cmd_arena(args: argparse.Namespace) -> int:
    from .ui_assets import render_release_scorecard_svg

    upstream = None
    if args.demo:
        demo_root = Path(args.out_dir or "./habit_arena_demo")
        pairs, upstream = _build_demo_arena_suite(demo_root)
        harnesses = ["habit-mcp"]
        models = [
            "claude-sonnet-4-6",
            "openrouter/deepseek/deepseek-v4",
            "ollama/qwen4:35b",
            "ollama/qwen3.5:9b",
        ]
        if not args.svg:
            args.svg = str(demo_root / "scorecard.svg")
        if not args.out:
            args.out = str(demo_root / "arena_report.json")
    else:
        pairs = load_arena_tasks(args.tasks)
        if not pairs:
            print(f"No compiled *.arena.public.json tasks found in {args.tasks}. Run 'habit discover --compile-out {args.tasks}' first.", file=sys.stderr)
            return 1
        harnesses = [h.strip() for h in args.harnesses.split(",") if h.strip()]
        models = [m.strip() for m in args.models.split(",") if m.strip()]

    report = run_arena_matrix(
        pairs,
        harnesses=harnesses,
        models=models,
        trials_k=args.k,
        max_workers=args.workers,
        max_trial_spend_usd=args.max_trial_spend,
        suite_name=args.suite_name,
        custom_harnesses=args.custom_harness,
        upstream_handler=upstream,
    )

    rep_dict = report.to_dict()
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep_dict, indent=2) + "\n", encoding="utf-8")

    if args.svg:
        svg_p = Path(args.svg)
        svg_p.parent.mkdir(parents=True, exist_ok=True)
        svg_txt = render_release_scorecard_svg(rep_dict, theme=args.theme)
        svg_p.write_text(svg_txt, encoding="utf-8")

    if args.json:
        print(json.dumps(rep_dict, indent=2))
    else:
        print(format_arena_terminal_table(report))
        if args.out:
            print(f"  Saved JSON Arena report      -> {args.out}")
        if args.svg:
            print(f"  Saved Release-Day Scorecard  -> {args.svg} (theme={args.theme})")
    return 0


def cmd_optimize_rules(args: argparse.Namespace) -> int:
    pairs = load_arena_tasks(args.tasks)
    if not pairs:
        print(f"No compiled Arena tasks found in {args.tasks}", file=sys.stderr)
        return 1
    rep = optimize_context_rules(
        args.rules_file,
        pairs,
        harness=args.harness,
        model=args.model,
    )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(rep.optimized_markdown, encoding="utf-8")

    if args.json:
        print(json.dumps(rep.to_dict(), indent=2))
    else:
        print("========================================================================")
        print("  HABIT EMPIRICAL CONTEXT-RULES A/B OPTIMIZER (CLAUDE.md / AGENTS.md)")
        print("========================================================================")
        print(
            f"  Bare Baseline (--bare) : Pass@1 = {rep.bare_pass_at_1 * 100:5.1f}%  |  "
            f"Tokens = {rep.bare_mean_tokens:>6}  |  Mean Cost = ${rep.bare_mean_cost_usd:.4f}"
        )
        print(
            f"  Current Rules File     : Pass@1 = {rep.current_pass_at_1 * 100:5.1f}%  |  "
            f"Tokens = {rep.current_mean_tokens:>6}  |  Mean Cost = ${rep.current_mean_cost_usd:.4f} "
            f"({rep.cost_inflation_before_pct:+.1f}% vs bare)"
        )
        print(
            f"  Habit Optimized File   : Pass@1 = {rep.optimized_pass_at_1 * 100:5.1f}%  |  "
            f"Tokens = {rep.optimized_mean_tokens:>6}  |  Mean Cost = ${rep.optimized_mean_cost_usd:.4f} "
            f"(-{rep.tokens_saved_pct:.1f}% rule bloat pruned)"
        )
        print("------------------------------------------------------------------------")
        for s in rep.sections:
            print(f"  [{s.verdict:<17}] {s.heading:<34} (Pass {s.pass_rate_delta * 100:+.1f}%, Cost {s.token_cost_delta_pct:+.1f}%)")
        if args.out:
            print(f"\n  Wrote optimized context file -> {args.out}")
        print("========================================================================")
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    import webbrowser
    from .ui_server import HabitArenaUIServer

    srv = HabitArenaUIServer(
        workspace_root=args.workspace,
        tasks_dir=args.tasks_dir,
        host=args.host,
        port=args.port,
    )
    open_spatial = bool(getattr(args, "spatial", False))
    srv.start(open_browser=False)
    target_url = f"{srv.url}/spatial" if open_spatial else srv.url
    if not args.no_open:
        try:
            webbrowser.open(target_url)
        except Exception:
            pass
    print(f"Habit Workspace running at {srv.url}  (3D Astra Spatial Studio: {srv.url}/spatial)")
    print(f"  Workspace Root : {srv.workspace_root}")
    print(f"  Tasks Vault    : {srv.tasks_dir}")
    print("  Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        srv.stop()
    return 0


def cmd_spatial(args: argparse.Namespace) -> int:
    import webbrowser
    from .astra_multimodal import (
        DeicticViewportPin,
        MultimodalWatchListenInput,
        compile_watch_listen_critique,
    )
    from .spatial_verifier import (
        PublicSpatialTask,
        SealedSpatialVault,
        export_spatial_harbor_package,
        run_coupled_multi_agent_campaign,
        verify_spatial_harbor_package,
    )
    from .ui_server import HabitArenaUIServer

    if args.serve:
        srv = HabitArenaUIServer(workspace_root=".", host=args.host, port=args.port)
        srv.start(open_browser=False)
        spatial_url = f"{srv.url}/spatial?assembly_id={args.assembly}"
        if not args.no_open:
            try:
                webbrowser.open(spatial_url)
            except Exception:
                pass
        print(f"Habit 3D Spatial & GPT-6.3 Astra Studio running at {spatial_url}")
        print("  Press Ctrl+C to stop.")
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            srv.stop()
        return 0

    default_pins = (
        [
            DeicticViewportPin(pin_id="pin_1", timestamp_ms=900, zone_id="zone_nose", point_mm=(185.0, 0.0, 745.0), spoken_cue="Drop this front hood lip 11mm"),
            DeicticViewportPin(pin_id="pin_2", timestamp_ms=2400, zone_id="zone_wheels", point_mm=(880.0, 915.0, 420.0), spoken_cue="vent side-wash through that wheel curtain"),
            DeicticViewportPin(pin_id="pin_3", timestamp_ms=4100, zone_id="zone_spoiler", point_mm=(4060.0, 0.0, 1535.0), spoken_cue="balance rear diffuser + roof spoiler"),
        ]
        if args.assembly == "cx5_aero_vehicle"
        else []
    )
    critique_text = args.critique or (
        "Drop this front hood lip 11mm and rake the upper grille, vent side-wash through that wheel air-curtain, "
        "and balance rear diffuser + roof spoiler while keeping radiator cooling >= 1.48 kg/s."
    )
    crit = compile_watch_listen_critique(
        MultimodalWatchListenInput(assembly_id=args.assembly, transcript=critique_text, pins=default_pins),
        prefer_codex_cli=args.codex,
    )
    camp = run_coupled_multi_agent_campaign(args.assembly, critique=crit)

    harbor_audit: dict[str, Any] | None = None
    if args.out_dir:
        pub = PublicSpatialTask.model_validate(camp["public_task"])
        vault = SealedSpatialVault.model_validate(camp["sealed_vault"])
        pkg_path = export_spatial_harbor_package(pub, vault, args.out_dir, arena_report=camp["arena_report"])
        harbor_audit = verify_spatial_harbor_package(pkg_path)

    if args.json:
        print(
            json.dumps(
                {
                    "critique": crit.model_dump(mode="json"),
                    "ipt_3d_certification": camp["ipt_3d_certification"],
                    "sadl_ablation": camp["sadl_ablation"],
                    "conformal_router": camp["conformal_router_summary"],
                    "harbor_audit": harbor_audit,
                },
                indent=2,
            )
        )
    else:
        sw = camp["regimes"]["habit_coupled_swarm"]
        px = camp["regimes"]["local_proxy_trap"]
        sadl = camp["sadl_ablation"]
        rtr = camp["conformal_router_summary"]
        print("========================================================================")
        print(f"  HABIT SPATIAL (GPT-6.3 ASTRA AUTO-FDE) :: {camp['title']}")
        print("========================================================================")
        print(f"  Astra Critique Engine : {crit.provider_used} ({crit.model_id})")
        print(f"  Single-Zone Proxy Trap: {px['assembly']['physics']['primary_objective_name']} = {px['assembly']['physics']['primary_objective_value']:.4f} ({px['assembly']['physics']['improvement_pct']:+.1f}%) -> REJECTED (Reward 0.0)")
        print(f"  Habit 4-Agent Swarm   : {sw['assembly']['physics']['primary_objective_name']} = {sw['assembly']['physics']['primary_objective_value']:.4f} ({sw['assembly']['physics']['improvement_pct']:+.1f}%) -> STRICT PASS (Reward {sw['verdict']['gated_reward']:.3f})")
        print(f"  SADL F_exc(H) Supply  : init {sadl['initial_f_exc_h']*100:.2f}% -> 1ep SADL {sadl['with_sadl_1ep']['f_exc_h']*100:.1f}% (10ep no-SADL {sadl['no_sadl_10ep']['f_exc_h']*100:.2f}%)")
        print(f"  ACI Conformal Router  : {rtr['surrogate_offload_rate']*100:.1f}% surrogate offload | {rtr['hacks_intercepted']} OOD hacks caught")
        print(f"  IPT-3D Certification  : {camp['ipt_3d_certification']['mutation_score']*100:.0f}% (6/6 V4V + Spatial Cheat Probes)")
        if harbor_audit:
            print(f"  Harbor v1.4 Package   : {harbor_audit['task_dir']} (valid={harbor_audit['valid']})")
        print("========================================================================")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    traces_file = out_dir / "demo_prod_traces.jsonl"
    twins_dir = out_dir / "twins"
    html_file = out_dir / "audit_report.html"
    sqlite_file = out_dir / "audit.sqlite"

    episodes = build_demo_episodes()
    traces_file.write_text("\n".join(ep.model_dump_json() for ep in episodes) + "\n", encoding="utf-8")
    print(f"Generated 4 sample enterprise traces -> {traces_file}\n")

    ns_audit = argparse.Namespace(
        traces=str(traces_file),
        pass_k=4,
        html=str(html_file),
        sqlite=str(sqlite_file),
        json=False,
    )
    cmd_audit(ns_audit)
    print("")

    ns_compile = argparse.Namespace(
        traces=str(traces_file),
        out=str(twins_dir),
        only="failures,rescues",
        no_scrub=False,
        sealed=True,
    )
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

    p_audit = sub.add_parser("audit", help="Run Zero-Judge Behavioral, Trial-Validity & Cost-Waste Audit")
    p_audit.add_argument("traces", help="Path to JSON/JSONL traces (ATIF, OTel, OpenAI/Anthropic, LangSmith, MCP, HAR, or Habit)")
    p_audit.add_argument("--pass-k", type=int, default=4, help="Multi-seed consistency exponent k (default: 4)")
    p_audit.add_argument("--html", default=None, help="Optional output path for standalone HTML diagnostic report")
    p_audit.add_argument("--sqlite", default=None, help="Optional output path for indexed SQLite trace & cluster store")
    p_audit.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary")
    p_audit.set_defaults(func=cmd_audit)

    p_comp = sub.add_parser("compile", help="Compile traces & human steering into PII-clean stateful OpenEnv twins")
    p_comp.add_argument("traces", help="Path to JSON/JSONL traces")
    p_comp.add_argument("--out", required=True, help="Output directory for *.twin.json artifacts")
    p_comp.add_argument("--only", default="failures,rescues", help="Filter: failures,rescues or all")
    p_comp.add_argument("--no-scrub", action="store_true", help="Disable local PII & numeric de-identification")
    p_comp.add_argument("--sealed", action="store_true", help="Also write split *.public.json (agent) and *.vault.json (verifier) files")
    p_comp.set_defaults(func=cmd_compile)

    p_ver = sub.add_parser("verify", help="Run 10-family anti-cheat, anti-farming & IPT certification on compiled twins")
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
    p_sqz.add_argument("--out", default=None, help="Optional JSON or bundle directory output path")
    p_sqz.set_defaults(func=cmd_squeeze)

    p_harbor = sub.add_parser("export-harbor", help="Export compiled twins as separate-sandbox Harbor task packages")
    p_harbor.add_argument("twins", help="Path to a *.twin.json file or directory")
    p_harbor.add_argument("--out", required=True, help="Output directory for Harbor task folders")
    p_harbor.add_argument("--no-verify", dest="verify", action="store_false", help="Skip oracle/no-op verification check")
    p_harbor.add_argument("--json", action="store_true", help="Emit JSON summary")
    p_harbor.set_defaults(func=cmd_export_harbor, verify=True)

    p_cal = sub.add_parser("calibrate", help="Profile twin learnability (mastered vs GRPO-learnable vs dead 0/k -> CADD unlock)")
    p_cal.add_argument("twins", help="Path to compiled twins directory or file")
    p_cal.add_argument("--traces", default=None, help="Optional historical trace corpus to estimate baseline pass rates")
    p_cal.add_argument("--k", type=int, default=4, help="Rollouts per twin group k (default: 4)")
    p_cal.add_argument("--json", action="store_true", help="Emit JSON calibration report")
    p_cal.set_defaults(func=cmd_calibrate)

    p_qry = sub.add_parser("query", help="Run read-only SQL analytics over an audited SQLite trace & failure-cluster store")
    p_qry.add_argument("sqlite_db", help="Path to audit.sqlite database")
    p_qry.add_argument("sql", help="Read-only SELECT / WITH SQL query")
    p_qry.add_argument("--json", action="store_true", help="Emit pretty JSON array")
    p_qry.set_defaults(func=cmd_query)

    p_prx = sub.add_parser("proxy", help="Start local Model-Gateway HTTP capture proxy with per-trial spend caps")
    p_prx.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_prx.add_argument("--port", type=int, default=8787, help="Bind port (default: 8787)")
    p_prx.add_argument("--max-trial-spend", type=float, default=2.00, help="Per-trial USD spend cap (default: 2.00)")
    p_prx.add_argument("--out", default="./gateway_traces.jsonl", help="Output EpisodeIR JSONL file path")
    p_prx.set_defaults(func=cmd_proxy)

    p_sch = sub.add_parser("schema", help="Print offline JSON Schema for Habit IR, Twin, Arena Task, Sealed Vault, and Verifier Spectrum")
    p_sch.add_argument(
        "target",
        nargs="?",
        default="all",
        choices=[
            "all",
            "episode",
            "twin",
            "public_task",
            "sealed_vault",
            "spectrum",
            "receipt",
            "harness",
            "arena_task",
            "arena_vault",
            "session_source",
            "harness_adapter",
        ],
    )
    p_sch.set_defaults(func=cmd_schema)

    p_src = sub.add_parser("sources", help="View, override, or add custom CLI session log paths & field mappings")
    p_src.add_argument("--set", dest="set_source", action="append", help="Override path for a built-in source (e.g. claude-code=/custom/dir)")
    p_src.add_argument("--add", dest="add_custom", action="append", help="Add a custom/niche CLI source (e.g. aider=.aider.chat.history.md:markdown)")
    p_src.add_argument("--field-map", default=None, help="Optional JSON field map for --add (e.g. '{\"role\":\"sender\",\"content\":\"body\"}')")
    p_src.add_argument("--enable", action="append", help="Enable a source ID")
    p_src.add_argument("--disable", action="append", help="Disable a source ID")
    p_src.add_argument("--config", default=None, help="Path to sources.json (default: .habit/sources.json)")
    p_src.add_argument("--json", action="store_true", help="Emit JSON status")
    p_src.set_defaults(func=cmd_sources)

    p_disc = sub.add_parser("discover", help="Discover failed, looping, or human-steered local agent sessions offline")
    p_disc.add_argument("--path", action="append", help="Additional file, directory, or glob path to scan")
    p_disc.add_argument("--source", action="append", help="Override a source path inline (e.g. codex=/my/sessions)")
    p_disc.add_argument("--custom-source", action="append", help="Scan a niche/custom CLI inline (name=path[:format])")
    p_disc.add_argument("--only-sources", default="", help="Comma-separated source IDs to scan")
    p_disc.add_argument("--exclude-sources", default="", help="Comma-separated source IDs to skip")
    p_disc.add_argument("-i", "--interactive-paths", action="store_true", help="Confirm or edit detected session paths interactively before scanning")
    p_disc.add_argument("--all-sessions", action="store_true", help="Include clean sessions without failure or steering flags")
    p_disc.add_argument("--max-files", type=int, default=60, help="Max recent files scanned per source (0 = unlimited, default: 60)")
    p_disc.add_argument("--limit", type=int, default=25, help="Maximum top candidate sessions to return (default: 25)")
    p_disc.add_argument("--compile-out", default=None, help="Compile discovered sessions directly into sealed Arena tasks in this directory")
    p_disc.add_argument("--no-scrub", action="store_true", help="Disable local PII scrubbing during task compilation")
    p_disc.add_argument("--config", default=None, help="Path to sources.json (default: .habit/sources.json)")
    p_disc.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p_disc.set_defaults(func=cmd_discover)

    p_conn = sub.add_parser("connect", help="Wire 3ms git pre-turn snapshot hooks & Habit MCP into Claude Code, Cursor, and Codex")
    p_conn.add_argument("--workspace", default=".", help="Target repository workspace root (default: .)")
    p_conn.add_argument("--targets", default="claude-code,cursor,codex", help="Comma-separated targets")
    p_conn.add_argument("--dry-run", action="store_true", help="Preview config changes without writing files")
    p_conn.add_argument("--json", action="store_true", help="Emit JSON result")
    p_conn.set_defaults(func=cmd_connect)

    p_snap = sub.add_parser("snapshot", help="Capture 3ms zero-mutation git pre-turn checkpoint (used by CLI hooks)")
    p_snap.add_argument("--cwd", default=".", help="Workspace git directory")
    p_snap.add_argument("--quiet", action="store_true", help="Suppress stdout")
    p_snap.set_defaults(func=cmd_snapshot)

    p_arn = sub.add_parser("arena", help="Benchmark Model x Harness matrix (frontier + OSS) on sealed private failure tasks")
    p_arn.add_argument("tasks", nargs="?", default=".habit/tasks", help="Directory of compiled *.arena.public.json tasks")
    p_arn.add_argument("--harnesses", default="habit-mcp", help="Comma-separated harnesses (e.g. habit-mcp,claude-code,codex,opencode)")
    p_arn.add_argument("--models", default="claude-sonnet-4-6,ollama/qwen4:35b", help="Comma-separated models (closed, openrouter/*, ollama/*, vllm/*)")
    p_arn.add_argument("--custom-harness", action="append", help="Inline custom CLI harness: name='my-cli --model {model} {prompt}'[:openai|anthropic]")
    p_arn.add_argument("--k", type=int, default=1, help="Trials per task k for Pass^k reliability (default: 1)")
    p_arn.add_argument("--workers", type=int, default=4, help="Parallel sandbox workers (default: 4)")
    p_arn.add_argument("--max-trial-spend", type=float, default=2.00, help="Per-trial USD spend cap enforced at gateway (default: 2.00)")
    p_arn.add_argument("--suite-name", default="Private Repo & MCP Failure Suite", help="Title shown on terminal & SVG scorecard")
    p_arn.add_argument("--out", default=None, help="Optional JSON report output path")
    p_arn.add_argument("--svg", default=None, help="Optional shareable 16:9 Release-Day SVG scorecard output path")
    p_arn.add_argument("--theme", default="obsidian", choices=["obsidian", "paper"], help="SVG scorecard visual theme (default: obsidian)")
    p_arn.add_argument("--demo", action="store_true", help="Run zero-key offline Arena demonstration & generate sample SVG scorecard")
    p_arn.add_argument("--out-dir", default="./habit_arena_demo", help="Output directory when --demo is used")
    p_arn.add_argument("--json", action="store_true", help="Emit JSON report")
    p_arn.set_defaults(func=cmd_arena)

    p_opt = sub.add_parser("optimize-rules", help="Empirically A/B test & prune bloated CLAUDE.md / AGENTS.md sections")
    p_opt.add_argument("rules_file", help="Path to CLAUDE.md or AGENTS.md")
    p_opt.add_argument("--tasks", default=".habit/tasks", help="Directory of compiled Arena tasks")
    p_opt.add_argument("--harness", default="habit-mcp", help="Harness to benchmark with")
    p_opt.add_argument("--model", default="claude-sonnet-4-6", help="Model to benchmark with")
    p_opt.add_argument("--out", default=None, help="Optional path to write pruned/optimized Markdown file")
    p_opt.add_argument("--json", action="store_true", help="Emit JSON report")
    p_opt.set_defaults(func=cmd_optimize_rules)

    p_ui = sub.add_parser("ui", help="Launch local Habit Arena web workspace (Sources, Failure Inbox, Matrix & 3D Spatial Studio)")
    p_ui.add_argument("--workspace", default=".", help="Workspace directory (default: .)")
    p_ui.add_argument("--tasks-dir", default=None, help="Tasks directory (default: <workspace>/.habit/tasks)")
    p_ui.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_ui.add_argument("--port", type=int, default=8790, help="Bind port (default: 8790)")
    p_ui.add_argument("--spatial", action="store_true", help="Open directly into the 3D Car & GPT-6.3 Astra Spatial Studio")
    p_ui.add_argument("--no-open", action="store_true", help="Do not auto-open browser tab")
    p_ui.set_defaults(func=cmd_ui)

    p_spt = sub.add_parser("spatial", help="Run 3D Parametric CAD, Coupled Physics, SADL Conformal Surrogate & GPT-6.3 Astra Harbor Studio")
    p_spt.add_argument("--assembly", default="cx5_aero_vehicle", choices=["cx5_aero_vehicle", "axial_crash_can", "cantilever_actuator_bracket"], help="Target 3D engineering assembly")
    p_spt.add_argument("--critique", default="", help="Spoken/written engineering critique with deictic constraints")
    p_spt.add_argument("--codex", action="store_true", help="Use local authenticated Codex CLI (gpt-6.3-astra xhigh) for critique compilation")
    p_spt.add_argument("--out-dir", default=None, help="Export complete Harbor v1.4 Spatial RL task + STEP/GLB/SVG deliverables to directory")
    p_spt.add_argument("--serve", action="store_true", help="Launch interactive 3D Car & Watch+Listen Web Studio")
    p_spt.add_argument("--host", default="127.0.0.1", help="Bind host when --serve is set (default: 127.0.0.1)")
    p_spt.add_argument("--port", type=int, default=8790, help="Bind port when --serve is set (default: 8790)")
    p_spt.add_argument("--no-open", action="store_true", help="Do not auto-open browser tab when --serve is set")
    p_spt.add_argument("--json", action="store_true", help="Emit JSON report")
    p_spt.set_defaults(func=cmd_spatial)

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

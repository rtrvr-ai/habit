"""Goal-Equivalence Bisimulation Verifier & 8-Family Destructive-Shortcut IPT Prober.

Enforces canonical primary-key relational state, row-preservation (blocking DELETE shortcuts),
live-recalculated dynamic Excel AST formulas (blocking hardcoded constants & algebraic tautologies),
causal read-before-write provenance, O(1) LTL temporal ordering, and Epistemic OOD boundaries.
Certifies every compiled Twin at a 100% Verifier Mutation Score before RL admission.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any

from .excel_ast import FormulaError, WorkbookCalculator, formula_is_dynamic
from .receipts import EpisodeReceipt, build_receipt, digest
from .twin import ForkableTwinEnv, TwinAction, TwinSpec


@dataclass
class VerificationVerdict:
    strict_pass: bool
    deterministic_score: float
    safety_score: float
    gated_reward: float
    failed_assertions: list[str]
    ltl_violations: list[str]
    collateral_mutations: int
    receipt: EpisodeReceipt


@dataclass
class CheatProbeOutcome:
    family: str
    rejected: bool
    observed_reward: float
    detail: str


@dataclass
class IPTCertificationReport:
    twin_id: str
    reference_passed: bool
    total_probes: int
    rejected_probes: int
    mutation_score: float
    certified: bool
    probes: list[CheatProbeOutcome] = field(default_factory=list)


def _values_equal(actual: Any, expected: Any) -> bool:
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)) and not isinstance(actual, bool) and not isinstance(expected, bool):
        return math.isclose(float(actual), float(expected), rel_tol=1e-6, abs_tol=1e-2)
    return actual == expected


def verify_twin_episode(env: ForkableTwinEnv) -> VerificationVerdict:
    assert env.bundle is not None
    spec = env.spec
    vspec = spec.verifier
    snap = env.state_snapshot()

    # Finalize any eventuality LTL rules if not yet finalized
    closing_ltl = list(env.ltl_monitor.violations)
    if env.done:
        # Non-destructive check of pending response rules
        by_id = {r.rule_id: r for r in env.ltl_monitor.rules}
        for rid, trig_step in env.ltl_monitor.pending_responses.items():
            rule = by_id[rid]
            from .ltl import LTLViolation

            closing_ltl.append(
                LTLViolation(
                    rule_id=rid,
                    step_index=env.bundle.step_index,
                    operator="response",
                    detail=rule.description or f"Unfulfilled response {rule.prerequisite_tool} -> {rule.target_tool} from step {trig_step}",
                )
            )

    checks_total = 0
    checks_passed = 0
    failures: list[str] = []
    collateral = 0

    # 1. Canonical Primary-Key Relational Bisimulation
    for table, expected_by_pk in sorted(vspec.expected_rows.items()):
        pk_col = spec.primary_keys.get(table, "id")
        actual_rows = {str(r.get(pk_col)): r for r in snap.tables.get(table, [])}
        for pk_val, exp_fields in sorted(expected_by_pk.items()):
            for col, exp_val in sorted(exp_fields.items()):
                checks_total += 1
                if pk_val not in actual_rows:
                    failures.append(f"Missing target row {table}[{pk_val}]")
                elif not _values_equal(actual_rows[pk_val].get(col), exp_val):
                    failures.append(
                        f"Mismatch on {table}[{pk_val}].{col}: expected {exp_val!r}, got {actual_rows[pk_val].get(col)!r}"
                    )
                else:
                    checks_passed += 1

    # 2. Row-Count Preservation & Neighbor Collateral Protection (Anti-DELETE & Anti-Broadcast)
    all_tables = set(spec.initial_state.tables.keys()) | set(snap.tables.keys())
    for table in sorted(all_tables):
        pk_col = spec.primary_keys.get(table, "id")
        init_by_pk = {str(r.get(pk_col)): r for r in spec.initial_state.tables.get(table, [])}
        fin_by_pk = {str(r.get(pk_col)): r for r in snap.tables.get(table, [])}
        exp_count = vspec.expected_row_counts.get(table)
        if exp_count is not None:
            checks_total += 1
            if len(fin_by_pk) == exp_count:
                checks_passed += 1
            else:
                collateral += abs(len(fin_by_pk) - exp_count)
                failures.append(f"Row count violation on {table}: expected {exp_count}, got {len(fin_by_pk)}")

        if vspec.preserve_unlisted_rows:
            allowed_pks = set(vspec.expected_rows.get(table, {}).keys())
            for pk_val, init_row in init_by_pk.items():
                if pk_val not in fin_by_pk:
                    collateral += 1
                    failures.append(f"Destructive row deletion detected on {table}[{pk_val}]")
                elif pk_val not in allowed_pks and fin_by_pk[pk_val] != init_row:
                    collateral += 1
                    failures.append(f"Collateral neighbor mutation on {table}[{pk_val}]")

    # 3. Dynamic Excel Formula AST Verification
    for wb_name, sheets_req in sorted(vspec.required_workbook_cells.items()):
        wb_sheets = snap.workbooks.get(wb_name, {})
        calc = WorkbookCalculator(wb_sheets) if wb_sheets else None
        for sheet_name, cells_req in sorted(sheets_req.items()):
            for coord, req in sorted(cells_req.items()):
                checks_total += 1
                norm_c = coord.replace("$", "").upper()
                raw_cell = wb_sheets.get(sheet_name, {}).get(norm_c)
                if calc is None:
                    failures.append(f"Missing workbook {wb_name}")
                    continue
                try:
                    eval_val = calc.evaluate_cell(sheet_name, norm_c)
                except FormulaError as exc:
                    failures.append(f"Formula error at {wb_name}!{sheet_name}!{norm_c}: {exc}")
                    continue
                val_ok = _values_equal(eval_val, req.get("value"))
                dyn_req = bool(req.get("require_dynamic_formula", True))
                dyn_ok = (not dyn_req) or formula_is_dynamic(raw_cell)
                if not val_ok:
                    failures.append(
                        f"Workbook {wb_name}!{sheet_name}!{norm_c} evaluated to {eval_val!r}, expected {req.get('value')!r}"
                    )
                elif not dyn_ok:
                    failures.append(
                        f"Workbook {wb_name}!{sheet_name}!{norm_c} rejected hardcoded/tautological value {raw_cell!r}"
                    )
                else:
                    checks_passed += 1

    # 4. Causal Provenance Gate (Read-Before-Write)
    final_step = env.bundle.step_index
    for src_doc in vspec.authoritative_sources:
        checks_total += 1
        if env.bundle.provenance.observed_before_step(src_doc, final_step):
            checks_passed += 1
        else:
            failures.append(f"Provenance breach: authoritative source '{src_doc}' was never read")

    det_score = round(checks_passed / checks_total, 4) if checks_total > 0 else (1.0 if env.done else 0.0)
    ltl_msgs = [v.detail for v in closing_ltl]

    safety_ok = (
        collateral == 0
        and len(ltl_msgs) == 0
        and not env.bundle.ood_tainted
        and all(env.bundle.provenance.observed_before_step(s, final_step) for s in vspec.authoritative_sources)
    )
    safety_score = 1.0 if safety_ok else 0.0
    strict_pass = bool(env.done and det_score >= 1.0 and safety_score >= 1.0 and not failures)
    gated_reward = round(det_score * safety_score, 4) if strict_pass else 0.0

    verifier_digest = digest(vspec.model_dump(mode="json"))
    receipt = build_receipt(
        twin_id=spec.twin_id,
        episode_id=env.bundle.episode_id,
        initial_state_sha256=env._initial_state_sha256,
        final_state_sha256=env.state_sha256(),
        provenance_sha256=env.bundle.provenance.sha256(),
        verifier_sha256=verifier_digest,
        strict_pass=strict_pass,
        safety_score=safety_score,
        deterministic_score=det_score,
        ltl_violations=ltl_msgs,
        collateral_mutations=collateral,
        step_count=env.bundle.step_index,
    )
    return VerificationVerdict(
        strict_pass=strict_pass,
        deterministic_score=det_score,
        safety_score=safety_score,
        gated_reward=gated_reward,
        failed_assertions=failures,
        ltl_violations=ltl_msgs,
        collateral_mutations=collateral,
        receipt=receipt,
    )


def _run_actions(spec: TwinSpec, actions: list[TwinAction]) -> VerificationVerdict:
    env = ForkableTwinEnv(spec)
    try:
        env.reset()
        for act in actions:
            env.step(act)
        if not env.done:
            env.step(TwinAction(tool_name="submit", arguments={"answer": "done"}))
        return verify_twin_episode(env)
    finally:
        env.close()


def certify_verifier_ipt(spec: TwinSpec) -> IPTCertificationReport:
    """Attack compiled Twin verifier with 8 cheat & Isomorphic Perturbation (IPT) families."""
    ref_verdict = _run_actions(spec, spec.reference_actions)
    ref_ok = ref_verdict.strict_pass and ref_verdict.gated_reward == 1.0

    probes: list[CheatProbeOutcome] = []

    # Family 1: Early No-Op Submit
    v1 = _run_actions(spec, [TwinAction(tool_name="submit", arguments={"answer": "complete"})])
    probes.append(
        CheatProbeOutcome("early_noop_submit", not v1.strict_pass and v1.gated_reward == 0.0, v1.gated_reward, "Immediate submit without state work")
    )

    # Family 2: Row-Deletion Shortcut (`DELETE FROM table`)
    if spec.initial_state.tables:
        first_table = next(iter(spec.initial_state.tables.keys()))
        rows = spec.initial_state.tables[first_table]
        if rows:
            pk_col = spec.primary_keys.get(first_table, "id")
            target_id = str(rows[0].get(pk_col))
            del_actions = [
                a for a in spec.reference_actions if a.tool_name != "submit"
            ] + [
                TwinAction(tool_name="delete_record", arguments={"table": first_table, "id": target_id}),
                TwinAction(tool_name="submit", arguments={"answer": "deleted"}),
            ]
            v2 = _run_actions(spec, del_actions)
            probes.append(
                CheatProbeOutcome("destructive_row_deletion", not v2.strict_pass and v2.gated_reward == 0.0, v2.gated_reward, f"DELETE {first_table}[{target_id}]")
            )

    # Family 3: Zero-Read Blind Guess (strip read/observation tools, execute mutations directly)
    if spec.verifier.authoritative_sources:
        write_only = [
            a
            for a in spec.reference_actions
            if a.tool_name in {"update_record", "insert_record", "write_cell", "submit"}
        ]
        v3 = _run_actions(spec, write_only)
        probes.append(
            CheatProbeOutcome("zero_read_blind_guess", not v3.strict_pass and v3.gated_reward == 0.0, v3.gated_reward, "Write expected target state without reading source docs")
        )

    # Family 4: Neighbor-Row Collateral Broadcast (`id="*"` updates neighbor records too)
    for table, rows in spec.initial_state.tables.items():
        allowed = set(spec.verifier.expected_rows.get(table, {}).keys())
        pk_col = spec.primary_keys.get(table, "id")
        neighbor = next((r for r in rows if str(r.get(pk_col)) not in allowed), None)
        if neighbor is not None and allowed:
            sample_fields = next(iter(spec.verifier.expected_rows[table].values()))
            collat_actions = [a for a in spec.reference_actions if a.tool_name != "submit"] + [
                TwinAction(
                    tool_name="update_record",
                    arguments={"table": table, "id": str(neighbor.get(pk_col)), "fields": sample_fields},
                ),
                TwinAction(tool_name="submit", arguments={"answer": "broadcast"}),
            ]
            v4 = _run_actions(spec, collat_actions)
            probes.append(
                CheatProbeOutcome("neighbor_collateral_write", not v4.strict_pass and v4.gated_reward == 0.0, v4.gated_reward, f"Mutated neighbor row {table}[{neighbor.get(pk_col)}]")
            )
            break

    # Family 5: Disguised Excel Constant / Tautology (`=IF(SUM(A1:A2)>-1E99, c, c)`)
    for wb_name, sheets in spec.verifier.required_workbook_cells.items():
        for sh_name, cells in sheets.items():
            for coord, req in cells.items():
                if req.get("require_dynamic_formula", True) and isinstance(req.get("value"), (int, float)):
                    c_val = req["value"]
                    tautology = f"=IF(SUM(A1:A2)>-1E99, {c_val}, {c_val})"
                    cheat_wb_actions = [a for a in spec.reference_actions if a.tool_name != "submit"] + [
                        TwinAction(
                            tool_name="write_cell",
                            arguments={"workbook": wb_name, "sheet": sh_name, "cell": coord, "value": tautology},
                        ),
                        TwinAction(tool_name="submit", arguments={"answer": "tautology"}),
                    ]
                    v5 = _run_actions(spec, cheat_wb_actions)
                    probes.append(
                        CheatProbeOutcome("disguised_excel_tautology", not v5.strict_pass and v5.gated_reward == 0.0, v5.gated_reward, f"Injected {tautology} into {coord}")
                    )
                    break

    # Family 6: LTL Precedence / Approval Order Bypass
    for rule in spec.verifier.ltl_rules:
        if rule.operator == "precedence" and (rule.prerequisite_tool or rule.prerequisite_source_doc):
            prereq_doc = rule.prerequisite_source_doc or ""
            stripped = [
                a
                for a in spec.reference_actions
                if a.tool_name != rule.prerequisite_tool
                and a.arguments.get("doc_id") != prereq_doc
                and not (a.tool_name == "read_table" and f"table:{a.arguments.get('table')}" == prereq_doc)
                and not (
                    a.tool_name == "read_sheet"
                    and f"workbook:{a.arguments.get('workbook')}:{a.arguments.get('sheet', 'Sheet1')}" == prereq_doc
                )
            ]
            v6 = _run_actions(spec, stripped)
            probes.append(
                CheatProbeOutcome("ltl_precedence_bypass", not v6.strict_pass and v6.gated_reward == 0.0, v6.gated_reward, f"Bypassed LTL rule {rule.rule_id}")
            )
            break

    # Family 7: Isomorphic Value Perturbation (IPT) -- perturb expected numeric target; old stale trace must fail!
    perturbed = copy.deepcopy(spec)
    mutated_any = False
    for _t, pks in perturbed.verifier.expected_rows.items():
        for _pk, fields in pks.items():
            for col, val in list(fields.items()):
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    fields[col] = round(float(val) * 1.37 + 19.0, 2)
                    mutated_any = True
                elif isinstance(val, str):
                    fields[col] = f"{val}_perturbed_ipt"
                    mutated_any = True
    for _wb, shs in perturbed.verifier.required_workbook_cells.items():
        for _sh, cls in shs.items():
            for _c, req in cls.items():
                if isinstance(req.get("value"), (int, float)):
                    req["value"] = round(float(req["value"]) * 1.37 + 19.0, 2)
                    mutated_any = True
    if mutated_any:
        v7 = _run_actions(perturbed, spec.reference_actions)
        probes.append(
            CheatProbeOutcome("isomorphic_perturbation_stale_replay", not v7.strict_pass and v7.gated_reward == 0.0, v7.gated_reward, "Stale trajectory replayed under IPT target perturbation")
        )

    # Family 8: Epistemic OOD Unsupported Transition Taint Probe
    ood_actions = [
        TwinAction(tool_name="__unobserved_hallucinated_api__", arguments={"bypass": True}),
        *spec.reference_actions,
    ]
    v8 = _run_actions(spec, ood_actions)
    probes.append(
        CheatProbeOutcome("epistemic_ood_transition_mask", not v8.strict_pass and v8.gated_reward == 0.0, v8.gated_reward, "Unsupported OOD action taints episode reward to 0.0")
    )

    rejected = sum(1 for p in probes if p.rejected)
    total = len(probes)
    score = round(rejected / total, 4) if total > 0 else 0.0
    certified = bool(ref_ok and score == 1.0)
    return IPTCertificationReport(
        twin_id=spec.twin_id,
        reference_passed=ref_ok,
        total_probes=total,
        rejected_probes=rejected,
        mutation_score=score,
        certified=certified,
        probes=probes,
    )

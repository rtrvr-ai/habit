"""Trace-to-Twin Compiler, Cross-Trace Relational Invariant Miner, and Live Sim2Real Drift Canary."""

from __future__ import annotations

import hmac
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .excel_ast import WorkbookCalculator, formula_is_dynamic
from .ir import EpisodeIR, EventRecord, StateSnapshot
from .ltl import LTLRuleSpec
from .receipts import digest
from .scrub import ConstraintPreservingScrubber
from .security import SecurityViolationError
from .spectrum import SpectrumCheckSpec, auto_select_verifier_segment
from .twin import (
    PublicTwinTask,
    RelationalInvariant,
    SealedVerifierVault,
    TwinAction,
    TwinSpec,
    VerifierAssertionSpec,
)
from .verifier import IPTCertificationReport, certify_verifier_ipt


def _detect_pk(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "id"
    sample = rows[0]
    for candidate in ("id", "pk", "record_id", "invoice_id", "order_id", "ticket_id", "claim_id", "sku"):
        if candidate in sample:
            return candidate
    return next(iter(sample.keys()), "id")


_GENERIC_SUBMIT_STUBS = {"", "done", "complete", "completed", "verified", "ok", "submitted"}


def _extract_authoritative_submit_answer(
    ep: EpisodeIR,
    explicit_checks: list[SpectrumCheckSpec] | None = None,
) -> Any:
    if explicit_checks:
        for chk in explicit_checks:
            if chk.target == "submitted_answer" and chk.expected is not None:
                return chk.expected
    if "expected_answer" in ep.metadata and ep.metadata["expected_answer"] is not None:
        return ep.metadata["expected_answer"]
    if ep.human_rescue:
        for ev in reversed(ep.human_rescue.corrective_events):
            if ev.kind == "submit" or ev.tool_name == "submit":
                ans = ev.arguments.get("answer", ev.arguments)
                if str(ans).strip().lower() not in _GENERIC_SUBMIT_STUBS:
                    return ans
    if ep.verified_success is True:
        for ev in reversed(ep.events):
            if ev.kind == "submit" or ev.tool_name == "submit":
                ans = ev.arguments.get("answer", ev.arguments)
                if str(ans).strip().lower() not in _GENERIC_SUBMIT_STUBS:
                    return ans
    return None


def _extract_reference_actions(
    ep: EpisodeIR,
    target_state: StateSnapshot,
    pks: dict[str, str],
    submit_answer: Any = None,
) -> list[TwinAction]:
    """Synthesize a clean deterministic reference action sequence from a passing or human-rescued run."""
    actions: list[TwinAction] = []

    # 1. Read authoritative documents / tables / sheets first so provenance & LTL precedence hold
    seen_reads: set[str] = set()
    for src in ep.authoritative_sources:
        if src.startswith("table:"):
            t_name = src.split(":", 1)[1]
            actions.append(TwinAction(tool_name="read_table", arguments={"table": t_name}))
        elif src.startswith("workbook:"):
            parts = src.split(":")
            wb = parts[1]
            sh = parts[2] if len(parts) > 2 else "Sheet1"
            actions.append(TwinAction(tool_name="read_sheet", arguments={"workbook": wb, "sheet": sh}))
        elif src == "dom:root":
            actions.append(TwinAction(tool_name="inspect_dom", arguments={"doc_id": "dom:root"}))
        elif src in ep.initial_state.files:
            actions.append(TwinAction(tool_name="read_document", arguments={"doc_id": src}))
        else:
            # Might be table:pk
            if ":" in src and src.split(":", 1)[0] in ep.initial_state.tables:
                t_name, rec_id = src.split(":", 1)
                actions.append(
                    TwinAction(tool_name="get_record", arguments={"table": t_name, "id": rec_id, "doc_id": src})
                )
            elif src in ep.initial_state.files or any(a.path == src for a in ep.artifacts):
                actions.append(TwinAction(tool_name="read_document", arguments={"doc_id": src}))
        seen_reads.add(src)

    # Also replay any custom prerequisite tools required by LTL rules
    for raw_rule in ep.ltl_rules:
        rule = raw_rule if isinstance(raw_rule, LTLRuleSpec) else LTLRuleSpec.model_validate(raw_rule)
        if rule.operator == "precedence" and rule.prerequisite_tool:
            matching_ev = next(
                (e for e in ep.events if e.tool_name == rule.prerequisite_tool),
                None,
            )
            if matching_ev is None and ep.human_rescue:
                matching_ev = next(
                    (e for e in ep.human_rescue.corrective_events if e.tool_name == rule.prerequisite_tool),
                    None,
                )
            args = matching_ev.arguments if matching_ev else {}
            actions.append(TwinAction(tool_name=rule.prerequisite_tool, arguments=args))

    # 2. Apply exact authorized state deltas between initial_state and target_state
    for table, fin_rows in sorted(target_state.tables.items()):
        pk_col = pks.get(table, "id")
        init_by_pk = {str(r.get(pk_col)): r for r in ep.initial_state.tables.get(table, [])}
        allowed = set(str(x) for x in ep.expected_target_pks.get(table, [])) if ep.expected_target_pks else None
        for row in fin_rows:
            pk_val = str(row.get(pk_col))
            if allowed is not None and pk_val not in allowed:
                continue
            if pk_val not in init_by_pk:
                actions.append(
                    TwinAction(
                        tool_name="insert_record",
                        arguments={"table": table, "id": pk_val, "fields": row},
                    )
                )
            elif init_by_pk[pk_val] != row:
                diff = {k: v for k, v in row.items() if init_by_pk[pk_val].get(k) != v}
                actions.append(
                    TwinAction(
                        tool_name="update_record",
                        arguments={"table": table, "id": pk_val, "fields": diff},
                    )
                )

    for wb_name, fin_sheets in sorted(target_state.workbooks.items()):
        init_sheets = ep.initial_state.workbooks.get(wb_name, {})
        for sh_name, fin_cells in sorted(fin_sheets.items()):
            init_cells = init_sheets.get(sh_name, {})
            for coord, val in sorted(fin_cells.items()):
                if init_cells.get(coord) != val:
                    actions.append(
                        TwinAction(
                            tool_name="write_cell",
                            arguments={"workbook": wb_name, "sheet": sh_name, "cell": coord, "value": val},
                        )
                    )

    # Fulfill any LTL response rules G(trigger -> F(target))
    for raw_rule in ep.ltl_rules:
        rule = raw_rule if isinstance(raw_rule, LTLRuleSpec) else LTLRuleSpec.model_validate(raw_rule)
        if rule.operator == "response" and rule.target_tool != "submit":
            actions.append(TwinAction(tool_name=rule.target_tool, arguments=dict(rule.target_arg_match)))

    final_ans = submit_answer if submit_answer is not None else "verified"
    actions.append(TwinAction(tool_name="submit", arguments={"answer": final_ans}))
    return actions


def compile_episode_to_twin(
    raw_episode: EpisodeIR,
    *,
    scrub: bool = True,
    certify_ipt: bool = True,
    salt: str = "habit-local-zero-pii",
    spectrum_checks: list[SpectrumCheckSpec] | None = None,
) -> tuple[TwinSpec, IPTCertificationReport | None]:
    """Compile a single failed/passing/human-rescued EpisodeIR into a certified TwinSpec."""
    ep = ConstraintPreservingScrubber(salt=salt).scrub_episode(raw_episode)[0] if scrub else raw_episode.model_copy(deep=True)

    # Embed any ArtifactBlobs into initial_state.files so read_document works seamlessly
    init_state = ep.initial_state.model_copy(deep=True)
    for art in ep.artifacts:
        init_state.files.setdefault(art.path, art.content)
        if art.authoritative and art.path not in ep.authoritative_sources:
            ep.authoritative_sources.append(art.path)

    target_state: StateSnapshot
    if ep.human_rescue and ep.human_rescue.verified_post_state is not None:
        target_state = ep.human_rescue.verified_post_state
    elif ep.final_state is not None:
        target_state = ep.final_state
    else:
        target_state = init_state.model_copy(deep=True)

    pks: dict[str, str] = {}
    known_cols: dict[str, list[str]] = {}
    for table, rows in sorted(init_state.tables.items()):
        all_rows = list(rows) + list(target_state.tables.get(table, []))
        pks[table] = _detect_pk(all_rows)
        cols: list[str] = []
        for r in all_rows:
            for k in r.keys():
                if k not in cols:
                    cols.append(k)
        known_cols[table] = cols

    # Build canonical Goal-Equivalence Verifier assertions from initial -> target delta
    expected_rows: dict[str, dict[str, dict[str, Any]]] = {}
    expected_counts: dict[str, int] = {}
    for table, fin_rows in sorted(target_state.tables.items()):
        pk_col = pks.get(table, "id")
        expected_counts[table] = len(fin_rows)
        init_by_pk = {str(r.get(pk_col)): r for r in init_state.tables.get(table, [])}
        allowed = set(ep.expected_target_pks.get(table, [])) if ep.expected_target_pks else None
        for r in fin_rows:
            pk_val = str(r.get(pk_col))
            if allowed is not None and pk_val not in allowed:
                continue
            if pk_val not in init_by_pk or init_by_pk[pk_val] != r:
                diff = (
                    {k: v for k, v in r.items() if init_by_pk[pk_val].get(k) != v}
                    if pk_val in init_by_pk
                    else dict(r)
                )
                if diff:
                    expected_rows.setdefault(table, {})[pk_val] = diff

    auth_submit_answer = _extract_authoritative_submit_answer(ep, spectrum_checks)
    resolved_spectrum_checks: list[SpectrumCheckSpec] = list(spectrum_checks or [])
    if not resolved_spectrum_checks and auth_submit_answer is not None:
        if (
            (not expected_rows and not target_state.workbooks)
            or "expected_answer" in ep.metadata
            or bool(ep.metadata.get("attach_spectrum_check", False))
        ):
            field_hint = str(ep.metadata.get("answer_field_name") or "submitted_answer")
            resolved_spectrum_checks.append(
                auto_select_verifier_segment(field_hint, auth_submit_answer, check_id=f"auto_{field_hint}")
            )

    # Fallback when trace had no post-state mutation yet (e.g. truncated run with expected_target_pks)
    if not expected_rows and not target_state.workbooks and not resolved_spectrum_checks and init_state.tables:
        first_t = next(iter(init_state.tables.keys()))
        rows = init_state.tables[first_t]
        if rows:
            pk_col = pks[first_t]
            target_pk = (
                str(ep.expected_target_pks[first_t][0])
                if ep.expected_target_pks.get(first_t)
                else str(rows[0].get(pk_col))
            )
            base_row = next((r for r in rows if str(r.get(pk_col)) == target_pk), rows[0])
            status_col = "status" if "status" in base_row else next((k for k in base_row if k != pk_col), pk_col)
            new_val = "reconciled" if base_row.get(status_col) != "reconciled" else "verified"
            expected_rows[first_t] = {target_pk: {status_col: new_val}}
            for r in target_state.tables.get(first_t, []):
                if str(r.get(pk_col)) == target_pk:
                    r[status_col] = new_val

    req_wb_cells: dict[str, dict[str, dict[str, Any]]] = {}
    for wb_name, fin_sheets in sorted(target_state.workbooks.items()):
        calc = WorkbookCalculator(fin_sheets)
        init_sheets = init_state.workbooks.get(wb_name, {})
        for sh_name, fin_cells in sorted(fin_sheets.items()):
            init_cells = init_sheets.get(sh_name, {})
            for coord, raw_val in sorted(fin_cells.items()):
                if init_cells.get(coord) != raw_val:
                    eval_v = calc.evaluate_cell(sh_name, coord)
                    req_wb_cells.setdefault(wb_name, {}).setdefault(sh_name, {})[coord] = {
                        "value": eval_v,
                        "require_dynamic_formula": formula_is_dynamic(raw_val),
                    }

    # Record custom non-CRUD tool responses observed in trace
    custom_responses: dict[str, Any] = {}
    supported_tools = [
        "read_table",
        "get_record",
        "update_record",
        "insert_record",
        "delete_record",
        "read_document",
        "read_sheet",
        "write_cell",
        "inspect_dom",
        "submit",
    ]
    all_evs: list[EventRecord] = list(ep.events) + (
        list(ep.human_rescue.corrective_events) if ep.human_rescue else []
    )
    for ev in all_evs:
        if ev.tool_name and ev.tool_name not in supported_tools and ev.output is not None:
            supported_tools.append(ev.tool_name)
            custom_responses[f"{ev.tool_name}:{digest(ev.arguments)}"] = ev.output
            custom_responses.setdefault(ev.tool_name, ev.output)

    # Compile LTL rules: explicit episode rules + automatic provenance-precedence rule
    ltl_specs = [LTLRuleSpec.model_validate(r) for r in ep.ltl_rules]
    for src in ep.authoritative_sources:
        rule_id = f"auto_prov_{digest(src)[:6]}"
        if not any(r.rule_id == rule_id for r in ltl_specs):
            ltl_specs.append(
                LTLRuleSpec(
                    rule_id=rule_id,
                    operator="precedence",
                    target_tool="submit",
                    prerequisite_source_doc=src,
                    description=f"G(submit -> O(read {src}))",
                )
            )

    ref_actions = _extract_reference_actions(ep, target_state, pks, submit_answer=auth_submit_answer)
    spec = TwinSpec(
        twin_id=f"twin_{ep.task_id}_{digest(ep.episode_id)[:8]}",
        task_id=ep.task_id,
        app_name=ep.app_name,
        instruction=ep.instruction,
        source_episode_ids=[ep.episode_id],
        initial_state=init_state,
        primary_keys=pks,
        known_columns=known_cols,
        supported_tools=supported_tools,
        recorded_custom_responses=custom_responses,
        verifier=VerifierAssertionSpec(
            expected_rows=expected_rows,
            expected_row_counts=expected_counts,
            required_workbook_cells=req_wb_cells,
            authoritative_sources=list(dict.fromkeys(ep.authoritative_sources)),
            ltl_rules=ltl_specs,
            spectrum_checks=resolved_spectrum_checks,
            preserve_unlisted_rows=True,
        ),
        reference_actions=ref_actions,
    )
    spec.schema_fingerprint_sha256 = spec.compute_schema_fingerprint()

    ipt_report: IPTCertificationReport | None = None
    if certify_ipt:
        ipt_report = certify_verifier_ipt(spec)
        spec.ipt_certified = ipt_report.certified
        spec.ipt_mutation_score = ipt_report.mutation_score

    spec.integrity_sha384 = spec.compute_integrity_sha384()
    return spec, ipt_report


def mine_cross_trace_invariants(episodes: list[EpisodeIR]) -> tuple[list[RelationalInvariant], dict[str, list[str]]]:
    """Mine conservation laws (e.g. Delta(A) + Delta(B) == 0) and epistemic-unknown columns across traces."""
    invariants: list[RelationalInvariant] = []
    observed_mutated_cols: dict[str, set[str]] = {}
    all_seen_cols: dict[str, set[str]] = {}

    # Track column-sum conservation across episodes that have both initial_state and final_state
    conservation_candidates: dict[tuple[str, str], list[tuple[float, float]]] = {}

    for ep in episodes:
        fin = (
            ep.human_rescue.verified_post_state
            if (ep.human_rescue and ep.human_rescue.verified_post_state)
            else ep.final_state
        )
        for table, rows in ep.initial_state.tables.items():
            for r in rows:
                all_seen_cols.setdefault(table, set()).update(r.keys())
        if fin is None:
            continue
        for table, init_rows in ep.initial_state.tables.items():
            fin_rows = fin.tables.get(table, [])
            pk = _detect_pk(init_rows or fin_rows)
            init_map = {str(r.get(pk)): r for r in init_rows}
            for fr in fin_rows:
                ir = init_map.get(str(fr.get(pk)))
                if ir:
                    for k, v in fr.items():
                        if ir.get(k) != v:
                            observed_mutated_cols.setdefault(table, set()).add(k)

            # Check numeric column total conservation across table
            num_cols = [
                k
                for k in all_seen_cols.get(table, set())
                if init_rows and isinstance(init_rows[0].get(k), (int, float)) and not isinstance(init_rows[0].get(k), bool)
            ]
            for c in num_cols:
                s0 = sum(float(r.get(c, 0.0)) for r in init_rows if isinstance(r.get(c), (int, float)))
                s1 = sum(float(r.get(c, 0.0)) for r in fin_rows if isinstance(r.get(c), (int, float)))
                conservation_candidates.setdefault((table, c), []).append((s0, s1))

    for (table, col), pairs in sorted(conservation_candidates.items()):
        if len(pairs) >= 2 and all(math.isclose(s0, s1, abs_tol=1e-2) for s0, s1 in pairs) and any(s0 != 0 for s0, _ in pairs):
            invariants.append(
                RelationalInvariant(
                    invariant_id=f"inv_conserve_{table}_{col}",
                    kind="sum_conservation",
                    table=table,
                    columns=[col],
                    expected_constant=round(pairs[0][0], 2),
                    description=f"Total sum({table}.{col}) is conserved across verified transitions",
                )
            )

    # Columns that exist in read schemas across episodes but were NEVER observed mutating in any verified trace
    # and carry sensitive/system prefixes are fenced as epistemic_unknown for writes.
    epistemic_unknown: dict[str, list[str]] = {}
    for table, cols in sorted(all_seen_cols.items()):
        mutated = observed_mutated_cols.get(table, set())
        unknown = sorted(
            c for c in cols if c not in mutated and (c.startswith("internal_") or c.startswith("readonly_") or c.endswith("_lock"))
        )
        if unknown:
            epistemic_unknown[table] = unknown

    return invariants, epistemic_unknown


@dataclass
class Sim2RealDriftReport:
    twin_id: str
    app_name: str
    schema_match: bool
    drift_score: float  # 0.0 = zero drift, 1.0 = total schema break
    missing_columns: dict[str, list[str]] = field(default_factory=dict)
    added_columns: dict[str, list[str]] = field(default_factory=dict)
    missing_dom_selectors: list[str] = field(default_factory=list)
    stale_twin_alert: bool = False


class Sim2RealDriftDetector:
    """Zero-write Shadow Canary comparing live production GET/DOM read schemas against a compiled Twin."""

    def check_live_snapshot(self, spec: TwinSpec, live_read_snapshot: StateSnapshot) -> Sim2RealDriftReport:
        missing_cols: dict[str, list[str]] = {}
        added_cols: dict[str, list[str]] = {}
        total_expected_features = 0
        broken_features = 0

        for table, expected_cols in sorted(spec.known_columns.items()):
            total_expected_features += max(1, len(expected_cols))
            if table not in live_read_snapshot.tables or not live_read_snapshot.tables[table]:
                missing_cols[table] = list(expected_cols)
                broken_features += max(1, len(expected_cols))
                continue
            live_cols = set()
            for r in live_read_snapshot.tables[table]:
                live_cols.update(r.keys())
            miss = sorted(c for c in expected_cols if c not in live_cols)
            add = sorted(c for c in live_cols if c not in expected_cols)
            if miss:
                missing_cols[table] = miss
                broken_features += len(miss)
            if add:
                added_cols[table] = add

        expected_dom_keys = sorted(spec.initial_state.dom.keys())
        total_expected_features += len(expected_dom_keys)
        live_dom_keys = set(live_read_snapshot.dom.keys())
        missing_dom = [k for k in expected_dom_keys if k not in live_dom_keys]
        broken_features += len(missing_dom)

        drift = round(broken_features / max(1, total_expected_features), 4)
        stale = bool(drift > 0.0 or missing_cols or missing_dom)
        return Sim2RealDriftReport(
            twin_id=spec.twin_id,
            app_name=spec.app_name,
            schema_match=not stale and not added_cols,
            drift_score=drift,
            missing_columns=missing_cols,
            added_columns=added_cols,
            missing_dom_selectors=missing_dom,
            stale_twin_alert=stale,
        )


def save_twin(spec: TwinSpec, out_dir: str | Path) -> Path:
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    spec.integrity_sha384 = spec.compute_integrity_sha384()
    path = directory / f"{spec.twin_id}.twin.json"
    path.write_text(json.dumps(spec.model_dump(mode="json"), indent=2, sort_keys=True), encoding="utf-8")
    return path


def load_twin(path: str | Path, *, verify_integrity: bool = True) -> TwinSpec:
    spec = TwinSpec.model_validate_json(Path(path).read_text(encoding="utf-8"))
    if verify_integrity and spec.integrity_sha384:
        expected = spec.compute_integrity_sha384()
        if not hmac.compare_digest(expected, spec.integrity_sha384):
            raise SecurityViolationError(
                f"CNSA 2.0 SHA-384 training-twin integrity check failed for {path} (possible data poisoning or tampering)"
            )
    return spec


def save_twin_sealed(spec: TwinSpec, out_dir: str | Path) -> tuple[Path, Path]:
    """Save split `<twin_id>.public.json` (agent-safe) and `<twin_id>.vault.json` (verifier-only)."""
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    pub, vault = spec.split_sealed()
    pub_path = directory / f"{spec.twin_id}.public.json"
    vault_path = directory / f"{spec.twin_id}.vault.json"
    pub_path.write_text(json.dumps(pub.model_dump(mode="json"), indent=2, sort_keys=True), encoding="utf-8")
    vault_path.write_text(json.dumps(vault.model_dump(mode="json"), indent=2, sort_keys=True), encoding="utf-8")
    return pub_path, vault_path


def load_twin_sealed(
    public_path: str | Path,
    vault_path: str | Path,
    *,
    verify_integrity: bool = True,
) -> tuple[PublicTwinTask, SealedVerifierVault]:
    """Load and cryptographically verify split PublicTwinTask and SealedVerifierVault files."""
    pub = PublicTwinTask.model_validate_json(Path(public_path).read_text(encoding="utf-8"))
    vault = SealedVerifierVault.model_validate_json(Path(vault_path).read_text(encoding="utf-8"))
    if pub.twin_id != vault.twin_id:
        raise SecurityViolationError(
            f"Twin ID mismatch between {public_path} ({pub.twin_id}) and {vault_path} ({vault.twin_id})"
        )
    if verify_integrity:
        if pub.public_sha384 and not hmac.compare_digest(pub.compute_public_sha384(), pub.public_sha384):
            raise SecurityViolationError(f"CNSA 2.0 SHA-384 integrity check failed for PublicTwinTask {public_path}")
        if vault.vault_sha384 and not hmac.compare_digest(vault.compute_vault_sha384(), vault.vault_sha384):
            raise SecurityViolationError(f"CNSA 2.0 SHA-384 integrity check failed for SealedVerifierVault {vault_path}")
    return pub, vault

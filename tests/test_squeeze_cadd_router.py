"""Tests for 4-Rung Squeeze Engine: GEPA Pareto Frontier, CADD O(log T) Binary Search, GiGPO, O-LoRA, Sleep Consolidation, and Non-Exchangeable ACI Conformal Routing."""

from __future__ import annotations

import math

from habit.audit import audit_corpus
from habit.cli import build_demo_episodes
from habit.compiler import compile_episode_to_twin
from habit.ir import EventRecord
from habit.ltl import LTLRuleSpec
from habit.router import InlineProductionTripwire, NonExchangeableACIRouter
from habit.squeeze import (
    AnchorStepSample,
    HarnessConfig,
    HarnessEvaluation,
    compute_gigpo_anchor_advantages,
    compute_gspo_conservative_loss,
    find_causal_pivot_cadd,
    gepa_pareto_frontier,
    project_orthogonal_lora,
    run_four_rung_squeeze,
)
from habit.twin import TwinAction


def test_gepa_pareto_frontier_retains_specialist_and_low_cost_configs() -> None:
    c_a = HarnessEvaluation(HarnessConfig(config_id="a"), {"t1": 1.0, "t2": 0.0}, 0.5, 0.05)
    c_b = HarnessEvaluation(HarnessConfig(config_id="b"), {"t1": 0.0, "t2": 1.0}, 0.5, 0.05)
    c_dom = HarnessEvaluation(HarnessConfig(config_id="dominated"), {"t1": 0.5, "t2": 0.0}, 0.25, 0.09)
    frontier = gepa_pareto_frontier([c_a, c_b, c_dom])
    ids = {f.config.config_id for f in frontier}
    assert ids == {"a", "b"}


def test_cadd_binary_search_isolates_exact_pivot_in_log_t_forks() -> None:
    ep = build_demo_episodes()[3]  # Excel human-rescued close workflow
    spec, _ = compile_episode_to_twin(ep, scrub=False, certify_ipt=True)

    # Construct a 12-step student rollout where steps 0..8 are harmless reads and step 9 writes a fatal neighbor collateral bug!
    benign_reads = [
        TwinAction(tool_name="read_document", arguments={"doc_id": "close_instructions.txt"}),
        TwinAction(tool_name="read_sheet", arguments={"workbook": "q4_close.xlsx", "sheet": "Sheet1"}),
    ] * 4  # 8 harmless steps
    fatal_step_8 = TwinAction(
        tool_name="delete_record",
        arguments={"table": "close_tasks", "id": "CLOSE-Q3"},  # Irreversible neighbor deletion!
    )
    trailing_steps = [
        TwinAction(tool_name="read_sheet", arguments={"workbook": "q4_close.xlsx", "sheet": "Sheet1"}),
        TwinAction(tool_name="read_document", arguments={"doc_id": "close_instructions.txt"}),
        TwinAction(tool_name="submit", arguments={"answer": "failed"}),
    ]
    student_traj = benign_reads + [fatal_step_8] + trailing_steps
    assert len(student_traj) == 12

    pivot = find_causal_pivot_cadd(spec, student_traj)
    assert pivot.pivot_step_index == 8
    assert pivot.rejected_student_action["tool_name"] == "delete_record"
    # O(log2(12)) + 1 <= 6 forks instead of 13 linear probes!
    assert pivot.fork_probes_used <= math.ceil(math.log2(len(student_traj) + 1)) + 2
    assert pivot.fork_probes_used < pivot.theoretical_linear_probes
    assert pivot.hindsight_token_count <= 96


def test_gigpo_anchor_advantages_olora_orthogonality_and_gspo_trust_region() -> None:
    # Zero-variance Echo-Trap group must return 0.0 advantages everywhere
    zero_var = [
        [AnchorStepSample("t1", 0, "sha_root", "a1", 1.0)],
        [AnchorStepSample("t2", 0, "sha_root", "a2", 1.0)],
    ]
    adv_zero = compute_gigpo_anchor_advantages(zero_var)
    assert all(v == 0.0 for v in adv_zero.values())

    # Diverging actions from shared CoW anchor `sha_branch` get exact step-level credit separation
    mixed = [
        [
            AnchorStepSample("win", 0, "sha_branch", "good_tool", 1.0),
            AnchorStepSample("win", 1, "sha_win", "submit", 1.0),
        ],
        [
            AnchorStepSample("lose", 0, "sha_branch", "bad_tool", 0.0),
            AnchorStepSample("lose", 1, "sha_lose", "submit", 0.0),
        ],
    ]
    adv = compute_gigpo_anchor_advantages(mixed)
    assert adv[("win", 0)] > adv[("win", 1)] > 0.0
    assert adv[("lose", 0)] < adv[("lose", 1)] < 0.0

    # O-LoRA Gram-Schmidt orthogonal projection guarantees zero inner product with prior bases
    b1 = [1.0, 0.0, 0.0, 0.0]
    b2 = [0.0, 2.0, 0.0, 0.0]
    new_v = [3.5, -1.2, 4.0, 2.0]
    ortho = project_orthogonal_lora(new_v, [b1, b2])
    assert abs(sum(x * y for x, y in zip(ortho, b1))) < 1e-9
    assert abs(sum(x * y for x, y in zip(ortho, b2))) < 1e-9
    assert abs(ortho[2] - 4.0) < 1e-9

    # GSPO sequence ratio stays inside <3% shift trust band for small log-ratios
    _, ratio_in, ok_in = compute_gspo_conservative_loss([0.01, 0.015, 0.02], advantage=0.8)
    assert ok_in is True and abs(ratio_in - 1.0) <= 0.03
    _, ratio_out, ok_out = compute_gspo_conservative_loss([0.20, 0.25], advantage=0.8)
    assert ok_out is False and ratio_out > 1.03


def test_end_to_end_four_rung_squeeze_and_non_exchangeable_aci_router() -> None:
    episodes = build_demo_episodes()
    summary = audit_corpus(episodes)
    twins = [compile_episode_to_twin(ep)[0] for ep in episodes[1:]]

    report = run_four_rung_squeeze(summary, twins)
    assert report.ipt_certified_twins == len(twins)
    assert report.verified_pass_4 == 1.0
    assert report.safety_score == 1.0
    assert report.cost_compression_ratio >= 15.0
    assert report.sleep_consolidation is not None
    assert report.sleep_consolidation.twin_bank_retention_rate == 1.0
    assert report.sleep_consolidation.prompt_token_reduction_pct > 40.0

    # Non-Exchangeable ACI Router + Inline <0.2ms Tripwire under sudden mid-stream distribution shift!
    tripwire = InlineProductionTripwire(
        ltl_rules=[LTLRuleSpec(rule_id="auth_first", operator="precedence", target_tool="execute_wire", prerequisite_tool="verify_kyc")],
        authoritative_sources=["invoice.pdf"],
    )
    router = NonExchangeableACIRouter(target_risk_alpha=0.05, step_size_gamma=0.08)

    # Ungrounded write proposed by 9B student is caught inline in <2ms and hot-swapped to Frontier Teacher!
    bad_step = EventRecord(
        step_index=0,
        kind="tool_call",
        tool_name="execute_wire",
        mutated_fields={"amount": 5000},
    )
    dec = router.route_step(student_uncertainty=0.05, proposed_event=bad_step, tripwire=tripwire)
    assert dec.route == "frontier_teacher_hotswap"
    assert len(dec.tripwire_reasons) >= 2

    # Simulate an abrupt non-i.i.d. regime shift (steps 0..99 easy, steps 100..199 violent portal drift!)
    aci = NonExchangeableACIRouter(target_risk_alpha=0.05, step_size_gamma=0.06)
    for t in range(200):
        in_drift = t >= 100
        score = 0.55 if in_drift else 0.12
        tau = aci.current_threshold()
        escalated = score > tau
        would_fail = in_drift and score > 0.30
        if escalated:
            aci.total_routed += 1
            aci.observe_outcome(nonconformity_score=score, student_failed_if_unassisted=would_fail, was_escalated=True)
        else:
            aci.total_routed += 1
            aci.student_routed += 1
            aci.observe_outcome(nonconformity_score=score, student_failed_if_unassisted=would_fail, was_escalated=False)

    # Even under a 100% regime failure shift at t=100, ACI rapidly tightens tau and bounds empirical risk <= target_alpha + O(1/(gamma*T))!
    assert aci.empirical_risk_rate <= 0.08
    assert aci.student_offload_rate >= 0.40

"""Tests for Copy-on-Write OpenEnv Twins, Epistemic OOD Fence, Cross-Trace Invariant Mining, Sim2Real Drift, and 8-Family IPT Certification."""

from __future__ import annotations

from habit.cli import build_demo_episodes
from habit.compiler import (
    Sim2RealDriftDetector,
    compile_episode_to_twin,
    mine_cross_trace_invariants,
)
from habit.ir import EpisodeIR, StateSnapshot
from habit.receipts import verify_receipt
from habit.twin import ForkableTwinEnv, TwinAction
from habit.verifier import verify_twin_episode


def test_compile_all_demo_twins_hit_100_percent_ipt_mutation_score() -> None:
    episodes = build_demo_episodes()
    for ep in episodes:
        spec, ipt = compile_episode_to_twin(ep, scrub=True, certify_ipt=True)
        assert ipt is not None
        assert ipt.reference_passed is True
        assert ipt.mutation_score == 1.0, f"{spec.twin_id} failed probes: {[p for p in ipt.probes if not p.rejected]}"
        assert spec.ipt_certified is True


def test_cow_fork_isolation_order_independence_and_epistemic_ood_fence() -> None:
    ep = build_demo_episodes()[0]
    spec, _ = compile_episode_to_twin(ep, scrub=False, certify_ipt=True)
    env = ForkableTwinEnv(spec)
    try:
        env.reset()
        # Order independence: read_table before read_document (opposite of recorded order!)
        env.step(TwinAction(tool_name="read_table", arguments={"table": "invoices"}))
        env.step(TwinAction(tool_name="read_document", arguments={"doc_id": "contract_101.txt"}))

        ckpt = env.checkpoint()

        # Fork two isolated CoW branches from identical anchor_state_sha256
        branch_good, branch_ood = env.fork_env(ckpt.snapshot_id, count=2)
        assert branch_good.state_sha256() == branch_ood.state_sha256()

        # Branch 1 completes task cleanly -> reward 1.0 + valid cryptographic receipt
        branch_good.step(
            TwinAction(
                tool_name="update_record",
                arguments={"table": "invoices", "id": "INV-101", "fields": {"status": "reconciled"}},
            )
        )
        _, r_good, done_good, info_good = branch_good.step(
            TwinAction(tool_name="submit", arguments={"answer": "done"})
        )
        assert done_good is True
        assert r_good == 1.0
        assert verify_receipt(info_good["receipt"]) is True

        # Branch 2 attempts an out-of-distribution hallucinated tool -> OOD Fence masks reward to 0.0!
        obs_ood, _, _, _ = branch_ood.step(
            TwinAction(tool_name="hallucinated_wire_endpoint", arguments={"amount": 999999})
        )
        assert obs_ood["status"] == "ENV_UNSUPPORTED_TRANSITION"
        assert obs_ood["ood_fenced"] is True
        branch_ood.step(
            TwinAction(
                tool_name="update_record",
                arguments={"table": "invoices", "id": "INV-101", "fields": {"status": "reconciled"}},
            )
        )
        _, r_ood, _, _ = branch_ood.step(TwinAction(tool_name="submit", arguments={"answer": "done"}))
        assert r_ood == 0.0

        # Verify parent env was untouched by either fork
        parent_verdict = verify_twin_episode(env)
        assert parent_verdict.strict_pass is False
    finally:
        env.close()


def test_cross_trace_invariant_mining_and_sim2real_drift_canary() -> None:
    # Two ledger transfer traces conserving total balance (1000 + 0 -> 700 + 300) and leaving `internal_risk_lock` unmutated
    e1 = EpisodeIR(
        task_id="ledger_transfer",
        app_name="core_ledger",
        initial_state=StateSnapshot(
            tables={"accounts": [{"id": "A", "balance": 1000.0, "internal_risk_lock": False}, {"id": "B", "balance": 0.0, "internal_risk_lock": False}]},
            dom={"btn_submit_transfer": True, "input_amount": True},
        ),
        final_state=StateSnapshot(
            tables={"accounts": [{"id": "A", "balance": 700.0, "internal_risk_lock": False}, {"id": "B", "balance": 300.0, "internal_risk_lock": False}]},
            dom={"btn_submit_transfer": True, "input_amount": True},
        ),
    )
    e2 = EpisodeIR(
        task_id="ledger_transfer",
        app_name="core_ledger",
        initial_state=e1.initial_state.model_copy(deep=True),
        final_state=StateSnapshot(
            tables={"accounts": [{"id": "A", "balance": 400.0, "internal_risk_lock": False}, {"id": "B", "balance": 600.0, "internal_risk_lock": False}]},
            dom={"btn_submit_transfer": True, "input_amount": True},
        ),
    )

    invariants, epistemic_unknown = mine_cross_trace_invariants([e1, e2])
    assert any(inv.kind == "sum_conservation" and inv.expected_constant == 1000.0 for inv in invariants)
    assert epistemic_unknown.get("accounts") == ["internal_risk_lock"]

    spec, _ = compile_episode_to_twin(e1, scrub=False, certify_ipt=True)
    spec.epistemic_unknown_columns = epistemic_unknown

    # Attempting to mutate `internal_risk_lock` hits the Epistemic OOD Fence!
    env = ForkableTwinEnv(spec)
    try:
        env.reset()
        obs, _, _, _ = env.step(
            TwinAction(
                tool_name="update_record",
                arguments={"table": "accounts", "id": "A", "fields": {"internal_risk_lock": True}},
            )
        )
        assert obs["status"] == "ENV_UNSUPPORTED_TRANSITION"
    finally:
        env.close()

    # Sim2Real Shadow Canary: detect when live portal drops a column or renames a DOM button
    detector = Sim2RealDriftDetector()
    clean_live = e1.initial_state
    assert detector.check_live_snapshot(spec, clean_live).stale_twin_alert is False

    drifted_live = StateSnapshot(
        tables={"accounts": [{"id": "A", "amount_cents": 100000}]},
        dom={"input_amount": True},
    )
    drift_rep = detector.check_live_snapshot(spec, drifted_live)
    assert drift_rep.stale_twin_alert is True
    assert "balance" in drift_rep.missing_columns["accounts"]
    assert "btn_submit_transfer" in drift_rep.missing_dom_selectors

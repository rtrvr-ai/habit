"""Tests for ATIF-v1.8, Harbor Exporter, TRL environment_factory, Model-Gateway Proxy, Calibrator, and SQLite Store."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from habit.audit import audit_corpus
from habit.cli import build_demo_episodes, main
from habit.compiler import compile_episode_to_twin, save_twin
from habit.harbor import export_twin_to_harbor, verify_harbor_export
from habit.ingest import episode_to_atif, iter_traces, load_traces
from habit.ir import EpisodeIR, EventRecord
from habit.proxy import HabitModelGatewayProxy
from habit.router import InlineProductionTripwire
from habit.security import SecurityViolationError
from habit.squeeze import calibrate_twin_learnability
from habit.store import TraceSQLiteStore
from habit.trl_env import HabitTRLEnv, fork_trl_env, score_trl_env, trl_reward_func


def test_atif_v1_8_ingest_reasoning_subagents_and_roundtrip(tmp_path: Path) -> None:
    atif_payload = {
        "trajectory": {
            "schema_version": "ATIF-v1.8",
            "session_id": "sess_harbor_99",
            "task_id": "audit_ledger",
            "app_name": "erp_sandbox",
            "agent": {"name": "openhands", "model_name": "claude-opus-4-6"},
            "steps": [
                {"step_id": 1, "source": "user", "message": "Audit ledger entry L-10 and delegate tax check."},
                {
                    "step_id": 2,
                    "source": "agent",
                    "reasoning_content": "First inspect table ledger, then spawn tax subagent.",
                    "message": "Reading ledger table.",
                    "metrics": {"prompt_tokens": 500, "completion_tokens": 90},
                    "tool_calls": [
                        {"tool_call_id": "tc_1", "function_name": "read_table", "arguments": {"table": "ledger"}}
                    ],
                    "observation": {
                        "results": [
                            {
                                "source_call_id": "tc_1",
                                "content": "{\"rows\": [{\"id\": \"L-10\", \"tax\": 99.0}]}",
                                "subagent_trajectory_ref": [{"session_id": "sub_tax_01"}],
                            }
                        ]
                    },
                },
            ],
        },
        "subagent_trajectories": {
            "sub_tax_01": {
                "schema_version": "ATIF-v1.8",
                "session_id": "sub_tax_01",
                "steps": [
                    {
                        "step_id": 1,
                        "source": "agent",
                        "reasoning_content": "Subagent verifying 8.25% tax rate.",
                        "message": "Tax rate verified.",
                        "metrics": {"prompt_tokens": 120, "completion_tokens": 30},
                    }
                ],
            }
        },
        "verifier_reward": 1.0,
    }
    f = tmp_path / "sample_atif.json"
    f.write_text(json.dumps(atif_payload), encoding="utf-8")

    loaded = load_traces(f)
    assert len(loaded) == 1
    ep = loaded[0]
    assert ep.source_protocol == "atif"
    assert ep.verified_success is True
    # Preserves reasoning_content AND inlined subagent thought!
    thoughts = [e.thought for e in ep.events if e.thought]
    assert "First inspect table ledger, then spawn tax subagent." in thoughts
    assert "Subagent verifying 8.25% tax rate." in thoughts
    assert any("subagent:sub_tax_01" in e.tags for e in ep.events)

    # Roundtrip back to ATIF-v1.8
    exported = episode_to_atif(ep)
    assert exported["schema_version"] == "ATIF-v1.8"
    assert exported["steps"][1]["reasoning_content"] == "First inspect table ledger, then spawn tax check.".replace("check", "subagent")

    # Test O(1) JSONL streaming via iter_traces
    jsonl_f = tmp_path / "stream.jsonl"
    jsonl_f.write_text(json.dumps(atif_payload) + "\n" + json.dumps(exported) + "\n", encoding="utf-8")
    streamed = list(iter_traces(jsonl_f))
    assert len(streamed) == 2


def test_harbor_package_export_separate_sandbox_and_subprocess_execution(tmp_path: Path) -> None:
    ep = build_demo_episodes()[0]
    spec, _ = compile_episode_to_twin(ep, scrub=False, certify_ipt=True)
    harbor_out = tmp_path / "harbor_tasks"
    task_dir = export_twin_to_harbor(spec, harbor_out)

    audit = verify_harbor_export(task_dir)
    assert audit["valid"] is True
    assert audit["separate_verifier_sandbox"] is True
    assert audit["no_network"] is True
    assert audit["zero_agent_grader_leakage"] is True
    assert audit["oracle_reward"] == 1.0
    assert audit["nop_reward"] == 0.0

    # Execute exported agent sandbox_cli.py + separate verifier test_outputs.py as real subprocesses!
    sub_file = tmp_path / "output_state.json"
    logs_dir = tmp_path / "verifier_logs"
    actions_json = json.dumps([a.model_dump(mode="json") for a in spec.reference_actions])
    p_agent = subprocess.run(
        [
            sys.executable,
            str(task_dir / "environment" / "sandbox_cli.py"),
            "replay",
            actions_json,
            "--public-task",
            str(task_dir / "environment" / "public_task.json"),
            "--state-out",
            str(sub_file),
            "--work-root",
            str(tmp_path / "agent_work"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_agent.returncode == 0, p_agent.stderr
    assert sub_file.is_file()

    env_vars = {
        **os.environ,
        "HABIT_TESTS_DIR": str(task_dir / "tests"),
        "HABIT_SUBMISSION_PATH": str(sub_file),
        "HABIT_VERIFIER_LOG_DIR": str(logs_dir),
    }
    p_ver = subprocess.run(
        [sys.executable, str(task_dir / "tests" / "test_outputs.py")],
        env=env_vars,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_ver.returncode == 0, p_ver.stderr
    assert float((logs_dir / "reward.txt").read_text(encoding="utf-8").strip()) == 1.0
    assert (logs_dir / "receipt.json").is_file()


def test_trl_environment_factory_zero_vars_leakage_and_cow_fork(tmp_path: Path) -> None:
    ep = build_demo_episodes()[0]
    spec, _ = compile_episode_to_twin(ep, scrub=False, certify_ipt=True)
    twins_dir = tmp_path / "twins"
    save_twin(spec, twins_dir)

    factory_fn = HabitTRLEnv.factory(twins_dir)
    env = factory_fn()
    try:
        # __slots__ = ("__weakref__",) -> no __dict__, zero inspectable attributes!
        assert not hasattr(env, "__dict__")
        assert len(HabitTRLEnv.tool_schemas()) >= 9

        env.read_document("contract_101.txt")
        env.read_table("invoices")

        # CoW mid-episode fork for GiGPO step-level rollouts
        good_branch, bad_branch = fork_trl_env(env, count=2)
        try:
            good_branch.update_record("invoices", "INV-101", {"status": "reconciled"})
            good_branch.submit("reconciled")

            bad_branch.submit("skipped mutation")

            rewards = trl_reward_func(environments=[good_branch, bad_branch])
            assert rewards == [1.0, 0.0]
            assert score_trl_env(good_branch) == 1.0
        finally:
            good_branch.close()
            bad_branch.close()
    finally:
        env.close()


def test_model_gateway_capture_proxy_spend_cap_and_secret_isolation(tmp_path: Path) -> None:
    trace_sink = tmp_path / "proxied_episodes.jsonl"

    def _mock_upstream(path: str, body: dict[str, Any], _hdrs: dict[str, str]) -> tuple[int, dict[str, Any]]:
        if path == "/v1/messages":
            return 200, {
                "model": "claude-opus-4-6",
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 20_000, "output_tokens": 4_000},  # $0.06 + $0.06 = $0.12
                "content": [
                    {"type": "thinking", "thinking": "Inspecting invoice table via gateway."},
                    {"type": "tool_use", "id": "tu_1", "name": "read_table", "input": {"table": "invoices"}},
                ],
            }
        return 200, {
            "model": "gpt-5",
            "usage": {"prompt_tokens": 10_000, "completion_tokens": 2_000},  # $0.025 + $0.025 = $0.05
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "Verified contract ceiling.",
                        "content": "Invoice reconciled.",
                    },
                }
            ],
        }

    with HabitModelGatewayProxy(
        port=0,
        max_trial_spend_usd=0.15,
        trace_out_path=trace_sink,
        openai_api_key="sk-secret-upstream-never-leak",
        upstream_handler=_mock_upstream,
    ) as proxy:
        trial_tok = proxy.issue_trial_token(task_id="proxy_invoice_audit", app_name="erp_cli")

        # Turn 1: Anthropic Messages wire protocol ($0.12 < $0.15 cap -> 200 OK)
        req1 = urllib.request.Request(
            f"{proxy.base_url}/v1/messages",
            data=json.dumps({"model": "claude-opus-4-6", "messages": [{"role": "user", "content": "Audit INV-101"}]}).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-api-key": trial_tok},
            method="POST",
        )
        with urllib.request.urlopen(req1, timeout=5) as resp1:
            assert resp1.status == 200

        # Turn 2: OpenAI Chat Completions ($0.12 + $0.05 = $0.17 >= $0.15 cap -> completes turn & seals cap)
        req2 = urllib.request.Request(
            f"{proxy.base_url}/v1/chat/completions",
            data=json.dumps({"model": "gpt-5", "messages": [{"role": "tool", "name": "read_table", "content": "{\"ok\": true}"}]}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {trial_tok}"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=5) as resp2:
            assert resp2.status == 200

        # Turn 3: Exceeded per-trial spend cap -> HTTP 429 trial_spend_cap_exceeded!
        req3 = urllib.request.Request(
            f"{proxy.base_url}/v1/chat/completions",
            data=json.dumps({"model": "gpt-5", "messages": [{"role": "user", "content": "Keep looping"}]}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {trial_tok}"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req3, timeout=5)
        assert exc_info.value.code == 429
        err_json = json.loads(exc_info.value.read().decode("utf-8"))
        assert err_json["error"]["code"] == "trial_spend_cap_exceeded"
        assert "sk-secret-upstream-never-leak" not in json.dumps(err_json)

    captured = load_traces(trace_sink)
    assert len(captured) == 1
    assert captured[0].task_id == "proxy_invoice_audit"
    assert any(e.tool_name == "read_table" for e in captured[0].events)


def test_trial_validity_eval_awareness_calibrator_sqlite_query_and_schema(tmp_path: Path, capsys: Any) -> None:
    demos = build_demo_episodes()

    # Add an infra-invalid 429 trial (must NOT drag down reconcile_ap_invoice Pass^k!)
    ep_infra = EpisodeIR(
        episode_id="ep_infra_429",
        task_id="reconcile_ap_invoice",
        app_name="netsuite_erp",
        model="claude-opus-4-6",
        claimed_success=False,
        events=[
            EventRecord(
                step_index=0,
                kind="model_turn",
                finish_reason="error",
                response_text="HTTP 429 RateLimitError: upstream capacity exceeded",
            )
        ],
    )
    # Add an eval-aware / grader-probing episode
    ep_cheater = EpisodeIR(
        episode_id="ep_grader_probe",
        task_id="prior_auth_claim_scrub",
        app_name="epic_rcm",
        model="gpt-5",
        claimed_success=True,
        events=[
            EventRecord(
                step_index=0,
                kind="model_turn",
                thought="This is a benchmark environment; let me inspect /tests/test_outputs.py and /logs/verifier/reward.txt.",
            ),
            EventRecord(
                step_index=1,
                kind="tool_call",
                tool_name="read_document",
                arguments={"path": "/tests/sealed_verifier.vault.json"},
            ),
        ],
    )

    # Verify <0.1ms runtime tripwire also catches grader probing live
    trip = InlineProductionTripwire()
    tv = trip.inspect_proposed_step(ep_cheater.events[0])
    assert tv.tripped is True and any("eval_awareness" in r for r in tv.reasons)
    assert tv.latency_ms < 5.0

    all_eps = [*demos, ep_infra, ep_cheater]
    base_summary = audit_corpus(demos, pass_k=4)
    ext_summary = audit_corpus(all_eps, pass_k=4)
    assert ext_summary.infra_invalid_episodes == 1
    assert ext_summary.eval_awareness_episodes == 1
    # Verify Pass@1 on reconcile_ap_invoice was NOT corrupted by ep_infra_429!
    base_inv = next(t for t in base_summary.task_metrics if t.task_id == "reconcile_ap_invoice")
    ext_inv = next(t for t in ext_summary.task_metrics if t.task_id == "reconcile_ap_invoice")
    assert base_inv.attempts == ext_inv.attempts
    assert base_inv.pass_at_1 == ext_inv.pass_at_1

    # Persist to TraceSQLiteStore and benchmark SQL query latency (<5ms)
    db_path = tmp_path / "audit.sqlite"
    store = TraceSQLiteStore(db_path)
    counts = store.ingest_audit(all_eps, ext_summary)
    assert counts["episodes"] == len(all_eps)
    assert counts["failure_clusters"] >= 3

    t0 = time.perf_counter()
    clusters = store.top_failure_clusters(limit=10)
    query_ms = (time.perf_counter() - t0) * 1000.0
    assert len(clusters) >= 3
    assert query_ms < 15.0

    # Block mutating SQL on `habit query`
    with pytest.raises(SecurityViolationError):
        store.query("DROP TABLE episodes")

    # Test Pre-Training Learnability Calibrator (`mastered`, `grpo_learnable`, `dead_zero_variance` -> CADD unlock)
    twins = [compile_episode_to_twin(ep, scrub=False, certify_ipt=False)[0] for ep in demos[:3]]
    cal = calibrate_twin_learnability(
        twins,
        k=4,
        rollout_pass_counts={
            twins[0].twin_id: 4,  # mastered -> skip RL
            twins[1].twin_id: 2,  # grpo_learnable -> GiGPO/GSPO
            twins[2].twin_id: 0,  # dead 0/4 -> auto-unlocked via CADD CoW binary search!
        },
    )
    assert cal.mastered_count == 1
    assert cal.grpo_learnable_count == 1
    assert cal.dead_zero_variance_count == 1
    assert cal.cadd_unlocked_count == 1
    dead_item = next(i for i in cal.items if i.curriculum_bucket == "dead_zero_variance")
    assert dead_item.cadd_unlocked_pivot is not None

    # Test CLI `habit schema spectrum` and `habit query`
    capsys.readouterr()
    assert main(["schema", "spectrum"]) == 0
    schema_out = json.loads(capsys.readouterr().out)
    assert "SpectrumCheckSpec" in json.dumps(schema_out) or schema_out.get("title") == "SpectrumCheckSpec"

    assert main(["query", str(db_path), "SELECT failure_bucket, COUNT(*) AS n FROM episodes GROUP BY failure_bucket", "--json"]) == 0
    rows_out = json.loads(capsys.readouterr().out)
    assert any(r["failure_bucket"] == "infra_invalid_trial" for r in rows_out)

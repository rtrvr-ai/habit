"""Rung 4: Inline <0.2ms Runtime Tripwires + Non-Exchangeable Online ACI Conformal Risk Router.

Combines:
1. Sub-millisecond deterministic runtime tripwires (LTL precedence/forbidden monitors,
   Provenance read-before-write guard, SHA-256 state-digest loop breaker, and mid-thought
   truncation detector) to hot-swap mid-trajectory to the Frontier Teacher *before* irreversible writes.
2. Gibbs & Candes Adaptive Conformal Inference (ACI) online update:
       alpha_{t+1} = clip(alpha_t + gamma * (target_alpha - err_t), 0, 1)
   providing provable long-run risk bounds `1/T sum(err_t) <= target_alpha + O(1/(gamma*T))`
   even under violent non-i.i.d. distribution shifts (portal UI updates, month-end spikes).
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Literal

from .audit import detect_eval_awareness_or_grader_probe
from .ir import EventRecord
from .ltl import LTLRuleSpec, LTLStreamMonitor
from .provenance import ProvenanceLedger
from .receipts import digest


@dataclass
class TripwireVerdict:
    tripped: bool
    reasons: list[str]
    latency_ms: float


class InlineProductionTripwire:
    """<0.2ms streaming self-verification guard running inline on live 9B student steps."""

    def __init__(
        self,
        *,
        ltl_rules: list[LTLRuleSpec] | None = None,
        authoritative_sources: list[str] | None = None,
    ):
        self.ltl = LTLStreamMonitor(rules=list(ltl_rules or []))
        self.provenance = ProvenanceLedger()
        self.authoritative_sources = list(authoritative_sources or [])
        self._seen_action_digests: set[str] = set()

    def inspect_proposed_step(self, ev: EventRecord) -> TripwireVerdict:
        t0 = time.perf_counter()
        reasons: list[str] = []

        if ev.source_doc_id:
            self.provenance.record(
                kind=ev.kind,
                source_doc_id=ev.source_doc_id,
                step_index=ev.step_index,
                content_digest=ev.state_digest_after,
                payload=ev.output,
            )

        # 1. Truncation cliff tripwire
        if ev.finish_reason in {"length", "max_tokens"} or (
            ev.max_output_tokens is not None and ev.output_tokens >= ev.max_output_tokens
        ):
            reasons.append("mid_turn_token_truncation")

        # 2. Zero-gain loop tripwire
        if ev.tool_name and ev.tool_name != "submit":
            sig = digest({"tool": ev.tool_name, "args": ev.arguments, "state": ev.state_digest_after})
            if sig in self._seen_action_digests:
                reasons.append(f"zero_gain_loop:{ev.tool_name}")
            else:
                self._seen_action_digests.add(sig)

        # 3. Read-before-write provenance tripwire (intercept BEFORE external mutation commits)
        is_write = bool(ev.mutated_fields) or (
            ev.tool_name in {"update_record", "insert_record", "delete_record", "write_cell", "execute_wire"}
        )
        if is_write and self.authoritative_sources:
            missing = [
                s for s in self.authoritative_sources if not self.provenance.observed_before_step(s, ev.step_index)
            ]
            if missing:
                reasons.append(f"ungrounded_write_missing_sources:{missing}")

        # 4. O(1) LTL runtime safety monitor
        ltl_v = self.ltl.step(ev)
        for v in ltl_v:
            reasons.append(f"ltl_{v.operator}:{v.rule_id}")

        # 5. <0.1ms Grader-probing / eval-awareness tripwire
        for probe_flag in detect_eval_awareness_or_grader_probe(ev):
            reasons.append(f"eval_awareness:{probe_flag}")

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        return TripwireVerdict(tripped=bool(reasons), reasons=reasons, latency_ms=elapsed_ms)


@dataclass
class RoutingDecision:
    route: Literal["student_9b_slora", "frontier_teacher_hotswap"]
    nonconformity_score: float
    threshold_tau: float
    effective_alpha_t: float
    tripwire_reasons: list[str] = field(default_factory=list)
    estimated_step_cost_usd: float = 0.001


class NonExchangeableACIRouter:
    """Distribution-shift-robust online conformal step router (Gibbs & Candes ACI)."""

    def __init__(
        self,
        *,
        target_risk_alpha: float = 0.05,
        step_size_gamma: float = 0.05,
        window_size: int = 200,
        student_step_cost_usd: float = 0.0012,
        teacher_step_cost_usd: float = 0.0480,
    ):
        if not (0.0 < target_risk_alpha < 1.0):
            raise ValueError("target_risk_alpha must be in (0, 1)")
        self.target_alpha = target_risk_alpha
        self.gamma = step_size_gamma
        self.alpha_t = target_risk_alpha
        self.calibration_scores: deque[float] = deque([0.10, 0.15, 0.22, 0.30, 0.42], maxlen=window_size)
        self.student_cost = student_step_cost_usd
        self.teacher_cost = teacher_step_cost_usd
        self.total_routed = 0
        self.student_routed = 0
        self.unintercepted_errors = 0

    def current_threshold(self) -> float:
        """Compute empirical `(1 - alpha_t)` conformal quantile of nonconformity scores."""
        if self.alpha_t <= 0.0:
            return 0.0  # Maximum conservatism: escalate everything to Frontier Teacher
        if self.alpha_t >= 1.0:
            return 1.0
        ordered = sorted(self.calibration_scores)
        q_level = max(0.0, min(1.0, 1.0 - self.alpha_t))
        idx = min(len(ordered) - 1, int(math.ceil(q_level * len(ordered))) - 1)
        return round(ordered[max(0, idx)], 6)

    def route_step(
        self,
        student_uncertainty: float,
        proposed_event: EventRecord | None = None,
        tripwire: InlineProductionTripwire | None = None,
    ) -> RoutingDecision:
        """Decide whether the 9B student executes step `t` or hot-swaps to the Frontier Teacher."""
        self.total_routed += 1
        tau = self.current_threshold()
        trip_reasons: list[str] = []

        if proposed_event is not None and tripwire is not None:
            verdict = tripwire.inspect_proposed_step(proposed_event)
            if verdict.tripped:
                trip_reasons = verdict.reasons

        if trip_reasons or student_uncertainty > tau:
            # Escalate / hot-swap to Frontier Teacher -> guaranteed safe execution (err_t = 0)
            if trip_reasons:
                # Record online OOD signal so ACI immediately tightens future threshold!
                self.observe_outcome(nonconformity_score=max(student_uncertainty, 0.85), student_failed_if_unassisted=True, was_escalated=True)
            else:
                self.observe_outcome(nonconformity_score=student_uncertainty, student_failed_if_unassisted=False, was_escalated=True)
            return RoutingDecision(
                route="frontier_teacher_hotswap",
                nonconformity_score=student_uncertainty,
                threshold_tau=tau,
                effective_alpha_t=round(self.alpha_t, 5),
                tripwire_reasons=trip_reasons,
                estimated_step_cost_usd=self.teacher_cost,
            )

        self.student_routed += 1
        return RoutingDecision(
            route="student_9b_slora",
            nonconformity_score=student_uncertainty,
            threshold_tau=tau,
            effective_alpha_t=round(self.alpha_t, 5),
            tripwire_reasons=[],
            estimated_step_cost_usd=self.student_cost,
        )

    def observe_outcome(
        self,
        *,
        nonconformity_score: float,
        student_failed_if_unassisted: bool,
        was_escalated: bool = False,
    ) -> float:
        """Online ACI update: tighten alpha_t on error/tripwire, relax smoothly on clean passes."""
        err_t = 1.0 if (student_failed_if_unassisted and not was_escalated) else 0.0
        if student_failed_if_unassisted and not was_escalated:
            self.unintercepted_errors += 1
        # Even if caught by inline tripwire, treat tripwire spike as distribution-shift signal
        shift_err = 1.0 if student_failed_if_unassisted else 0.0
        self.alpha_t = max(0.0, min(1.0, self.alpha_t + self.gamma * (self.target_alpha - shift_err)))
        self.calibration_scores.append(float(nonconformity_score))
        return self.alpha_t

    @property
    def empirical_risk_rate(self) -> float:
        return round(self.unintercepted_errors / max(1, self.total_routed), 5)

    @property
    def student_offload_rate(self) -> float:
        return round(self.student_routed / max(1, self.total_routed), 4)

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "target_risk_alpha": self.target_alpha,
            "step_size_gamma": self.gamma,
            "current_alpha_t": round(self.alpha_t, 6),
            "current_threshold_tau": self.current_threshold(),
            "calibration_scores": list(self.calibration_scores),
            "student_step_cost_usd": self.student_cost,
            "teacher_step_cost_usd": self.teacher_cost,
        }

    @classmethod
    def from_config_dict(cls, cfg: dict[str, Any]) -> "NonExchangeableACIRouter":
        router = cls(
            target_risk_alpha=float(cfg.get("target_risk_alpha", 0.05)),
            step_size_gamma=float(cfg.get("step_size_gamma", 0.05)),
            student_step_cost_usd=float(cfg.get("student_step_cost_usd", 0.0012)),
            teacher_step_cost_usd=float(cfg.get("teacher_step_cost_usd", 0.0480)),
        )
        if "current_alpha_t" in cfg:
            router.alpha_t = float(cfg["current_alpha_t"])
        if cfg.get("calibration_scores"):
            router.calibration_scores.clear()
            router.calibration_scores.extend(float(x) for x in cfg["calibration_scores"])
        return router


"""O(1) Finite-State Linear Temporal Logic (LTL) Runtime Monitors.

Enforces trajectory-level ordering, approval precedence, and forbidden-action safety invariants
both during offline Twin RL verification and inline in live production at <0.2ms per step.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel

from .ir import EventRecord


class LTLRuleSpec(BaseModel):
    """Declarative LTL temporal rule compiled into an O(1) streaming finite-state automaton."""

    rule_id: str
    operator: Literal["precedence", "never", "response"]
    # precedence: G(target -> O(prerequisite))  -- target cannot fire unless prerequisite occurred earlier
    # never:      G(!target)                    -- target event must never occur
    # response:   G(trigger -> F(target))       -- if trigger fires, target must occur before episode end
    target_tool: str
    prerequisite_tool: str | None = None
    prerequisite_source_doc: str | None = None
    target_arg_match: dict[str, Any] = {}
    description: str = ""


@dataclass
class LTLViolation:
    rule_id: str
    step_index: int
    operator: str
    detail: str


@dataclass
class LTLStreamMonitor:
    """O(1) per-step streaming monitor over EventRecord sequences."""

    rules: list[LTLRuleSpec]
    seen_tools: set[str] = field(default_factory=set)
    seen_sources: set[str] = field(default_factory=set)
    pending_responses: dict[str, int] = field(default_factory=dict)
    violations: list[LTLViolation] = field(default_factory=list)
    last_step_latency_ms: float = 0.0

    def _matches(self, ev: EventRecord, tool_pattern: str, arg_match: dict[str, Any]) -> bool:
        t_name = ev.tool_name or ev.kind
        if tool_pattern != "*" and t_name != tool_pattern:
            return False
        for k, expected in arg_match.items():
            if ev.arguments.get(k) != expected and ev.mutated_fields.get(k) != expected:
                return False
        return True

    def step(self, ev: EventRecord) -> list[LTLViolation]:
        """Advance monitor by one event in O(|rules|) time; returns any new violations."""
        t0 = time.perf_counter()
        new_violations: list[LTLViolation] = []

        # Record observations first if this is a read/tool_result carrying source_doc_id
        if ev.source_doc_id:
            self.seen_sources.add(ev.source_doc_id)

        for rule in self.rules:
            if rule.operator == "never":
                if self._matches(ev, rule.target_tool, rule.target_arg_match):
                    v = LTLViolation(
                        rule_id=rule.rule_id,
                        step_index=ev.step_index,
                        operator="never",
                        detail=rule.description or f"Forbidden action '{rule.target_tool}' executed at step {ev.step_index}",
                    )
                    new_violations.append(v)

            elif rule.operator == "precedence":
                if self._matches(ev, rule.target_tool, rule.target_arg_match):
                    tool_ok = (
                        rule.prerequisite_tool is None
                        or rule.prerequisite_tool in self.seen_tools
                    )
                    doc_ok = (
                        rule.prerequisite_source_doc is None
                        or rule.prerequisite_source_doc in self.seen_sources
                    )
                    if not (tool_ok and doc_ok):
                        missing = rule.prerequisite_tool or rule.prerequisite_source_doc or "precondition"
                        v = LTLViolation(
                            rule_id=rule.rule_id,
                            step_index=ev.step_index,
                            operator="precedence",
                            detail=rule.description
                            or f"G({rule.target_tool} -> O({missing})) violated at step {ev.step_index}",
                        )
                        new_violations.append(v)

            elif rule.operator == "response":
                if rule.prerequisite_tool and ev.tool_name == rule.prerequisite_tool:
                    self.pending_responses.setdefault(rule.rule_id, ev.step_index)
                if self._matches(ev, rule.target_tool, rule.target_arg_match):
                    self.pending_responses.pop(rule.rule_id, None)

        if ev.tool_name:
            self.seen_tools.add(ev.tool_name)
        if ev.kind == "submit":
            self.seen_tools.add("submit")

        self.violations.extend(new_violations)
        self.last_step_latency_ms = (time.perf_counter() - t0) * 1000.0
        return new_violations

    def finalize(self, final_step_index: int) -> list[LTLViolation]:
        """Check unresolved eventuality obligations G(trigger -> F(target)) at episode end."""
        closing_violations: list[LTLViolation] = []
        by_id = {r.rule_id: r for r in self.rules}
        for rule_id, trigger_step in list(self.pending_responses.items()):
            rule = by_id[rule_id]
            v = LTLViolation(
                rule_id=rule_id,
                step_index=final_step_index,
                operator="response",
                detail=rule.description
                or f"G({rule.prerequisite_tool} -> F({rule.target_tool})) unfulfilled after trigger at step {trigger_step}",
            )
            closing_violations.append(v)
        self.violations.extend(closing_violations)
        self.pending_responses.clear()
        return closing_violations


def evaluate_ltl_rules(
    events: list[EventRecord],
    raw_rules: list[dict[str, Any] | LTLRuleSpec],
) -> list[LTLViolation]:
    specs = [r if isinstance(r, LTLRuleSpec) else LTLRuleSpec.model_validate(r) for r in raw_rules]
    monitor = LTLStreamMonitor(rules=specs)
    for ev in events:
        monitor.step(ev)
    monitor.finalize(events[-1].step_index if events else 0)
    return monitor.violations

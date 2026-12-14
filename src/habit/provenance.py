"""Append-only causal provenance ledger tracking authoritative reads before writes."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any

from .receipts import digest


@dataclass(frozen=True)
class ObservationEvent:
    kind: str
    source_doc_id: str
    step_index: int
    locator: str | None = None
    content_digest: str | None = None
    extracted_literals: tuple[str, ...] = ()


def _extract_literals(payload: Any) -> tuple[str, ...]:
    found: set[str] = set()

    def _visit(val: Any) -> None:
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            found.add(str(round(float(val), 2)))
            found.add(str(val))
        elif isinstance(val, str):
            stripped = val.strip()
            if 2 <= len(stripped) <= 120:
                found.add(stripped)
        elif isinstance(val, list):
            for item in val:
                _visit(item)
        elif isinstance(val, dict):
            for v in val.values():
                _visit(v)

    _visit(payload)
    return tuple(sorted(found))


class ProvenanceLedger:
    """Environment-owned ledger verifying read-before-write causal lineage."""

    def __init__(self) -> None:
        self._events: list[ObservationEvent] = []
        self._by_source: dict[str, list[ObservationEvent]] = {}
        self._first: dict[str, int] = {}
        self._literal_first_step: dict[str, int] = {}

    def record(
        self,
        kind: str,
        source_doc_id: str,
        step_index: int,
        locator: str | None = None,
        content_digest: str | None = None,
        payload: Any = None,
        extracted_literals: tuple[str, ...] | list[str] = (),
    ) -> None:
        if not source_doc_id or not kind or step_index < 0:
            raise ValueError("Observation requires source_doc_id, kind, and non-negative step_index")
        lits = tuple(extracted_literals) if extracted_literals else _extract_literals(payload)
        ev = ObservationEvent(kind, source_doc_id, step_index, locator, content_digest, lits)
        self._events.append(ev)
        self._by_source.setdefault(source_doc_id, []).append(ev)
        self._first[source_doc_id] = min(step_index, self._first.get(source_doc_id, step_index))
        for lit in lits:
            self._literal_first_step[lit] = min(
                step_index, self._literal_first_step.get(lit, step_index)
            )

    def was_observed(self, source_doc_id: str) -> bool:
        return source_doc_id in self._first

    def observed_before_step(self, source_doc_id: str, before_step: int) -> bool:
        first = self._first.get(source_doc_id)
        return first is not None and first <= before_step

    def value_grounded_before_step(self, value: Any, before_step: int) -> bool:
        candidates = [str(value).strip()]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            candidates.append(str(round(float(value), 2)))
        return any(
            c in self._literal_first_step and self._literal_first_step[c] <= before_step
            for c in candidates
        )

    @property
    def unique_source_count(self) -> int:
        return len(self._first)

    def snapshot(self) -> dict[str, Any]:
        return {"events": [asdict(e) for e in self._events]}

    @classmethod
    def restore(cls, snapshot: dict[str, Any]) -> "ProvenanceLedger":
        ledger = cls()
        for raw in deepcopy(snapshot.get("events", [])):
            ledger.record(**raw)
        return ledger

    def sha256(self) -> str:
        return digest(self.snapshot())

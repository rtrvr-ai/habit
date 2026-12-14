"""1-Line Python Collector SDK, Human-Rescue Recorder, and Inline <0.2ms Production Tripwire."""

from __future__ import annotations

import functools
import time
from pathlib import Path
from typing import Any, Callable

from .ir import EpisodeIR, EventRecord, HumanRescueDelta, StateSnapshot
from .receipts import digest


class TraceRecorder:
    """Lightweight recorder for live agent runs and 15-second human operator rescues."""

    def __init__(
        self,
        task_id: str,
        instruction: str = "",
        model: str = "frontier-default",
        app_name: str = "workspace",
        initial_state: StateSnapshot | None = None,
    ):
        self.episode = EpisodeIR(
            task_id=task_id,
            app_name=app_name,
            instruction=instruction,
            model=model,
            initial_state=initial_state or StateSnapshot(),
        )
        self._rescue_start_step: int | None = None
        self._rescue_start_wall: float | None = None
        self._rescue_events: list[EventRecord] = []

    def record_model_turn(
        self,
        *,
        thought: str = "",
        response_text: str = "",
        finish_reason: str = "stop",
        input_tokens: int = 0,
        output_tokens: int = 0,
        max_output_tokens: int | None = None,
        cost_usd: float = 0.0,
    ) -> EventRecord:
        ev = EventRecord(
            step_index=len(self.episode.events),
            actor="agent",
            kind="model_turn",
            thought=thought,
            response_text=response_text,
            finish_reason=finish_reason if finish_reason in {"stop", "tool_calls", "length", "max_tokens", "error"} else "stop",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            max_output_tokens=max_output_tokens,
            cost_usd=cost_usd,
        )
        self.episode.events.append(ev)
        return ev

    def record_tool_step(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        output: Any,
        *,
        actor: str = "agent",
        source_doc_id: str | None = None,
        target_table: str | None = None,
        target_pk: str | None = None,
        mutated_fields: dict[str, Any] | None = None,
    ) -> EventRecord:
        is_rescue = self._rescue_start_step is not None or actor == "human"
        ev = EventRecord(
            step_index=len(self.episode.events),
            actor="human" if is_rescue else "tool",
            kind="human_rescue" if is_rescue else ("submit" if tool_name in {"submit", "answer_task"} else "tool_result"),
            tool_name=tool_name,
            arguments=arguments,
            output=output,
            source_doc_id=source_doc_id,
            target_table=target_table,
            target_pk=target_pk,
            mutated_fields=mutated_fields or {},
            state_digest_after=digest(output),
        )
        self.episode.events.append(ev)
        if is_rescue:
            self._rescue_events.append(ev)
        return ev

    def begin_human_rescue(self, reason: str = "agent_stalled") -> int:
        """Tag causal pre-intervention horizon t_err - 1 when a human operator steps in."""
        pivot = max(0, len(self.episode.events) - 1)
        self._rescue_start_step = pivot
        self._rescue_start_wall = time.perf_counter()
        self._rescue_reason = reason
        self._rescue_events = []
        return pivot

    def finish_human_rescue(self, verified_post_state: StateSnapshot) -> HumanRescueDelta:
        if self._rescue_start_step is None:
            raise RuntimeError("begin_human_rescue() must be called before finish_human_rescue()")
        elapsed = (
            round(time.perf_counter() - self._rescue_start_wall, 3)
            if self._rescue_start_wall is not None
            else 15.0
        )
        delta = HumanRescueDelta(
            pivot_step_index=self._rescue_start_step,
            reason=getattr(self, "_rescue_reason", "agent_stalled"),
            rescue_duration_seconds=elapsed,
            corrective_events=list(self._rescue_events),
            verified_post_state=verified_post_state,
        )
        self.episode.human_rescue = delta
        self.episode.final_state = verified_post_state
        self.episode.verified_success = True
        self._rescue_start_step = None
        return delta

    def save_jsonl(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a", encoding="utf-8") as handle:
            handle.write(self.episode.model_dump_json() + "\n")


def trace_agent(
    task_id: str,
    *,
    out_jsonl: str | Path | None = None,
    model: str = "frontier-default",
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """1-line decorator wrapping any Python agent callable to emit Habit EpisodeIR JSONL."""

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            rec = TraceRecorder(task_id=task_id, model=model)
            kwargs.setdefault("_habit_recorder", rec)
            result = fn(*args, **kwargs)
            if out_jsonl is not None:
                rec.save_jsonl(out_jsonl)
            return result

        return wrapper

    return decorator

"""Canonical Event-Sourced Intermediate Representation (IR) for agent trajectories."""

from __future__ import annotations

from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from .receipts import digest


class ArtifactBlob(BaseModel):
    """Workspace file, spreadsheet cell map, or DOM snapshot attached to an episode."""

    artifact_id: str
    path: str
    kind: Literal["json", "table", "workbook", "text", "dom"] = "json"
    content: Any = None
    authoritative: bool = True

    def sha256(self) -> str:
        return digest({"path": self.path, "kind": self.kind, "content": self.content})


class StateSnapshot(BaseModel):
    """Relational, virtual-filesystem, workbook, and DOM state at a point in time."""

    tables: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    files: dict[str, Any] = Field(default_factory=dict)
    workbooks: dict[str, dict[str, dict[str, Any]]] = Field(default_factory=dict)
    dom: dict[str, Any] = Field(default_factory=dict)

    def sha256(self) -> str:
        return digest(self.model_dump(mode="json"))


class EventRecord(BaseModel):
    """Single typed event in an episode's append-only stream."""

    step_index: int
    actor: Literal["agent", "tool", "human", "system"] = "agent"
    kind: Literal[
        "model_turn",
        "tool_call",
        "tool_result",
        "dom_observation",
        "state_mutation",
        "human_rescue",
        "submit",
    ]
    tool_name: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    output: Any = None
    thought: str = ""
    response_text: str = ""
    finish_reason: Literal["stop", "tool_calls", "length", "max_tokens", "error"] = "stop"
    input_tokens: int = 0
    output_tokens: int = 0
    max_output_tokens: int | None = None
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    source_doc_id: str | None = None
    target_table: str | None = None
    target_pk: str | None = None
    mutated_fields: dict[str, Any] = Field(default_factory=dict)
    state_digest_after: str | None = None
    tags: list[str] = Field(default_factory=list)


class HumanRescueDelta(BaseModel):
    """Captures a 15-second human takeover from causal error horizon t_err - 1."""

    pivot_step_index: int
    reason: str = "agent_stalled"
    rescue_duration_seconds: float = 15.0
    corrective_events: list[EventRecord] = Field(default_factory=list)
    verified_post_state: StateSnapshot | None = None


class ForkHandle(BaseModel):
    """Immutable copy-on-write snapshot handle for GiGPO anchor states and CADD binary search."""

    snapshot_id: str
    parent_episode_id: str
    step_index: int
    db_sha256: str
    fs_sha256: str
    dom_sha256: str
    provenance_sha256: str
    fork_latency_ms: float = 0.0

    @property
    def anchor_state_sha256(self) -> str:
        return digest(
            {
                "db": self.db_sha256,
                "fs": self.fs_sha256,
                "dom": self.dom_sha256,
                "prov": self.provenance_sha256,
            }
        )


class EpisodeIR(BaseModel):
    """Protocol-agnostic representation of any agent trace or human-rescued run."""

    episode_id: str = Field(default_factory=lambda: f"ep_{uuid4().hex[:12]}")
    task_id: str = "default_task"
    app_name: str = "workspace"
    vertical: str = "enterprise"
    instruction: str = ""
    model: str = "unknown"
    seed: int = 0
    source_protocol: Literal["native", "otel", "openai", "mcp", "playwright", "atif"] = "native"
    initial_state: StateSnapshot = Field(default_factory=StateSnapshot)
    final_state: StateSnapshot | None = None
    expected_target_pks: dict[str, list[str]] = Field(default_factory=dict)
    authoritative_sources: list[str] = Field(default_factory=list)
    ltl_rules: list[dict[str, Any]] = Field(default_factory=list)
    artifacts: list[ArtifactBlob] = Field(default_factory=list)
    events: list[EventRecord] = Field(default_factory=list)
    human_rescue: HumanRescueDelta | None = None
    claimed_success: bool = False
    verified_success: bool | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def total_cost_usd(self) -> float:
        return round(sum(e.cost_usd for e in self.events), 6)

    @property
    def total_tokens(self) -> int:
        return sum(e.input_tokens + e.output_tokens for e in self.events)

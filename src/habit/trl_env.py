"""Hugging Face `TRL` `GRPOTrainer(environment_factory=...)` Adapter with Sealed Vault Isolation.

Provides `HabitTRLEnv`, whose public typed methods (`read_table`, `get_record`, `update_record`,
`insert_record`, `delete_record`, `read_document`, `read_sheet`, `write_cell`, `inspect_dom`,
`submit`) become callable tool schemas directly inside Hugging Face `TRL` / `OpenEnv` rollouts.

Security & Anti-Hacking Guarantee:
- Neither `SealedVerifierVault` nor `AgentTwinHandle` is stored on `self.__dict__`; both live in
  module-private `WeakKeyDictionary` registries so `vars(env)` exposes zero grading targets.
- Mid-episode calls return observations only (single-graded-submit rule); rewards are computed
  externally after rollout termination via `score_trl_env(env)` or `trl_reward_func(...)`.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Callable
from weakref import WeakKeyDictionary

from .compiler import load_twin, load_twin_sealed
from .twin import AgentTwinHandle, PublicTwinTask, SealedVerifierVault, TwinAction, TwinSpec
from .verifier import VerificationVerdict, verify_sealed_episode

_HANDLE_REGISTRY: WeakKeyDictionary["HabitTRLEnv", AgentTwinHandle] = WeakKeyDictionary()
_SEALED_VAULT_REGISTRY: WeakKeyDictionary["HabitTRLEnv", SealedVerifierVault] = WeakKeyDictionary()
_PUBLIC_TASK_REGISTRY: WeakKeyDictionary["HabitTRLEnv", PublicTwinTask] = WeakKeyDictionary()


def _load_pair(item: TwinSpec | tuple[PublicTwinTask, SealedVerifierVault] | str | Path) -> tuple[PublicTwinTask, SealedVerifierVault]:
    if isinstance(item, TwinSpec):
        return item.split_sealed()
    if isinstance(item, tuple) and len(item) == 2:
        return item
    p = Path(item)
    if p.name.endswith(".public.json"):
        vault_p = p.with_name(p.name.replace(".public.json", ".vault.json"))
        return load_twin_sealed(p, vault_p)
    return load_twin(p).split_sealed()


class HabitTRLEnv:
    """Drop-in OpenEnv / Hugging Face TRL `environment_factory` environment class."""

    __slots__ = ("__weakref__",)

    def __init__(
        self,
        public_task: PublicTwinTask,
        sealed_vault: SealedVerifierVault,
        *,
        work_root: str | Path | None = None,
    ) -> None:
        handle = AgentTwinHandle(public_task, work_root=work_root)
        _PUBLIC_TASK_REGISTRY[self] = public_task
        _SEALED_VAULT_REGISTRY[self] = sealed_vault
        _HANDLE_REGISTRY[self] = handle

    @classmethod
    def from_twin(
        cls,
        spec_or_path: TwinSpec | tuple[PublicTwinTask, SealedVerifierVault] | str | Path,
        *,
        work_root: str | Path | None = None,
    ) -> "HabitTRLEnv":
        pub, vault = _load_pair(spec_or_path)
        return cls(pub, vault, work_root=work_root)

    @classmethod
    def factory(
        cls,
        specs_or_dir: TwinSpec | list[TwinSpec] | str | Path,
        *,
        seed: int = 0,
    ) -> Callable[[], "HabitTRLEnv"]:
        """Build a `GRPOTrainer(environment_factory=...)` callable over one twin or a twin directory."""
        pairs: list[tuple[PublicTwinTask, SealedVerifierVault]] = []
        if isinstance(specs_or_dir, TwinSpec):
            pairs.append(specs_or_dir.split_sealed())
        elif isinstance(specs_or_dir, list):
            for sp in specs_or_dir:
                pairs.append(_load_pair(sp))
        else:
            p = Path(specs_or_dir)
            if p.is_dir():
                twin_files = sorted(p.glob("*.twin.json"))
                if twin_files:
                    pairs.extend(_load_pair(tf) for tf in twin_files)
                else:
                    for pub_f in sorted(p.glob("*.public.json")):
                        pairs.append(_load_pair(pub_f))
            else:
                pairs.append(_load_pair(p))
        if not pairs:
            raise ValueError(f"No compiled Habit twins found in {specs_or_dir!r}")

        rng = random.Random(seed)
        cursor = 0

        def _make_env() -> HabitTRLEnv:
            nonlocal cursor
            if len(pairs) == 1:
                pub, vault = pairs[0]
            else:
                pub, vault = pairs[cursor % len(pairs)]
                cursor += 1
                if cursor % len(pairs) == 0:
                    rng.shuffle(pairs)
            env = cls(pub, vault)
            env.reset()
            return env

        return _make_env

    def reset(self, **kwargs: Any) -> str:
        """Reset workspace to initial twin snapshot and return task context JSON."""
        obs = _HANDLE_REGISTRY[self].reset()
        return json.dumps(obs, sort_keys=True)

    def close(self) -> None:
        """Release temporary CoW SQLite and VFS workspace files."""
        handle = _HANDLE_REGISTRY.get(self)
        if handle is not None:
            handle.close()

    def read_table(self, table: str) -> str:
        """Read all rows from a workspace SQLite table by name."""
        obs, _, _, _ = _HANDLE_REGISTRY[self].step(TwinAction(tool_name="read_table", arguments={"table": table}))
        return json.dumps(obs, sort_keys=True)

    def get_record(self, table: str, id: str) -> str:
        """Fetch a single primary-key record from a workspace table."""
        obs, _, _, _ = _HANDLE_REGISTRY[self].step(
            TwinAction(tool_name="get_record", arguments={"table": table, "id": id})
        )
        return json.dumps(obs, sort_keys=True)

    def update_record(self, table: str, id: str, fields: dict[str, Any]) -> str:
        """Update specific column fields on an existing record by primary key."""
        obs, _, _, _ = _HANDLE_REGISTRY[self].step(
            TwinAction(tool_name="update_record", arguments={"table": table, "id": id, "fields": fields})
        )
        return json.dumps(obs, sort_keys=True)

    def insert_record(self, table: str, id: str, fields: dict[str, Any]) -> str:
        """Insert a new record with primary key `id` and column `fields` into `table`."""
        obs, _, _, _ = _HANDLE_REGISTRY[self].step(
            TwinAction(tool_name="insert_record", arguments={"table": table, "id": id, "fields": fields})
        )
        return json.dumps(obs, sort_keys=True)

    def delete_record(self, table: str, id: str) -> str:
        """Delete a record by primary key `id` from `table`."""
        obs, _, _, _ = _HANDLE_REGISTRY[self].step(
            TwinAction(tool_name="delete_record", arguments={"table": table, "id": id})
        )
        return json.dumps(obs, sort_keys=True)

    def read_document(self, doc_id: str) -> str:
        """Read an authoritative document or artifact from the workspace virtual filesystem."""
        obs, _, _, _ = _HANDLE_REGISTRY[self].step(
            TwinAction(tool_name="read_document", arguments={"doc_id": doc_id})
        )
        return json.dumps(obs, sort_keys=True)

    def read_sheet(self, workbook: str, sheet: str = "Sheet1") -> str:
        """Read formulas and live-evaluated cell values from a spreadsheet workbook tab."""
        obs, _, _, _ = _HANDLE_REGISTRY[self].step(
            TwinAction(tool_name="read_sheet", arguments={"workbook": workbook, "sheet": sheet})
        )
        return json.dumps(obs, sort_keys=True)

    def write_cell(self, workbook: str, sheet: str, cell: str, value: Any) -> str:
        """Write a formula (e.g. `=SUM(B2:B5)`) or scalar value to a spreadsheet cell."""
        obs, _, _, _ = _HANDLE_REGISTRY[self].step(
            TwinAction(
                tool_name="write_cell",
                arguments={"workbook": workbook, "sheet": sheet, "cell": cell, "value": value},
            )
        )
        return json.dumps(obs, sort_keys=True)

    def inspect_dom(self, doc_id: str = "dom:root") -> str:
        """Inspect the active browser DOM snapshot in the workspace."""
        obs, _, _, _ = _HANDLE_REGISTRY[self].step(
            TwinAction(tool_name="inspect_dom", arguments={"doc_id": doc_id})
        )
        return json.dumps(obs, sort_keys=True)

    def call_custom_tool(self, tool_name: str, arguments: dict[str, Any] | None = None) -> str:
        """Invoke a recorded domain-specific custom tool observed during trace compilation."""
        obs, _, _, _ = _HANDLE_REGISTRY[self].step(
            TwinAction(tool_name=tool_name, arguments=dict(arguments or {}))
        )
        return json.dumps(obs, sort_keys=True)

    def submit(self, answer: Any = "verified") -> str:
        """Submit final task answer and seal the episode for external grading."""
        obs, _, _, _ = _HANDLE_REGISTRY[self].step(
            TwinAction(tool_name="submit", arguments={"answer": answer})
        )
        return json.dumps(obs, sort_keys=True)

    @staticmethod
    def tool_schemas() -> list[dict[str, Any]]:
        """OpenAI / Hugging Face TRL JSON function-calling tool schemas for `HabitTRLEnv`."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "read_table",
                    "description": "Read all rows from a workspace SQLite table by name.",
                    "parameters": {
                        "type": "object",
                        "properties": {"table": {"type": "string"}},
                        "required": ["table"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_record",
                    "description": "Fetch a single primary-key record from a workspace table.",
                    "parameters": {
                        "type": "object",
                        "properties": {"table": {"type": "string"}, "id": {"type": "string"}},
                        "required": ["table", "id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "update_record",
                    "description": "Update specific column fields on an existing record by primary key.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "table": {"type": "string"},
                            "id": {"type": "string"},
                            "fields": {"type": "object"},
                        },
                        "required": ["table", "id", "fields"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "insert_record",
                    "description": "Insert a new record with primary key id and column fields into table.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "table": {"type": "string"},
                            "id": {"type": "string"},
                            "fields": {"type": "object"},
                        },
                        "required": ["table", "id", "fields"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_document",
                    "description": "Read an authoritative document or artifact from the workspace VFS.",
                    "parameters": {
                        "type": "object",
                        "properties": {"doc_id": {"type": "string"}},
                        "required": ["doc_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_sheet",
                    "description": "Read formulas and live-evaluated cell values from a spreadsheet workbook tab.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "workbook": {"type": "string"},
                            "sheet": {"type": "string", "default": "Sheet1"},
                        },
                        "required": ["workbook"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "write_cell",
                    "description": "Write a formula or scalar value to a spreadsheet cell.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "workbook": {"type": "string"},
                            "sheet": {"type": "string"},
                            "cell": {"type": "string"},
                            "value": {},
                        },
                        "required": ["workbook", "sheet", "cell", "value"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "inspect_dom",
                    "description": "Inspect the active browser DOM snapshot in the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {"doc_id": {"type": "string", "default": "dom:root"}},
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "submit",
                    "description": "Submit final task answer and seal the episode for external grading.",
                    "parameters": {
                        "type": "object",
                        "properties": {"answer": {}},
                        "required": ["answer"],
                    },
                },
            },
        ]


def evaluate_trl_env(
    env: HabitTRLEnv,
    *,
    embedding_fn: Any = None,
    judge_fn: Any = None,
) -> VerificationVerdict:
    """Verify a completed `HabitTRLEnv` rollout against its external `SealedVerifierVault`."""
    pub = _PUBLIC_TASK_REGISTRY[env]
    vault = _SEALED_VAULT_REGISTRY[env]
    handle = _HANDLE_REGISTRY[env]
    return verify_sealed_episode(pub, vault, handle, embedding_fn=embedding_fn, judge_fn=judge_fn)


def score_trl_env(env: HabitTRLEnv) -> float:
    """Return the gated scalar RL reward `[0.0, 1.0]` for a `HabitTRLEnv` rollout."""
    return evaluate_trl_env(env).gated_reward


def fork_trl_env(env: HabitTRLEnv, count: int = 4) -> list[HabitTRLEnv]:
    """Fork `count` Copy-on-Write sibling `HabitTRLEnv` instances from `env`'s current step for GiGPO."""
    pub = _PUBLIC_TASK_REGISTRY[env]
    vault = _SEALED_VAULT_REGISTRY[env]
    handle = _HANDLE_REGISTRY[env]
    ckpt = handle.checkpoint()
    forked_handles = handle.fork_handle(ckpt.snapshot_id, count=count)
    out: list[HabitTRLEnv] = []
    for fh in forked_handles:
        child = object.__new__(HabitTRLEnv)
        _PUBLIC_TASK_REGISTRY[child] = pub
        _SEALED_VAULT_REGISTRY[child] = vault
        _HANDLE_REGISTRY[child] = fh
        out.append(child)
    return out


def trl_reward_func(
    completions: list[Any] | None = None,
    environments: list[HabitTRLEnv] | None = None,
    **kwargs: Any,
) -> list[float]:
    """Plug-and-play `reward_funcs=[trl_reward_func]` callback for Hugging Face `TRL` `GRPOTrainer`."""
    envs = environments or kwargs.get("envs") or []
    if envs:
        return [score_trl_env(e) for e in envs]
    n = len(completions) if completions is not None else 0
    return [0.0] * n

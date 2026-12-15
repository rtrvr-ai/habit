"""3-Tier Hybrid Relational/AST Forkable OpenEnv Twin Runtime with Epistemic OOD Fencing.

Executes tool calls against a real embedded SQLite database, Virtual Filesystem, and live
`WorkbookCalculator` spreadsheet AST engine, while enforcing an Epistemic Out-of-Distribution
Boundary Fence (`ENV_UNSUPPORTED_TRANSITION`) on unobserved or under-determined state transitions.
"""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from .cow import CoWStore, LiveWorkspaceBundle
from .excel_ast import FormulaError, WorkbookCalculator
from .ir import EventRecord, ForkHandle, StateSnapshot
from .ltl import LTLRuleSpec, LTLStreamMonitor
from .provenance import ProvenanceLedger
from .receipts import EpisodeReceipt, digest, digest_sha384, hash_directory, hash_file
from .security import SecurityViolationError, open_hardened_sqlite, resolve_confined_path
from .spectrum import SpectrumCheckSpec

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")


def _safe_sql_ident(name: str) -> str:
    if not _IDENT_RE.match(name):
        raise ValueError(f"Unsafe SQL identifier: {name!r}")
    return name


class RelationalInvariant(BaseModel):
    """Cross-trace mined conservation law or read-before-write precondition."""

    invariant_id: str
    kind: str  # "sum_conservation" | "read_before_write" | "non_negative"
    table: str
    columns: list[str] = Field(default_factory=list)
    required_source_doc: str | None = None
    expected_constant: float | None = None
    description: str = ""


class VerifierAssertionSpec(BaseModel):
    """Canonical goal-equivalence post-conditions and anti-cheat constraints."""

    expected_rows: dict[str, dict[str, dict[str, Any]]] = Field(default_factory=dict)
    # {table: {pk_str: {col: expected_val}}}
    expected_row_counts: dict[str, int] = Field(default_factory=dict)
    required_workbook_cells: dict[str, dict[str, dict[str, Any]]] = Field(default_factory=dict)
    # {workbook_name: {sheet_name: {coord: {"value": float, "require_dynamic_formula": True}}}}
    authoritative_sources: list[str] = Field(default_factory=list)
    ltl_rules: list[LTLRuleSpec] = Field(default_factory=list)
    spectrum_checks: list[SpectrumCheckSpec] = Field(default_factory=list)
    preserve_unlisted_rows: bool = True


class TwinAction(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class TwinSpec(BaseModel):
    """Git-native JSON specification (`*.twin.json`) for a stateful zero-judge OpenEnv twin."""

    twin_id: str = Field(default_factory=lambda: f"twin_{uuid4().hex[:10]}")
    task_id: str
    app_name: str = "workspace"
    instruction: str = ""
    source_episode_ids: list[str] = Field(default_factory=list)
    initial_state: StateSnapshot = Field(default_factory=StateSnapshot)
    primary_keys: dict[str, str] = Field(default_factory=dict)
    known_columns: dict[str, list[str]] = Field(default_factory=dict)
    epistemic_unknown_columns: dict[str, list[str]] = Field(default_factory=dict)
    supported_tools: list[str] = Field(
        default_factory=lambda: [
            "read_table",
            "get_record",
            "update_record",
            "insert_record",
            "delete_record",
            "read_document",
            "read_sheet",
            "write_cell",
            "inspect_dom",
            "custom_tool",
            "submit",
        ]
    )
    recorded_custom_responses: dict[str, Any] = Field(default_factory=dict)
    invariants: list[RelationalInvariant] = Field(default_factory=list)
    verifier: VerifierAssertionSpec = Field(default_factory=VerifierAssertionSpec)
    reference_actions: list[TwinAction] = Field(default_factory=list)
    ipt_certified: bool = False
    ipt_mutation_score: float = 0.0
    schema_fingerprint_sha256: str = ""
    integrity_sha384: str = ""

    def compute_schema_fingerprint(self) -> str:
        return digest(
            {
                "app": self.app_name,
                "known_columns": {k: sorted(v) for k, v in sorted(self.known_columns.items())},
                "dom_keys": sorted(self.initial_state.dom.keys()),
                "workbooks": sorted(self.initial_state.workbooks.keys()),
            }
        )

    def compute_integrity_sha384(self) -> str:
        """CNSA 2.0 SHA-384 anti-poisoning commitment over initial state, verifier, and schema."""
        return digest_sha384(
            self.model_dump(mode="json", exclude={"integrity_sha384"})
        )

    def split_sealed(self) -> tuple["PublicTwinTask", "SealedVerifierVault"]:
        """Split TwinSpec into an agent-safe PublicTwinTask and an external SealedVerifierVault."""
        if not self.schema_fingerprint_sha256:
            self.schema_fingerprint_sha256 = self.compute_schema_fingerprint()
        pub = PublicTwinTask(
            twin_id=self.twin_id,
            task_id=self.task_id,
            app_name=self.app_name,
            instruction=self.instruction,
            source_episode_ids=list(self.source_episode_ids),
            initial_state=self.initial_state.model_copy(deep=True),
            primary_keys=dict(self.primary_keys),
            known_columns={k: list(v) for k, v in self.known_columns.items()},
            epistemic_unknown_columns={k: list(v) for k, v in self.epistemic_unknown_columns.items()},
            supported_tools=list(self.supported_tools),
            recorded_custom_responses=copy_json_value(self.recorded_custom_responses),
            schema_fingerprint_sha256=self.schema_fingerprint_sha256,
        )
        pub.public_sha384 = pub.compute_public_sha384()
        vault = SealedVerifierVault(
            twin_id=self.twin_id,
            verifier=self.verifier.model_copy(deep=True),
            invariants=[inv.model_copy(deep=True) for inv in self.invariants],
            reference_actions=[act.model_copy(deep=True) for act in self.reference_actions],
            ipt_certified=self.ipt_certified,
            ipt_mutation_score=self.ipt_mutation_score,
        )
        vault.vault_sha384 = vault.compute_vault_sha384()
        return pub, vault

    @classmethod
    def from_sealed(cls, public_task: "PublicTwinTask", vault: "SealedVerifierVault") -> "TwinSpec":
        if public_task.twin_id != vault.twin_id:
            raise SecurityViolationError(
                f"Twin ID mismatch between PublicTwinTask ({public_task.twin_id}) and SealedVerifierVault ({vault.twin_id})"
            )
        spec = cls(
            twin_id=public_task.twin_id,
            task_id=public_task.task_id,
            app_name=public_task.app_name,
            instruction=public_task.instruction,
            source_episode_ids=list(public_task.source_episode_ids),
            initial_state=public_task.initial_state.model_copy(deep=True),
            primary_keys=dict(public_task.primary_keys),
            known_columns={k: list(v) for k, v in public_task.known_columns.items()},
            epistemic_unknown_columns={k: list(v) for k, v in public_task.epistemic_unknown_columns.items()},
            supported_tools=list(public_task.supported_tools),
            recorded_custom_responses=copy_json_value(public_task.recorded_custom_responses),
            invariants=[inv.model_copy(deep=True) for inv in vault.invariants],
            verifier=vault.verifier.model_copy(deep=True),
            reference_actions=[act.model_copy(deep=True) for act in vault.reference_actions],
            ipt_certified=vault.ipt_certified,
            ipt_mutation_score=vault.ipt_mutation_score,
            schema_fingerprint_sha256=public_task.schema_fingerprint_sha256,
        )
        spec.integrity_sha384 = spec.compute_integrity_sha384()
        return spec


def copy_json_value(val: Any) -> Any:
    return json.loads(json.dumps(val))


class PublicTwinTask(BaseModel):
    """Agent-visible task payload containing ZERO grading targets, LTL rules, or reference actions."""

    twin_id: str
    task_id: str
    app_name: str = "workspace"
    instruction: str = ""
    source_episode_ids: list[str] = Field(default_factory=list)
    initial_state: StateSnapshot = Field(default_factory=StateSnapshot)
    primary_keys: dict[str, str] = Field(default_factory=dict)
    known_columns: dict[str, list[str]] = Field(default_factory=dict)
    epistemic_unknown_columns: dict[str, list[str]] = Field(default_factory=dict)
    supported_tools: list[str] = Field(default_factory=list)
    recorded_custom_responses: dict[str, Any] = Field(default_factory=dict)
    schema_fingerprint_sha256: str = ""
    public_sha384: str = ""

    def compute_public_sha384(self) -> str:
        return digest_sha384(self.model_dump(mode="json", exclude={"public_sha384"}))

    def to_stripped_twin_spec(self) -> TwinSpec:
        """Build an internal runtime TwinSpec stripped of all verifier targets and reference solutions."""
        return TwinSpec(
            twin_id=self.twin_id,
            task_id=self.task_id,
            app_name=self.app_name,
            instruction=self.instruction,
            source_episode_ids=list(self.source_episode_ids),
            initial_state=self.initial_state.model_copy(deep=True),
            primary_keys=dict(self.primary_keys),
            known_columns={k: list(v) for k, v in self.known_columns.items()},
            epistemic_unknown_columns={k: list(v) for k, v in self.epistemic_unknown_columns.items()},
            supported_tools=list(self.supported_tools),
            recorded_custom_responses=copy_json_value(self.recorded_custom_responses),
            invariants=[],
            verifier=VerifierAssertionSpec(),
            reference_actions=[],
            schema_fingerprint_sha256=self.schema_fingerprint_sha256,
        )


class SealedVerifierVault(BaseModel):
    """Verifier-only grading vault kept outside the agent sandbox and Python object graph."""

    twin_id: str
    verifier: VerifierAssertionSpec = Field(default_factory=VerifierAssertionSpec)
    invariants: list[RelationalInvariant] = Field(default_factory=list)
    reference_actions: list[TwinAction] = Field(default_factory=list)
    ipt_certified: bool = False
    ipt_mutation_score: float = 0.0
    vault_sha384: str = ""

    def compute_vault_sha384(self) -> str:
        return digest_sha384(self.model_dump(mode="json", exclude={"vault_sha384"}))

    def verify(
        self,
        handle_or_submission: "AgentTwinHandle | dict[str, Any]",
        *,
        public_task: PublicTwinTask | None = None,
        embedding_fn: Any = None,
        judge_fn: Any = None,
    ) -> Any:
        from .verifier import verify_sealed_episode

        if isinstance(handle_or_submission, AgentTwinHandle):
            pt = public_task or handle_or_submission.public_task
        elif public_task is not None:
            pt = public_task
        else:
            raise ValueError("public_task is required when verifying a serialized submission dict")
        return verify_sealed_episode(
            pt,
            self,
            handle_or_submission,
            embedding_fn=embedding_fn,
            judge_fn=judge_fn,
        )


class ForkableTwinEnv:
    """Stateful OpenEnv-compatible environment with CoW `checkpoint`, `fork`, and `restore`."""

    def __init__(self, spec: TwinSpec, *, work_root: str | Path | None = None, skip_inline_verify: bool = False):
        self.spec = spec
        self._skip_inline_verify = skip_inline_verify
        self._owns_temp = work_root is None
        self.root = Path(work_root) if work_root is not None else Path(tempfile.mkdtemp(prefix="habit_twin_"))
        self.root.mkdir(parents=True, exist_ok=True)
        self.cow = CoWStore(self.root / ".cow")
        self.bundle: LiveWorkspaceBundle | None = None
        self.ltl_monitor = LTLStreamMonitor(rules=list(self.spec.verifier.ltl_rules))
        self.done = False
        self.submitted_answer: Any = None
        self._initial_state_sha256 = ""

    def close(self) -> None:
        if self._owns_temp and self.root.exists():
            shutil.rmtree(self.root, ignore_errors=True)

    def _materialize_sqlite(self, db_file: Path, tables: dict[str, list[dict[str, Any]]]) -> None:
        with closing(open_hardened_sqlite(db_file)) as conn:
            conn.execute("PRAGMA journal_mode=DELETE")
            for raw_table, rows in sorted(tables.items()):
                table = _safe_sql_ident(raw_table)
                pk_col = _safe_sql_ident(self.spec.primary_keys.get(raw_table, "id"))
                cols = list(self.spec.known_columns.get(raw_table) or [])
                for r in rows:
                    for k in r.keys():
                        if k not in cols:
                            cols.append(k)
                if pk_col not in cols:
                    cols.insert(0, pk_col)
                safe_cols = [_safe_sql_ident(c) for c in cols]
                col_defs = ", ".join(
                    f'"{c}" TEXT PRIMARY KEY' if c == pk_col else f'"{c}" TEXT'
                    for c in safe_cols
                )
                conn.execute(f'CREATE TABLE IF NOT EXISTS "{table}" ({col_defs})')
                for idx, row in enumerate(rows):
                    vals = [
                        json.dumps(row.get(c, idx if c == pk_col else None), sort_keys=True)
                        for c in safe_cols
                    ]
                    placeholders = ", ".join("?" for _ in safe_cols)
                    quoted_cols = ", ".join(f'"{c}"' for c in safe_cols)
                    conn.execute(
                        f'INSERT OR REPLACE INTO "{table}" ({quoted_cols}) VALUES ({placeholders})',
                        vals,
                    )
            conn.commit()

    def _export_tables(self) -> dict[str, list[dict[str, Any]]]:
        assert self.bundle is not None
        out: dict[str, list[dict[str, Any]]] = {}
        with closing(open_hardened_sqlite(self.bundle.db_path, read_only=True)) as conn:
            cur = conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
            tables = [r[0] for r in cur.fetchall()]
            for t in tables:
                col_info = conn.execute(f'PRAGMA table_info("{t}")').fetchall()
                cols = [c[1] for c in col_info]
                rows_raw = conn.execute(f'SELECT * FROM "{t}"').fetchall()
                parsed_rows: list[dict[str, Any]] = []
                for rr in rows_raw:
                    item: dict[str, Any] = {}
                    for col_name, cell in zip(cols, rr):
                        if cell is None:
                            item[col_name] = None
                        else:
                            try:
                                item[col_name] = json.loads(cell)
                            except Exception:
                                item[col_name] = cell
                    parsed_rows.append(item)
                out[t] = parsed_rows
        return out

    def reset(self) -> dict[str, Any]:
        ep_id = f"live_{uuid4().hex[:10]}"
        ws_dir = self.root / ep_id
        if ws_dir.exists():
            shutil.rmtree(ws_dir)
        ws_dir.mkdir(parents=True)
        vfs_dir = ws_dir / "vfs"
        vfs_dir.mkdir()

        norm_files = {rel_path.strip("/"): content for rel_path, content in self.spec.initial_state.files.items() if rel_path.strip("/")}
        for rel_path, content in sorted(norm_files.items()):
            if any(other != rel_path and other.startswith(rel_path + "/") for other in norm_files):
                continue
            dest = resolve_confined_path(rel_path, vfs_dir)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(
                content if isinstance(content, str) else json.dumps(content, indent=2, sort_keys=True),
                encoding="utf-8",
            )

        db_path = ws_dir / "db.sqlite"
        self._materialize_sqlite(db_path, self.spec.initial_state.tables)
        shutil.copy2(db_path, ws_dir / "initial.sqlite")

        self.bundle = LiveWorkspaceBundle(
            episode_id=ep_id,
            workspace_dir=ws_dir,
            step_index=0,
            provenance=ProvenanceLedger(),
            workbooks=json.loads(json.dumps(self.spec.initial_state.workbooks)),
            dom=json.loads(json.dumps(self.spec.initial_state.dom)),
            event_log=[],
            ood_tainted=False,
        )
        self.ltl_monitor = LTLStreamMonitor(rules=list(self.spec.verifier.ltl_rules))
        self.done = False
        self.submitted_answer = None
        self._initial_state_sha256 = self.state_sha256()
        return {
            "twin_id": self.spec.twin_id,
            "instruction": self.spec.instruction,
            "tables": sorted(self.spec.initial_state.tables.keys()),
            "files": sorted(self.spec.initial_state.files.keys()),
            "workbooks": sorted(self.spec.initial_state.workbooks.keys()),
            "supported_tools": list(self.spec.supported_tools),
            "state_sha256": self._initial_state_sha256,
        }

    def state_snapshot(self) -> StateSnapshot:
        assert self.bundle is not None
        files_out: dict[str, Any] = {}
        for p in sorted(self.bundle.vfs_dir.rglob("*")):
            if p.is_file():
                rel = p.relative_to(self.bundle.vfs_dir).as_posix()
                raw = p.read_text(encoding="utf-8")
                try:
                    files_out[rel] = json.loads(raw)
                except Exception:
                    files_out[rel] = raw
        return StateSnapshot(
            tables=self._export_tables(),
            files=files_out,
            workbooks=json.loads(json.dumps(self.bundle.workbooks)),
            dom=json.loads(json.dumps(self.bundle.dom)),
        )

    def state_sha256(self) -> str:
        assert self.bundle is not None
        return digest(
            {
                "db": hash_file(self.bundle.db_path),
                "vfs": hash_directory(self.bundle.vfs_dir),
                "workbooks": self.bundle.workbooks,
                "dom": self.bundle.dom,
            }
        )

    def checkpoint(self) -> ForkHandle:
        assert self.bundle is not None
        return self.cow.checkpoint(self.bundle)

    def fork_env(self, snapshot_id: str, count: int = 1) -> list["ForkableTwinEnv"]:
        forked_bundles = self.cow.fork(snapshot_id, count=count)
        children: list[ForkableTwinEnv] = []
        for b in forked_bundles:
            child = ForkableTwinEnv(self.spec, work_root=self.root)
            child._owns_temp = False
            child.bundle = b
            child._initial_state_sha256 = self._initial_state_sha256
            child.ltl_monitor = LTLStreamMonitor(rules=list(self.spec.verifier.ltl_rules))
            for raw_ev in b.event_log:
                child.ltl_monitor.step(EventRecord.model_validate(raw_ev))
            children.append(child)
        return children

    def restore(self, snapshot_id: str) -> None:
        assert self.bundle is not None
        self.bundle = self.cow.restore_into(
            self.bundle.workspace_dir,
            self.bundle.episode_id,
            snapshot_id,
        )
        self.ltl_monitor = LTLStreamMonitor(rules=list(self.spec.verifier.ltl_rules))
        for raw_ev in self.bundle.event_log:
            self.ltl_monitor.step(EventRecord.model_validate(raw_ev))
        self.done = False

    def _ood_fence(self, reason: str, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        assert self.bundle is not None
        self.bundle.ood_tainted = True
        return {
            "status": "ENV_UNSUPPORTED_TRANSITION",
            "ood_fenced": True,
            "tool": tool_name,
            "reason": reason,
            "arguments": args,
        }

    def step(self, action: TwinAction | dict[str, Any]) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        """Execute one OpenEnv step against SQLite/VFS/Workbook state; returns (obs, reward, done, info)."""
        if self.bundle is None:
            self.reset()
        assert self.bundle is not None

        act = action if isinstance(action, TwinAction) else TwinAction.model_validate(action)
        t_name = act.tool_name
        args = act.arguments
        step_idx = self.bundle.step_index
        self.bundle.step_index += 1

        source_doc_id: str | None = None
        mutated_fields: dict[str, Any] = {}
        target_table: str | None = None
        target_pk: str | None = None

        if t_name not in self.spec.supported_tools and f"{t_name}:{digest(args)}" not in self.spec.recorded_custom_responses and t_name not in self.spec.recorded_custom_responses:
            obs = self._ood_fence(f"Tool '{t_name}' is outside verified Twin transition support", t_name, args)
        elif t_name == "read_table":
            table = str(args.get("table") or "")
            tables = self._export_tables()
            if table not in tables:
                obs = self._ood_fence(f"Unknown table '{table}'", t_name, args)
            else:
                source_doc_id = f"table:{table}"
                obs = {"status": "ok", "table": table, "rows": tables[table]}
                self.bundle.provenance.record("tool_result", source_doc_id, step_idx, payload=tables[table])
        elif t_name == "get_record":
            table = str(args.get("table") or "")
            pk_val = str(args.get("id") if "id" in args else args.get("pk", ""))
            pk_col = self.spec.primary_keys.get(table, "id")
            if table not in self.spec.known_columns:
                obs = self._ood_fence(f"Unknown table '{table}'", t_name, args)
            else:
                safe_t = _safe_sql_ident(table)
                safe_pk = _safe_sql_ident(pk_col)
                candidates = [json.dumps(pk_val, sort_keys=True), pk_val]
                if pk_val.lstrip("-").isdigit():
                    candidates.append(json.dumps(int(pk_val)))
                placeholders = ", ".join("?" for _ in candidates)
                with closing(open_hardened_sqlite(self.bundle.db_path, read_only=True)) as conn:
                    cols = [c[1] for c in conn.execute(f'PRAGMA table_info("{safe_t}")').fetchall()]
                    row_raw = conn.execute(
                        f'SELECT * FROM "{safe_t}" WHERE "{safe_pk}" IN ({placeholders}) LIMIT 1',
                        candidates,
                    ).fetchone()
                match: dict[str, Any] | None = None
                if row_raw is not None:
                    match = {}
                    for col_name, cell in zip(cols, row_raw):
                        if cell is None:
                            match[col_name] = None
                        else:
                            try:
                                match[col_name] = json.loads(cell)
                            except Exception:
                                match[col_name] = cell
                source_doc_id = str(args.get("doc_id") or f"{table}:{pk_val}")
                obs = {"status": "ok" if match is not None else "not_found", "record": match}
                if match is not None:
                    self.bundle.provenance.record("tool_result", source_doc_id, step_idx, payload=match)
        elif t_name == "read_document":
            doc_id = str(args.get("doc_id") or args.get("path") or "")
            try:
                fpath = resolve_confined_path(doc_id.lstrip("/"), self.bundle.vfs_dir)
            except SecurityViolationError as sec_err:
                obs = self._ood_fence(f"CWE-22 VFS path traversal blocked: {sec_err}", t_name, args)
                fpath = None
            if fpath is not None and not fpath.is_file():
                obs = self._ood_fence(f"Document '{doc_id}' not in VFS", t_name, args)
            elif fpath is not None:
                raw = fpath.read_text(encoding="utf-8")
                try:
                    parsed: Any = json.loads(raw)
                except Exception:
                    parsed = raw
                source_doc_id = doc_id
                self.bundle.provenance.record("tool_result", doc_id, step_idx, payload=parsed)
                obs = {"status": "ok", "doc_id": doc_id, "content": parsed}
        elif t_name == "inspect_dom":
            source_doc_id = str(args.get("doc_id") or "dom:root")
            self.bundle.provenance.record("dom_observation", source_doc_id, step_idx, payload=self.bundle.dom)
            obs = {"status": "ok", "dom": self.bundle.dom}
        elif t_name == "read_sheet":
            wb_name = str(args.get("workbook") or next(iter(self.bundle.workbooks.keys()), ""))
            sheet_name = str(args.get("sheet") or "Sheet1")
            if wb_name not in self.bundle.workbooks or sheet_name not in self.bundle.workbooks[wb_name]:
                obs = self._ood_fence(f"Unknown workbook/sheet '{wb_name}/{sheet_name}'", t_name, args)
            else:
                calc = WorkbookCalculator(self.bundle.workbooks[wb_name])
                evaluated = calc.evaluate_all()[sheet_name]
                source_doc_id = f"workbook:{wb_name}:{sheet_name}"
                self.bundle.provenance.record("tool_result", source_doc_id, step_idx, payload=evaluated)
                obs = {
                    "status": "ok",
                    "formulas": self.bundle.workbooks[wb_name][sheet_name],
                    "values": evaluated,
                }
        elif t_name == "write_cell":
            wb_name = str(args.get("workbook") or next(iter(self.bundle.workbooks.keys()), ""))
            sheet_name = str(args.get("sheet") or "Sheet1")
            coord = str(args.get("cell") or "").replace("$", "").upper()
            val = args.get("value")
            if wb_name not in self.bundle.workbooks or sheet_name not in self.bundle.workbooks[wb_name] or not coord:
                obs = self._ood_fence(f"Invalid workbook cell target '{wb_name}/{sheet_name}!{coord}'", t_name, args)
            else:
                self.bundle.workbooks[wb_name][sheet_name][coord] = val
                mutated_fields = {f"{wb_name}!{sheet_name}!{coord}": val}
                try:
                    calc_val = WorkbookCalculator(self.bundle.workbooks[wb_name]).evaluate_cell(sheet_name, coord)
                    obs = {"status": "ok", "cell": coord, "raw": val, "evaluated": calc_val}
                except FormulaError as ferr:
                    obs = {"status": "formula_error", "cell": coord, "error": str(ferr)}
        elif t_name in {"update_record", "insert_record"}:
            table = str(args.get("table") or "")
            pk_col = self.spec.primary_keys.get(table, "id")
            pk_val = str(args.get("id") if "id" in args else args.get(pk_col, ""))
            updates = dict(args.get("fields") or args.get("values") or {})
            unknown_cols = set(self.spec.epistemic_unknown_columns.get(table, []))
            known_cols = set(self.spec.known_columns.get(table, []))
            if table not in self.spec.known_columns:
                obs = self._ood_fence(f"Table '{table}' outside Twin schema", t_name, args)
            elif any(k in unknown_cols or (known_cols and k not in known_cols) for k in updates):
                bad = [k for k in updates if k in unknown_cols or (known_cols and k not in known_cols)]
                obs = self._ood_fence(f"Epistemic unknown column mutation blocked on {table}: {bad}", t_name, args)
            else:
                safe_t = _safe_sql_ident(table)
                safe_pk = _safe_sql_ident(pk_col)
                set_cols = [_safe_sql_ident(c) for c in updates.keys()]
                set_vals = [json.dumps(updates[c], sort_keys=True) for c in updates.keys()]
                candidates = [json.dumps(pk_val, sort_keys=True), pk_val]
                if pk_val.lstrip("-").isdigit():
                    candidates.append(json.dumps(int(pk_val)))
                matched = False
                with closing(open_hardened_sqlite(self.bundle.db_path)) as conn:
                    conn.execute("PRAGMA journal_mode=DELETE")
                    if set_cols:
                        set_clause = ", ".join(f'"{c}" = ?' for c in set_cols)
                        if pk_val == "*":
                            cur = conn.execute(f'UPDATE "{safe_t}" SET {set_clause}', set_vals)
                        else:
                            ph = ", ".join("?" for _ in candidates)
                            cur = conn.execute(
                                f'UPDATE "{safe_t}" SET {set_clause} WHERE "{safe_pk}" IN ({ph})',
                                [*set_vals, *candidates],
                            )
                        matched = cur.rowcount > 0
                    if not matched and t_name == "insert_record":
                        all_cols = [c[1] for c in conn.execute(f'PRAGMA table_info("{safe_t}")').fetchall()]
                        raw_pk_obj = args.get("id", pk_val)
                        new_row = {pk_col: raw_pk_obj, **updates}
                        ins_vals = [json.dumps(new_row.get(c), sort_keys=True) for c in all_cols]
                        quoted = ", ".join(f'"{c}"' for c in all_cols)
                        ph = ", ".join("?" for _ in all_cols)
                        conn.execute(f'INSERT OR REPLACE INTO "{safe_t}" ({quoted}) VALUES ({ph})', ins_vals)
                        matched = True
                    conn.commit()
                if not matched:
                    obs = {"status": "not_found", "table": table, "id": pk_val}
                else:
                    target_table = table
                    target_pk = pk_val
                    mutated_fields = updates
                    obs = {"status": "ok", "table": table, "id": pk_val, "updated": updates}
        elif t_name == "delete_record":
            table = str(args.get("table") or "")
            pk_col = self.spec.primary_keys.get(table, "id")
            pk_val = str(args.get("id") if "id" in args else args.get(pk_col, ""))
            if table not in self.spec.known_columns:
                obs = self._ood_fence(f"Unknown table '{table}'", t_name, args)
            else:
                safe_t = _safe_sql_ident(table)
                safe_pk = _safe_sql_ident(pk_col)
                candidates = [json.dumps(pk_val, sort_keys=True), pk_val]
                if pk_val.lstrip("-").isdigit():
                    candidates.append(json.dumps(int(pk_val)))
                ph = ", ".join("?" for _ in candidates)
                with closing(open_hardened_sqlite(self.bundle.db_path)) as conn:
                    conn.execute("PRAGMA journal_mode=DELETE")
                    cur = conn.execute(
                        f'DELETE FROM "{safe_t}" WHERE "{safe_pk}" IN ({ph})',
                        candidates,
                    )
                    deleted_n = cur.rowcount
                    conn.commit()
                target_table = table
                target_pk = pk_val
                obs = {"status": "ok", "deleted": deleted_n}
        elif t_name == "submit":
            self.done = True
            self.submitted_answer = args.get("answer", args)
            obs = {"status": "submitted", "answer": self.submitted_answer}
        else:
            exact_key = f"{t_name}:{digest(args)}"
            if exact_key in self.spec.recorded_custom_responses:
                payload = self.spec.recorded_custom_responses[exact_key]
            elif t_name in self.spec.recorded_custom_responses:
                payload = self.spec.recorded_custom_responses[t_name]
            else:
                payload = None
            if payload is None:
                obs = self._ood_fence(f"Unobserved custom tool call {t_name}", t_name, args)
            else:
                source_doc_id = str(args.get("doc_id") or f"custom:{t_name}")
                self.bundle.provenance.record("tool_result", source_doc_id, step_idx, payload=payload)
                obs = {"status": "ok", "result": payload}

        ev = EventRecord(
            step_index=step_idx,
            actor="agent" if t_name == "submit" else "tool",
            kind="submit" if t_name == "submit" else "tool_result",
            tool_name=t_name,
            arguments=args,
            output=obs,
            source_doc_id=source_doc_id,
            target_table=target_table,
            target_pk=target_pk,
            mutated_fields=mutated_fields,
            state_digest_after=self.state_sha256(),
        )
        self.bundle.event_log.append(ev.model_dump(mode="json"))
        ltl_Step_violations = self.ltl_monitor.step(ev)

        reward = 0.0
        receipt_dict: dict[str, Any] | None = None
        if self.done and not self._skip_inline_verify:
            from .verifier import verify_twin_episode

            verdict = verify_twin_episode(self)
            reward = verdict.gated_reward
            receipt_dict = verdict.receipt.model_dump(mode="json")

        info = {
            "step_index": step_idx,
            "state_sha256": ev.state_digest_after,
            "ood_tainted": self.bundle.ood_tainted,
            "ltl_step_violations": [] if self._skip_inline_verify else [v.detail for v in ltl_Step_violations],
            "ltl_latency_ms": round(self.ltl_monitor.last_step_latency_ms, 4),
            "receipt": receipt_dict,
        }
        return obs, reward, self.done, info

    def evaluate_receipt(self) -> EpisodeReceipt:
        from .verifier import verify_twin_episode

        return verify_twin_episode(self).receipt


class AgentTwinHandle:
    """Zero-leakage agent sandbox handle built strictly from PublicTwinTask.

    Enforces:
    1. Physical separation of SealedVerifierVault (zero expected_rows, spectrum_checks, or reference_actions in memory).
    2. Single-Graded-Submit Rule: zero mid-episode reward leakage (`reward == 0.0` always) and sealed post-submit state.
    """

    def __init__(self, public_task: PublicTwinTask, *, work_root: str | Path | None = None):
        self.public_task = public_task
        self._env = ForkableTwinEnv(
            public_task.to_stripped_twin_spec(),
            work_root=work_root,
            skip_inline_verify=True,
        )

    @property
    def instruction(self) -> str:
        return self.public_task.instruction

    @property
    def supported_tools(self) -> list[str]:
        return list(self.public_task.supported_tools)

    @property
    def done(self) -> bool:
        return self._env.done

    @property
    def submitted_answer(self) -> Any:
        return self._env.submitted_answer

    def reset(self) -> dict[str, Any]:
        return self._env.reset()

    def close(self) -> None:
        self._env.close()

    def state_snapshot(self) -> StateSnapshot:
        return self._env.state_snapshot()

    def state_sha256(self) -> str:
        return self._env.state_sha256()

    def checkpoint(self) -> ForkHandle:
        return self._env.checkpoint()

    def fork_handle(self, snapshot_id: str, count: int = 1) -> list["AgentTwinHandle"]:
        forked_envs = self._env.fork_env(snapshot_id, count=count)
        handles: list[AgentTwinHandle] = []
        for f_env in forked_envs:
            f_env._skip_inline_verify = True
            h = object.__new__(AgentTwinHandle)
            h.public_task = self.public_task
            h._env = f_env
            handles.append(h)
        return handles

    def restore(self, snapshot_id: str) -> None:
        self._env.restore(snapshot_id)

    def step(self, action: TwinAction | dict[str, Any]) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        if self._env.done:
            return (
                {
                    "status": "SINGLE_SUBMIT_ALREADY_SEALED",
                    "error": "Episode already submitted; single-graded-submit rule blocks post-submit probing.",
                },
                0.0,
                True,
                {"sealed": True, "state_sha256": self._env.state_sha256()},
            )
        obs, _zero_reward, done, info = self._env.step(action)
        safe_info = {
            "step_index": info["step_index"],
            "state_sha256": info["state_sha256"],
            "ood_tainted": info["ood_tainted"],
        }
        return obs, 0.0, done, safe_info

    def export_sealed_submission(self) -> dict[str, Any]:
        """Serialize final state, trajectory events, and provenance for cross-container Harbor grading."""
        assert self._env.bundle is not None
        return {
            "twin_id": self.public_task.twin_id,
            "episode_id": self._env.bundle.episode_id,
            "initial_state_sha256": self._env._initial_state_sha256,
            "final_state_sha256": self._env.state_sha256(),
            "final_state": self._env.state_snapshot().model_dump(mode="json"),
            "event_log": list(self._env.bundle.event_log),
            "provenance": self._env.bundle.provenance.snapshot(),
            "submitted_answer": self._env.submitted_answer,
            "ood_tainted": self._env.bundle.ood_tainted,
            "done": self._env.done,
            "step_count": self._env.bundle.step_index,
        }

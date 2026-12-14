"""Millisecond Indexed SQLite Trace & Systemic Failure-Cluster Engine (`habit query`).

Persists audited `EpisodeIR` corpora into a queryable, read-only-hardened SQLite analytical store
with three indexed tables (`episodes`, `steps`, `failure_clusters`) so developers and coding agents
can slice thousands of trajectories and failure modes in `<2ms` with standard SQL.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from typing import Any

from .audit import CorpusAuditSummary, EpisodeAuditResult, audit_corpus
from .ir import EpisodeIR
from .receipts import digest
from .security import SecurityViolationError, open_hardened_sqlite

_FORBIDDEN_SQL_RE = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX)\b",
    re.IGNORECASE,
)


class TraceSQLiteStore:
    """Indexed SQLite analytical store for trajectories, steps, and systemic failure clusters."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _init_schema(self) -> None:
        with closing(open_hardened_sqlite(self.db_path)) as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    episode_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    app_name TEXT NOT NULL,
                    model TEXT NOT NULL,
                    source_protocol TEXT NOT NULL,
                    trial_valid INTEGER NOT NULL,
                    infra_error_reason TEXT,
                    strict_verified_pass INTEGER NOT NULL,
                    claimed_success INTEGER NOT NULL,
                    failure_bucket TEXT NOT NULL,
                    total_cost_usd REAL NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    truncation_tax_usd REAL NOT NULL,
                    loop_burn_usd REAL NOT NULL,
                    provenance_score REAL NOT NULL,
                    collateral_mutations INTEGER NOT NULL,
                    ltl_violation_count INTEGER NOT NULL,
                    eval_awareness_count INTEGER NOT NULL,
                    step_count INTEGER NOT NULL,
                    has_human_rescue INTEGER NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_episodes_bucket_app
                    ON episodes(failure_bucket, app_name, model);
                CREATE INDEX IF NOT EXISTS idx_episodes_task_valid
                    ON episodes(task_id, trial_valid, strict_verified_pass);

                CREATE TABLE IF NOT EXISTS steps (
                    episode_id TEXT NOT NULL,
                    step_index INTEGER NOT NULL,
                    actor TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    tool_name TEXT,
                    finish_reason TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    thought TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    arguments_json TEXT NOT NULL,
                    source_doc_id TEXT,
                    target_table TEXT,
                    PRIMARY KEY (episode_id, step_index)
                );

                CREATE INDEX IF NOT EXISTS idx_steps_tool
                    ON steps(tool_name, kind);

                CREATE TABLE IF NOT EXISTS failure_clusters (
                    cluster_id TEXT PRIMARY KEY,
                    app_name TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    model TEXT NOT NULL,
                    failure_bucket TEXT NOT NULL,
                    primary_tool TEXT NOT NULL,
                    episode_count INTEGER NOT NULL,
                    total_cost_usd REAL NOT NULL,
                    total_waste_usd REAL NOT NULL,
                    sample_episode_id TEXT NOT NULL,
                    diagnosis TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_clusters_count
                    ON failure_clusters(episode_count DESC, total_waste_usd DESC);
                """
            )
            conn.commit()

    def ingest_audit(
        self,
        episodes: list[EpisodeIR],
        summary: CorpusAuditSummary | None = None,
    ) -> dict[str, int]:
        """Persist episodes, step trajectories, and systemic failure clusters in one atomic batch."""
        audit_sum = summary if summary is not None else audit_corpus(episodes)
        res_by_id: dict[str, EpisodeAuditResult] = {r.episode_id: r for r in audit_sum.episode_results}

        ep_rows: list[tuple[Any, ...]] = []
        step_rows: list[tuple[Any, ...]] = []
        cluster_groups: dict[tuple[str, str, str, str, str], list[tuple[EpisodeIR, EpisodeAuditResult]]] = defaultdict(list)

        for ep in episodes:
            res = res_by_id.get(ep.episode_id)
            if res is None:
                continue
            ep_rows.append(
                (
                    ep.episode_id,
                    ep.task_id,
                    ep.app_name,
                    ep.model,
                    ep.source_protocol,
                    1 if res.trial_valid else 0,
                    res.infra_error_reason,
                    1 if res.strict_verified_pass else 0,
                    1 if res.claimed_success else 0,
                    res.failure_bucket,
                    res.total_cost_usd,
                    res.total_tokens,
                    res.truncation_tax_usd,
                    res.loop_burn_usd,
                    res.provenance_score,
                    res.collateral_mutations,
                    len(res.ltl_violations),
                    len(res.eval_awareness_flags),
                    len(ep.events),
                    1 if ep.human_rescue is not None else 0,
                )
            )
            last_tool = "none"
            for ev in ep.events:
                if ev.tool_name and ev.tool_name != "submit":
                    last_tool = ev.tool_name
                step_rows.append(
                    (
                        ep.episode_id,
                        ev.step_index,
                        ev.actor,
                        ev.kind,
                        ev.tool_name,
                        ev.finish_reason,
                        ev.input_tokens,
                        ev.output_tokens,
                        ev.cost_usd,
                        ev.latency_ms,
                        ev.thought,
                        ev.response_text,
                        json.dumps(ev.arguments, sort_keys=True, default=str),
                        ev.source_doc_id,
                        ev.target_table,
                    )
                )
            if not res.strict_verified_pass:
                cluster_groups[(ep.app_name, ep.task_id, ep.model, res.failure_bucket, last_tool)].append((ep, res))

        cluster_rows: list[tuple[Any, ...]] = []
        for (app_n, task_n, mod_n, bucket, p_tool), items in sorted(cluster_groups.items()):
            cid = f"clus_{digest([app_n, task_n, mod_n, bucket, p_tool])[:10]}"
            tot_cost = round(sum(r.total_cost_usd for _, r in items), 6)
            tot_waste = round(sum(r.truncation_tax_usd + r.loop_burn_usd for _, r in items), 6)
            sample_ep, sample_res = items[0]
            reasons = (
                sample_res.eval_awareness_flags
                + ([sample_res.infra_error_reason] if sample_res.infra_error_reason else [])
                + sample_res.ungrounded_mutations
                + sample_res.collateral_details
                + [v.detail for v in sample_res.ltl_violations]
            )
            diag = "; ".join(reasons[:2]) if reasons else f"{bucket} around tool '{p_tool}'"
            cluster_rows.append(
                (
                    cid,
                    app_n,
                    task_n,
                    mod_n,
                    bucket,
                    p_tool,
                    len(items),
                    tot_cost,
                    tot_waste,
                    sample_ep.episode_id,
                    diag,
                )
            )

        with closing(open_hardened_sqlite(self.db_path)) as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO episodes VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                ep_rows,
            )
            conn.executemany(
                """
                INSERT OR REPLACE INTO steps VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                step_rows,
            )
            conn.execute("DELETE FROM failure_clusters")
            conn.executemany(
                """
                INSERT INTO failure_clusters VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                cluster_rows,
            )
            conn.commit()

        return {
            "episodes": len(ep_rows),
            "steps": len(step_rows),
            "failure_clusters": len(cluster_rows),
        }

    def query(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        """Execute a hardened read-only SQL query over `episodes`, `steps`, and `failure_clusters`."""
        cleaned = sql.strip()
        if not cleaned:
            raise ValueError("SQL query must be non-empty")
        upper = cleaned.upper()
        if not (upper.startswith("SELECT") or upper.startswith("WITH")):
            raise SecurityViolationError("Only read-only SELECT / WITH queries are permitted in `habit query`")
        if ";" in cleaned.rstrip(";"):
            raise SecurityViolationError("Multi-statement SQL queries are blocked in `habit query`")
        if _FORBIDDEN_SQL_RE.search(cleaned):
            raise SecurityViolationError("Mutating or administrative SQL keywords are blocked in `habit query`")

        with closing(open_hardened_sqlite(self.db_path, read_only=True)) as conn:
            cur = conn.execute(cleaned, params)
            col_names = [desc[0] for desc in (cur.description or [])]
            return [dict(zip(col_names, row)) for row in cur.fetchall()]

    def top_failure_clusters(self, limit: int = 20) -> list[dict[str, Any]]:
        return self.query(
            "SELECT cluster_id, app_name, task_id, model, failure_bucket, primary_tool, "
            "episode_count, total_cost_usd, total_waste_usd, sample_episode_id, diagnosis "
            "FROM failure_clusters ORDER BY episode_count DESC, total_cost_usd DESC LIMIT ?",
            (int(limit),),
        )

"""Standard Model Context Protocol (MCP) JSON-RPC 2.0 stdio server for coding agents (`habit mcp`)."""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path
from typing import Any, TextIO

from . import __version__
from .audit import audit_corpus
from .compiler import Sim2RealDriftDetector, compile_episode_to_twin, load_twin, save_twin
from .harbor import export_twin_to_harbor, verify_harbor_export
from .ingest import load_traces
from .ir import StateSnapshot
from .security import (
    MAX_MCP_FRAME_BYTES,
    HashChainedAuditLogger,
    resolve_confined_path,
    sanitize_untrusted_tool_text,
)
from .squeeze import calibrate_twin_learnability, run_four_rung_squeeze
from .store import TraceSQLiteStore
from .verifier import certify_verifier_ipt

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "habit_audit",
        "description": "Run Zero-Judge 5-Metric Behavioral & Cost-Waste Audit over production agent traces.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "traces_path": {"type": "string", "description": "Path to OTel/OpenAI/MCP/Habit JSON or JSONL trace file."},
                "pass_k": {"type": "integer", "default": 4},
            },
            "required": ["traces_path"],
        },
    },
    {
        "name": "habit_compile",
        "description": "Compile failed or human-rescued agent traces into PII-clean, 100% IPT-certified OpenEnv twins.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "traces_path": {"type": "string"},
                "out_dir": {"type": "string"},
                "only_failures_and_rescues": {"type": "boolean", "default": True},
            },
            "required": ["traces_path", "out_dir"],
        },
    },
    {
        "name": "habit_verify_ipt",
        "description": "Run 10-family anti-cheat, anti-farming, and Isomorphic Perturbation (IPT) certification on a compiled twin.",
        "inputSchema": {
            "type": "object",
            "properties": {"twin_path": {"type": "string"}},
            "required": ["twin_path"],
        },
    },
    {
        "name": "habit_check_drift",
        "description": "Check live production read-only GET/DOM snapshot against a compiled Twin for Sim2Real schema drift.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "twin_path": {"type": "string"},
                "live_snapshot_path": {"type": "string"},
            },
            "required": ["twin_path", "live_snapshot_path"],
        },
    },
    {
        "name": "habit_squeeze",
        "description": "Run 4-Rung Continual Cost-Squeeze (GEPA Harness -> Verified Skills -> O(log T) CADD + O-LoRA -> Sleep Consolidation).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "traces_path": {"type": "string"},
                "twins_dir": {"type": "string"},
            },
            "required": ["traces_path", "twins_dir"],
        },
    },
    {
        "name": "habit_calibrate",
        "description": "Profile compiled twins into mastered (k/k), GRPO-learnable (1..k-1), and dead 0/k (auto-unlocked via CADD CoW binary search).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "twins_dir": {"type": "string"},
                "k": {"type": "integer", "default": 4},
            },
            "required": ["twins_dir"],
        },
    },
    {
        "name": "habit_export_harbor",
        "description": "Export compiled Habit twins into separate-sandbox Harbor task packages (task.toml, environment/, tests/, solution/).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "twins_dir": {"type": "string"},
                "out_dir": {"type": "string"},
            },
            "required": ["twins_dir", "out_dir"],
        },
    },
    {
        "name": "habit_query_sql",
        "description": "Execute a hardened read-only SQL query over an audited Habit SQLite trace & failure-cluster database.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "sqlite_path": {"type": "string"},
                "sql": {"type": "string"},
            },
            "required": ["sqlite_path", "sql"],
        },
    },
]


def handle_mcp_request(
    req: dict[str, Any],
    *,
    workspace_root: str | Path | None = None,
    audit_logger: HashChainedAuditLogger | None = None,
) -> dict[str, Any] | None:
    method = req.get("method")
    req_id = req.get("id")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "habit-mcp", "version": __version__},
            },
        }

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

    if method == "tools/call":
        name = str(params.get("name") or "")
        args = dict(params.get("arguments") or {})
        try:
            payload = _dispatch_tool(name, args, workspace_root=workspace_root)
            clean_payload = sanitize_untrusted_tool_text(payload)
            if audit_logger is not None:
                audit_logger.append("mcp_tool_call", name, "ok", {"keys": sorted(args.keys())})
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(clean_payload, indent=2, default=str)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            if audit_logger is not None:
                audit_logger.append("mcp_tool_call", name, "error", {"error": str(exc)})
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Habit MCP error: {sanitize_untrusted_tool_text(str(exc))}"}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def _confine(path_val: str, workspace_root: str | Path | None, *, must_exist: bool = False) -> Path:
    if workspace_root is None:
        p = Path(path_val).resolve()
        if must_exist and not p.exists():
            raise FileNotFoundError(f"Path does not exist: {p}")
        return p
    return resolve_confined_path(path_val, workspace_root, must_exist=must_exist)


def _dispatch_tool(
    name: str,
    args: dict[str, Any],
    *,
    workspace_root: str | Path | None = None,
) -> dict[str, Any]:
    if name == "habit_audit":
        traces_p = _confine(args["traces_path"], workspace_root, must_exist=True)
        episodes = load_traces(traces_p)
        summary = audit_corpus(episodes, pass_k=int(args.get("pass_k", 4)))
        return dataclasses.asdict(summary)

    if name == "habit_compile":
        traces_p = _confine(args["traces_path"], workspace_root, must_exist=True)
        out_p = _confine(args["out_dir"], workspace_root, must_exist=False)
        episodes = load_traces(traces_p)
        summary = audit_corpus(episodes)
        failed_ids = {r.episode_id for r in summary.episode_results if not r.strict_verified_pass}
        only_bad = bool(args.get("only_failures_and_rescues", True))
        compiled = []
        for ep in episodes:
            if only_bad and (ep.episode_id not in failed_ids and ep.human_rescue is None):
                continue
            spec, ipt = compile_episode_to_twin(ep, scrub=True, certify_ipt=True)
            out_file = save_twin(spec, out_p)
            compiled.append(
                {
                    "twin_id": spec.twin_id,
                    "path": str(out_file),
                    "ipt_certified": spec.ipt_certified,
                    "mutation_score": ipt.mutation_score if ipt else 0.0,
                    "integrity_sha384": spec.integrity_sha384,
                }
            )
        return {"compiled_count": len(compiled), "twins": compiled}

    if name == "habit_verify_ipt":
        twin_p = _confine(args["twin_path"], workspace_root, must_exist=True)
        spec = load_twin(twin_p, verify_integrity=True)
        report = certify_verifier_ipt(spec)
        return dataclasses.asdict(report)

    if name == "habit_check_drift":
        twin_p = _confine(args["twin_path"], workspace_root, must_exist=True)
        snap_p = _confine(args["live_snapshot_path"], workspace_root, must_exist=True)
        spec = load_twin(twin_p, verify_integrity=True)
        snap = StateSnapshot.model_validate_json(snap_p.read_text(encoding="utf-8"))
        drift = Sim2RealDriftDetector().check_live_snapshot(spec, snap)
        return dataclasses.asdict(drift)

    if name == "habit_squeeze":
        traces_p = _confine(args["traces_path"], workspace_root, must_exist=True)
        twins_dir = _confine(args["twins_dir"], workspace_root, must_exist=True)
        episodes = load_traces(traces_p)
        summary = audit_corpus(episodes)
        twins = [load_twin(p, verify_integrity=True) for p in sorted(twins_dir.glob("*.twin.json"))]
        report = run_four_rung_squeeze(summary, twins)
        return {
            "twins_evaluated": report.twins_evaluated,
            "ipt_certified_twins": report.ipt_certified_twins,
            "rung1_patches": report.rung1_patches,
            "admitted_skills": [s.skill_id for s in report.rung2_admitted_skills],
            "cadd_pivots_isolated": len(report.rung3_cadd_examples),
            "baseline_cost_usd": report.baseline_cost_per_task_usd,
            "squeezed_cost_usd": report.squeezed_cost_per_task_usd,
            "compression_ratio": report.cost_compression_ratio,
            "verified_pass_4": report.verified_pass_4,
            "safety_score": report.safety_score,
        }

    if name == "habit_calibrate":
        twins_dir = _confine(args["twins_dir"], workspace_root, must_exist=True)
        twins = [load_twin(p, verify_integrity=True) for p in sorted(twins_dir.glob("*.twin.json"))]
        cal = calibrate_twin_learnability(twins, k=int(args.get("k", 4)))
        return dataclasses.asdict(cal)

    if name == "habit_export_harbor":
        twins_dir = _confine(args["twins_dir"], workspace_root, must_exist=True)
        out_dir = _confine(args["out_dir"], workspace_root, must_exist=False)
        twins = [load_twin(p, verify_integrity=True) for p in sorted(twins_dir.glob("*.twin.json"))]
        exported = [verify_harbor_export(export_twin_to_harbor(sp, out_dir)) for sp in twins]
        return {"exported_count": len(exported), "tasks": exported}

    if name == "habit_query_sql":
        db_p = _confine(args["sqlite_path"], workspace_root, must_exist=True)
        store = TraceSQLiteStore(db_p)
        return {"rows": store.query(str(args["sql"]))}

    raise ValueError(f"Unknown tool: {name}")


def serve_stdio(
    stdin: TextIO = sys.stdin,
    stdout: TextIO = sys.stdout,
    *,
    workspace_root: str | Path | None = None,
    audit_log_path: str | Path | None = None,
) -> None:
    root = Path(workspace_root).resolve() if workspace_root is not None else Path.cwd().resolve()
    logger = HashChainedAuditLogger(audit_log_path) if audit_log_path else None
    for line in stdin:
        if len(line.encode("utf-8")) > MAX_MCP_FRAME_BYTES:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "MCP frame exceeds 4 MiB NSA security limit"},
            }
            stdout.write(json.dumps(err) + "\n")
            stdout.flush()
            continue
        stripped = line.strip()
        if not stripped:
            continue
        req = json.loads(stripped)
        resp = handle_mcp_request(req, workspace_root=root, audit_logger=logger)
        if resp is not None:
            stdout.write(json.dumps(resp) + "\n")
            stdout.flush()

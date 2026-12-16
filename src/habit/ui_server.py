"""Thread-Safe Local HTTP Server for `habit ui` (Sources, Failure Inbox, Arena Matrix, Rules A/B & SVG Scorecard)."""

from __future__ import annotations

import json
import threading
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .arena import (
    ArenaMatrixReport,
    HarnessAdapterSpec,
    list_harnesses_status,
    load_harnesses_config,
    optimize_context_rules,
    parse_custom_harness_arg,
    run_arena_matrix,
    save_harnesses_config,
)
from .git_sandbox import (
    compile_session_to_arena_task,
    load_arena_tasks,
    save_arena_task,
)
from .importers import (
    DiscoveredSession,
    SessionSourceSpec,
    discover_sessions,
    load_sources_config,
    resolve_session_sources,
    save_sources_config,
)
from .proxy import UpstreamCallback
from .security import MAX_MCP_FRAME_BYTES, resolve_confined_path
from .spatial_cad import (
    build_spatial_assembly,
    export_binary_stl,
    export_engineering_drawing_svg,
    export_glb_binary,
    export_iso_step,
    list_spatial_assemblies,
)
from .spatial_ui_assets import SPATIAL_EXAMPLES, render_spatial_studio_html
from .spatial_verifier import (
    PublicSpatialTask,
    SealedSpatialVault,
    export_spatial_harbor_zip_bytes,
    run_coupled_multi_agent_campaign,
)
from .ui_assets import RTRVR_MARK, render_arena_ui_html, render_release_scorecard_svg

DEFAULT_MODEL_PRESETS = [
    "claude-sonnet-4-6",
    "claude-opus-4-6",
    "gpt-6.3-astra",
    "gpt-5.4",
    "gemini-2.5-pro",
    "openrouter/deepseek/deepseek-v4",
    "openrouter/moonshotai/kimi-k3.1",
    "openrouter/z-ai/glm-5.3",
    "ollama/qwen4:35b",
    "ollama/qwen3.5:9b",
]


def detect_local_ollama_models(ollama_host: str = "http://127.0.0.1:11434") -> list[str]:
    """Non-blocking (<250ms) probe to list locally pulled Ollama models as `ollama/<tag>`."""
    try:
        req = urllib.request.Request(f"{ollama_host.rstrip('/')}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=0.25) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            out: list[str] = []
            for m in data.get("models") or []:
                if isinstance(m, dict) and m.get("name"):
                    out.append(f"ollama/{m['name']}")
            return out
    except Exception:
        return []


def _enrich_report_for_ui(report_dict: dict[str, Any]) -> dict[str, Any]:
    """Attach normalized `oss_health` view fields consumed by `ui_assets.py`."""
    cells_out = []
    for c in report_dict.get("cells") or []:
        if not isinstance(c, dict):
            continue
        issues = c.get("oss_issues") or {}
        enriched = {
            **c,
            "oss_health": {
                "ok": bool(c.get("oss_health_ok", True)),
                "tool_json_errors": int(issues.get("malformed_tool_json", 0)),
                "context_truncation_warnings": int(issues.get("ollama_ctx_guarded", 0))
                + int(issues.get("thinking_arg_leaks", 0)),
                "error_spin_loops": int(issues.get("error_spin_loops", 0)),
                "scope_violations": int(issues.get("scope_violations", 0)),
            },
        }
        cells_out.append(enriched)
    return {
        **report_dict,
        "v4v_sealed": report_dict.get("v4v_calibrated_tasks", 0) == report_dict.get("task_count", 0)
        and report_dict.get("task_count", 0) > 0,
        "cells": cells_out,
    }


class HabitArenaUIServer:
    """Self-contained local web workspace for `habit ui` (`127.0.0.1` confined by default)."""

    def __init__(
        self,
        *,
        workspace_root: str | Path = ".",
        tasks_dir: str | Path | None = None,
        host: str = "127.0.0.1",
        port: int = 8790,
        upstream_handler: UpstreamCallback | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.habit_dir = self.workspace_root / ".habit"
        self.sources_cfg_path = self.habit_dir / "sources.json"
        self.harnesses_cfg_path = self.habit_dir / "harnesses.json"
        self.tasks_dir = Path(tasks_dir).resolve() if tasks_dir else (self.habit_dir / "tasks")
        self.latest_report_path = self.habit_dir / "latest_arena_report.json"

        self.host = host
        self._requested_port = port
        self._upstream_handler = upstream_handler

        self._lock = threading.Lock()
        self._discovered_by_id: dict[str, DiscoveredSession] = {}
        self._latest_report: dict[str, Any] = self._load_saved_report()
        self._spatial_campaigns: dict[str, dict[str, Any]] = {}
        self._spatial_critiques: dict[str, dict[str, Any]] = {}
        self._latest_spatial_assembly: str = "cx5_aero_vehicle"
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _get_or_create_spatial_campaign(self, assembly_id: str = "cx5_aero_vehicle") -> tuple[dict[str, Any], dict[str, Any]]:
        with self._lock:
            if assembly_id in self._spatial_campaigns:
                return self._spatial_campaigns[assembly_id], self._spatial_critiques.get(assembly_id, {})
        from .astra_multimodal import (
            DeicticViewportPin,
            MultimodalWatchListenInput,
            compile_watch_listen_critique,
        )

        example = SPATIAL_EXAMPLES[assembly_id]
        default_pins = [
            DeicticViewportPin(pin_id=f"pin_{i + 1}", timestamp_ms=900 + 1500 * i, zone_id=z, point_mm=point)
            for i, (z, point) in enumerate(example["pins"])
        ]
        crit = compile_watch_listen_critique(
            MultimodalWatchListenInput(
                assembly_id=assembly_id,
                transcript=example["prompt"],
                pins=default_pins,
            ),
            api_key="",
            prefer_codex_cli=False,
        )
        camp = run_coupled_multi_agent_campaign(assembly_id, critique=crit)
        crit_dict = crit.model_dump(mode="json")
        crit_dict["example"] = True
        with self._lock:
            # A concurrent submission takes precedence over the starter comparison.
            if assembly_id in self._spatial_campaigns:
                return self._spatial_campaigns[assembly_id], self._spatial_critiques[assembly_id]
            self._spatial_campaigns[assembly_id] = camp
            self._spatial_critiques[assembly_id] = crit_dict
            self._latest_spatial_assembly = assembly_id
        return camp, crit_dict

    def _load_saved_report(self) -> dict[str, Any]:
        if self.latest_report_path.is_file():
            try:
                return json.loads(self.latest_report_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    @property
    def port(self) -> int:
        if self._server is None:
            return self._requested_port
        return int(self._server.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _list_tasks_summary(self) -> list[dict[str, Any]]:
        if not self.tasks_dir.is_dir():
            return []
        out = []
        for task, vault in load_arena_tasks(self.tasks_dir):
            out.append(
                {
                    "task_id": task.task_id,
                    "title": task.title or task.instruction[:80],
                    "instruction": task.instruction,
                    "mode": task.mode,
                    "source_id": task.source_id,
                    "v4v_calibrated": task.v4v_calibrated,
                    "test_commands": vault.test_commands,
                }
            )
        return out

    def _build_overview(self) -> dict[str, Any]:
        _specs, statuses = resolve_session_sources(config_path=self.sources_cfg_path)
        local_ollama = detect_local_ollama_models()
        models = list(dict.fromkeys([*local_ollama, *DEFAULT_MODEL_PRESETS]))
        with self._lock:
            sessions = [s.to_summary_dict() for s in self._discovered_by_id.values()]
            latest = dict(self._latest_report)
        return {
            "workspace_root": str(self.workspace_root),
            "out_dir": str(self.tasks_dir),
            "sources": [st.to_dict() for st in statuses],
            "sessions": sessions,
            "tasks": self._list_tasks_summary(),
            "harnesses": list_harnesses_status(self.harnesses_cfg_path),
            "models": models,
            "latest_report": _enrich_report_for_ui(latest) if latest else {},
        }

    def _is_trusted_local_request(self, method: str, headers: dict[str, str]) -> tuple[bool, int, str]:
        """Defend local `habit ui` against cross-origin browser CSRF and DNS-rebinding attacks."""
        allowed_hosts = {self.host.lower(), "127.0.0.1", "localhost", "[::1]", "::1"}
        raw_host = (headers.get("Host") or headers.get("host") or "").strip().lower()
        if raw_host:
            host_only = raw_host.split("]")[0] + "]" if raw_host.startswith("[") else raw_host.split(":")[0]
            if host_only not in allowed_hosts:
                return False, 403, f"Blocked untrusted Host header ({host_only}) against DNS rebinding"

        if method == "POST":
            sec_site = (headers.get("Sec-Fetch-Site") or headers.get("sec-fetch-site") or "").strip().lower()
            if sec_site == "cross-site":
                return False, 403, "Blocked cross-site browser POST request (CSRF guard)"

            origin = (headers.get("Origin") or headers.get("origin") or "").strip().lower()
            if origin:
                if origin == "null":
                    return False, 403, "Blocked null Origin POST request (CSRF guard)"
                parsed_o = urllib.parse.urlparse(origin)
                o_host = (parsed_o.hostname or "").lower()
                if f"[{o_host}]" not in allowed_hosts and o_host not in allowed_hosts:
                    return False, 403, f"Blocked cross-origin POST from {origin}"

            ctype = (headers.get("Content-Type") or headers.get("content-type") or "").strip().lower()
            if not ctype.startswith("application/json"):
                return False, 415, "POST endpoints require Content-Type: application/json"

        return True, 200, ""

    def handle_request(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, str, bytes]:
        """Dispatch HTTP request and return `(status_code, content_type, payload_bytes)`."""
        parsed = urllib.parse.urlparse(raw_path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        def _json_resp(code: int, obj: Any) -> tuple[int, str, bytes]:
            return code, "application/json; charset=utf-8", json.dumps(obj, default=str).encode("utf-8")

        if headers is not None:
            ok_req, err_code, err_reason = self._is_trusted_local_request(method, headers)
            if not ok_req:
                return _json_resp(err_code, {"error": err_reason})

        if method == "GET" and path in {"/", "/index.html"}:
            boot = json.dumps({"out_dir": str(self.tasks_dir)})
            html_doc = render_arena_ui_html(boot)
            return 200, "text/html; charset=utf-8", html_doc.encode("utf-8")

        if method == "GET" and path == "/favicon.ico":
            fav_svg = RTRVR_MARK.replace(
                'fill="none"', 'fill="none" style="background:#F2EFE8;border-radius:22%"', 1
            )
            return 200, "image/svg+xml; charset=utf-8", fav_svg.encode("utf-8")

        if method == "GET" and path == "/healthz":
            return _json_resp(200, {"status": "ok", "workspace_root": str(self.workspace_root)})

        if method == "GET" and path == "/api/overview":
            return _json_resp(200, self._build_overview())

        if method == "GET" and path == "/api/sources":
            _specs, statuses = resolve_session_sources(config_path=self.sources_cfg_path)
            return _json_resp(200, {"sources": [st.to_dict() for st in statuses]})

        if method == "GET" and path == "/api/tasks":
            return _json_resp(200, {"tasks": self._list_tasks_summary()})

        if method == "GET" and path == "/api/harnesses":
            return _json_resp(200, {"harnesses": list_harnesses_status(self.harnesses_cfg_path)})

        if method == "GET" and path == "/api/arena/latest":
            with self._lock:
                rep = _enrich_report_for_ui(self._latest_report) if self._latest_report else {}
            return _json_resp(200, {"report": rep})

        if method == "GET" and path in {"/spatial", "/spatial/", "/api/spatial/session"}:
            req_aid = (query.get("assembly_id") or [self._latest_spatial_assembly])[0]
            try:
                camp, crit = self._get_or_create_spatial_campaign(req_aid)
            except KeyError:
                camp, crit = self._get_or_create_spatial_campaign("cx5_aero_vehicle")
            if path == "/api/spatial/session":
                return _json_resp(200, {"campaign": camp, "critique": crit})
            boot = json.dumps(
                {
                    "assemblies": list_spatial_assemblies(),
                    "initial_campaign": camp,
                    "initial_critique": crit,
                }
            )
            html_doc = render_spatial_studio_html(boot)
            return 200, "text/html; charset=utf-8", html_doc.encode("utf-8")

        if method == "GET" and path == "/api/spatial/assemblies":
            return _json_resp(200, {"assemblies": list_spatial_assemblies()})

        if method == "GET" and path.startswith("/api/spatial/export/"):
            artifact_name = path.removeprefix("/api/spatial/export/")
            req_aid = (query.get("assembly_id") or [self._latest_spatial_assembly])[0]
            try:
                camp, _crit = self._get_or_create_spatial_campaign(req_aid)
            except KeyError:
                return _json_resp(404, {"error": f"Unknown assembly_id: {req_aid}"})
            # Another tab may have replaced the cached run for this assembly.
            expected = (query.get("receipt") or [""])[0]
            receipt = camp["regimes"]["habit_coupled_swarm"]["verdict"]["receipt"]
            if expected and expected != receipt["receipt_id"]:
                return _json_resp(409, {"error": "This comparison has been replaced. Run it again before downloading."})
            opt_params = camp["sealed_vault"]["oracle_reference_parameters"]
            asm_obj = build_spatial_assembly(req_aid, opt_params)
            if artifact_name == "part.step":
                return 200, "application/step; charset=utf-8", export_iso_step(asm_obj).encode("utf-8")
            if artifact_name == "part.glb":
                return 200, "model/gltf-binary", export_glb_binary(asm_obj)
            if artifact_name == "part.stl":
                return 200, "model/stl", export_binary_stl(asm_obj)
            if artifact_name == "blueprint.svg":
                return 200, "image/svg+xml; charset=utf-8", export_engineering_drawing_svg(asm_obj).encode("utf-8")
            if artifact_name == "SKILL.md":
                md = camp["public_task"].get("codex_skill_md") or ""
                return 200, "text/markdown; charset=utf-8", md.encode("utf-8")
            if artifact_name == "scorecard.svg":
                theme = (query.get("theme") or ["obsidian"])[0]
                if theme not in {"obsidian", "paper"}:
                    theme = "obsidian"
                svg = render_release_scorecard_svg(camp["arena_report"], theme=theme)
                return 200, "image/svg+xml; charset=utf-8", svg.encode("utf-8")
            if artifact_name == "harbor.zip":
                pub_obj = PublicSpatialTask.model_validate(camp["public_task"])
                vault_obj = SealedSpatialVault.model_validate(camp["sealed_vault"])
                zip_bytes = export_spatial_harbor_zip_bytes(pub_obj, vault_obj, arena_report=camp["arena_report"])
                return 200, "application/zip", zip_bytes
            return _json_resp(404, {"error": f"Unknown spatial artifact: {artifact_name}"})

        if method == "GET" and path == "/api/scorecard.svg":
            theme = (query.get("theme") or ["obsidian"])[0]
            if theme not in {"obsidian", "paper"}:
                theme = "obsidian"
            with self._lock:
                rep = _enrich_report_for_ui(self._latest_report) if self._latest_report else {"suite_name": "Habit Arena", "task_count": 0, "cells": []}
            svg = render_release_scorecard_svg(rep, theme=theme)
            return 200, "image/svg+xml; charset=utf-8", svg.encode("utf-8")

        # POST JSON endpoints
        try:
            payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
        except json.JSONDecodeError:
            return _json_resp(400, {"error": "Request body must be valid JSON"})

        if method == "POST" and path == "/api/sources":
            try:
                current = {s.source_id: s for s in load_sources_config(self.sources_cfg_path)}
                if isinstance(payload.get("sources"), list):
                    updated_list = [SessionSourceSpec.model_validate(item) for item in payload["sources"]]
                    save_sources_config(updated_list, self.sources_cfg_path)
                elif isinstance(payload.get("upsert"), dict):
                    up = SessionSourceSpec.model_validate(payload["upsert"])
                    up.confidence = "user_configured"
                    current[up.source_id] = up
                    save_sources_config(list(current.values()), self.sources_cfg_path)
                _specs, statuses = resolve_session_sources(config_path=self.sources_cfg_path)
                return _json_resp(200, {"sources": [st.to_dict() for st in statuses]})
            except Exception as exc:
                return _json_resp(400, {"error": str(exc)})

        if method == "POST" and path == "/api/discover":
            limit = int(payload.get("limit") or 40)
            only_flagged = bool(payload.get("only_flagged", True))
            sessions, statuses = discover_sessions(
                only_flagged=only_flagged,
                limit=limit,
                config_path=self.sources_cfg_path,
            )
            with self._lock:
                self._discovered_by_id = {s.session_id: s for s in sessions}
            return _json_resp(
                200,
                {
                    "sources": [st.to_dict() for st in statuses],
                    "sessions": [s.to_summary_dict() for s in sessions],
                },
            )

        if method == "POST" and path == "/api/compile":
            try:
                req_ids = set(payload.get("session_ids") or [])
                raw_out = str(payload.get("out_dir") or self.tasks_dir)
                try:
                    out_p = resolve_confined_path(raw_out, self.workspace_root, must_exist=False)
                except Exception:
                    out_p = self.tasks_dir

                with self._lock:
                    if not self._discovered_by_id:
                        discovered, _ = discover_sessions(only_flagged=False, limit=100, config_path=self.sources_cfg_path)
                        self._discovered_by_id = {s.session_id: s for s in discovered}
                    chosen = [s for sid, s in self._discovered_by_id.items() if not req_ids or sid in req_ids]

                compiled_tasks = []
                v4v_checks = []
                compile_errors = []
                for sess in chosen:
                    try:
                        task, vault, v4v = compile_session_to_arena_task(sess, scrub_pii=True, calibrate_v4v=True)
                        save_arena_task(task, vault, out_p)
                        compiled_tasks.append(
                            {
                                "task_id": task.task_id,
                                "title": task.title,
                                "instruction": task.instruction,
                                "mode": task.mode,
                                "v4v_calibrated": task.v4v_calibrated,
                            }
                        )
                        if v4v is not None:
                            v4v_checks.append(
                                {
                                    "task_id": task.task_id,
                                    "title": task.title,
                                    "v4v_passed": v4v.calibrated,
                                    "failed_run_score": v4v.baseline_reward,
                                    "human_fix_score": v4v.reference_reward,
                                    "detail": v4v.detail,
                                }
                            )
                    except Exception as item_exc:
                        compile_errors.append(f"{sess.session_id}: {item_exc}")
                if not compiled_tasks and compile_errors:
                    return _json_resp(400, {"error": "; ".join(compile_errors[:3])})
                self.tasks_dir = out_p
                return _json_resp(200, {"tasks": compiled_tasks, "v4v_checks": v4v_checks, "warnings": compile_errors})
            except Exception as exc:
                return _json_resp(400, {"error": str(exc)})

        if method == "POST" and path == "/api/harnesses":
            try:
                existing = {h.harness_id: h for h in load_harnesses_config(self.harnesses_cfg_path)}
                if "command_template" in payload and isinstance(payload["command_template"], str):
                    cmd_str = payload["command_template"]
                    hid = str(payload.get("harness_id") or payload.get("display_name") or "custom-cli")
                    proto = str(payload.get("protocol") or "auto")
                    sp = parse_custom_harness_arg(f"{hid}={cmd_str}:{proto}")
                    if payload.get("display_name"):
                        sp.display_name = str(payload["display_name"])
                else:
                    sp = HarnessAdapterSpec.model_validate(payload)
                existing[sp.harness_id] = sp
                save_harnesses_config(list(existing.values()), self.harnesses_cfg_path)
                return _json_resp(200, {"harnesses": list_harnesses_status(self.harnesses_cfg_path)})
            except Exception as exc:
                return _json_resp(400, {"error": str(exc)})

        if method == "POST" and path == "/api/arena/run":
            try:
                all_pairs = load_arena_tasks(self.tasks_dir)
                wanted_ids = set(payload.get("task_ids") or [])
                selected_pairs = [(t, v) for (t, v) in all_pairs if not wanted_ids or t.task_id in wanted_ids]
                if not selected_pairs:
                    return _json_resp(400, {"error": "No compiled Arena tasks found. Compile sessions first."})

                harnesses = list(payload.get("harnesses") or ["habit-mcp"])
                models = list(payload.get("models") or ["claude-sonnet-4-6"])
                trials_k = max(1, int(payload.get("trials_k") or 1))
                max_spend = float(payload.get("max_trial_spend_usd") or 2.00)

                rep: ArenaMatrixReport = run_arena_matrix(
                    selected_pairs,
                    harnesses=harnesses,
                    models=models,
                    trials_k=trials_k,
                    max_trial_spend_usd=max_spend,
                    harnesses_config_path=self.harnesses_cfg_path,
                    upstream_handler=self._upstream_handler,
                )
                enriched = _enrich_report_for_ui(rep.to_dict())
                self.latest_report_path.parent.mkdir(parents=True, exist_ok=True)
                self.latest_report_path.write_text(json.dumps(enriched, indent=2) + "\n", encoding="utf-8")
                with self._lock:
                    self._latest_report = enriched
                return _json_resp(200, {"report": enriched})
            except Exception as exc:
                return _json_resp(400, {"error": str(exc)})

        if method == "POST" and path == "/api/rules/optimize":
            try:
                raw_rules_p = str(payload.get("rules_path") or "CLAUDE.md")
                confined_rules = resolve_confined_path(raw_rules_p, self.workspace_root, must_exist=True)
                all_pairs = load_arena_tasks(self.tasks_dir)
                if not all_pairs:
                    return _json_resp(400, {"error": "Compile at least one Arena task before optimizing rules."})
                harness = str(payload.get("harness") or "habit-mcp")
                model = str(payload.get("model") or "claude-sonnet-4-6")

                opt = optimize_context_rules(
                    confined_rules,
                    all_pairs,
                    harness=harness,
                    model=model,
                    upstream_handler=self._upstream_handler,
                )
                prune_list = [
                    {
                        "heading": s.heading,
                        "reason": f"Pass delta {s.pass_rate_delta * 100:+.1f}%, cost delta {s.token_cost_delta_pct:+.1f}% ({s.verdict})",
                    }
                    for s in opt.sections
                    if s.verdict != "keep_helpful"
                ]
                keep_list = [
                    {
                        "heading": s.heading,
                        "reason": f"Lifted pass rate by {s.pass_rate_delta * 100:+.1f}%",
                    }
                    for s in opt.sections
                    if s.verdict == "keep_helpful"
                ] + [{"heading": r, "reason": "Verified steering rule lift"} for r in opt.admitted_steering_rules]

                ui_payload = {
                    **opt.to_dict(),
                    "baseline": {
                        "pass_at_1": opt.bare_pass_at_1,
                        "tokens": opt.bare_mean_tokens,
                        "mean_cost_usd": opt.bare_mean_cost_usd,
                    },
                    "current": {
                        "pass_at_1": opt.current_pass_at_1,
                        "tokens": opt.current_mean_tokens,
                        "mean_cost_usd": opt.current_mean_cost_usd,
                    },
                    "optimized": {
                        "pass_at_1": opt.optimized_pass_at_1,
                        "tokens": opt.optimized_mean_tokens,
                        "mean_cost_usd": opt.optimized_mean_cost_usd,
                    },
                    "prune_sections": prune_list,
                    "keep_sections": keep_list,
                }
                return _json_resp(200, {"report": ui_payload})
            except Exception as exc:
                return _json_resp(400, {"error": str(exc)})

        if method == "POST" and path == "/api/spatial/campaign":
            try:
                from .astra_multimodal import (
                    MultimodalWatchListenInput,
                    compile_watch_listen_critique,
                )

                aid = str(payload.get("assembly_id") or "cx5_aero_vehicle")
                specs = next((item for item in list_spatial_assemblies() if item["assembly_id"] == aid), None)
                if not specs:
                    return _json_resp(400, {"error": "Select a supported assembly."})
                wl_input = MultimodalWatchListenInput.model_validate(
                    {
                        "assembly_id": aid,
                        "available_zones": [zone["zone_id"] for zone in specs["zones"]],
                        "parameter_names": [param["name"] for param in specs["params"]],
                        "transcript": str(payload.get("transcript") or ""),
                        "pins": payload.get("pins") or [],
                        "viewport_frames_b64": payload.get("viewport_frames_b64") or [],
                        "webcam_frame_b64": payload.get("webcam_frame_b64"),
                        "audio_b64": payload.get("audio_b64"),
                        "audio_format": str(payload.get("audio_format") or "webm"),
                        "prosody": payload.get("prosody") or {},
                        "video_b64": payload.get("video_b64"),
                        "video_format": payload.get("video_format") or "webm",
                        "fast": bool(payload.get("fast")),
                    }
                )
                force_det = bool(payload.get("force_deterministic", False))
                api_key = "" if force_det else (str(payload.get("api_key") or "").strip() or None)
                prefer_codex = False if force_det else bool(payload.get("prefer_codex_cli", False))
                crit = compile_watch_listen_critique(
                    wl_input,
                    api_key=api_key,
                    prefer_codex_cli=prefer_codex,
                )
                crit_dict = crit.model_dump(mode="json")
                if crit.barge_in_halted:
                    return _json_resp(200, {"critique": crit_dict, "campaign": None})
                if not wl_input.transcript.strip() and crit.provider_used == "deterministic_spatial_compiler":
                    return _json_resp(400, {"error": "Astra was unavailable. Add text to run the local compiler."})
                if wl_input.video_b64 and not wl_input.transcript.strip() and not crit.video_reads:
                    return _json_resp(400, {"error": "No video read was confirmed. Add your instructions as text."})
                crit_dict.update(
                    transcript=wl_input.transcript,
                    video_attached=bool(wl_input.video_b64),
                    pins=[pin.model_dump(mode="json") for pin in wl_input.pins],
                    prosody=wl_input.prosody.model_dump(mode="json"),
                    locked=bool(payload.get("lock_protected_zones")),
                )
                camp = run_coupled_multi_agent_campaign(
                    aid,
                    critique=crit,
                    lock_protected_zones=bool(payload.get("lock_protected_zones", False)),
                )
                with self._lock:
                    self._spatial_campaigns[aid] = camp
                    self._spatial_critiques[aid] = crit_dict
                    self._latest_spatial_assembly = aid
                return _json_resp(200, {"critique": crit_dict, "campaign": camp})
            except (ValueError, TypeError, KeyError, OverflowError):
                return _json_resp(400, {"error": "Check the instructions, pins and recording format, then try again."})

        if method == "POST" and path == "/api/spatial/evaluate":
            try:
                aid = str(payload.get("assembly_id") or "cx5_aero_vehicle")
                params = payload.get("parameters") if isinstance(payload.get("parameters"), dict) else None
                asm = build_spatial_assembly(aid, params)
                return _json_resp(200, {"assembly": asm.model_dump(mode="json")})
            except Exception as exc:
                return _json_resp(400, {"error": str(exc)})

        if method == "POST" and path == "/api/spatial/realtime/offer":
            try:
                from .astra_multimodal import create_astra_webrtc_realtime_answer

                sdp = str(payload.get("sdp") or "")
                key = str(payload.get("api_key") or "").strip() or None
                ans = create_astra_webrtc_realtime_answer(sdp, api_key=key)
                return _json_resp(200, ans)
            except Exception as exc:
                return _json_resp(400, {"error": str(exc)})

        return _json_resp(404, {"error": f"Unknown endpoint: {method} {path}"})

    def start(self, *, open_browser: bool = False) -> "HabitArenaUIServer":
        srv_ref = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
                return

            def _serve(self, method: str) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                if length > MAX_MCP_FRAME_BYTES:
                    err_raw = json.dumps({"error": "Payload exceeds 4 MiB UI limit"}).encode("utf-8")
                    self.send_response(413)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(err_raw)))
                    self.end_headers()
                    self.wfile.write(err_raw)
                    return
                body = self.rfile.read(length) if length > 0 else b""
                hdrs = {k: v for k, v in self.headers.items()}
                code, ctype, raw_out = srv_ref.handle_request(method, self.path, body, headers=hdrs)
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(raw_out)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
                if ctype.startswith("image/svg+xml") and "blueprint" not in self.path:
                    self.send_header("Content-Disposition", 'inline; filename="habit-arena-scorecard.svg"')
                elif self.path.startswith("/api/spatial/export/harbor.zip"):
                    self.send_header("Content-Disposition", 'attachment; filename="habit-spatial-harbor-v1.4.zip"')
                elif self.path.startswith("/api/spatial/export/part.step"):
                    self.send_header("Content-Disposition", 'attachment; filename="habit-spatial-optimized.step"')
                elif self.path.startswith("/api/spatial/export/part.glb"):
                    self.send_header("Content-Disposition", 'attachment; filename="habit-spatial-optimized.glb"')
                elif self.path.startswith("/api/spatial/export/part.stl"):
                    self.send_header("Content-Disposition", 'attachment; filename="habit-spatial-optimized.stl"')
                elif self.path.startswith("/api/spatial/export/SKILL.md"):
                    self.send_header("Content-Disposition", 'attachment; filename="SKILL.md"')
                self.end_headers()
                self.wfile.write(raw_out)

            def do_GET(self) -> None:  # noqa: N802
                self._serve("GET")

            def do_POST(self) -> None:  # noqa: N802
                self._serve("POST")

        self._server = ThreadingHTTPServer((self.host, self._requested_port), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        if open_browser:
            try:
                webbrowser.open(self.url)
            except Exception:
                pass
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "HabitArenaUIServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

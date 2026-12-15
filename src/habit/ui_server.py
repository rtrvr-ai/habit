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
from .ui_assets import render_arena_ui_html, render_release_scorecard_svg

DEFAULT_MODEL_PRESETS = [
    "claude-sonnet-4-6",
    "claude-opus-4-6",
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
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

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
            fav_svg = (
                '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
                '<rect width="32" height="32" rx="7" fill="#171715"/>'
                '<path d="M9 8v16M23 8v16M9 16h14" stroke="#f5f3ec" stroke-width="3.2" stroke-linecap="round"/>'
                '<circle cx="23" cy="9" r="3" fill="#00ad68"/>'
                "</svg>"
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
                if ctype.startswith("image/svg+xml"):
                    self.send_header("Content-Disposition", 'inline; filename="habit-arena-scorecard.svg"')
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

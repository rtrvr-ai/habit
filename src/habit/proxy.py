"""Model-Gateway HTTP Capture Proxy (`habit proxy`) for Black-Box CLI Harnesses & Zero-Key Sandboxes.

Speaks OpenAI (`/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`) wire protocols so
unmodified black-box agents (Claude Code, Codex CLI, OpenCode, LangGraph, browser agents) can run inside
keyless sandboxes using phase-scoped `hb_trial_*` tokens while the proxy:
1. Keeps real provider API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`) strictly outside the sandbox.
2. Enforces per-trial USD spend caps (`--max-trial-spend`), returning `HTTP 429 trial_spend_cap_exceeded`.
3. Streams every turn, reasoning block, and tool call directly into `EpisodeIR` JSONL traces.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from .ingest import _split_thought, estimate_turn_cost
from .ir import EpisodeIR, EventRecord

UpstreamCallback = Callable[[str, dict[str, Any], dict[str, str]], tuple[int, dict[str, Any]]]


@dataclass
class TrialSessionState:
    trial_token: str
    episode_id: str
    task_id: str = "proxied_agent_task"
    app_name: str = "model_gateway"
    instruction: str = ""
    model: str = "unknown"
    spend_usd: float = 0.0
    turn_count: int = 0
    capped: bool = False
    events: list[EventRecord] = field(default_factory=list)


class HabitModelGatewayProxy:
    """Thread-safe local HTTP Model Gateway & `EpisodeIR` Trajectory Capture Proxy."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        max_trial_spend_usd: float = 2.00,
        trace_out_path: str | Path | None = None,
        openai_base_url: str = "https://api.openai.com",
        anthropic_base_url: str = "https://api.anthropic.com",
        openai_api_key: str | None = None,
        anthropic_api_key: str | None = None,
        allowed_trial_tokens: set[str] | None = None,
        upstream_handler: UpstreamCallback | None = None,
    ) -> None:
        self.host = host
        self._requested_port = port
        self.max_trial_spend_usd = max_trial_spend_usd
        self.trace_out_path = Path(trace_out_path) if trace_out_path else None
        self.openai_base_url = openai_base_url.rstrip("/")
        self.anthropic_base_url = anthropic_base_url.rstrip("/")
        self._openai_key = openai_api_key if openai_api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self._anthropic_key = (
            anthropic_api_key if anthropic_api_key is not None else os.environ.get("ANTHROPIC_API_KEY", "")
        )
        self.allowed_trial_tokens = set(allowed_trial_tokens) if allowed_trial_tokens else None
        self._upstream_handler = upstream_handler

        self._lock = threading.Lock()
        self._trials: dict[str, TrialSessionState] = {}
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def issue_trial_token(self, task_id: str = "proxied_agent_task", app_name: str = "model_gateway") -> str:
        token = f"hb_trial_{uuid4().hex[:16]}"
        with self._lock:
            if self.allowed_trial_tokens is not None:
                self.allowed_trial_tokens.add(token)
            self._trials[token] = TrialSessionState(
                trial_token=token,
                episode_id=f"ep_{token[-12:]}",
                task_id=task_id,
                app_name=app_name,
            )
        return token

    @property
    def port(self) -> int:
        if self._server is None:
            return self._requested_port
        return int(self._server.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _scrub_secrets(self, text: str) -> str:
        out = text
        for secret in (self._openai_key, self._anthropic_key):
            if secret and len(secret) >= 6 and secret in out:
                out = out.replace(secret, "[REDACTED_GATEWAY_KEY]")
        return out

    def _extract_trial_token(self, headers: dict[str, str]) -> str:
        auth = headers.get("authorization") or headers.get("Authorization") or ""
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        x_key = headers.get("x-api-key") or headers.get("X-Api-Key") or ""
        if x_key:
            return x_key.strip()
        return "hb_trial_default"

    def _forward_upstream(self, path: str, body: dict[str, Any], headers: dict[str, str]) -> tuple[int, dict[str, Any]]:
        if self._upstream_handler is not None:
            return self._upstream_handler(path, body, headers)

        is_anthropic = path.startswith("/v1/messages")
        target_url = f"{self.anthropic_base_url if is_anthropic else self.openai_base_url}{path}"
        req_headers = {"Content-Type": "application/json"}
        if is_anthropic:
            if not self._anthropic_key:
                return 502, {"error": {"code": "missing_gateway_key", "message": "ANTHROPIC_API_KEY not configured on gateway"}}
            req_headers["x-api-key"] = self._anthropic_key
            req_headers["anthropic-version"] = headers.get("anthropic-version", "2023-06-01")
        else:
            if not self._openai_key:
                return 502, {"error": {"code": "missing_gateway_key", "message": "OPENAI_API_KEY not configured on gateway"}}
            req_headers["Authorization"] = f"Bearer {self._openai_key}"

        req = urllib.request.Request(
            target_url,
            data=json.dumps(body).encode("utf-8"),
            headers=req_headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                raw_bytes = resp.read()
                return resp.status, json.loads(raw_bytes.decode("utf-8"))
        except urllib.error.HTTPError as herr:
            err_text = self._scrub_secrets(herr.read().decode("utf-8", errors="replace"))
            try:
                return herr.code, json.loads(err_text)
            except json.JSONDecodeError:
                return herr.code, {"error": {"code": f"upstream_http_{herr.code}", "message": err_text}}
        except Exception as exc:
            return 502, {"error": {"code": "upstream_transport_error", "message": self._scrub_secrets(str(exc))}}

    def _record_turn(
        self,
        trial: TrialSessionState,
        path: str,
        req_body: dict[str, Any],
        resp_body: dict[str, Any],
        latency_ms: float,
    ) -> float:
        model = str(resp_body.get("model") or req_body.get("model") or trial.model or "gateway-model")
        trial.model = model

        # Capture user instruction and latest tool results from request messages/input
        messages = req_body.get("messages") or req_body.get("input") or []
        if isinstance(messages, str) and not trial.instruction:
            trial.instruction = messages
        elif isinstance(messages, list):
            for m in messages:
                if not isinstance(m, dict):
                    continue
                role = m.get("role", "")
                content = m.get("content", "")
                if role == "user" and not trial.instruction and isinstance(content, str) and content.strip():
                    trial.instruction = content.strip()
            # Check if trailing message(s) are tool results from the previous step
            if messages and isinstance(messages[-1], dict):
                last_m = messages[-1]
                if last_m.get("role") == "tool":
                    raw_out = last_m.get("content", "")
                    try:
                        parsed_out = json.loads(raw_out) if isinstance(raw_out, str) else raw_out
                    except json.JSONDecodeError:
                        parsed_out = raw_out
                    trial.events.append(
                        EventRecord(
                            step_index=len(trial.events),
                            actor="tool",
                            kind="tool_result",
                            tool_name=str(last_m.get("name") or "tool"),
                            output=parsed_out,
                        )
                    )
                elif last_m.get("role") == "user" and isinstance(last_m.get("content"), list):
                    for part in last_m["content"]:
                        if isinstance(part, dict) and part.get("type") == "tool_result":
                            raw_out = part.get("content", "")
                            try:
                                parsed_out = json.loads(raw_out) if isinstance(raw_out, str) else raw_out
                            except json.JSONDecodeError:
                                parsed_out = raw_out
                            trial.events.append(
                                EventRecord(
                                    step_index=len(trial.events),
                                    actor="tool",
                                    kind="tool_result",
                                    tool_name=str(part.get("name") or "tool"),
                                    output=parsed_out,
                                )
                            )

        usage = resp_body.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        out_tok = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        turn_cost = estimate_turn_cost(model, in_tok, out_tok)

        thought = ""
        resp_text = ""
        tool_calls_out: list[tuple[str, dict[str, Any]]] = []
        finish_reason = "stop"

        if path.startswith("/v1/messages"):
            # Anthropic Messages wire format
            raw_stop = str(resp_body.get("stop_reason") or "end_turn")
            finish_reason = "tool_calls" if raw_stop == "tool_use" else ("max_tokens" if raw_stop == "max_tokens" else "stop")
            for block in resp_body.get("content") or []:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "thinking":
                    thought = (thought + "\n" + str(block.get("thinking") or "")).strip()
                elif btype == "text":
                    resp_text = (resp_text + " " + str(block.get("text") or "")).strip()
                elif btype == "tool_use":
                    tool_calls_out.append((str(block.get("name") or "tool"), dict(block.get("input") or {})))
        elif path.startswith("/v1/responses"):
            # OpenAI Responses API format
            for item in resp_body.get("output") or []:
                if not isinstance(item, dict):
                    continue
                itype = item.get("type")
                if itype == "reasoning":
                    summary = item.get("summary") or []
                    thought = " ".join(str(s.get("text") or "") for s in summary if isinstance(s, dict)).strip()
                elif itype == "message":
                    for c in item.get("content") or []:
                        if isinstance(c, dict) and c.get("type") in {"output_text", "text"}:
                            resp_text = (resp_text + " " + str(c.get("text") or "")).strip()
                elif itype == "function_call":
                    raw_args = item.get("arguments") or "{}"
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except json.JSONDecodeError:
                        args = {"raw": raw_args}
                    tool_calls_out.append((str(item.get("name") or "tool"), args))
            if tool_calls_out:
                finish_reason = "tool_calls"
        else:
            # OpenAI Chat Completions format
            choice = (resp_body.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            raw_content = str(msg.get("content") or "")
            inline_th, clean_txt = _split_thought(raw_content)
            thought = str(msg.get("reasoning_content") or inline_th)
            resp_text = clean_txt
            raw_fr = str(choice.get("finish_reason") or ("tool_calls" if msg.get("tool_calls") else "stop"))
            finish_reason = raw_fr if raw_fr in {"stop", "tool_calls", "length", "max_tokens", "error"} else "stop"
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments") or "{}"
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except json.JSONDecodeError:
                    args = {"raw": raw_args}
                tool_calls_out.append((str(fn.get("name") or "tool"), args))

        trial.events.append(
            EventRecord(
                step_index=len(trial.events),
                actor="agent",
                kind="model_turn",
                thought=thought,
                response_text=resp_text,
                finish_reason=finish_reason,  # type: ignore[arg-type]
                input_tokens=in_tok,
                output_tokens=out_tok,
                cost_usd=turn_cost,
                latency_ms=round(latency_ms, 3),
            )
        )
        for t_name, t_args in tool_calls_out:
            kind = "submit" if t_name in {"submit", "answer_task", "finish"} else "tool_call"
            trial.events.append(
                EventRecord(
                    step_index=len(trial.events),
                    actor="agent",
                    kind=kind,  # type: ignore[arg-type]
                    tool_name=t_name,
                    arguments=t_args,
                )
            )

        trial.spend_usd = round(trial.spend_usd + turn_cost, 6)
        trial.turn_count += 1
        return turn_cost

    def _trial_to_episode(self, trial: TrialSessionState) -> EpisodeIR:
        return EpisodeIR(
            episode_id=trial.episode_id,
            task_id=trial.task_id,
            app_name=trial.app_name,
            instruction=trial.instruction or "Gateway-captured agent session",
            model=trial.model,
            source_protocol="openai",
            events=list(trial.events),
            claimed_success=not trial.capped,
            metadata={
                "trial_token_prefix": trial.trial_token[:12],
                "spend_usd": trial.spend_usd,
                "spend_cap_exceeded": trial.capped,
            },
        )

    def flush_jsonl(self) -> Path | None:
        """Write all captured trial trajectories as `EpisodeIR` JSONL to `trace_out_path`."""
        if self.trace_out_path is None:
            return None
        episodes = self.export_episodes()
        self.trace_out_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(ep.model_dump(mode="json"), sort_keys=True) for ep in episodes]
        self.trace_out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return self.trace_out_path

    def export_episodes(self) -> list[EpisodeIR]:
        with self._lock:
            return [self._trial_to_episode(t) for t in self._trials.values() if t.events]

    def handle_json_rpc_or_rest(
        self,
        method: str,
        path: str,
        headers: dict[str, str],
        raw_body: bytes,
    ) -> tuple[int, dict[str, Any]]:
        if method == "GET" and path == "/healthz":
            return 200, {"status": "ok", "max_trial_spend_usd": self.max_trial_spend_usd}

        if method == "GET" and path.startswith("/v1/trials/"):
            tok = path.split("/v1/trials/", 1)[1].split("/")[0]
            with self._lock:
                st = self._trials.get(tok)
                if st is None:
                    return 404, {"error": {"code": "unknown_trial", "message": f"Unknown trial {tok}"}}
                return 200, {
                    "trial_token_prefix": tok[:12],
                    "episode_id": st.episode_id,
                    "spend_usd": st.spend_usd,
                    "turn_count": st.turn_count,
                    "capped": st.capped,
                }

        if method != "POST" or path not in {"/v1/chat/completions", "/v1/responses", "/v1/messages"}:
            return 404, {"error": {"code": "not_found", "message": f"Unsupported gateway endpoint {method} {path}"}}

        token = self._extract_trial_token(headers)
        with self._lock:
            if self.allowed_trial_tokens is not None and token not in self.allowed_trial_tokens:
                return 401, {"error": {"code": "invalid_trial_token", "message": "Unrecognized sandbox trial token"}}
            trial = self._trials.get(token)
            if trial is None:
                ep_hdr = headers.get("x-habit-episode-id") or headers.get("X-Habit-Episode-Id") or f"ep_{uuid4().hex[:10]}"
                task_hdr = headers.get("x-habit-task-id") or headers.get("X-Habit-Task-Id") or "proxied_agent_task"
                app_hdr = headers.get("x-habit-app-name") or headers.get("X-Habit-App-Name") or "model_gateway"
                trial = TrialSessionState(
                    trial_token=token,
                    episode_id=ep_hdr,
                    task_id=task_hdr,
                    app_name=app_hdr,
                )
                self._trials[token] = trial
            if trial.spend_usd >= self.max_trial_spend_usd:
                trial.capped = True
                return 429, {
                    "error": {
                        "code": "trial_spend_cap_exceeded",
                        "message": f"Trial spend ${trial.spend_usd:.4f} reached cap ${self.max_trial_spend_usd:.4f}",
                    }
                }

        try:
            req_body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except json.JSONDecodeError:
            return 400, {"error": {"code": "invalid_json", "message": "Request body must be valid JSON"}}

        t0 = time.perf_counter()
        status, resp_body = self._forward_upstream(path, req_body, headers)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if 200 <= status < 300:
            with self._lock:
                self._record_turn(trial, path, req_body, resp_body, elapsed_ms)
                if trial.spend_usd >= self.max_trial_spend_usd:
                    trial.capped = True
            self.flush_jsonl()
        return status, resp_body

    def start(self) -> "HabitModelGatewayProxy":
        proxy_ref = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
                return

            def _dispatch(self, method: str) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b""
                hdrs = {k: v for k, v in self.headers.items()}
                code, payload = proxy_ref.handle_json_rpc_or_rest(method, self.path.split("?", 1)[0], hdrs, raw)
                encoded = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def do_GET(self) -> None:  # noqa: N802
                self._dispatch("GET")

            def do_POST(self) -> None:  # noqa: N802
                self._dispatch("POST")

        self._server = ThreadingHTTPServer((self.host, self._requested_port), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self.flush_jsonl()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "HabitModelGatewayProxy":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

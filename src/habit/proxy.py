"""Model-Gateway HTTP Capture Proxy (`habit proxy`) for Black-Box CLI Harnesses, OSS Routing & Zero-Key Sandboxes.

Speaks OpenAI (`/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`) wire protocols so
unmodified black-box agents (Claude Code, Codex CLI, OpenCode, Gemini CLI, Goose, custom CLIs, browser agents)
can run inside keyless sandboxes using phase-scoped `hb_trial_*` tokens while the proxy:
1. Keeps real provider API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY`)
   strictly outside the sandbox.
2. Enforces per-trial USD spend caps (`--max-trial-spend`), returning `HTTP 429 trial_spend_cap_exceeded`.
3. Transparently translates Anthropic `/v1/messages` <-> OpenAI `/v1/chat/completions` so closed harnesses
   (like Claude Code or Codex) can benchmark open-source models (`ollama/*`, `openrouter/*`, `vllm/*`) and
   auto-enforces `num_ctx >= 32768` on Ollama endpoints to prevent silent 4k context truncation.
4. Tracks Harness Wrapper Overhead tokens and OSS tool-call failure diagnostics (`malformed_tool_json`,
   `thinking_leak_in_args`) while streaming every turn into `EpisodeIR` JSONL traces.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from .ingest import _MODEL_PRICING_PER_1M, _split_thought, estimate_turn_cost
from .ir import EpisodeIR, EventRecord

UpstreamCallback = Callable[[str, dict[str, Any], dict[str, str]], tuple[int, dict[str, Any]]]

MAX_GATEWAY_BODY_BYTES = 32 * 1024 * 1024  # 32 MiB request body ceiling against OOM DoS

# Extend pricing fallback table for common 2026 OSS & frontier endpoints
_EXTENDED_OSS_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "ollama/": (0.0, 0.0),
    "vllm/": (0.05, 0.15),
    "deepseek": (0.27, 1.10),
    "kimi": (0.60, 2.50),
    "glm": (0.35, 1.40),
    "qwen4": (0.18, 0.54),
    "llama": (0.15, 0.45),
}


def estimate_gateway_cost(model: str, input_tokens: int, output_tokens: int, cache_read: int = 0, cache_write: int = 0) -> float:
    lower = (model or "").lower()
    for prefix, (in_r, out_r) in _EXTENDED_OSS_PRICING_PER_1M.items():
        if prefix in lower:
            eff_in = input_tokens + int(cache_read * 0.1) + int(cache_write * 1.25)
            return round((eff_in * in_r + output_tokens * out_r) / 1_000_000.0, 6)
    if any(k in lower for k in _MODEL_PRICING_PER_1M if k != "default"):
        eff_in = input_tokens + int(cache_read * 0.1) + int(cache_write * 1.25)
        return estimate_turn_cost(model, eff_in, output_tokens)
    return estimate_turn_cost(model, input_tokens, output_tokens)


@dataclass
class TrialDiagnostics:
    """Per-trial harness wrapper overhead and OSS model health telemetry."""

    first_turn_input_tokens: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    tool_schema_count: int = 0
    malformed_tool_json_count: int = 0
    thinking_leak_in_args_count: int = 0
    ollama_num_ctx_enforced: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrialSessionState:
    trial_token: str
    episode_id: str
    task_id: str = "proxied_agent_task"
    app_name: str = "model_gateway"
    instruction: str = ""
    model: str = "unknown"
    target_model_override: str = ""
    spend_usd: float = 0.0
    turn_count: int = 0
    capped: bool = False
    diagnostics: TrialDiagnostics = field(default_factory=TrialDiagnostics)
    events: list[EventRecord] = field(default_factory=list)


def anthropic_req_to_openai_chat(req: dict[str, Any], target_model: str) -> dict[str, Any]:
    """Translate Anthropic `POST /v1/messages` payload into OpenAI `/v1/chat/completions` format."""
    oa_msgs: list[dict[str, Any]] = []
    sys_val = req.get("system")
    if isinstance(sys_val, str) and sys_val.strip():
        oa_msgs.append({"role": "system", "content": sys_val})
    elif isinstance(sys_val, list):
        sys_txt = "\n".join(str(b.get("text") or "") for b in sys_val if isinstance(b, dict) and b.get("text"))
        if sys_txt.strip():
            oa_msgs.append({"role": "system", "content": sys_txt})

    for m in req.get("messages") or []:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user")
        content = m.get("content")
        if isinstance(content, str):
            oa_msgs.append({"role": role, "content": content})
        elif isinstance(content, list):
            if role == "assistant":
                txt_parts: list[str] = []
                t_calls: list[dict[str, Any]] = []
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    bt = blk.get("type")
                    if bt == "text" and blk.get("text"):
                        txt_parts.append(str(blk["text"]))
                    elif bt == "tool_use":
                        t_calls.append(
                            {
                                "id": str(blk.get("id") or f"call_{uuid4().hex[:8]}"),
                                "type": "function",
                                "function": {
                                    "name": str(blk.get("name") or "tool"),
                                    "arguments": json.dumps(blk.get("input") or {}),
                                },
                            }
                        )
                entry: dict[str, Any] = {"role": "assistant", "content": "\n".join(txt_parts) if txt_parts else None}
                if t_calls:
                    entry["tool_calls"] = t_calls
                oa_msgs.append(entry)
            else:
                user_txts: list[str] = []
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    bt = blk.get("type")
                    if bt == "tool_result":
                        tr_c = blk.get("content")
                        if isinstance(tr_c, list):
                            tr_s = "\n".join(str(x.get("text") or "") for x in tr_c if isinstance(x, dict))
                        else:
                            tr_s = str(tr_c if tr_c is not None else "")
                        oa_msgs.append(
                            {
                                "role": "tool",
                                "tool_call_id": str(blk.get("tool_use_id") or "call_0"),
                                "content": tr_s,
                            }
                        )
                    elif bt == "text" and blk.get("text"):
                        user_txts.append(str(blk["text"]))
                if user_txts:
                    oa_msgs.append({"role": "user", "content": "\n".join(user_txts)})

    out: dict[str, Any] = {
        "model": target_model,
        "messages": oa_msgs,
    }
    if req.get("max_tokens"):
        out["max_tokens"] = int(req["max_tokens"])
    if "temperature" in req:
        out["temperature"] = req["temperature"]

    anth_tools = req.get("tools") or []
    if isinstance(anth_tools, list) and anth_tools:
        oa_tools = []
        for t in anth_tools:
            if isinstance(t, dict) and t.get("name"):
                oa_tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": str(t["name"]),
                            "description": str(t.get("description") or ""),
                            "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                        },
                    }
                )
        if oa_tools:
            out["tools"] = oa_tools
    return out


def openai_resp_to_anthropic_msg(oa_resp: dict[str, Any], requested_model: str) -> tuple[dict[str, Any], int]:
    """Translate OpenAI `/v1/chat/completions` response back into Anthropic `/v1/messages` format."""
    choice = (oa_resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    raw_txt = str(msg.get("content") or "")
    inline_th, clean_txt = _split_thought(raw_txt)
    thought = str(msg.get("reasoning_content") or inline_th or "")

    blocks: list[dict[str, Any]] = []
    if thought:
        blocks.append({"type": "thinking", "thinking": thought})
    if clean_txt:
        blocks.append({"type": "text", "text": clean_txt})

    malformed_json = 0
    t_calls = msg.get("tool_calls") or []
    for tc in t_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments") or "{}"
        if isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args)
                if not isinstance(parsed_args, dict):
                    parsed_args = {"value": parsed_args}
            except json.JSONDecodeError:
                malformed_json += 1
                parsed_args = {"_malformed_raw": raw_args}
        elif isinstance(raw_args, dict):
            parsed_args = raw_args
        else:
            parsed_args = {}
        blocks.append(
            {
                "type": "tool_use",
                "id": str(tc.get("id") or f"toolu_{uuid4().hex[:10]}"),
                "name": str(fn.get("name") or "tool"),
                "input": parsed_args,
            }
        )

    if not blocks:
        blocks.append({"type": "text", "text": ""})

    usage = oa_resp.get("usage") or {}
    stop_reason = "tool_use" if t_calls else ("max_tokens" if choice.get("finish_reason") in {"length", "max_tokens"} else "end_turn")
    return (
        {
            "id": str(oa_resp.get("id") or f"msg_{uuid4().hex[:12]}"),
            "type": "message",
            "role": "assistant",
            "model": str(oa_resp.get("model") or requested_model),
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "content": blocks,
            "usage": {
                "input_tokens": int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
                "output_tokens": int(usage.get("completion_tokens") or usage.get("output_tokens") or 0),
            },
        },
        malformed_json,
    )


def openai_chat_to_anthropic_req(req: dict[str, Any], target_model: str) -> dict[str, Any]:
    """Translate OpenAI `/v1/chat/completions` payload into Anthropic `POST /v1/messages` format."""
    sys_chunks: list[str] = []
    anth_msgs: list[dict[str, Any]] = []

    for m in req.get("messages") or []:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user")
        content = m.get("content")
        if role in {"system", "developer"}:
            if isinstance(content, str) and content.strip():
                sys_chunks.append(content.strip())
            elif isinstance(content, list):
                sys_chunks.extend(str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("text"))
            continue

        if role == "tool":
            tr_block = {
                "type": "tool_result",
                "tool_use_id": str(m.get("tool_call_id") or "call_0"),
                "content": str(content if content is not None else ""),
            }
            # Coalesce consecutive tool results into a single Anthropic user message
            if anth_msgs and anth_msgs[-1]["role"] == "user" and isinstance(anth_msgs[-1]["content"], list):
                anth_msgs[-1]["content"].append(tr_block)
            else:
                anth_msgs.append({"role": "user", "content": [tr_block]})
            continue

        if role == "assistant":
            blocks: list[dict[str, Any]] = []
            if isinstance(content, str) and content.strip():
                blocks.append({"type": "text", "text": content})
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("text"):
                        blocks.append({"type": "text", "text": str(part["text"])})
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments") or "{}"
                if isinstance(raw_args, str):
                    try:
                        parsed_in = json.loads(raw_args)
                        if not isinstance(parsed_in, dict):
                            parsed_in = {"value": parsed_in}
                    except json.JSONDecodeError:
                        parsed_in = {"raw": raw_args}
                elif isinstance(raw_args, dict):
                    parsed_in = raw_args
                else:
                    parsed_in = {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": str(tc.get("id") or f"toolu_{uuid4().hex[:10]}"),
                        "name": str(fn.get("name") or "tool"),
                        "input": parsed_in,
                    }
                )
            if blocks:
                anth_msgs.append({"role": "assistant", "content": blocks})
            continue

        # Standard user turn
        u_txt = (
            content
            if isinstance(content, str)
            else "\n".join(str(p.get("text") or "") for p in (content or []) if isinstance(p, dict))
        )
        anth_msgs.append({"role": "user", "content": u_txt or "Continue."})

    out: dict[str, Any] = {
        "model": target_model,
        "max_tokens": int(req.get("max_tokens") or req.get("max_completion_tokens") or 4096),
        "messages": anth_msgs or [{"role": "user", "content": "Hello"}],
    }
    if sys_chunks:
        out["system"] = "\n\n".join(sys_chunks)
    if "temperature" in req and req["temperature"] is not None:
        out["temperature"] = req["temperature"]

    oa_tools = req.get("tools") or []
    if isinstance(oa_tools, list) and oa_tools:
        anth_tools = []
        for t in oa_tools:
            if not isinstance(t, dict):
                continue
            fn = t.get("function") or t
            if fn.get("name"):
                anth_tools.append(
                    {
                        "name": str(fn["name"]),
                        "description": str(fn.get("description") or ""),
                        "input_schema": fn.get("parameters") or fn.get("input_schema") or {"type": "object", "properties": {}},
                    }
                )
        if anth_tools:
            out["tools"] = anth_tools
    return out


def anthropic_msg_to_openai_resp(anth_resp: dict[str, Any], requested_model: str) -> dict[str, Any]:
    """Translate Anthropic `/v1/messages` response back into OpenAI `/v1/chat/completions` format."""
    texts: list[str] = []
    thoughts: list[str] = []
    t_calls: list[dict[str, Any]] = []

    for blk in anth_resp.get("content") or []:
        if not isinstance(blk, dict):
            continue
        bt = blk.get("type")
        if bt == "thinking" and blk.get("thinking"):
            thoughts.append(str(blk["thinking"]))
        elif bt == "text" and blk.get("text"):
            texts.append(str(blk["text"]))
        elif bt == "tool_use":
            t_calls.append(
                {
                    "id": str(blk.get("id") or f"call_{uuid4().hex[:10]}"),
                    "type": "function",
                    "function": {
                        "name": str(blk.get("name") or "tool"),
                        "arguments": json.dumps(blk.get("input") or {}),
                    },
                }
            )

    raw_stop = str(anth_resp.get("stop_reason") or "end_turn")
    finish = "tool_calls" if (raw_stop == "tool_use" or t_calls) else ("length" if raw_stop == "max_tokens" else "stop")
    msg_out: dict[str, Any] = {
        "role": "assistant",
        "content": "\n".join(texts) if texts else None,
    }
    if thoughts:
        msg_out["reasoning_content"] = "\n".join(thoughts)
    if t_calls:
        msg_out["tool_calls"] = t_calls

    usage = anth_resp.get("usage") or {}
    in_tok = int(usage.get("input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    c_read = int(usage.get("cache_read_input_tokens") or 0)
    c_write = int(usage.get("cache_creation_input_tokens") or 0)
    return {
        "id": str(anth_resp.get("id") or f"chatcmpl_{uuid4().hex[:12]}"),
        "object": "chat.completion",
        "model": str(anth_resp.get("model") or requested_model),
        "choices": [{"index": 0, "finish_reason": finish, "message": msg_out}],
        "usage": {
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
            "cache_read_input_tokens": c_read,
            "cache_creation_input_tokens": c_write,
        },
    }


class HabitModelGatewayProxy:
    """Thread-safe local HTTP Model Gateway, Cross-Protocol OSS Router & `EpisodeIR` Capture Proxy."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        max_trial_spend_usd: float = 2.00,
        trace_out_path: str | Path | None = None,
        openai_base_url: str = "https://api.openai.com",
        anthropic_base_url: str = "https://api.anthropic.com",
        ollama_base_url: str | None = None,
        openrouter_base_url: str = "https://openrouter.ai/api",
        vllm_base_url: str | None = None,
        openai_api_key: str | None = None,
        anthropic_api_key: str | None = None,
        openrouter_api_key: str | None = None,
        gemini_api_key: str | None = None,
        min_ollama_num_ctx: int = 32768,
        allowed_trial_tokens: set[str] | None = None,
        upstream_handler: UpstreamCallback | None = None,
    ) -> None:
        self.host = host
        self._requested_port = port
        self.max_trial_spend_usd = max_trial_spend_usd
        self.trace_out_path = Path(trace_out_path) if trace_out_path else None
        self.openai_base_url = openai_base_url.rstrip("/")
        self.anthropic_base_url = anthropic_base_url.rstrip("/")
        self.ollama_base_url = (ollama_base_url or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
        self.openrouter_base_url = openrouter_base_url.rstrip("/")
        self.vllm_base_url = (vllm_base_url or os.environ.get("VLLM_BASE_URL") or "http://127.0.0.1:8000").rstrip("/")
        self.min_ollama_num_ctx = min_ollama_num_ctx

        self._openai_key = openai_api_key if openai_api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self._anthropic_key = (
            anthropic_api_key if anthropic_api_key is not None else os.environ.get("ANTHROPIC_API_KEY", "")
        )
        self._openrouter_key = (
            openrouter_api_key if openrouter_api_key is not None else os.environ.get("OPENROUTER_API_KEY", "")
        )
        self._gemini_key = (
            gemini_api_key if gemini_api_key is not None else os.environ.get("GEMINI_API_KEY", "")
        )
        self.allowed_trial_tokens = set(allowed_trial_tokens) if allowed_trial_tokens else None
        self._upstream_handler = upstream_handler

        self._lock = threading.Lock()
        self._flush_lock = threading.Lock()
        self._trials: dict[str, TrialSessionState] = {}
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def issue_trial_token(
        self,
        task_id: str = "proxied_agent_task",
        app_name: str = "model_gateway",
        *,
        target_model: str = "",
    ) -> str:
        token = f"hb_trial_{uuid4().hex[:16]}"
        with self._lock:
            if self.allowed_trial_tokens is not None:
                self.allowed_trial_tokens.add(token)
            self._trials[token] = TrialSessionState(
                trial_token=token,
                episode_id=f"ep_{token[-12:]}",
                task_id=task_id,
                app_name=app_name,
                target_model_override=target_model.strip(),
            )
        return token

    def get_trial_state(self, token: str) -> TrialSessionState | None:
        with self._lock:
            return self._trials.get(token)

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
        for secret in (self._openai_key, self._anthropic_key, self._openrouter_key, self._gemini_key):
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

    def _resolve_provider_target(self, model_spec: str) -> tuple[str, str, str, str]:
        """Resolve `model_spec` -> `(wire_family, base_url, api_key, upstream_model_name)`.

        `wire_family` is `"anthropic"` or `"openai"`.
        """
        raw = model_spec.strip()
        lower = raw.lower()

        if "@" in raw and ("http://" in raw or "https://" in raw):
            m_name, custom_url = raw.split("@", 1)
            return ("openai", custom_url.rstrip("/"), self._openai_key or "local", m_name)

        if lower.startswith("ollama/"):
            return ("openai", self.ollama_base_url, "ollama", raw.split("/", 1)[1])

        if lower.startswith("vllm/"):
            return ("openai", self.vllm_base_url, self._openai_key or "vllm", raw.split("/", 1)[1])

        if lower.startswith("openrouter/"):
            return ("openai", self.openrouter_base_url, self._openrouter_key, raw.split("/", 1)[1])

        if lower.startswith("claude"):
            return ("anthropic", self.anthropic_base_url, self._anthropic_key, raw)

        if lower.startswith("gemini"):
            return (
                "openai",
                "https://generativelanguage.googleapis.com/v1beta/openai",
                self._gemini_key or self._openai_key,
                raw,
            )

        return ("openai", self.openai_base_url, self._openai_key, raw)

    def _http_post_json(self, url: str, body: dict[str, Any], req_headers: dict[str, str]) -> tuple[int, dict[str, Any]]:
        req = urllib.request.Request(
            url,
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

    def _forward_upstream(
        self,
        trial: TrialSessionState,
        path: str,
        body: dict[str, Any],
        headers: dict[str, str],
    ) -> tuple[int, dict[str, Any]]:
        effective_model = str(trial.target_model_override or body.get("model") or "gpt-5")
        if trial.target_model_override:
            body = {**body, "model": effective_model}

        # Enforce Ollama 32k num_ctx guard even when using mock upstream_handler
        if effective_model.lower().startswith("ollama/"):
            opts = dict(body.get("options") or {})
            if int(opts.get("num_ctx") or 0) < self.min_ollama_num_ctx:
                opts["num_ctx"] = self.min_ollama_num_ctx
                body = {**body, "options": opts}
                trial.diagnostics.ollama_num_ctx_enforced = True

        incoming_anthropic = path.startswith("/v1/messages")
        wire_family, target_base, api_key, upstream_model = self._resolve_provider_target(effective_model)

        if self._upstream_handler is not None:
            if incoming_anthropic and trial.target_model_override and wire_family == "openai":
                oa_payload = anthropic_req_to_openai_chat(body, upstream_model)
                if "options" in body:
                    oa_payload["options"] = body["options"]
                code, oa_resp = self._upstream_handler("/v1/chat/completions", oa_payload, headers)
                if 200 <= code < 300 and "choices" in oa_resp:
                    anth_resp, _bad = openai_resp_to_anthropic_msg(oa_resp, effective_model)
                    return code, anth_resp
                return code, oa_resp
            if not incoming_anthropic and wire_family == "anthropic":
                code, u_resp = self._upstream_handler(path, body, headers)
                if 200 <= code < 300 and "content" in u_resp and "choices" not in u_resp:
                    return code, anthropic_msg_to_openai_resp(u_resp, effective_model)
                return code, u_resp
            return self._upstream_handler(path, body, headers)
        if not trial.target_model_override:
            # Preserve exact direct upstream routing when no cross-model override is active and prefix isn't oss/cross-protocol
            low_m = effective_model.lower()
            is_cross_anth = (not incoming_anthropic) and low_m.startswith("claude")
            if not is_cross_anth and not any(low_m.startswith(p) for p in ("ollama/", "vllm/", "openrouter/", "gemini")) and "@" not in effective_model:
                if incoming_anthropic:
                    if not self._anthropic_key:
                        return 502, {"error": {"code": "missing_gateway_key", "message": "ANTHROPIC_API_KEY not configured on gateway"}}
                    return self._http_post_json(
                        f"{self.anthropic_base_url}{path}",
                        body,
                        {
                            "Content-Type": "application/json",
                            "x-api-key": self._anthropic_key,
                            "anthropic-version": headers.get("anthropic-version", "2023-06-01"),
                        },
                    )
                if not self._openai_key:
                    return 502, {"error": {"code": "missing_gateway_key", "message": "OPENAI_API_KEY not configured on gateway"}}
                return self._http_post_json(
                    f"{self.openai_base_url}{path}",
                    body,
                    {"Content-Type": "application/json", "Authorization": f"Bearer {self._openai_key}"},
                )

        if not api_key:
            return 502, {
                "error": {
                    "code": "missing_gateway_key",
                    "message": f"API key not configured on gateway for model '{effective_model}'",
                }
            }

        if incoming_anthropic and wire_family == "openai":
            # Cross-protocol bridge: Claude Code (/v1/messages) -> Ollama / OpenRouter / vLLM / OpenAI (/v1/chat/completions)
            oa_payload = anthropic_req_to_openai_chat(body, upstream_model)
            if "options" in body:
                oa_payload["options"] = body["options"]
            target_ep = f"{target_base}/v1/chat/completions" if not target_base.endswith("/v1") else f"{target_base}/chat/completions"
            code, oa_resp = self._http_post_json(
                target_ep,
                oa_payload,
                {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            )
            if 200 <= code < 300:
                anth_resp, _bad_json = openai_resp_to_anthropic_msg(oa_resp, effective_model)
                return code, anth_resp
            return code, oa_resp

        if wire_family == "anthropic":
            anth_body = {**body, "model": upstream_model} if incoming_anthropic else openai_chat_to_anthropic_req(body, upstream_model)
            code, anth_resp = self._http_post_json(
                f"{target_base}/v1/messages",
                anth_body,
                {
                    "Content-Type": "application/json",
                    "x-api-key": api_key,
                    "anthropic-version": headers.get("anthropic-version", "2023-06-01"),
                },
            )
            if 200 <= code < 300 and not incoming_anthropic:
                return code, anthropic_msg_to_openai_resp(anth_resp, effective_model)
            return code, anth_resp

        oa_body = {**body, "model": upstream_model}
        ep_suffix = "/chat/completions" if target_base.endswith("/v1") else path
        return self._http_post_json(
            f"{target_base}{ep_suffix}",
            oa_body,
            {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        )

    def _record_turn(
        self,
        trial: TrialSessionState,
        path: str,
        req_body: dict[str, Any],
        resp_body: dict[str, Any],
        latency_ms: float,
    ) -> float:
        model = str(trial.target_model_override or resp_body.get("model") or req_body.get("model") or trial.model or "gateway-model")
        trial.model = model

        tools_list = req_body.get("tools") or []
        if isinstance(tools_list, list) and len(tools_list) > trial.diagnostics.tool_schema_count:
            trial.diagnostics.tool_schema_count = len(tools_list)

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
        c_read = int(usage.get("cache_read_input_tokens") or (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        c_write = int(usage.get("cache_creation_input_tokens") or 0)

        if trial.turn_count == 0:
            trial.diagnostics.first_turn_input_tokens = in_tok + c_read + c_write
        trial.diagnostics.total_input_tokens += in_tok
        trial.diagnostics.total_output_tokens += out_tok
        trial.diagnostics.cache_read_tokens += c_read
        trial.diagnostics.cache_write_tokens += c_write

        turn_cost = estimate_gateway_cost(model, in_tok, out_tok, c_read, c_write)

        thought = ""
        resp_text = ""
        tool_calls_out: list[tuple[str, dict[str, Any]]] = []
        finish_reason = "stop"

        if path.startswith("/v1/messages"):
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
                    t_in = dict(block.get("input") or {})
                    if "_malformed_raw" in t_in:
                        trial.diagnostics.malformed_tool_json_count += 1
                    tool_calls_out.append((str(block.get("name") or "tool"), t_in))
        elif path.startswith("/v1/responses"):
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
                        trial.diagnostics.malformed_tool_json_count += 1
                        args = {"raw": raw_args}
                    tool_calls_out.append((str(item.get("name") or "tool"), args))
            if tool_calls_out:
                finish_reason = "tool_calls"
        else:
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
                    trial.diagnostics.malformed_tool_json_count += 1
                    args = {"raw": raw_args}
                tool_calls_out.append((str(fn.get("name") or "tool"), args))

        # Check for OSS thinking-block leakage inside tool arguments
        for _t_name, t_args in tool_calls_out:
            serialized_args = json.dumps(t_args)
            if "<think>" in serialized_args or "</think>" in serialized_args:
                trial.diagnostics.thinking_leak_in_args_count += 1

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
                "diagnostics": trial.diagnostics.to_dict(),
            },
        )

    def flush_jsonl(self) -> Path | None:
        """Thread-safely write captured trial trajectories as `EpisodeIR` JSONL to `trace_out_path`."""
        if self.trace_out_path is None:
            return None
        with self._flush_lock:
            episodes = self.export_episodes()
            self.trace_out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.trace_out_path.with_suffix(self.trace_out_path.suffix + ".tmp")
            lines = [json.dumps(ep.model_dump(mode="json"), sort_keys=True) for ep in episodes]
            tmp_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            os.replace(tmp_path, self.trace_out_path)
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
                    "model": st.model,
                    "spend_usd": st.spend_usd,
                    "turn_count": st.turn_count,
                    "capped": st.capped,
                    "diagnostics": st.diagnostics.to_dict(),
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
        status, resp_body = self._forward_upstream(trial, path, req_body, headers)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if 200 <= status < 300:
            with self._lock:
                self._record_turn(trial, path, req_body, resp_body, elapsed_ms)
                if trial.spend_usd >= self.max_trial_spend_usd:
                    trial.capped = True
            if self.trace_out_path is not None:
                self.flush_jsonl()
        return status, resp_body

    def start(self) -> "HabitModelGatewayProxy":
        proxy_ref = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
                return

            def _dispatch(self, method: str) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                if length > MAX_GATEWAY_BODY_BYTES:
                    err_b = json.dumps({"error": {"code": "payload_too_large", "message": "Request exceeds 32 MiB gateway limit"}}).encode("utf-8")
                    self.send_response(413)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err_b)))
                    self.end_headers()
                    self.wfile.write(err_b)
                    return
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

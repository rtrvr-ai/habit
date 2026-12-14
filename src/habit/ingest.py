"""Universal Multi-Format Trace Ingestor lowering OTel, OpenAI/LangSmith, MCP, and Playwright logs into EpisodeIR."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .ir import ArtifactBlob, EpisodeIR, EventRecord, HumanRescueDelta, StateSnapshot
from .receipts import digest

_THINK_RE = re.compile(r"<think>(.*?)(?:</think>|$)", re.DOTALL)

# Default per-1M token fallback rates when raw traces omit explicit USD spend
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "claude": (3.00, 15.00),
    "gpt-5": (2.50, 12.50),
    "gpt-4": (2.50, 10.00),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini": (0.30, 2.50),
    "qwen3.5-9b": (0.08, 0.24),
    "qwen": (0.15, 0.45),
    "default": (1.50, 6.00),
}


def estimate_turn_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    lower = (model or "").lower()
    in_rate, out_rate = _MODEL_PRICING_PER_1M["default"]
    for prefix, rates in _MODEL_PRICING_PER_1M.items():
        if prefix != "default" and prefix in lower:
            in_rate, out_rate = rates
            break
    return round((input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0, 6)


def _split_thought(content: str) -> tuple[str, str]:
    if not content:
        return "", ""
    match = _THINK_RE.search(content)
    if not match:
        return "", content
    thought = match.group(1)
    rest = _THINK_RE.sub("", content).strip()
    return thought, rest


def parse_native_record(raw: dict[str, Any]) -> EpisodeIR:
    ep = EpisodeIR.model_validate(raw)
    for event in ep.events:
        if event.cost_usd == 0.0 and (event.input_tokens or event.output_tokens):
            event.cost_usd = estimate_turn_cost(ep.model, event.input_tokens, event.output_tokens)
    return ep


def parse_openai_or_langsmith_record(raw: dict[str, Any]) -> EpisodeIR:
    """Convert OpenAI / Anthropic / LiteLLM / LangSmith chat+tool trace JSON into EpisodeIR."""
    messages = raw.get("messages") or raw.get("inputs", {}).get("messages") or []
    model = raw.get("model") or raw.get("extra", {}).get("invocation_params", {}).get("model") or "frontier-default"
    episode_id = str(raw.get("episode_id") or raw.get("id") or raw.get("run_id") or f"ep_{digest(raw)[:10]}")
    task_id = str(raw.get("task_id") or raw.get("name") or "chat_tool_workflow")
    app_name = str(raw.get("app_name") or raw.get("app") or "enterprise_portal")

    instruction = str(raw.get("instruction") or "")
    events: list[EventRecord] = []
    tables: dict[str, list[dict[str, Any]]] = dict(raw.get("initial_tables") or {})
    step = 0
    pending_calls: dict[str, tuple[str, dict[str, Any]]] = {}

    for msg in messages:
        role = msg.get("role", "")
        raw_content = msg.get("content") or ""
        anthropic_tool_uses: list[dict[str, Any]] = []
        anthropic_tool_results: list[dict[str, Any]] = []
        anthropic_thinking_parts: list[str] = []

        if isinstance(raw_content, list):
            text_parts: list[str] = []
            for part in raw_content:
                if isinstance(part, dict):
                    ptype = part.get("type", "")
                    if ptype == "thinking":
                        anthropic_thinking_parts.append(str(part.get("thinking") or ""))
                    elif ptype == "tool_use":
                        anthropic_tool_uses.append(part)
                    elif ptype == "tool_result":
                        anthropic_tool_results.append(part)
                    else:
                        text_parts.append(str(part.get("text") or ""))
                else:
                    text_parts.append(str(part))
            content = " ".join(p for p in text_parts if p).strip()
        else:
            content = str(raw_content)

        if role == "user" and anthropic_tool_results:
            for tr in anthropic_tool_results:
                call_id = str(tr.get("tool_use_id") or "")
                t_name, args = pending_calls.get(call_id, (str(tr.get("name") or "tool"), {}))
                tr_body = tr.get("content")
                parsed_out: Any = tr_body
                if isinstance(tr_body, str):
                    try:
                        parsed_out = json.loads(tr_body)
                    except json.JSONDecodeError:
                        parsed_out = tr_body
                source_doc = args.get("doc_id") or args.get("path") or args.get("id")
                events.append(
                    EventRecord(
                        step_index=step,
                        actor="tool",
                        kind="tool_result",
                        tool_name=t_name,
                        arguments=args,
                        output=parsed_out,
                        source_doc_id=str(source_doc) if source_doc else None,
                        state_digest_after=digest(parsed_out),
                    )
                )
                step += 1
        elif role == "user" and not instruction:
            instruction = str(content)
        elif role == "assistant":
            thought, clean_text = _split_thought(str(content))
            if anthropic_thinking_parts and not thought:
                thought = "\n".join(anthropic_thinking_parts)
            usage = msg.get("usage") or raw.get("usage") or {}
            in_tok = int(usage.get("prompt_tokens") or usage.get("input_tokens") or max(40, len(str(content)) // 3))
            out_tok = int(usage.get("completion_tokens") or usage.get("output_tokens") or max(20, len(str(content)) // 4))
            raw_finish = msg.get("finish_reason") or msg.get("stop_reason") or (
                "tool_calls" if (msg.get("tool_calls") or anthropic_tool_uses) else "stop"
            )
            if raw_finish == "tool_use":
                finish = "tool_calls"
            elif raw_finish == "end_turn":
                finish = "stop"
            elif raw_finish in {"stop", "tool_calls", "length", "max_tokens", "error"}:
                finish = raw_finish
            else:
                finish = "stop"
            events.append(
                EventRecord(
                    step_index=step,
                    actor="agent",
                    kind="model_turn",
                    thought=thought,
                    response_text=clean_text,
                    finish_reason=finish,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    max_output_tokens=msg.get("max_tokens"),
                    cost_usd=float(msg.get("cost_usd") or estimate_turn_cost(model, in_tok, out_tok)),
                )
            )
            step += 1
            combined_calls = list(msg.get("tool_calls") or []) + [
                {
                    "id": tu.get("id"),
                    "function": {"name": tu.get("name"), "arguments": tu.get("input") or {}},
                }
                for tu in anthropic_tool_uses
            ]
            for tc in combined_calls:
                fn = tc.get("function") or tc
                t_name = str(fn.get("name") or "tool")
                raw_args = fn.get("arguments") or {}
                if isinstance(raw_args, str):
                    try:
                        args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        args = {"raw": raw_args}
                else:
                    args = dict(raw_args)
                call_id = str(tc.get("id") or f"call_{step}")
                pending_calls[call_id] = (t_name, args)
                kind = "submit" if t_name in {"submit", "answer_task", "finish"} else "tool_call"
                events.append(
                    EventRecord(
                        step_index=step,
                        actor="agent",
                        kind=kind,
                        tool_name=t_name,
                        arguments=args,
                    )
                )
                step += 1
        elif role == "tool":
            call_id = str(msg.get("tool_call_id") or "")
            t_name, args = pending_calls.get(call_id, (str(msg.get("name") or "tool"), {}))
            parsed_out: Any = content
            if isinstance(content, str):
                try:
                    parsed_out = json.loads(content)
                except json.JSONDecodeError:
                    parsed_out = content
            source_doc = args.get("doc_id") or args.get("path") or args.get("id")
            if isinstance(parsed_out, dict) and "table" in parsed_out and "rows" in parsed_out:
                t_key = str(parsed_out["table"])
                tables.setdefault(t_key, list(parsed_out["rows"]))
            events.append(
                EventRecord(
                    step_index=step,
                    actor="tool",
                    kind="tool_result",
                    tool_name=t_name,
                    arguments=args,
                    output=parsed_out,
                    source_doc_id=str(source_doc) if source_doc else None,
                    state_digest_after=digest(parsed_out),
                )
            )
            step += 1

    return EpisodeIR(
        episode_id=episode_id,
        task_id=task_id,
        app_name=app_name,
        instruction=instruction,
        model=model,
        source_protocol="openai",
        initial_state=StateSnapshot(tables=tables),
        final_state=StateSnapshot.model_validate(raw["final_state"]) if "final_state" in raw else None,
        claimed_success=bool(raw.get("claimed_success", True)),
        events=events,
    )


def parse_otel_spans(spans: list[dict[str, Any]]) -> list[EpisodeIR]:
    """Group OpenTelemetry GenAI spans by trace_id and lower each trace into EpisodeIR."""
    by_trace: dict[str, list[dict[str, Any]]] = {}
    for span in spans:
        tid = str(span.get("trace_id") or span.get("context", {}).get("trace_id") or "otel_default")
        by_trace.setdefault(tid, []).append(span)

    episodes: list[EpisodeIR] = []
    for tid, group in by_trace.items():
        ordered = sorted(group, key=lambda s: s.get("start_time", 0))
        events: list[EventRecord] = []
        model = "otel-model"
        instruction = ""
        task_id = "otel_task"
        for idx, sp in enumerate(ordered):
            attrs = sp.get("attributes") or {}
            model = str(attrs.get("gen_ai.request.model") or attrs.get("gen_ai.response.model") or model)
            task_id = str(attrs.get("habit.task_id") or attrs.get("service.name") or task_id)
            if not instruction and attrs.get("gen_ai.prompt"):
                instruction = str(attrs["gen_ai.prompt"])
            op = str(attrs.get("gen_ai.operation.name") or sp.get("name") or "chat")
            in_tok = int(attrs.get("gen_ai.usage.input_tokens") or 0)
            out_tok = int(attrs.get("gen_ai.usage.output_tokens") or 0)
            finish = str(attrs.get("gen_ai.response.finish_reasons", ["stop"])[0] if isinstance(attrs.get("gen_ai.response.finish_reasons"), list) else attrs.get("gen_ai.response.finish_reason") or "stop")
            if finish not in {"stop", "tool_calls", "length", "max_tokens", "error"}:
                finish = "stop"
            if "tool" in op.lower() or attrs.get("gen_ai.tool.name"):
                t_name = str(attrs.get("gen_ai.tool.name") or op)
                raw_args = attrs.get("gen_ai.tool.arguments") or {}
                if isinstance(raw_args, str):
                    try:
                        raw_args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        raw_args = {"raw": raw_args}
                out_val = attrs.get("gen_ai.tool.output")
                if isinstance(out_val, str):
                    try:
                        out_val = json.loads(out_val)
                    except json.JSONDecodeError:
                        pass
                events.append(
                    EventRecord(
                        step_index=idx,
                        actor="tool",
                        kind="tool_result",
                        tool_name=t_name,
                        arguments=dict(raw_args) if isinstance(raw_args, dict) else {},
                        output=out_val,
                        source_doc_id=attrs.get("habit.source_doc_id"),
                        state_digest_after=digest(out_val),
                    )
                )
            else:
                thought, text = _split_thought(str(attrs.get("gen_ai.completion") or ""))
                events.append(
                    EventRecord(
                        step_index=idx,
                        actor="agent",
                        kind="model_turn",
                        thought=thought,
                        response_text=text,
                        finish_reason=finish,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        max_output_tokens=attrs.get("gen_ai.request.max_tokens"),
                        cost_usd=float(attrs.get("gen_ai.usage.cost_usd") or estimate_turn_cost(model, in_tok, out_tok)),
                    )
                )
        episodes.append(
            EpisodeIR(
                episode_id=f"otel_{tid[:12]}",
                task_id=task_id,
                instruction=instruction or "OTel traced agent execution",
                model=model,
                source_protocol="otel",
                events=events,
            )
        )
    return episodes


def parse_mcp_transcript(raw: dict[str, Any]) -> EpisodeIR:
    """Lower a bidirectional MCP JSON-RPC session transcript into EpisodeIR."""
    frames = raw.get("jsonrpc_frames") or raw.get("frames") or []
    req_by_id: dict[Any, tuple[str, dict[str, Any]]] = {}
    events: list[EventRecord] = []
    step = 0
    for frame in frames:
        method = frame.get("method")
        if method == "tools/call":
            params = frame.get("params") or {}
            t_name = str(params.get("name") or "mcp_tool")
            args = dict(params.get("arguments") or {})
            req_by_id[frame.get("id")] = (t_name, args)
            events.append(
                EventRecord(
                    step_index=step,
                    actor="agent",
                    kind="submit" if t_name in {"submit", "answer_task"} else "tool_call",
                    tool_name=t_name,
                    arguments=args,
                )
            )
            step += 1
        elif "result" in frame and frame.get("id") in req_by_id:
            t_name, args = req_by_id[frame["id"]]
            res = frame["result"]
            events.append(
                EventRecord(
                    step_index=step,
                    actor="tool",
                    kind="tool_result",
                    tool_name=t_name,
                    arguments=args,
                    output=res,
                    source_doc_id=str(args.get("doc_id") or args.get("id") or "") or None,
                    state_digest_after=digest(res),
                )
            )
            step += 1
    rescue_obj = None
    if "human_rescue" in raw and raw["human_rescue"]:
        rescue_obj = HumanRescueDelta.model_validate(raw["human_rescue"])
    return EpisodeIR(
        episode_id=str(raw.get("episode_id") or f"mcp_{digest(raw)[:10]}"),
        task_id=str(raw.get("task_id") or "mcp_workflow"),
        app_name=str(raw.get("app_name") or "mcp_server"),
        instruction=str(raw.get("instruction") or "MCP tool session"),
        model=str(raw.get("model") or "mcp-agent"),
        source_protocol="mcp",
        initial_state=StateSnapshot.model_validate(raw.get("initial_state") or {}),
        final_state=StateSnapshot.model_validate(raw["final_state"]) if raw.get("final_state") else None,
        artifacts=[ArtifactBlob.model_validate(a) for a in raw.get("artifacts", [])],
        events=events,
        human_rescue=rescue_obj,
        claimed_success=bool(raw.get("claimed_success", False)),
    )


def parse_playwright_har(raw: dict[str, Any]) -> EpisodeIR:
    """Lower a standard W3C Playwright / Chrome DevTools HAR capture (`{'log': {'entries': [...]}}`) into EpisodeIR."""
    log_obj = raw.get("log") or {}
    entries = log_obj.get("entries") or []
    tables: dict[str, list[dict[str, Any]]] = {}
    final_tables: dict[str, list[dict[str, Any]]] = {}
    events: list[EventRecord] = []
    authoritative_sources: list[str] = []

    for idx, entry in enumerate(entries):
        req = entry.get("request") or {}
        resp = entry.get("response") or {}
        method = str(req.get("method") or "GET").upper()
        url = str(req.get("url") or "")
        path_parts = [p for p in re.sub(r"^https?://[^/]+", "", url).split("?")[0].split("/") if p]
        resource = re.sub(r"[^A-Za-z0-9_]", "_", path_parts[0] if path_parts else "records")
        rec_id = path_parts[1] if len(path_parts) >= 2 else "row_0"

        resp_text = (resp.get("content") or {}).get("text") or ""
        resp_body: Any = resp_text
        if isinstance(resp_text, str) and resp_text.strip():
            try:
                resp_body = json.loads(resp_text)
            except json.JSONDecodeError:
                resp_body = resp_text

        post_text = (req.get("postData") or {}).get("text") or ""
        post_body: dict[str, Any] = {}
        if isinstance(post_text, str) and post_text.strip():
            try:
                parsed_post = json.loads(post_text)
                if isinstance(parsed_post, dict):
                    post_body = parsed_post
            except json.JSONDecodeError:
                post_body = {"raw": post_text}

        status = int(resp.get("status") or 200)
        if method == "GET":
            if isinstance(resp_body, list) and all(isinstance(x, dict) for x in resp_body):
                tables.setdefault(resource, json.loads(json.dumps(resp_body)))
                final_tables.setdefault(resource, json.loads(json.dumps(resp_body)))
            elif isinstance(resp_body, dict):
                row_obj = {"id": rec_id, **resp_body}
                tables.setdefault(resource, []).append(json.loads(json.dumps(row_obj)))
                final_tables.setdefault(resource, []).append(json.loads(json.dumps(row_obj)))
            doc_key = f"table:{resource}"
            if doc_key not in authoritative_sources:
                authoritative_sources.append(doc_key)
            events.append(
                EventRecord(
                    step_index=idx,
                    actor="tool",
                    kind="tool_result",
                    tool_name="read_table",
                    arguments={"table": resource, "url": url},
                    output=resp_body,
                    source_doc_id=doc_key,
                    state_digest_after=digest(resp_body),
                )
            )
        elif method in {"POST", "PUT", "PATCH", "DELETE"}:
            mutated = post_body if status < 400 else {}
            if status < 400 and resource in final_tables:
                if method == "DELETE":
                    final_tables[resource] = [r for r in final_tables[resource] if str(r.get("id")) != rec_id]
                else:
                    matched = False
                    for r in final_tables[resource]:
                        if str(r.get("id")) == rec_id:
                            r.update(post_body)
                            matched = True
                    if not matched and post_body:
                        final_tables[resource].append({"id": rec_id, **post_body})
            events.append(
                EventRecord(
                    step_index=idx,
                    actor="tool",
                    kind="tool_result",
                    tool_name="delete_record" if method == "DELETE" else "update_record",
                    arguments={"table": resource, "id": rec_id, "fields": post_body, "status": status},
                    output=resp_body,
                    target_table=resource,
                    target_pk=rec_id,
                    mutated_fields=mutated,
                    state_digest_after=digest({"status": status, "body": resp_body}),
                )
            )

    return EpisodeIR(
        episode_id=f"har_{digest(raw)[:10]}",
        task_id=str(raw.get("task_id") or "playwright_har_session"),
        app_name=str((log_obj.get("creator") or {}).get("name") or "browser_app"),
        instruction=str(raw.get("instruction") or "Browser HAR session"),
        model=str(raw.get("model") or "browser-agent"),
        source_protocol="playwright",
        initial_state=StateSnapshot(tables=tables),
        final_state=StateSnapshot(tables=final_tables) if final_tables else None,
        authoritative_sources=authoritative_sources,
        events=events,
        claimed_success=all(int((e.get("response") or {}).get("status", 200)) < 400 for e in entries),
    )


def parse_langsmith_run_tree(raw: dict[str, Any]) -> EpisodeIR:
    """Lower a LangSmith run tree with `child_runs` (`run_type` == 'llm' | 'tool') into EpisodeIR."""
    children = sorted(raw.get("child_runs") or [], key=lambda c: str(c.get("start_time") or ""))
    events: list[EventRecord] = []
    model = str(raw.get("model") or "langsmith-agent")
    for idx, child in enumerate(children):
        rtype = str(child.get("run_type") or "").lower()
        if rtype == "llm":
            extra = child.get("extra") or {}
            model = str((extra.get("invocation_params") or {}).get("model") or model)
            out_gen = ((child.get("outputs") or {}).get("generations") or [[{}]])[0][0]
            text = str(out_gen.get("text") or "")
            thought, clean = _split_thought(text)
            in_tok = int(child.get("prompt_tokens") or 100)
            out_tok = int(child.get("completion_tokens") or 40)
            events.append(
                EventRecord(
                    step_index=idx,
                    actor="agent",
                    kind="model_turn",
                    thought=thought,
                    response_text=clean,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cost_usd=float(child.get("total_cost") or estimate_turn_cost(model, in_tok, out_tok)),
                )
            )
        elif rtype == "tool":
            t_name = str(child.get("name") or "tool")
            t_in = child.get("inputs") or {}
            t_out = child.get("outputs") or {}
            events.append(
                EventRecord(
                    step_index=idx,
                    actor="tool",
                    kind="tool_result",
                    tool_name=t_name,
                    arguments=dict(t_in) if isinstance(t_in, dict) else {"input": t_in},
                    output=t_out,
                    state_digest_after=digest(t_out),
                )
            )
    return EpisodeIR(
        episode_id=str(raw.get("id") or f"ls_{digest(raw)[:10]}"),
        task_id=str(raw.get("name") or "langsmith_workflow"),
        instruction=str((raw.get("inputs") or {}).get("input") or "LangSmith trace"),
        model=model,
        source_protocol="openai",
        events=events,
        claimed_success=(raw.get("error") is None),
    )


def load_traces(path: str | Path) -> list[EpisodeIR]:
    """Auto-detect trace format (native, OTel spans, OpenAI/Anthropic, LangSmith, MCP, or W3C HAR)."""
    target = Path(path)
    text = target.read_text(encoding="utf-8").strip()
    if not text:
        return []

    records: list[dict[str, Any]] = []
    if text.startswith("["):
        loaded = json.loads(text)
        records = list(loaded) if isinstance(loaded, list) else [loaded]
    elif text.startswith("{") and "\n{" not in text:
        loaded = json.loads(text)
        if "log" in loaded and isinstance(loaded["log"], dict) and "entries" in loaded["log"]:
            return [parse_playwright_har(loaded)]
        if "episodes" in loaded and isinstance(loaded["episodes"], list):
            records = list(loaded["episodes"])
        else:
            records = [loaded]
    else:
        for line in text.splitlines():
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))

    if records and all("attributes" in r and ("trace_id" in r or "context" in r) for r in records):
        return parse_otel_spans(records)

    episodes: list[EpisodeIR] = []
    for rec in records:
        if "log" in rec and isinstance(rec.get("log"), dict) and "entries" in rec["log"]:
            episodes.append(parse_playwright_har(rec))
        elif "child_runs" in rec and isinstance(rec.get("child_runs"), list):
            episodes.append(parse_langsmith_run_tree(rec))
        elif "events" in rec and ("initial_state" in rec or "source_protocol" in rec):
            episodes.append(parse_native_record(rec))
        elif "jsonrpc_frames" in rec or "frames" in rec:
            episodes.append(parse_mcp_transcript(rec))
        elif "messages" in rec or "inputs" in rec:
            episodes.append(parse_openai_or_langsmith_record(rec))
        elif "attributes" in rec:
            episodes.extend(parse_otel_spans([rec]))
        else:
            episodes.append(parse_native_record(rec))
    return episodes

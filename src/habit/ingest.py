"""Universal Multi-Format Trace Ingestor lowering OTel, OpenAI/LangSmith, MCP, and Playwright logs into EpisodeIR."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterator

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


def parse_atif_record(raw: dict[str, Any]) -> EpisodeIR:
    """Lower a Harbor Agent Trajectory Interchange Format (ATIF v1.4..v1.8) JSON record into EpisodeIR.

    Preserves `steps[].reasoning_content` into `EventRecord.thought` and recursively inlines
    nested `subagent_trajectories` referenced via `subagent_trajectory_ref`.
    """
    traj = raw.get("trajectory") if isinstance(raw.get("trajectory"), dict) else raw
    sub_map: dict[str, Any] = {}
    if isinstance(raw.get("subagent_trajectories"), dict):
        sub_map.update(raw["subagent_trajectories"])
    if isinstance(traj.get("subagent_trajectories"), dict):
        sub_map.update(traj["subagent_trajectories"])

    session_id = str(traj.get("session_id") or raw.get("episode_id") or f"atif_{digest(traj)[:10]}")
    agent_meta = traj.get("agent") or {}
    extra = traj.get("extra") or {}
    model = str(
        agent_meta.get("model_name")
        or agent_meta.get("model")
        or agent_meta.get("name")
        or "atif-agent"
    )
    task_id = str(traj.get("task_id") or extra.get("task_id") or "harbor_atif_task")
    app_name = str(traj.get("app_name") or extra.get("app_name") or "harbor_sandbox")

    instruction = str(traj.get("instruction") or extra.get("instruction") or "")
    events: list[EventRecord] = []
    step_counter = 0

    def _walk_steps(steps_list: list[dict[str, Any]], tag_prefix: list[str]) -> None:
        nonlocal instruction, step_counter
        for st in steps_list:
            src = str(st.get("source") or "agent").lower()
            msg = str(st.get("message") or "")
            if src in {"user", "system"}:
                if src == "user" and not instruction and msg.strip():
                    instruction = msg.strip()
                continue

            raw_reasoning = str(st.get("reasoning_content") or "")
            inline_thought, clean_msg = _split_thought(msg)
            thought = raw_reasoning if raw_reasoning else inline_thought

            metrics = st.get("metrics") or {}
            in_tok = int(metrics.get("prompt_tokens") or metrics.get("input_tokens") or 0)
            out_tok = int(metrics.get("completion_tokens") or metrics.get("output_tokens") or 0)
            turn_cost = float(
                metrics.get("cost_usd")
                or (estimate_turn_cost(model, in_tok, out_tok) if (in_tok or out_tok) else 0.0)
            )
            tool_calls = list(st.get("tool_calls") or [])
            raw_finish = str(st.get("finish_reason") or ("tool_calls" if tool_calls else "stop"))
            finish = raw_finish if raw_finish in {"stop", "tool_calls", "length", "max_tokens", "error"} else "stop"

            events.append(
                EventRecord(
                    step_index=step_counter,
                    actor="agent",
                    kind="model_turn",
                    thought=thought,
                    response_text=clean_msg,
                    finish_reason=finish,  # type: ignore[arg-type]
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    max_output_tokens=metrics.get("max_output_tokens"),
                    cost_usd=turn_cost,
                    latency_ms=float(metrics.get("latency_ms") or 0.0),
                    tags=list(tag_prefix),
                )
            )
            step_counter += 1

            calls_by_id: dict[str, tuple[str, dict[str, Any]]] = {}
            for tc in tool_calls:
                cid = str(tc.get("tool_call_id") or tc.get("id") or f"call_{step_counter}")
                fn_name = str(tc.get("function_name") or (tc.get("function") or {}).get("name") or tc.get("name") or "tool")
                raw_args = tc.get("arguments")
                if raw_args is None and isinstance(tc.get("function"), dict):
                    raw_args = tc["function"].get("arguments")
                if isinstance(raw_args, str):
                    try:
                        args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        args = {"raw": raw_args}
                elif isinstance(raw_args, dict):
                    args = dict(raw_args)
                else:
                    args = {}
                calls_by_id[cid] = (fn_name, args)
                kind = "submit" if fn_name in {"submit", "answer_task", "finish"} else "tool_call"
                events.append(
                    EventRecord(
                        step_index=step_counter,
                        actor="agent",
                        kind=kind,  # type: ignore[arg-type]
                        tool_name=fn_name,
                        arguments=args,
                        tags=list(tag_prefix),
                    )
                )
                step_counter += 1

            obs = st.get("observation") or {}
            results = obs.get("results") if isinstance(obs, dict) else []
            for res in results or []:
                src_cid = str(res.get("source_call_id") or "")
                t_name, t_args = calls_by_id.get(src_cid, (str(res.get("tool_name") or "tool"), {}))
                raw_out = res.get("content")
                parsed_out: Any = raw_out
                if isinstance(raw_out, str):
                    try:
                        parsed_out = json.loads(raw_out)
                    except json.JSONDecodeError:
                        parsed_out = raw_out
                source_doc = t_args.get("doc_id") or t_args.get("path") or t_args.get("id")
                events.append(
                    EventRecord(
                        step_index=step_counter,
                        actor="tool",
                        kind="tool_result",
                        tool_name=t_name,
                        arguments=t_args,
                        output=parsed_out,
                        source_doc_id=str(source_doc) if source_doc else None,
                        state_digest_after=digest(parsed_out),
                        tags=list(tag_prefix),
                    )
                )
                step_counter += 1

                for sub_ref in res.get("subagent_trajectory_ref") or []:
                    sub_sid = str(sub_ref.get("session_id") if isinstance(sub_ref, dict) else sub_ref)
                    if sub_sid and sub_sid in sub_map and isinstance(sub_map[sub_sid], dict):
                        sub_steps = sub_map[sub_sid].get("steps") or []
                        _walk_steps(sub_steps, [*tag_prefix, f"subagent:{sub_sid}"])

    _walk_steps(list(traj.get("steps") or []), [])

    verifier_reward = raw.get("verifier_reward", traj.get("verifier_reward"))
    verified_success: bool | None = None
    if isinstance(verifier_reward, (int, float)):
        verified_success = float(verifier_reward) >= 1.0

    return EpisodeIR(
        episode_id=session_id,
        task_id=task_id,
        app_name=app_name,
        instruction=instruction or "Harbor ATIF trajectory",
        model=model,
        source_protocol="atif",
        initial_state=StateSnapshot.model_validate(extra.get("initial_state") or {}),
        final_state=StateSnapshot.model_validate(extra["final_state"]) if extra.get("final_state") else None,
        events=events,
        claimed_success=bool(traj.get("claimed_success", True)),
        verified_success=verified_success,
        metadata={"atif_schema_version": str(traj.get("schema_version") or "ATIF-v1.8")},
    )


def episode_to_atif(ep: EpisodeIR) -> dict[str, Any]:
    """Export an EpisodeIR to Harbor Agent Trajectory Interchange Format (`ATIF-v1.8`)."""
    atif_steps: list[dict[str, Any]] = [
        {
            "step_id": 1,
            "source": "user",
            "message": ep.instruction,
        }
    ]
    step_id = 2
    idx = 0
    evs = ep.events
    while idx < len(evs):
        ev = evs[idx]
        if ev.kind == "model_turn":
            step_obj: dict[str, Any] = {
                "step_id": step_id,
                "source": "agent",
                "message": ev.response_text,
                "reasoning_content": ev.thought,
                "finish_reason": ev.finish_reason,
                "metrics": {
                    "prompt_tokens": ev.input_tokens,
                    "completion_tokens": ev.output_tokens,
                    "cost_usd": ev.cost_usd,
                    "latency_ms": ev.latency_ms,
                },
            }
            tool_calls: list[dict[str, Any]] = []
            obs_results: list[dict[str, Any]] = []
            cursor = idx + 1
            while cursor < len(evs) and evs[cursor].kind in {"tool_call", "submit", "tool_result"}:
                cev = evs[cursor]
                if cev.kind in {"tool_call", "submit"}:
                    cid = f"call_{cev.step_index}"
                    tool_calls.append(
                        {
                            "tool_call_id": cid,
                            "function_name": cev.tool_name or "submit",
                            "arguments": cev.arguments,
                        }
                    )
                elif cev.kind == "tool_result":
                    matched_cid = tool_calls[-1]["tool_call_id"] if tool_calls else f"call_{cev.step_index}"
                    obs_results.append(
                        {
                            "source_call_id": matched_cid,
                            "content": cev.output if isinstance(cev.output, str) else json.dumps(cev.output, sort_keys=True),
                        }
                    )
                cursor += 1
            if tool_calls:
                step_obj["tool_calls"] = tool_calls
            if obs_results:
                step_obj["observation"] = {"results": obs_results}
            atif_steps.append(step_obj)
            step_id += 1
            idx = cursor
        else:
            # Standalone tool call or result without a preceding model_turn
            cid = f"call_{ev.step_index}"
            step_obj = {
                "step_id": step_id,
                "source": "agent",
                "message": ev.response_text,
                "reasoning_content": ev.thought,
                "tool_calls": [
                    {
                        "tool_call_id": cid,
                        "function_name": ev.tool_name or ev.kind,
                        "arguments": ev.arguments,
                    }
                ],
            }
            if ev.output is not None:
                step_obj["observation"] = {
                    "results": [
                        {
                            "source_call_id": cid,
                            "content": ev.output if isinstance(ev.output, str) else json.dumps(ev.output, sort_keys=True),
                        }
                    ]
                }
            atif_steps.append(step_obj)
            step_id += 1
            idx += 1

    return {
        "schema_version": "ATIF-v1.8",
        "session_id": ep.episode_id,
        "task_id": ep.task_id,
        "app_name": ep.app_name,
        "agent": {
            "name": "habit-agent",
            "model_name": ep.model,
        },
        "steps": atif_steps,
        "final_metrics": {
            "total_prompt_tokens": sum(e.input_tokens for e in ep.events),
            "total_completion_tokens": sum(e.output_tokens for e in ep.events),
            "total_cost_usd": ep.total_cost_usd,
            "total_steps": len(atif_steps),
        },
    }


def _flatten_otlp_resource_spans(raw: dict[str, Any]) -> list[dict[str, Any]]:
    """Unwrap OTLP JSON `{'resourceSpans': [...]}` into flat span dicts for `parse_otel_spans`."""
    flat: list[dict[str, Any]] = []
    for rs in raw.get("resourceSpans") or []:
        res_attrs: dict[str, Any] = {}
        for kv in (rs.get("resource") or {}).get("attributes") or []:
            k = kv.get("key")
            val_obj = kv.get("value") or {}
            v = next(iter(val_obj.values()), None) if isinstance(val_obj, dict) else val_obj
            if k:
                res_attrs[k] = v
        for ss in rs.get("scopeSpans") or rs.get("instrumentationLibrarySpans") or []:
            for sp in ss.get("spans") or []:
                attrs = dict(res_attrs)
                raw_sp_attrs = sp.get("attributes")
                if isinstance(raw_sp_attrs, dict):
                    attrs.update(raw_sp_attrs)
                elif isinstance(raw_sp_attrs, list):
                    for kv in raw_sp_attrs:
                        k = kv.get("key")
                        val_obj = kv.get("value") or {}
                        v = next(iter(val_obj.values()), None) if isinstance(val_obj, dict) else val_obj
                        if k:
                            attrs[k] = v
                flat.append(
                    {
                        "trace_id": sp.get("traceId") or sp.get("trace_id") or "otlp_trace",
                        "span_id": sp.get("spanId") or sp.get("span_id"),
                        "name": sp.get("name"),
                        "start_time": int(sp.get("startTimeUnixNano") or sp.get("start_time") or 0),
                        "attributes": attrs,
                    }
                )
    return flat


def _is_atif_dict(rec: dict[str, Any]) -> bool:
    sv = str(rec.get("schema_version") or "")
    if sv.upper().startswith("ATIF"):
        return True
    if isinstance(rec.get("trajectory"), dict):
        tsv = str(rec["trajectory"].get("schema_version") or "")
        if tsv.upper().startswith("ATIF") or "steps" in rec["trajectory"]:
            return True
    return "steps" in rec and ("session_id" in rec or "agent" in rec)


def _dispatch_single_record(rec: dict[str, Any]) -> list[EpisodeIR]:
    if "resourceSpans" in rec and isinstance(rec.get("resourceSpans"), list):
        return parse_otel_spans(_flatten_otlp_resource_spans(rec))
    if _is_atif_dict(rec):
        return [parse_atif_record(rec)]
    if "log" in rec and isinstance(rec.get("log"), dict) and "entries" in rec["log"]:
        return [parse_playwright_har(rec)]
    if "child_runs" in rec and isinstance(rec.get("child_runs"), list):
        return [parse_langsmith_run_tree(rec)]
    if "events" in rec and ("initial_state" in rec or "source_protocol" in rec):
        return [parse_native_record(rec)]
    if "jsonrpc_frames" in rec or "frames" in rec:
        return [parse_mcp_transcript(rec)]
    if "messages" in rec or "inputs" in rec:
        return [parse_openai_or_langsmith_record(rec)]
    if "attributes" in rec:
        return parse_otel_spans([rec])
    return [parse_native_record(rec)]


def iter_traces(path: str | Path) -> Iterator[EpisodeIR]:
    """Stream traces in O(1) line memory for JSONL files, or auto-detect single/array JSON payloads."""
    target = Path(path)
    with target.open("r", encoding="utf-8") as fh:
        first_chunk = fh.read(4096)
        if not first_chunk.strip():
            return
        fh.seek(0)
        lead = first_chunk.lstrip()
        # Fast O(1)-memory streaming path for newline-delimited JSONL
        if lead.startswith("{") and "\n{" in first_chunk:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    for ep in _dispatch_single_record(json.loads(stripped)):
                        yield ep
            return

    for ep in load_traces(target):
        yield ep
def load_traces(path: str | Path) -> list[EpisodeIR]:
    """Auto-detect trace format (native, ATIF v1.4..v1.8, OTel/OTLP spans, OpenAI/Anthropic, LangSmith, MCP, or W3C HAR)."""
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
        if "resourceSpans" in loaded and isinstance(loaded["resourceSpans"], list):
            return parse_otel_spans(_flatten_otlp_resource_spans(loaded))
        if _is_atif_dict(loaded):
            return [parse_atif_record(loaded)]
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
        episodes.extend(_dispatch_single_record(rec))
    return episodes

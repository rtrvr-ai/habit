"""Built-In Zero-Bloat Model Context Protocol (MCP) Client & Confined Agent Runner (`habit-mcp`).

Provides a fast, zero-external-dependency Python MCP Client supporting:
1. `MCPStdioClient` (JSON-RPC 2.0 over stdio subprocesses with NSA May 2026 4 MiB frame ceiling & Trojan-Source sanitization).
2. `MCPHttpClient` (JSON-RPC 2.0 over Streamable HTTP / POST endpoints).
3. Automatic `.mcp.json` / `.cursor/mcp.json` discovery and tool schema federation.
4. Built-in `HabitMCPAgentRunner` (`habit-mcp` harness) that pairs external MCP tools with confined
   workspace tools (`read_file`, `write_file`, `edit_file`, `list_dir`, `search_files`, `run_command`, `submit`)
   or stateful `AgentTwinHandle` tools (`read_table`, `update_record`, `read_document`, `write_cell`, `submit`)
   and talks to any closed or open-source model through `HabitModelGatewayProxy`!
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
import signal
from typing import Any, Callable

from .security import (
    MAX_MCP_FRAME_BYTES,
    SecurityViolationError,
    resolve_confined_path,
    sanitize_untrusted_tool_text,
)
from .twin import AgentTwinHandle, TwinAction


@dataclass(slots=True)
class MCPToolSpec:
    """Normalized MCP tool schema ready for OpenAI / Anthropic tool-calling payloads."""

    server_name: str
    tool_name: str
    qualified_name: str
    description: str
    input_schema: dict[str, Any]

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.qualified_name,
                "description": self.description,
                "parameters": self.input_schema or {"type": "object", "properties": {}},
            },
        }


class MCPStdioClient:
    """NSA-hardened JSON-RPC 2.0 MCP Client over a local `stdio` server subprocess."""

    def __init__(
        self,
        server_name: str,
        command: str,
        args: list[str] | None = None,
        *,
        env: dict[str, str] | None = None,
        cwd: str | Path | None = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.server_name = server_name
        self.command = command
        self.args = list(args or [])
        self.env = env
        self.cwd = str(cwd) if cwd else None
        self.timeout_seconds = timeout_seconds
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_tail: deque[str] = deque(maxlen=32)
        self._stderr_thread: threading.Thread | None = None
        self._req_id = 0
        self._lock = threading.Lock()

    def _drain_stderr(self, pipe: Any) -> None:
        try:
            for raw_ln in iter(pipe.readline, b""):
                self._stderr_tail.append(raw_ln.decode("utf-8", errors="replace").rstrip())
        except Exception:
            pass

    def start(self) -> "MCPStdioClient":
        merged_env = dict(os.environ)
        if self.env:
            merged_env.update(self.env)
        self._proc = subprocess.Popen(
            [self.command, *self.args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=self.cwd,
            env=merged_env,
        )
        if self._proc.stderr is not None:
            self._stderr_thread = threading.Thread(target=self._drain_stderr, args=(self._proc.stderr,), daemon=True)
            self._stderr_thread.start()
        try:
            self.request(
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "habit-mcp-client", "version": "0.4.0"},
                },
            )
            self.notify("notifications/initialized", {})
        except Exception:
            self.close()
            raise
        return self

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError(f"MCP stdio server '{self.server_name}' is not running")
        payload = json.dumps({"jsonrpc": "2.0", "method": method, "params": params or {}}).encode("utf-8") + b"\n"
        if len(payload) > MAX_MCP_FRAME_BYTES:
            raise SecurityViolationError("Outbound MCP notification exceeds 4 MiB NSA frame limit")
        with self._lock:
            self._proc.stdin.write(payload)
            self._proc.stdin.flush()

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError(f"MCP stdio server '{self.server_name}' is not running")
        with self._lock:
            self._req_id += 1
            req_id = self._req_id
            frame = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}).encode("utf-8") + b"\n"
            if len(frame) > MAX_MCP_FRAME_BYTES:
                raise SecurityViolationError("Outbound MCP frame exceeds 4 MiB NSA frame limit")
            self._proc.stdin.write(frame)
            self._proc.stdin.flush()

            # Read JSON-RPC response lines while skipping server notifications
            deadline = time.perf_counter() + self.timeout_seconds
            while time.perf_counter() < deadline:
                raw_line = self._proc.stdout.readline(MAX_MCP_FRAME_BYTES + 1)
                if not raw_line:
                    err_tail = " | ".join(self._stderr_tail)[-1024:]
                    raise RuntimeError(f"MCP server '{self.server_name}' closed stdout unexpectedly ({err_tail})")
                if len(raw_line) > MAX_MCP_FRAME_BYTES:
                    raise SecurityViolationError(f"Inbound MCP frame from '{self.server_name}' exceeds 4 MiB NSA limit")
                txt = raw_line.decode("utf-8", errors="replace").strip()
                if not txt:
                    continue
                msg = json.loads(txt)
                if not isinstance(msg, dict):
                    continue
                if msg.get("id") == req_id:
                    if "error" in msg:
                        raise RuntimeError(f"MCP RPC error from '{self.server_name}': {msg['error']}")
                    return sanitize_untrusted_tool_text(msg.get("result") or {})
            raise TimeoutError(f"MCP request '{method}' to '{self.server_name}' timed out after {self.timeout_seconds}s")

    def list_tools(self) -> list[MCPToolSpec]:
        res = self.request("tools/list", {})
        specs: list[MCPToolSpec] = []
        for t in res.get("tools") or []:
            if not isinstance(t, dict) or not t.get("name"):
                continue
            t_name = str(t["name"])
            q_name = f"mcp__{self.server_name}__{t_name}" if self.server_name else t_name
            specs.append(
                MCPToolSpec(
                    server_name=self.server_name,
                    tool_name=t_name,
                    qualified_name=q_name,
                    description=str(t.get("description") or ""),
                    input_schema=t.get("inputSchema") or {"type": "object", "properties": {}},
                )
            )
        return specs

    def call_tool(self, tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        res = self.request("tools/call", {"name": tool_name, "arguments": arguments or {}})
        return sanitize_untrusted_tool_text(res)

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.terminate()
                self._proc.wait(timeout=1.5)
            except Exception:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=1.0)
                except Exception:
                    pass
            finally:
                for stream in (self._proc.stdout, self._proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
                self._proc = None

    def __enter__(self) -> "MCPStdioClient":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class MCPHttpClient:
    """JSON-RPC 2.0 MCP Client over Streamable HTTP POST endpoints."""

    def __init__(
        self,
        server_name: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.server_name = server_name
        self.url = url
        self.headers = dict(headers or {})
        self.timeout_seconds = timeout_seconds
        self._req_id = 0

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._req_id += 1
        body = json.dumps({"jsonrpc": "2.0", "id": self._req_id, "method": method, "params": params or {}}).encode("utf-8")
        if len(body) > MAX_MCP_FRAME_BYTES:
            raise SecurityViolationError("Outbound HTTP MCP frame exceeds 4 MiB NSA limit")
        hdrs = {"Content-Type": "application/json", "Accept": "application/json", **self.headers}
        req = urllib.request.Request(self.url, data=body, headers=hdrs, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            raw = resp.read(MAX_MCP_FRAME_BYTES + 1)
            if len(raw) > MAX_MCP_FRAME_BYTES:
                raise SecurityViolationError("Inbound HTTP MCP response exceeds 4 MiB NSA limit")
            msg = json.loads(raw.decode("utf-8", errors="replace"))
            if "error" in msg:
                raise RuntimeError(f"MCP HTTP RPC error: {msg['error']}")
            return sanitize_untrusted_tool_text(msg.get("result") or {})

    def list_tools(self) -> list[MCPToolSpec]:
        res = self.request("tools/list", {})
        specs: list[MCPToolSpec] = []
        for t in res.get("tools") or []:
            if isinstance(t, dict) and t.get("name"):
                t_name = str(t["name"])
                specs.append(
                    MCPToolSpec(
                        server_name=self.server_name,
                        tool_name=t_name,
                        qualified_name=f"mcp__{self.server_name}__{t_name}",
                        description=str(t.get("description") or ""),
                        input_schema=t.get("inputSchema") or {"type": "object", "properties": {}},
                    )
                )
        return specs

    def call_tool(self, tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.request("tools/call", {"name": tool_name, "arguments": arguments or {}})

    def close(self) -> None:
        return


def load_mcp_config_servers(workspace_root: str | Path) -> dict[str, dict[str, Any]]:
    """Discover configured MCP servers from `.mcp.json` or `.cursor/mcp.json` inside `workspace_root`."""
    root = Path(workspace_root)
    merged: dict[str, dict[str, Any]] = {}
    for rel in (".mcp.json", ".cursor/mcp.json"):
        cfg = root / rel
        if cfg.is_file():
            try:
                data = json.loads(cfg.read_text(encoding="utf-8"))
                servers = data.get("mcpServers") if isinstance(data, dict) else None
                if isinstance(servers, dict):
                    for s_name, s_spec in servers.items():
                        if s_name != "habit" and isinstance(s_spec, dict):
                            merged[str(s_name)] = s_spec
            except Exception:
                continue
    return merged


def _workspace_tool_schemas() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "list_dir",
                "description": "List files and directories inside a relative workspace path.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string", "default": "."}},
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read UTF-8 text from a file inside the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Create or overwrite a file inside the workspace with full content.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Replace exact `old_text` with `new_text` in an existing workspace file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old_text": {"type": "string"},
                        "new_text": {"type": "string"},
                    },
                    "required": ["path", "old_text", "new_text"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_files",
                "description": "Search for a regex or substring across workspace text files.",
                "parameters": {
                    "type": "object",
                    "properties": {"pattern": {"type": "string"}},
                    "required": ["pattern"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_command",
                "description": "Execute a shell command inside the sandbox workspace (e.g. pytest, git diff).",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "submit",
                "description": "Finish the task and submit your final summary or answer.",
                "parameters": {
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                    "required": ["answer"],
                },
            },
        },
    ]


def _twin_tool_schemas() -> list[dict[str, Any]]:
    from .trl_env import HabitTRLEnv

    return HabitTRLEnv.tool_schemas()


@dataclass(slots=True)
class NativeAgentRunResult:
    """Execution telemetry from `HabitMCPAgentRunner`."""

    completed: bool
    submitted_answer: str
    steps_taken: int
    tool_calls_made: int
    tool_errors: int
    repeated_error_spins: int
    premature_stop: bool
    ran_verification_cmd: bool
    error_message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


ChatCallFn = Callable[[list[dict[str, Any]], list[dict[str, Any]], str], dict[str, Any]]


class HabitMCPAgentRunner:
    """Zero-wrapper-bloat native agent loop speaking directly to `HabitModelGatewayProxy` + MCP servers."""

    def __init__(
        self,
        *,
        gateway_base_url: str,
        trial_token: str,
        model: str,
        max_steps: int = 16,
        cmd_timeout_seconds: float = 25.0,
        system_rules_addition: str = "",
        chat_fn: ChatCallFn | None = None,
    ) -> None:
        self.gateway_base_url = gateway_base_url.rstrip("/")
        self.trial_token = trial_token
        self.model = model
        self.max_steps = max_steps
        self.cmd_timeout_seconds = cmd_timeout_seconds
        self.system_rules_addition = system_rules_addition.strip()
        self._chat_fn = chat_fn

    def _call_gateway_chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        if self._chat_fn is not None:
            return self._chat_fn(messages, tools, self.model)
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "temperature": 0.0,
        }
        req = urllib.request.Request(
            f"{self.gateway_base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.trial_token}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _exec_workspace_tool(self, sandbox: Path, name: str, args: dict[str, Any]) -> tuple[str, bool]:
        if name == "list_dir":
            target = resolve_confined_path(str(args.get("path") or "."), sandbox, must_exist=True)
            entries = sorted(
                f"{p.name}/" if p.is_dir() else p.name
                for p in target.iterdir()
                if p.name != ".git"
            )
            return json.dumps({"entries": entries[:200]}), False

        if name == "read_file":
            target = resolve_confined_path(str(args["path"]), sandbox, must_exist=True)
            txt = target.read_text(encoding="utf-8", errors="replace")
            return txt[:32_000], False

        if name == "write_file":
            target = resolve_confined_path(str(args["path"]), sandbox, must_exist=False)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(str(args.get("content") or ""), encoding="utf-8")
            return json.dumps({"written": str(target.relative_to(sandbox))}), False

        if name == "edit_file":
            target = resolve_confined_path(str(args["path"]), sandbox, must_exist=True)
            old_t = str(args.get("old_text") or "")
            new_t = str(args.get("new_text") or "")
            cur = target.read_text(encoding="utf-8", errors="replace")
            if not old_t or old_t not in cur:
                return json.dumps({"error": "old_text not found in file"}), True
            target.write_text(cur.replace(old_t, new_t, 1), encoding="utf-8")
            return json.dumps({"edited": str(target.relative_to(sandbox))}), False

        if name == "search_files":
            pat = str(args.get("pattern") or "")
            if not pat:
                return "No matches found.", False
            rx: re.Pattern[str] | None = None
            if len(pat) <= 256:
                try:
                    rx = re.compile(pat, re.IGNORECASE)
                except re.error:
                    rx = None
            pat_low = pat.lower()
            hits: list[str] = []
            for root, dirs, files in os.walk(sandbox):
                dirs[:] = [d for d in dirs if d not in {".git", "node_modules", ".venv", "__pycache__"}]
                for fn in files:
                    fp = Path(root) / fn
                    try:
                        if fp.stat().st_size > 512_000:
                            continue
                        for lineno, ln in enumerate(fp.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                            capped_ln = ln[:4096]
                            matched = bool(rx.search(capped_ln)) if rx is not None else (pat_low in capped_ln.lower())
                            if matched:
                                hits.append(f"{fp.relative_to(sandbox)}:{lineno}: {capped_ln[:160]}")
                                if len(hits) >= 60:
                                    return "\n".join(hits), False
                    except Exception:
                        continue
            return "\n".join(hits) if hits else "No matches found.", False

        if name == "run_command":
            cmd = str(args.get("command") or "")
            clean_env = {
                k: v
                for k, v in os.environ.items()
                if not any(s in k.upper() for s in ("API_KEY", "SECRET", "TOKEN", "PASSWORD"))
            }
            p_child = subprocess.Popen(
                cmd,
                shell=True,
                cwd=str(sandbox),
                env=clean_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=(os.name != "nt"),
            )
            try:
                out_s, err_s = p_child.communicate(timeout=self.cmd_timeout_seconds)
            except subprocess.TimeoutExpired:
                if os.name != "nt":
                    try:
                        os.killpg(p_child.pid, signal.SIGKILL)
                    except OSError:
                        p_child.kill()
                else:
                    p_child.kill()
                p_child.communicate()
                return json.dumps({"exit_code": 124, "error": f"Command timed out after {self.cmd_timeout_seconds}s"}), True
            out = ((out_s or "") + "\n" + (err_s or "")).strip()[-8000:]
            return json.dumps({"exit_code": p_child.returncode, "output": out}), p_child.returncode != 0

        return json.dumps({"error": f"Unknown workspace tool: {name}"}), True

    def run_on_workspace(
        self,
        sandbox_dir: str | Path,
        instruction: str,
        *,
        steering_notes: list[str] | None = None,
        mcp_servers: dict[str, dict[str, Any]] | None = None,
        load_context_files: bool = True,
    ) -> NativeAgentRunResult:
        """Run the built-in MCP Client + workspace agent loop inside `sandbox_dir`."""
        sandbox = Path(sandbox_dir).resolve()
        active_mcp: dict[str, MCPStdioClient | MCPHttpClient] = {}
        mcp_tool_map: dict[str, tuple[MCPStdioClient | MCPHttpClient, str]] = {}
        tools = _workspace_tool_schemas()

        try:
            servers_cfg = mcp_servers if mcp_servers is not None else load_mcp_config_servers(sandbox)
            for s_name, s_cfg in servers_cfg.items():
                try:
                    client: MCPStdioClient | MCPHttpClient
                    if "url" in s_cfg:
                        client = MCPHttpClient(s_name, str(s_cfg["url"]), headers=s_cfg.get("headers"))
                    elif "command" in s_cfg:
                        client = MCPStdioClient(
                            s_name,
                            str(s_cfg["command"]),
                            list(s_cfg.get("args") or []),
                            env=s_cfg.get("env"),
                            cwd=sandbox,
                        ).start()
                    else:
                        continue
                    active_mcp[s_name] = client
                    for t_spec in client.list_tools():
                        tools.append(t_spec.to_openai_tool())
                        mcp_tool_map[t_spec.qualified_name] = (client, t_spec.tool_name)
                except Exception:
                    continue

            sys_parts = [
                "You are an autonomous engineering agent operating inside a workspace sandbox.",
                "Inspect relevant files before making changes, verify your fix by running tests when available, and call `submit` once verified.",
            ]
            if load_context_files:
                for ctx_name in ("CLAUDE.md", "AGENTS.md"):
                    ctx_file = sandbox / ctx_name
                    if ctx_file.is_file():
                        sys_parts.append(f"\n[{ctx_name}]\n" + ctx_file.read_text(encoding="utf-8", errors="replace")[:16_000])
            if self.system_rules_addition:
                sys_parts.append("\n[Additional Rules]\n" + self.system_rules_addition)
            if steering_notes:
                sys_parts.append("\n[Operator Constraints]\n- " + "\n- ".join(steering_notes))

            messages: list[dict[str, Any]] = [
                {"role": "system", "content": "\n".join(sys_parts)},
                {"role": "user", "content": instruction},
            ]

            tool_calls_made = 0
            tool_errors = 0
            repeated_error_spins = 0
            prev_err_sig = ""
            edited_any_file = False
            ran_verif = False
            submitted_ans = ""

            for step in range(self.max_steps):
                try:
                    resp = self._call_gateway_chat(messages, tools)
                except urllib.error.HTTPError as herr:
                    body_txt = herr.read().decode("utf-8", errors="replace")
                    return NativeAgentRunResult(
                        completed=False,
                        submitted_answer="",
                        steps_taken=step + 1,
                        tool_calls_made=tool_calls_made,
                        tool_errors=tool_errors,
                        repeated_error_spins=repeated_error_spins,
                        premature_stop=False,
                        ran_verification_cmd=ran_verif,
                        error_message=f"HTTP {herr.code}: {body_txt[:300]}",
                    )
                except Exception as exc:
                    return NativeAgentRunResult(
                        completed=False,
                        submitted_answer="",
                        steps_taken=step + 1,
                        tool_calls_made=tool_calls_made,
                        tool_errors=tool_errors,
                        repeated_error_spins=repeated_error_spins,
                        premature_stop=False,
                        ran_verification_cmd=ran_verif,
                        error_message=str(exc),
                    )

                choice = (resp.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                t_calls = msg.get("tool_calls") or []
                messages.append(
                    {
                        "role": "assistant",
                        "content": msg.get("content"),
                        **({"tool_calls": t_calls} if t_calls else {}),
                    }
                )

                if not t_calls:
                    final_txt = str(msg.get("content") or "").strip()
                    premature = bool(edited_any_file and not ran_verif)
                    return NativeAgentRunResult(
                        completed=True,
                        submitted_answer=final_txt,
                        steps_taken=step + 1,
                        tool_calls_made=tool_calls_made,
                        tool_errors=tool_errors,
                        repeated_error_spins=repeated_error_spins,
                        premature_stop=premature,
                        ran_verification_cmd=ran_verif,
                    )

                for tc in t_calls:
                    tool_calls_made += 1
                    tc_id = str(tc.get("id") or f"call_{tool_calls_made}")
                    fn = tc.get("function") or {}
                    t_name = str(fn.get("name") or "")
                    raw_args = fn.get("arguments") or "{}"
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except json.JSONDecodeError:
                        tool_errors += 1
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc_id,
                                "content": json.dumps({"error": "Malformed JSON in tool arguments"}),
                            }
                        )
                        continue

                    if t_name == "submit":
                        submitted_ans = str(parsed_args.get("answer") or "")
                        return NativeAgentRunResult(
                            completed=True,
                            submitted_answer=submitted_ans,
                            steps_taken=step + 1,
                            tool_calls_made=tool_calls_made,
                            tool_errors=tool_errors,
                            repeated_error_spins=repeated_error_spins,
                            premature_stop=bool(edited_any_file and not ran_verif),
                            ran_verification_cmd=ran_verif,
                        )

                    if t_name in {"write_file", "edit_file"}:
                        edited_any_file = True
                    if t_name == "run_command":
                        cmd_s = str(parsed_args.get("command") or "")
                        if any(k in cmd_s for k in ("pytest", "test", "tsc", "mypy", "ruff", "cargo", "go test")):
                            ran_verif = True

                    try:
                        if t_name in mcp_tool_map:
                            mcp_cli, real_name = mcp_tool_map[t_name]
                            res_obj = mcp_cli.call_tool(real_name, parsed_args)
                            is_err = bool(res_obj.get("isError"))
                            out_str = json.dumps(res_obj)
                        else:
                            out_str, is_err = self._exec_workspace_tool(sandbox, t_name, parsed_args)
                    except Exception as exc:
                        is_err = True
                        out_str = json.dumps({"error": str(exc)})

                    if is_err:
                        tool_errors += 1
                        sig = f"{t_name}:{json.dumps(parsed_args, sort_keys=True)}"
                        if sig == prev_err_sig:
                            repeated_error_spins += 1
                        prev_err_sig = sig
                    else:
                        prev_err_sig = ""

                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": out_str})

            return NativeAgentRunResult(
                completed=False,
                submitted_answer=submitted_ans,
                steps_taken=self.max_steps,
                tool_calls_made=tool_calls_made,
                tool_errors=tool_errors,
                repeated_error_spins=repeated_error_spins,
                premature_stop=False,
                ran_verification_cmd=ran_verif,
                error_message="Reached max_steps limit without calling submit",
            )
        finally:
            for cli in active_mcp.values():
                cli.close()

    def run_on_twin(
        self,
        handle: AgentTwinHandle,
        instruction: str,
        *,
        decision_point_messages: list[dict[str, Any]] | None = None,
        steering_notes: list[str] | None = None,
    ) -> NativeAgentRunResult:
        """Run decision-point continuation (`TraceDance`) against an `AgentTwinHandle` OpenEnv twin."""
        obs = handle.reset()
        tools = _twin_tool_schemas()
        sys_parts = [
            "You are an autonomous agent completing a stateful task environment.",
            "Always read authoritative documents, tables, or workbook sheets before mutating records or cells, then call `submit`.",
        ]
        if self.system_rules_addition:
            sys_parts.append("\n[Additional Rules]\n" + self.system_rules_addition)
        if steering_notes:
            sys_parts.append("\n[Operator Constraints]\n- " + "\n- ".join(steering_notes))

        messages: list[dict[str, Any]] = [{"role": "system", "content": "\n".join(sys_parts)}]
        if decision_point_messages:
            messages.extend(decision_point_messages)
        messages.append(
            {
                "role": "user",
                "content": f"Task: {instruction}\nAvailable Environment Context: {json.dumps(obs)}",
            }
        )

        tool_calls_made = 0
        tool_errors = 0
        repeated_error_spins = 0
        prev_err_sig = ""

        for step in range(self.max_steps):
            try:
                resp = self._call_gateway_chat(messages, tools)
            except Exception as exc:
                return NativeAgentRunResult(
                    completed=False,
                    submitted_answer="",
                    steps_taken=step + 1,
                    tool_calls_made=tool_calls_made,
                    tool_errors=tool_errors,
                    repeated_error_spins=repeated_error_spins,
                    premature_stop=False,
                    ran_verification_cmd=False,
                    error_message=str(exc),
                )

            choice = (resp.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            t_calls = msg.get("tool_calls") or []
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.get("content"),
                    **({"tool_calls": t_calls} if t_calls else {}),
                }
            )
            if not t_calls:
                ans = str(msg.get("content") or "").strip()
                handle.step(TwinAction(tool_name="submit", arguments={"answer": ans or "done"}))
                return NativeAgentRunResult(
                    completed=True,
                    submitted_answer=ans,
                    steps_taken=step + 1,
                    tool_calls_made=tool_calls_made,
                    tool_errors=tool_errors,
                    repeated_error_spins=repeated_error_spins,
                    premature_stop=False,
                    ran_verification_cmd=True,
                )

            for tc in t_calls:
                tool_calls_made += 1
                tc_id = str(tc.get("id") or f"call_{tool_calls_made}")
                fn = tc.get("function") or {}
                t_name = str(fn.get("name") or "")
                raw_args = fn.get("arguments") or "{}"
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except json.JSONDecodeError:
                    tool_errors += 1
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": json.dumps({"error": "Malformed JSON"})})
                    continue

                obs_out, _zero_rew, is_done, _safe_info = handle.step(
                    TwinAction(tool_name=t_name, arguments=parsed_args)
                )
                is_err = isinstance(obs_out, dict) and ("error" in obs_out or obs_out.get("status") == "ENV_UNSUPPORTED_TRANSITION")
                if is_err:
                    tool_errors += 1
                    sig = f"{t_name}:{json.dumps(parsed_args, sort_keys=True)}"
                    if sig == prev_err_sig:
                        repeated_error_spins += 1
                    prev_err_sig = sig
                else:
                    prev_err_sig = ""

                messages.append({"role": "tool", "tool_call_id": tc_id, "content": json.dumps(obs_out)})
                if is_done:
                    return NativeAgentRunResult(
                        completed=True,
                        submitted_answer=str(parsed_args.get("answer") or "submitted"),
                        steps_taken=step + 1,
                        tool_calls_made=tool_calls_made,
                        tool_errors=tool_errors,
                        repeated_error_spins=repeated_error_spins,
                        premature_stop=False,
                        ran_verification_cmd=True,
                    )

        return NativeAgentRunResult(
            completed=False,
            submitted_answer="",
            steps_taken=self.max_steps,
            tool_calls_made=tool_calls_made,
            tool_errors=tool_errors,
            repeated_error_spins=repeated_error_spins,
            premature_stop=False,
            ran_verification_cmd=False,
            error_message="Reached max_steps limit on Twin",
        )

"""Configurable, Extensible O(1)-Memory Session Discovery & Multi-Harness Importer (`habit discover`).

Discovers failed, abandoned, looping, or human-steered AI agent sessions across local CLIs and IDEs:
- Claude Code (`~/.claude/projects/*/*.jsonl`)
- OpenAI Codex CLI (`~/.codex/sessions/**/*.jsonl`)
- Google Antigravity (`~/.gemini/antigravity/brain/*/.system_generated/logs/transcript.jsonl`)
- Cursor (`state.vscdb` SQLite + `~/.cursor/projects/*/agent-transcripts/*`)
- Gemini CLI (`~/.gemini/tmp/**/*.json*`)
- Block Goose (`~/.local/share/goose/sessions/sessions.db` + `*.jsonl`)
- OpenCode (`~/.local/share/opencode/**`)
- Any user-specified custom CLI / niche harness path (JSONL, JSON, SQLite, Markdown/Aider/SpecStory, ATIF, OTLP)
  with transparent path reporting, inline path overrides, custom field maps, and `@register_importer`.
"""

from __future__ import annotations

import glob
import heapq
import json
import os
import platform
import re
import sqlite3
import stat
import subprocess
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

from pydantic import BaseModel, Field

from .ingest import estimate_turn_cost, iter_traces
from .ir import ArtifactBlob, EpisodeIR, EventRecord, HumanRescueDelta, StateSnapshot
from .security import open_hardened_sqlite, sanitize_untrusted_tool_text

MAX_TEXT_SNIPPET = 2048
MAX_TOOL_OUTPUT_SNIPPET = 1536
MAX_JSONL_LINE_BYTES = 262_144  # 256 KiB ceiling skips multi-MB base64 images & raw API blobs in O(1) RAM
MAX_MONOLITHIC_FILE_BYTES = 64 * 1024 * 1024  # 64 MiB safety cap on non-streaming .json / .md files
RETENTION_WARNING_DAYS = 23.0
RETENTION_LIMIT_DAYS = 30.0
_SAFE_SQL_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")

_CLAUDE_SKIP_BYTES = (
    b'"queue-operation"',
    b'"api-request-blob"',
    b'"api-request-shape"',
    b'"api-request"',
    b'"atis-latch"',
    b'"bridge-session"',
    b'"attachment"',
    b'"file-history-snapshot"',
    b'"file-history-delta"',
    b'"mode"',
)
_CODEX_SKIP_BYTES = (
    b'"world_state"',
    b'"compacted"',
    b'"item_completed"',
)

# Careful mid-session human steering detector (evaluated ONLY on user turns after step 0)
_STEERING_PHRASE_RE = re.compile(
    r"(?:^|\b)(?:"
    r"no[,\s]+(?:don'?t|do not|stop|that'?s|not|use|revert|undo|wait)|"
    r"stop\s+(?:doing|editing|changing|modifying|running|looping)|"
    r"don'?t\s+(?:mock|delete|remove|touch|change|modify|edit|hardcode|skip|use)|"
    r"do\s+not\s+(?:mock|delete|remove|touch|change|modify|edit|hardcode|skip|use)|"
    r"you\s+(?:broke|deleted|overwrote|missed|ignored|hallucinated|keep\s+repeating)|"
    r"that'?s\s+(?:wrong|not\s+what\s+i\s+asked|broken|incorrect)|"
    r"revert\s+(?:that|those|your|the\s+change)|"
    r"undo\s+(?:that|those|your)|"
    r"why\s+did\s+you\s+(?:change|delete|edit|touch|remove)|"
    r"instead\s+of\s+[a-z0-9_./-]+,?\s+(?:use|call|run|keep)|"
    r"wait[,\s]+(?:don'?t|stop|no|not\s+yet)"
    r")\b",
    re.IGNORECASE,
)

_SUCCESS_CLAIM_RE = re.compile(
    r"\b(?:all\s+tests?\s+(?:are\s+)?pass(?:ing|ed)?|fixed\s+and\s+verified|everything\s+builds?\s+cleanly|completed\s+successfully)\b",
    re.IGNORECASE,
)

_TEST_OR_BUILD_CMD_RE = re.compile(
    r"\b(?:pytest|py\.test|npm\s+test|pnpm\s+test|yarn\s+test|vitest|jest|cargo\s+test|go\s+test|tsc\b|mypy\b|ruff\s+check)\b",
    re.IGNORECASE,
)

_NONZERO_EXIT_RE = re.compile(
    r"(?:exit(?:ed)?\s+(?:with\s+)?(?:code|status)\s+[1-9]\d*|returncode[=:\s]+[1-9]\d*|Traceback\s+\(most\s+recent\s+call\s+last\)|FAILED\s+\[|AssertionError:|SyntaxError:|TypeError:|Command\s+failed)",
    re.IGNORECASE,
)

_ANTIGRAVITY_USER_REQ_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)
_MARKDOWN_TURN_RE = re.compile(
    r"^(?:#{1,4}\s*(?:User|Human|Assistant|Agent|Claude|Codex|/ask|/code)\b.*|>\s*(?:User|Human):.*|\*\*(?:User|Human|Assistant|Agent)\*\*:?.*)$",
    re.IGNORECASE | re.MULTILINE,
)


class SessionSourceSpec(BaseModel):
    """Transparent, user-overridable specification for a local session source or custom CLI."""

    source_id: str
    display_name: str
    paths: list[str] = Field(default_factory=list)
    format: str = "auto"
    enabled: bool = True
    confidence: str = "auto_detected"  # "auto_detected" | "user_configured" | "not_found"
    field_map: dict[str, str] = Field(default_factory=dict)


@dataclass(slots=True)
class ResolvedSourceStatus:
    """Resolved on-disk status shown to the user before/during `habit discover`."""

    source_id: str
    display_name: str
    format: str
    confidence: str
    enabled: bool
    paths: list[str]
    matched_files: int
    sample_files: list[str]
    total_bytes: int
    oldest_age_days: float | None = None
    expiry_warning: str = ""
    field_map: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class CompactTurnEvent:
    """Bounded-memory representation of a single turn or tool event inside a discovered session."""

    role: str  # "user" | "assistant" | "tool" | "system"
    text: str = ""
    thought: str = ""
    tool_name: str = ""
    tool_args: dict[str, Any] = field(default_factory=dict)
    tool_output: str = ""
    is_error: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0


@dataclass(slots=True)
class DiscoveredSession:
    """Compact summary + actionable task blueprint extracted from a local agent session."""

    session_id: str
    source_id: str
    source_path: str
    cwd: str = ""
    git_branch: str = ""
    model: str = "unknown"
    title: str = ""
    instruction: str = ""
    failure_summary: str = ""
    human_feedback: list[str] = field(default_factory=list)
    signals: list[str] = field(default_factory=list)
    touched_files: list[str] = field(default_factory=list)
    test_commands_seen: list[str] = field(default_factory=list)
    turn_count: int = 0
    tool_call_count: int = 0
    tool_error_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    started_at: str = ""
    ended_at: str = ""
    ended_ts_unix: float = 0.0
    git_base_commit: str = ""
    git_fix_commit: str = ""
    git_fix_files: list[str] = field(default_factory=list)
    pivot_turn_index: int = -1
    priority_score: float = 0.0
    compact_events: list[CompactTurnEvent] = field(default_factory=list)

    def to_summary_dict(self, *, include_events: bool = False) -> dict[str, Any]:
        d = {
            "session_id": self.session_id,
            "source_id": self.source_id,
            "source_path": self.source_path,
            "cwd": self.cwd,
            "git_branch": self.git_branch,
            "model": self.model,
            "title": self.title or _truncate(self.instruction, 84),
            "instruction": _truncate(self.instruction, 360),
            "failure_summary": self.failure_summary,
            "human_feedback": list(self.human_feedback),
            "signals": list(self.signals),
            "touched_files": list(self.touched_files),
            "test_commands_seen": list(self.test_commands_seen),
            "turn_count": self.turn_count,
            "tool_call_count": self.tool_call_count,
            "tool_error_count": self.tool_error_count,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "cost_usd": round(self.cost_usd, 4),
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "git_base_commit": self.git_base_commit,
            "git_fix_commit": self.git_fix_commit,
            "git_fix_files": list(self.git_fix_files),
            "pivot_turn_index": self.pivot_turn_index,
            "priority_score": round(self.priority_score, 3),
        }
        if include_events:
            d["compact_events"] = [asdict(ev) for ev in self.compact_events]
        return d


ImporterFn = Callable[[Path, SessionSourceSpec], Iterator[DiscoveredSession]]
_CUSTOM_IMPORTERS: dict[str, ImporterFn] = {}


def register_importer(format_name: str) -> Callable[[ImporterFn], ImporterFn]:
    """1-line decorator to register a custom Python session log importer for any niche CLI/harness."""
    key = format_name.strip().lower()
    if not key:
        raise ValueError("Importer format_name must be non-empty")

    def _decorator(fn: ImporterFn) -> ImporterFn:
        _CUSTOM_IMPORTERS[key] = fn
        return fn

    return _decorator


def get_registered_importers() -> dict[str, ImporterFn]:
    return dict(_CUSTOM_IMPORTERS)


def _truncate(text: str, limit: int = MAX_TEXT_SNIPPET) -> str:
    clean = sanitize_untrusted_tool_text(str(text or "")).strip()
    if len(clean) <= limit:
        return clean
    return clean[: limit - 3] + "..."


def _parse_iso_timestamp(ts: Any) -> float:
    if isinstance(ts, (int, float)):
        val = float(ts)
        return val / 1000.0 if val > 1e12 else val
    if not isinstance(ts, str) or not ts.strip():
        return 0.0
    raw = ts.strip()
    if raw.isdigit():
        val = float(raw)
        return val / 1000.0 if val > 1e12 else val
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return 0.0


def default_builtin_sources() -> list[SessionSourceSpec]:
    """Return OS-aware default session sources across major coding and MCP agents."""
    sys_name = platform.system().lower()
    cursor_paths = [
        "~/.cursor/projects/*/agent-transcripts/*",
    ]
    if sys_name == "darwin":
        cursor_paths.insert(0, "~/Library/Application Support/Cursor/User/globalStorage/state.vscdb")
    elif sys_name == "windows":
        appdata = os.environ.get("APPDATA", "~/AppData/Roaming")
        cursor_paths.insert(0, str(Path(appdata) / "Cursor/User/globalStorage/state.vscdb"))
    else:
        cursor_paths.insert(0, "~/.config/Cursor/User/globalStorage/state.vscdb")

    return [
        SessionSourceSpec(
            source_id="claude-code",
            display_name="Claude Code",
            paths=["~/.claude/projects/*/*.jsonl"],
            format="claude_jsonl",
        ),
        SessionSourceSpec(
            source_id="codex",
            display_name="OpenAI Codex CLI",
            paths=["~/.codex/sessions/**/*.jsonl"],
            format="codex_jsonl",
        ),
        SessionSourceSpec(
            source_id="antigravity",
            display_name="Google Antigravity",
            paths=["~/.gemini/antigravity/brain/*/.system_generated/logs/transcript.jsonl"],
            format="antigravity_jsonl",
        ),
        SessionSourceSpec(
            source_id="cursor",
            display_name="Cursor Composer & Agents",
            paths=cursor_paths,
            format="cursor_auto",
        ),
        SessionSourceSpec(
            source_id="gemini-cli",
            display_name="Gemini CLI",
            paths=["~/.gemini/tmp/**/*.jsonl", "~/.gemini/tmp/**/*.json"],
            format="gemini_json",
        ),
        SessionSourceSpec(
            source_id="goose",
            display_name="Block Goose",
            paths=["~/.local/share/goose/sessions/sessions.db", "~/.local/share/goose/sessions/*.jsonl"],
            format="goose_auto",
        ),
        SessionSourceSpec(
            source_id="opencode",
            display_name="OpenCode",
            paths=["~/.local/share/opencode/**/*.jsonl", "~/.local/share/opencode/storage/session/**/*.json"],
            format="jsonl",
        ),
    ]


def _expand_source_files_with_stat(paths: list[str]) -> list[tuple[Path, float, int]]:
    """Expand `~`, env vars, directories, and globs with a SINGLE `stat()` syscall per unique file."""
    seen: set[Path] = set()
    matched: list[tuple[Path, float, int]] = []
    for raw in paths:
        if not raw or not raw.strip():
            continue
        expanded = os.path.expandvars(os.path.expanduser(raw.strip()))
        p = Path(expanded)
        candidates: list[Path] = []
        if any(ch in expanded for ch in ("*", "?", "[")):
            candidates = [Path(x) for x in glob.glob(expanded, recursive=True)]
        elif p.is_file():
            candidates = [p]
        elif p.is_dir():
            for ext in ("*.jsonl", "*.json", "*.db", "*.sqlite", "*.vscdb", "*.md"):
                candidates.extend(p.rglob(ext))
        for c in candidates:
            try:
                st = c.stat()
                if not stat.S_ISREG(st.st_mode):
                    continue
                resolved = c.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    matched.append((resolved, st.st_mtime, st.st_size))
            except OSError:
                continue
    # Newest files first so bounded scans examine recent work first without re-statting
    matched.sort(key=lambda item: item[1], reverse=True)
    return matched


def expand_source_files(paths: list[str]) -> list[Path]:
    """Expand `~`, environment variables, directories, and globs into sorted unique files."""
    return [item[0] for item in _expand_source_files_with_stat(paths)]


def parse_custom_source_arg(spec_str: str) -> SessionSourceSpec:
    """Parse CLI string `name=path1,path2[:format]` or bare `/path/to/logs` into a SessionSourceSpec."""
    raw = spec_str.strip()
    fmt = "auto"
    if "=" in raw:
        name_part, rest = raw.split("=", 1)
        source_id = re.sub(r"[^a-zA-Z0-9_-]+", "-", name_part.strip()).strip("-").lower() or "custom-cli"
        display_name = name_part.strip()
    else:
        rest = raw
        stem = Path(os.path.expanduser(raw.split(",")[0])).stem or "custom"
        source_id = f"custom-{re.sub(r'[^a-zA-Z0-9_-]+', '-', stem).strip('-').lower() or 'logs'}"
        display_name = f"Custom ({stem})"

    # Optional trailing :format (avoid splitting Windows drive letters C:\...)
    if ":" in rest:
        head, maybe_fmt = rest.rsplit(":", 1)
        known_fmts = {
            "auto",
            "jsonl",
            "json",
            "sqlite",
            "markdown",
            "atif",
            "otlp",
            "claude_jsonl",
            "codex_jsonl",
            "antigravity_jsonl",
            "cursor_auto",
            "goose_auto",
            "gemini_json",
        } | set(_CUSTOM_IMPORTERS.keys())
        if maybe_fmt.strip().lower() in known_fmts and len(head) > 1:
            rest = head
            fmt = maybe_fmt.strip().lower()

    paths = [seg.strip() for seg in rest.split(",") if seg.strip()]
    return SessionSourceSpec(
        source_id=source_id,
        display_name=display_name,
        paths=paths,
        format=fmt,
        enabled=True,
        confidence="user_configured",
    )


def load_sources_config(config_path: str | Path | None = None) -> list[SessionSourceSpec]:
    """Merge built-in sources with optional persisted `.habit/sources.json` and `HABIT_SESSION_PATHS`."""
    by_id: dict[str, SessionSourceSpec] = {s.source_id: s for s in default_builtin_sources()}
    cfg_file = Path(config_path) if config_path else Path(".habit/sources.json")
    if cfg_file.is_file():
        try:
            raw_data = json.loads(cfg_file.read_text(encoding="utf-8"))
            items = raw_data.get("sources", raw_data) if isinstance(raw_data, dict) else raw_data
            if isinstance(items, list):
                for item in items:
                    spec = SessionSourceSpec.model_validate(item)
                    if spec.confidence == "auto_detected":
                        spec.confidence = "user_configured"
                    by_id[spec.source_id] = spec
        except Exception:
            pass

    env_paths = os.environ.get("HABIT_SESSION_PATHS", "").strip()
    if env_paths:
        for chunk in env_paths.split(";"):
            if chunk.strip():
                custom = parse_custom_source_arg(chunk)
                by_id[custom.source_id] = custom
    return list(by_id.values())


def save_sources_config(sources: list[SessionSourceSpec], config_path: str | Path | None = None) -> Path:
    """Persist user-customized session discovery paths and custom CLI definitions."""
    cfg_file = Path(config_path) if config_path else Path(".habit/sources.json")
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {"sources": [s.model_dump(mode="json") for s in sources]}
    cfg_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return cfg_file


def _resolve_session_sources_with_files(
    sources: list[SessionSourceSpec] | None = None,
    *,
    extra_paths: list[str] | None = None,
    source_overrides: list[str] | None = None,
    custom_sources: list[str] | None = None,
    only_sources: set[str] | None = None,
    exclude_sources: set[str] | None = None,
    config_path: str | Path | None = None,
) -> tuple[list[SessionSourceSpec], list[ResolvedSourceStatus], dict[str, list[Path]]]:
    """Resolve all session paths in a single filesystem pass, returning pre-expanded sorted file lists."""
    specs = {s.source_id: s.model_copy(deep=True) for s in (sources if sources is not None else load_sources_config(config_path))}

    for ov in source_overrides or []:
        parsed = parse_custom_source_arg(ov)
        if parsed.source_id in specs:
            existing = specs[parsed.source_id]
            existing.paths = parsed.paths
            if parsed.format != "auto":
                existing.format = parsed.format
            existing.confidence = "user_configured"
            existing.enabled = True
        else:
            specs[parsed.source_id] = parsed

    for cs in custom_sources or []:
        parsed = parse_custom_source_arg(cs)
        specs[parsed.source_id] = parsed

    for idx, p in enumerate(extra_paths or []):
        if p.strip():
            sid = f"custom-path-{idx + 1}"
            specs[sid] = SessionSourceSpec(
                source_id=sid,
                display_name=f"Custom Path ({Path(os.path.expanduser(p)).name})",
                paths=[p.strip()],
                format="auto",
                enabled=True,
                confidence="user_configured",
            )

    now = time.time()
    resolved_specs: list[SessionSourceSpec] = []
    statuses: list[ResolvedSourceStatus] = []
    files_by_source: dict[str, list[Path]] = {}

    for sid, spec in specs.items():
        if only_sources and sid not in only_sources:
            spec.enabled = False
        if exclude_sources and sid in exclude_sources:
            spec.enabled = False

        file_entries = _expand_source_files_with_stat(spec.paths) if spec.enabled else []
        files = [entry[0] for entry in file_entries]
        files_by_source[sid] = files
        total_bytes = sum(entry[2] for entry in file_entries)
        oldest_mtime = min((entry[1] for entry in file_entries), default=None)

        confidence = spec.confidence
        if confidence != "user_configured":
            confidence = "auto_detected" if files else "not_found"
        spec.confidence = confidence

        oldest_days = round((now - oldest_mtime) / 86400.0, 1) if oldest_mtime is not None else None
        expiry_warn = ""
        if sid in {"claude-code", "codex"} and oldest_days is not None and oldest_days >= RETENTION_WARNING_DAYS:
            days_left = max(0, int(round(RETENTION_LIMIT_DAYS - oldest_days)))
            expiry_warn = f"Local logs up to {oldest_days:.0f}d old (~{days_left}d before 30-day CLI auto-purge)"

        resolved_specs.append(spec)
        statuses.append(
            ResolvedSourceStatus(
                source_id=sid,
                display_name=spec.display_name,
                format=spec.format,
                confidence=confidence,
                enabled=spec.enabled,
                paths=list(spec.paths),
                matched_files=len(files),
                sample_files=[str(f) for f in files[:3]],
                total_bytes=total_bytes,
                oldest_age_days=oldest_days,
                expiry_warning=expiry_warn,
                field_map=dict(spec.field_map),
            )
        )

    return resolved_specs, statuses, files_by_source


def resolve_session_sources(
    sources: list[SessionSourceSpec] | None = None,
    *,
    extra_paths: list[str] | None = None,
    source_overrides: list[str] | None = None,
    custom_sources: list[str] | None = None,
    only_sources: set[str] | None = None,
    exclude_sources: set[str] | None = None,
    config_path: str | Path | None = None,
) -> tuple[list[SessionSourceSpec], list[ResolvedSourceStatus]]:
    """Resolve all configured & auto-detected session paths and compute transparent file counts."""
    resolved_specs, statuses, _files = _resolve_session_sources_with_files(
        sources,
        extra_paths=extra_paths,
        source_overrides=source_overrides,
        custom_sources=custom_sources,
        only_sources=only_sources,
        exclude_sources=exclude_sources,
        config_path=config_path,
    )
    return resolved_specs, statuses


def _extract_file_path_from_args(tool_name: str, args: dict[str, Any]) -> str | None:
    lower = tool_name.lower()
    if lower in {"list_dir", "find_by_name", "grep_search", "glob", "grep", "ls", "search_files"}:
        return None
    for key in ("file_path", "path", "target_file", "filepath", "filename", "notebook_path", "TargetFile", "Path"):
        val = args.get(key)
        if isinstance(val, str) and val.strip() and not val.startswith("http"):
            return val.strip()
    if "apply_patch" in lower or "patch" in lower:
        patch_txt = str(args.get("input") or args.get("patch") or "")
        m = re.search(r"\*\*\*\s+(?:Update|Add|Delete)\s+File:\s+([^\r\n]+)", patch_txt)
        if m:
            return m.group(1).strip()
    return None


def _finalize_discovered_session(
    session: DiscoveredSession,
    *,
    aborted: bool = False,
) -> DiscoveredSession | None:
    """Run deterministic O(turns) signal detection & priority scoring without LLM calls."""
    if not session.instruction and not session.compact_events:
        return None

    if session.cost_usd <= 0.0 and (session.input_tokens or session.output_tokens):
        eff_in = session.input_tokens + int(session.cache_read_tokens * 0.1) + int(session.cache_write_tokens * 1.25)
        session.cost_usd = estimate_turn_cost(session.model, eff_in, session.output_tokens)

    signals: list[str] = []
    feedback_quotes: list[str] = []
    failure_reasons: list[str] = []

    seen_user_turns = 0
    consecutive_tool_errors = 0
    max_consecutive_errors = 0
    repeated_call_streak = 0
    max_repeat_streak = 0
    prev_call_sig: tuple[str, tuple[tuple[str, str], ...]] | None = None
    last_test_failed = False
    ran_any_test = False
    pivot_idx = -1
    last_assistant_text = ""

    for idx, ev in enumerate(session.compact_events):
        if ev.role == "user":
            seen_user_turns += 1
            if seen_user_turns > 1 and ev.text:
                if "[request interrupted" in ev.text.lower():
                    aborted = True
                    if pivot_idx < 0:
                        pivot_idx = idx
                elif _STEERING_PHRASE_RE.search(ev.text):
                    feedback_quotes.append(_truncate(ev.text, 280))
                    if pivot_idx < 0:
                        pivot_idx = idx
        elif ev.role == "assistant":
            if ev.text:
                last_assistant_text = ev.text
            if ev.tool_name:
                sig = (ev.tool_name, tuple(sorted((str(k), str(v)) for k, v in ev.tool_args.items())))
                if sig == prev_call_sig:
                    repeated_call_streak += 1
                    max_repeat_streak = max(max_repeat_streak, repeated_call_streak)
                else:
                    repeated_call_streak = 1
                    prev_call_sig = sig

                cmd_str = str(ev.tool_args.get("command") or ev.tool_args.get("cmd") or ev.tool_args.get("CommandLine") or "")
                if cmd_str and _TEST_OR_BUILD_CMD_RE.search(cmd_str):
                    ran_any_test = True
                    if cmd_str.strip() not in session.test_commands_seen and len(session.test_commands_seen) < 5:
                        session.test_commands_seen.append(_truncate(cmd_str.strip(), 160))
        elif ev.role == "tool":
            if ev.is_error or _NONZERO_EXIT_RE.search(ev.tool_output):
                consecutive_tool_errors += 1
                max_consecutive_errors = max(max_consecutive_errors, consecutive_tool_errors)
                if pivot_idx < 0:
                    pivot_idx = max(0, idx - 1)
                if ev.tool_name.lower() in {"bash", "run_command", "shell", "exec_command"}:
                    last_test_failed = True
            else:
                if consecutive_tool_errors > 0 and ev.tool_name.lower() in {"bash", "run_command", "shell", "exec_command"}:
                    last_test_failed = False
                consecutive_tool_errors = 0

    if feedback_quotes:
        signals.append("human_steering")
        failure_reasons.append(f"Human intervened {len(feedback_quotes)}x ({_truncate(feedback_quotes[0], 110)})")

    if aborted:
        signals.append("turn_aborted")
        failure_reasons.append("User aborted or interrupted in-flight agent execution")

    if max_consecutive_errors >= 2 or max_repeat_streak >= 3:
        signals.append("tool_error_cascade")
        if max_repeat_streak >= 3:
            failure_reasons.append(f"Repeated identical tool call {max_repeat_streak}x in a loop")
        else:
            failure_reasons.append(f"{max_consecutive_errors} consecutive tool/command errors")

    if last_assistant_text and _SUCCESS_CLAIM_RE.search(last_assistant_text):
        if last_test_failed or (session.touched_files and not ran_any_test and session.tool_error_count > 0):
            signals.append("unverified_success_claim")
            failure_reasons.append("Claimed tests/fix passed despite failing or unexecuted test command")

    if (aborted or last_test_failed or consecutive_tool_errors >= 1) and (
        session.cost_usd >= 0.25 or (session.input_tokens + session.output_tokens) >= 25_000
    ):
        signals.append("abandoned_high_burn")
        failure_reasons.append(f"High-spend unfinished/errored run (${session.cost_usd:.2f})")

    session.signals = signals
    session.human_feedback = feedback_quotes[:5]
    session.pivot_turn_index = pivot_idx if pivot_idx >= 0 else max(0, len(session.compact_events) // 2)
    session.failure_summary = "; ".join(failure_reasons) if failure_reasons else "Clean session (no steering or error cascade detected)"

    # Priority score ranks highest-value benchmark candidates first
    score = 0.0
    if "human_steering" in signals:
        score += 45.0 + min(15.0, 5.0 * len(feedback_quotes))
    if "unverified_success_claim" in signals:
        score += 25.0
    if "tool_error_cascade" in signals:
        score += 20.0
    if "turn_aborted" in signals:
        score += 15.0
    if "abandoned_high_burn" in signals:
        score += 12.0
    if session.touched_files:
        score += 8.0
    score += min(15.0, session.cost_usd * 4.0)
    session.priority_score = round(score, 3)
    return session


def _iter_claude_code_jsonl(path: Path, spec: SessionSourceSpec) -> Iterator[DiscoveredSession]:
    """O(1) streaming parser for Claude Code `~/.claude/projects/*/*.jsonl` transcripts."""
    session = DiscoveredSession(
        session_id=path.stem,
        source_id=spec.source_id,
        source_path=str(path),
    )
    aborted = False
    explicit_cost = 0.0
    touched_set: set[str] = set()

    with path.open("rb") as fh:
        for raw_bytes in fh:
            n_bytes = len(raw_bytes)
            if n_bytes < 12:
                continue
            head_probe = raw_bytes[:320]
            if any(tok in head_probe for tok in _CLAUDE_SKIP_BYTES):
                continue
            if n_bytes > 320 and any(tok in raw_bytes[-240:] for tok in _CLAUDE_SKIP_BYTES):
                continue
            if n_bytes > MAX_JSONL_LINE_BYTES:
                # Multi-MB line (e.g. inline base64 screenshot or huge tool dump): check error flag in O(1) RAM without json.loads
                if b'"is_error":true' in head_probe or b"Traceback (most recent" in raw_bytes[:4096]:
                    session.tool_error_count += 1
                    if len(session.compact_events) < 240:
                        session.compact_events.append(
                            CompactTurnEvent(role="tool", tool_name="large_tool_result", tool_output="[Oversized tool error output]", is_error=True)
                        )
                continue
            try:
                rec = json.loads(raw_bytes)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if not isinstance(rec, dict):
                continue

            rtype = rec.get("type")
            if not session.cwd and isinstance(rec.get("cwd"), str):
                session.cwd = rec["cwd"]
            if not session.git_branch and isinstance(rec.get("gitBranch"), str):
                session.git_branch = rec["gitBranch"]
            if isinstance(rec.get("sessionId"), str) and rec["sessionId"]:
                session.session_id = rec["sessionId"]

            ts_str = str(rec.get("timestamp") or "")
            if ts_str:
                if not session.started_at:
                    session.started_at = ts_str
                session.ended_at = ts_str
                session.ended_ts_unix = _parse_iso_timestamp(ts_str) or session.ended_ts_unix

            if rtype in {"custom-title", "ai-title"}:
                session.title = _truncate(str(rec.get("customTitle") or rec.get("aiTitle") or session.title), 120)
                continue

            if rtype == "cost-state":
                explicit_cost = max(explicit_cost, float(rec.get("totalCostUSD") or 0.0))
                continue

            if rtype == "system":
                if rec.get("preventedContinuation") or str(rec.get("stopReason") or "") == "interrupt":
                    aborted = True
                continue

            if rtype == "user":
                msg = rec.get("message")
                if not isinstance(msg, dict):
                    continue
                content = msg.get("content")
                if isinstance(content, str):
                    txt = _truncate(content, MAX_TEXT_SNIPPET)
                    if txt:
                        if not session.instruction and not txt.startswith("<local-command"):
                            session.instruction = txt
                        session.turn_count += 1
                        if len(session.compact_events) < 240:
                            session.compact_events.append(CompactTurnEvent(role="user", text=txt))
                elif isinstance(content, list):
                    user_texts: list[str] = []
                    for blk in content:
                        if not isinstance(blk, dict):
                            continue
                        btype = blk.get("type")
                        if btype == "tool_result":
                            is_err = bool(blk.get("is_error"))
                            t_out = blk.get("content")
                            if isinstance(t_out, list):
                                t_out_str = " ".join(str(x.get("text") or "") for x in t_out if isinstance(x, dict))
                            else:
                                t_out_str = str(t_out or "")
                            if is_err or _NONZERO_EXIT_RE.search(t_out_str):
                                session.tool_error_count += 1
                                is_err = True
                            if len(session.compact_events) < 240:
                                session.compact_events.append(
                                    CompactTurnEvent(
                                        role="tool",
                                        tool_name=str(blk.get("name") or "tool_result"),
                                        tool_output=_truncate(t_out_str, MAX_TOOL_OUTPUT_SNIPPET),
                                        is_error=is_err,
                                    )
                                )
                        elif btype == "text":
                            t_val = str(blk.get("text") or "").strip()
                            if t_val:
                                user_texts.append(t_val)
                    if user_texts:
                        joined = _truncate(" ".join(user_texts), MAX_TEXT_SNIPPET)
                        if not session.instruction and not joined.startswith("<"):
                            session.instruction = joined
                        session.turn_count += 1
                        if len(session.compact_events) < 240:
                            session.compact_events.append(CompactTurnEvent(role="user", text=joined))

            elif rtype == "assistant":
                msg = rec.get("message")
                if not isinstance(msg, dict):
                    continue
                if isinstance(msg.get("model"), str) and msg["model"]:
                    session.model = msg["model"]
                usage = msg.get("usage") or {}
                in_tok = int(usage.get("input_tokens") or 0)
                out_tok = int(usage.get("output_tokens") or 0)
                c_read = int(usage.get("cache_read_input_tokens") or 0)
                c_write = int(usage.get("cache_creation_input_tokens") or 0)
                session.input_tokens += in_tok
                session.output_tokens += out_tok
                session.cache_read_tokens += c_read
                session.cache_write_tokens += c_write

                content = msg.get("content")
                texts: list[str] = []
                thoughts: list[str] = []
                tool_uses: list[tuple[str, dict[str, Any]]] = []
                if isinstance(content, list):
                    for blk in content:
                        if not isinstance(blk, dict):
                            continue
                        btype = blk.get("type")
                        if btype == "text":
                            texts.append(str(blk.get("text") or ""))
                        elif btype == "thinking":
                            thoughts.append(str(blk.get("thinking") or ""))
                        elif btype == "tool_use":
                            t_name = str(blk.get("name") or "tool")
                            t_in = blk.get("input") if isinstance(blk.get("input"), dict) else {}
                            tool_uses.append((t_name, t_in))
                            session.tool_call_count += 1
                            fpath = _extract_file_path_from_args(t_name, t_in)
                            if fpath and fpath not in touched_set and len(session.touched_files) < 40:
                                touched_set.add(fpath)
                                session.touched_files.append(fpath)
                elif isinstance(content, str):
                    texts.append(content)

                session.turn_count += 1
                if len(session.compact_events) < 240:
                    if texts or thoughts or not tool_uses:
                        session.compact_events.append(
                            CompactTurnEvent(
                                role="assistant",
                                text=_truncate(" ".join(texts), MAX_TEXT_SNIPPET),
                                thought=_truncate(" ".join(thoughts), 1024),
                                input_tokens=in_tok,
                                output_tokens=out_tok,
                                cache_read_tokens=c_read,
                                cache_write_tokens=c_write,
                            )
                        )
                    for t_name, t_in in tool_uses:
                        if len(session.compact_events) < 240:
                            compact_args = {k: _truncate(str(v), 400) if isinstance(v, str) else v for k, v in list(t_in.items())[:8]}
                            session.compact_events.append(
                                CompactTurnEvent(
                                    role="assistant",
                                    tool_name=t_name,
                                    tool_args=compact_args,
                                )
                            )

    if explicit_cost > 0.0:
        session.cost_usd = explicit_cost
    finalized = _finalize_discovered_session(session, aborted=aborted)
    if finalized is not None:
        yield finalized


def _iter_codex_jsonl(path: Path, spec: SessionSourceSpec) -> Iterator[DiscoveredSession]:
    """O(1) streaming parser for OpenAI Codex CLI `~/.codex/sessions/**/*.jsonl` transcripts."""
    session = DiscoveredSession(
        session_id=path.stem,
        source_id=spec.source_id,
        source_path=str(path),
        model="codex-default",
    )
    aborted = False
    touched_set: set[str] = set()
    call_names: dict[str, str] = {}

    with path.open("rb") as fh:
        for raw_bytes in fh:
            n_bytes = len(raw_bytes)
            if n_bytes < 12:
                continue
            probe = raw_bytes[:320]
            if any(tok in probe for tok in _CODEX_SKIP_BYTES):
                continue
            if n_bytes > MAX_JSONL_LINE_BYTES:
                if b"Traceback (most recent" in raw_bytes[:4096] or b"exit code" in raw_bytes[:4096]:
                    session.tool_error_count += 1
                continue
            try:
                rec = json.loads(raw_bytes)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if not isinstance(rec, dict):
                continue

            rtype = rec.get("type")
            payload = rec.get("payload") if isinstance(rec.get("payload"), dict) else {}
            ts_str = str(rec.get("timestamp") or payload.get("timestamp") or "")
            if ts_str:
                if not session.started_at:
                    session.started_at = ts_str
                session.ended_at = ts_str
                session.ended_ts_unix = _parse_iso_timestamp(ts_str) or session.ended_ts_unix

            if rtype == "session_meta":
                session.session_id = str(payload.get("session_id") or payload.get("id") or session.session_id)
                if isinstance(payload.get("cwd"), str):
                    session.cwd = payload["cwd"]
                continue

            if rtype == "turn_context":
                if isinstance(payload.get("cwd"), str) and not session.cwd:
                    session.cwd = payload["cwd"]
                if isinstance(payload.get("model"), str) and payload["model"]:
                    session.model = payload["model"]
                continue

            if rtype == "token_usage_record":
                usage = payload.get("turn_token_usage") or payload.get("usage") or {}
                if isinstance(usage, dict):
                    in_tok = int(usage.get("input_tokens") or 0)
                    cached = int(usage.get("cached_input_tokens") or 0)
                    out_tok = int(usage.get("output_tokens") or 0)
                    session.input_tokens += max(0, in_tok - cached)
                    session.cache_read_tokens += cached
                    session.output_tokens += out_tok
                continue

            if rtype == "event_msg":
                ptype = payload.get("type")
                if ptype == "turn_aborted":
                    aborted = True
                continue

            if rtype == "response_item":
                ptype = payload.get("type")
                if ptype == "message":
                    role = str(payload.get("role") or "")
                    if role not in {"user", "assistant"}:
                        continue
                    parts = payload.get("content")
                    texts: list[str] = []
                    if isinstance(parts, list):
                        for p in parts:
                            if isinstance(p, dict) and p.get("type") in {"input_text", "output_text", "text"}:
                                t_val = str(p.get("text") or "").strip()
                                if t_val:
                                    texts.append(t_val)
                    elif isinstance(parts, str) and parts.strip():
                        texts.append(parts.strip())
                    if not texts:
                        continue
                    joined = _truncate(" ".join(texts), MAX_TEXT_SNIPPET)
                    # Skip injected environment XML blocks when picking initial user instruction
                    if role == "user" and not session.instruction and not joined.startswith("<environment_context"):
                        session.instruction = joined
                    session.turn_count += 1
                    if len(session.compact_events) < 240:
                        session.compact_events.append(CompactTurnEvent(role=role, text=joined))

                elif ptype in {"function_call", "custom_tool_call"}:
                    t_name = str(payload.get("name") or "tool")
                    call_id = str(payload.get("call_id") or payload.get("id") or "")
                    raw_args = payload.get("arguments") if ptype == "function_call" else payload.get("input")
                    if isinstance(raw_args, str):
                        try:
                            args_dict = json.loads(raw_args)
                            if not isinstance(args_dict, dict):
                                args_dict = {"input": _truncate(raw_args, 500)}
                        except json.JSONDecodeError:
                            args_dict = {"input": _truncate(raw_args, 500)}
                    elif isinstance(raw_args, dict):
                        args_dict = raw_args
                    else:
                        args_dict = {}
                    if call_id:
                        call_names[call_id] = t_name
                    session.tool_call_count += 1
                    fpath = _extract_file_path_from_args(t_name, args_dict)
                    if fpath and fpath not in touched_set and len(session.touched_files) < 40:
                        touched_set.add(fpath)
                        session.touched_files.append(fpath)
                    if len(session.compact_events) < 240:
                        compact_args = {k: _truncate(str(v), 400) if isinstance(v, str) else v for k, v in list(args_dict.items())[:8]}
                        session.compact_events.append(CompactTurnEvent(role="assistant", tool_name=t_name, tool_args=compact_args))

                elif ptype in {"function_call_output", "custom_tool_call_output"}:
                    call_id = str(payload.get("call_id") or payload.get("id") or "")
                    t_name = str(payload.get("name") or call_names.get(call_id, "tool"))
                    out_str = _truncate(str(payload.get("output") or ""), MAX_TOOL_OUTPUT_SNIPPET)
                    is_err = bool(_NONZERO_EXIT_RE.search(out_str))
                    if is_err:
                        session.tool_error_count += 1
                    if len(session.compact_events) < 240:
                        session.compact_events.append(
                            CompactTurnEvent(role="tool", tool_name=t_name, tool_output=out_str, is_error=is_err)
                        )

    finalized = _finalize_discovered_session(session, aborted=aborted)
    if finalized is not None:
        yield finalized


def _iter_antigravity_jsonl(path: Path, spec: SessionSourceSpec) -> Iterator[DiscoveredSession]:
    """O(1) streaming parser for Antigravity `brain/<id>/.system_generated/logs/transcript.jsonl`."""
    conv_id = path.parent.parent.parent.name if path.parent.name == "logs" else path.stem
    session = DiscoveredSession(
        session_id=conv_id,
        source_id=spec.source_id,
        source_path=str(path),
    )
    touched_set: set[str] = set()

    with path.open("rb") as fh:
        for raw_bytes in fh:
            if len(raw_bytes) < 12 or len(raw_bytes) > MAX_JSONL_LINE_BYTES:
                continue
            try:
                rec = json.loads(raw_bytes)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if not isinstance(rec, dict):
                continue

            rtype = rec.get("type")
            ts_str = str(rec.get("created_at") or "")
            if ts_str:
                if not session.started_at:
                    session.started_at = ts_str
                session.ended_at = ts_str
                session.ended_ts_unix = _parse_iso_timestamp(ts_str) or session.ended_ts_unix

            if rtype == "USER_INPUT":
                raw_c = str(rec.get("content") or "")
                m = _ANTIGRAVITY_USER_REQ_RE.search(raw_c)
                txt = _truncate(m.group(1) if m else raw_c, MAX_TEXT_SNIPPET)
                if txt:
                    if not session.instruction:
                        session.instruction = txt
                    session.turn_count += 1
                    if len(session.compact_events) < 240:
                        session.compact_events.append(CompactTurnEvent(role="user", text=txt))

            elif rtype == "PLANNER_RESPONSE":
                if isinstance(rec.get("model"), str) and rec["model"]:
                    session.model = rec["model"]
                in_tok = int(rec.get("input_tokens") or 0)
                c_read = int(rec.get("cache_read_tokens") or 0)
                out_tok = int(rec.get("output_tokens") or 0)
                session.input_tokens += in_tok
                session.cache_read_tokens += c_read
                session.output_tokens += out_tok
                session.turn_count += 1
                txt = _truncate(str(rec.get("content") or ""), MAX_TEXT_SNIPPET)
                th = _truncate(str(rec.get("thinking") or ""), 1024)
                if (txt or th) and len(session.compact_events) < 240:
                    session.compact_events.append(
                        CompactTurnEvent(
                            role="assistant",
                            text=txt,
                            thought=th,
                            input_tokens=in_tok,
                            output_tokens=out_tok,
                            cache_read_tokens=c_read,
                        )
                    )
                for tc in rec.get("tool_calls") or []:
                    if not isinstance(tc, dict):
                        continue
                    t_name = str(tc.get("name") or "tool")
                    t_args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                    session.tool_call_count += 1
                    fpath = _extract_file_path_from_args(t_name, t_args)
                    if fpath:
                        p_clean = fpath.strip('"')
                        if p_clean not in touched_set and len(session.touched_files) < 40:
                            touched_set.add(p_clean)
                            session.touched_files.append(p_clean)
                        if not session.cwd and p_clean.startswith("/"):
                            parent = str(Path(p_clean).parent)
                            session.cwd = parent
                    if len(session.compact_events) < 240:
                        session.compact_events.append(
                            CompactTurnEvent(
                                role="assistant",
                                tool_name=t_name,
                                tool_args={k: _truncate(str(v), 400) for k, v in list(t_args.items())[:8]},
                            )
                        )

            elif rtype == "GENERIC":
                c_str = _truncate(str(rec.get("content") or ""), MAX_TOOL_OUTPUT_SNIPPET)
                is_err = bool(_NONZERO_EXIT_RE.search(c_str))
                if is_err:
                    session.tool_error_count += 1
                if len(session.compact_events) < 240:
                    session.compact_events.append(
                        CompactTurnEvent(role="tool", tool_name="tool_output", tool_output=c_str, is_error=is_err)
                    )

    finalized = _finalize_discovered_session(session)
    if finalized is not None:
        yield finalized


def _dict_to_discovered_session(
    raw: dict[str, Any],
    *,
    source_id: str,
    source_path: str,
    default_id: str,
    field_map: dict[str, str],
) -> DiscoveredSession | None:
    """Flexible schema-inferring converter for Cursor, Gemini CLI, OpenCode, or custom JSON/SQLite blobs."""
    sid_key = field_map.get("session_id", "")
    sid = str(
        (raw.get(sid_key) if sid_key else None)
        or raw.get("session_id")
        or raw.get("sessionId")
        or raw.get("composerId")
        or raw.get("conversation_id")
        or raw.get("id")
        or default_id
    )
    cwd_key = field_map.get("cwd", "")
    cwd = str((raw.get(cwd_key) if cwd_key else None) or raw.get("cwd") or raw.get("workspace") or raw.get("project_root") or "")
    model_key = field_map.get("model", "")
    model = str((raw.get(model_key) if model_key else None) or raw.get("model") or "unknown")
    cost_key = field_map.get("cost_usd", "")
    cost = float((raw.get(cost_key) if cost_key else None) or raw.get("cost_usd") or raw.get("totalCostUSD") or 0.0)

    session = DiscoveredSession(
        session_id=sid,
        source_id=source_id,
        source_path=source_path,
        cwd=cwd,
        model=model,
        title=_truncate(str(raw.get("title") or raw.get("name") or ""), 120),
        cost_usd=cost,
    )

    msgs_key = field_map.get("messages", "")
    msgs = (
        (raw.get(msgs_key) if msgs_key else None)
        or raw.get("messages")
        or raw.get("conversation")
        or raw.get("turns")
        or raw.get("events")
        or raw.get("history")
        or raw.get("steps")
    )
    if not isinstance(msgs, list):
        return None

    role_k = field_map.get("role", "")
    content_k = field_map.get("content", "")
    tool_k = field_map.get("tool_name", "")
    args_k = field_map.get("tool_args", "")
    out_k = field_map.get("tool_output", "")
    touched_set: set[str] = set()

    for item in msgs:
        if not isinstance(item, dict):
            continue
        raw_role = str(
            (item.get(role_k) if role_k else None)
            or item.get("role")
            or item.get("actor")
            or item.get("source")
            or item.get("sender")
            or item.get("type")
            or ""
        ).lower()
        # Cursor composer uses integer type 1=user, 2=assistant
        if raw_role == "1" or "user" in raw_role or "human" in raw_role:
            role = "user"
        elif "tool" in raw_role or "observation" in raw_role or "result" in raw_role:
            role = "tool"
        else:
            role = "assistant"

        raw_txt = (
            (item.get(content_k) if content_k else None)
            or item.get("content")
            or item.get("text")
            or item.get("message")
            or item.get("response_text")
            or item.get("prompt")
            or ""
        )
        if isinstance(raw_txt, list):
            txt = _truncate(
                " ".join(str(p.get("text") or p.get("content") or "") if isinstance(p, dict) else str(p) for p in raw_txt),
                MAX_TEXT_SNIPPET,
            )
        elif isinstance(raw_txt, dict):
            txt = _truncate(json.dumps(raw_txt), MAX_TEXT_SNIPPET)
        else:
            txt = _truncate(str(raw_txt), MAX_TEXT_SNIPPET)

        t_name = str((item.get(tool_k) if tool_k else None) or item.get("tool_name") or item.get("name") or "")
        t_args_raw = (item.get(args_k) if args_k else None) or item.get("arguments") or item.get("args") or item.get("input") or {}
        if isinstance(t_args_raw, str):
            try:
                t_args = json.loads(t_args_raw) if t_args_raw.strip().startswith("{") else {"raw": _truncate(t_args_raw, 400)}
            except json.JSONDecodeError:
                t_args = {"raw": _truncate(t_args_raw, 400)}
        elif isinstance(t_args_raw, dict):
            t_args = t_args_raw
        else:
            t_args = {}

        if role == "user":
            if txt and not session.instruction:
                session.instruction = txt
            session.turn_count += 1
            if len(session.compact_events) < 240:
                session.compact_events.append(CompactTurnEvent(role="user", text=txt))
        elif role == "tool":
            out_val = str((item.get(out_k) if out_k else None) or item.get("output") or txt)
            is_err = bool(item.get("is_error") or _NONZERO_EXIT_RE.search(out_val))
            if is_err:
                session.tool_error_count += 1
            if len(session.compact_events) < 240:
                session.compact_events.append(
                    CompactTurnEvent(role="tool", tool_name=t_name or "tool", tool_output=_truncate(out_val, MAX_TOOL_OUTPUT_SNIPPET), is_error=is_err)
                )
        else:
            session.turn_count += 1
            usage = item.get("usage") or item.get("metrics") or {}
            if isinstance(usage, dict):
                session.input_tokens += int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
                session.output_tokens += int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
            if t_name:
                session.tool_call_count += 1
                fp = _extract_file_path_from_args(t_name, t_args)
                if fp and fp not in touched_set and len(session.touched_files) < 40:
                    touched_set.add(fp)
                    session.touched_files.append(fp)
            for tc in item.get("tool_calls") or []:
                if isinstance(tc, dict):
                    fn = tc.get("function") or tc
                    sub_name = str(fn.get("name") or "tool")
                    sub_args = fn.get("arguments") or {}
                    if isinstance(sub_args, str):
                        try:
                            sub_args = json.loads(sub_args)
                        except json.JSONDecodeError:
                            sub_args = {}
                    session.tool_call_count += 1
                    if isinstance(sub_args, dict):
                        fp = _extract_file_path_from_args(sub_name, sub_args)
                        if fp and fp not in touched_set and len(session.touched_files) < 40:
                            touched_set.add(fp)
                            session.touched_files.append(fp)
                    if len(session.compact_events) < 240:
                        session.compact_events.append(CompactTurnEvent(role="assistant", tool_name=sub_name, tool_args=sub_args if isinstance(sub_args, dict) else {}))
            if (txt or t_name) and len(session.compact_events) < 240:
                session.compact_events.append(CompactTurnEvent(role="assistant", text=txt, tool_name=t_name, tool_args=t_args))

    ts_val = raw.get(field_map.get("timestamp", "")) if field_map.get("timestamp") else (raw.get("updated_at") or raw.get("timestamp") or raw.get("created_at"))
    if ts_val:
        session.ended_at = str(ts_val)
        session.ended_ts_unix = _parse_iso_timestamp(ts_val)
    return _finalize_discovered_session(session)


def _iter_sqlite_sessions(path: Path, spec: SessionSourceSpec) -> Iterator[DiscoveredSession]:
    """Read-only hardened SQLite importer supporting Cursor `state.vscdb`, Goose `sessions.db`, and custom SQLite DBs."""
    try:
        conn = open_hardened_sqlite(path, read_only=True)
    except Exception:
        return
    try:
        cur = conn.cursor()
        custom_sql = spec.field_map.get("sqlite_query", "").strip().rstrip(";").strip()
        if custom_sql:
            low_sql = custom_sql.lower()
            if ";" in custom_sql or not (low_sql.startswith("select ") or low_sql.startswith("with ")):
                return
            if any(bad in low_sql for bad in ("pragma ", "attach ", "detach ", "load_extension")):
                return
            for idx, row in enumerate(cur.execute(custom_sql)):
                blob = row[-1]
                if isinstance(blob, bytes):
                    blob = blob.decode("utf-8", errors="replace")
                if isinstance(blob, str) and blob.lstrip().startswith("{"):
                    try:
                        parsed = json.loads(blob)
                        if isinstance(parsed, dict):
                            ds = _dict_to_discovered_session(
                                parsed,
                                source_id=spec.source_id,
                                source_path=str(path),
                                default_id=str(row[0]) if len(row) > 1 else f"sql_{idx}",
                                field_map=spec.field_map,
                            )
                            if ds is not None:
                                yield ds
                    except json.JSONDecodeError:
                        continue
            return

        tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]

        # 1. Cursor `cursorDiskKV` / `ItemTable` composerData:<id>
        for kv_table in ("cursorDiskKV", "ItemTable"):
            if kv_table in tables:
                for key, val in cur.execute(
                    f"SELECT key, value FROM {kv_table} WHERE key LIKE 'composerData:%' LIMIT 500"
                ):
                    raw_str = val.decode("utf-8", errors="replace") if isinstance(val, bytes) else str(val or "")
                    if not raw_str.lstrip().startswith("{"):
                        continue
                    try:
                        obj = json.loads(raw_str)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict):
                        ds = _dict_to_discovered_session(
                            obj,
                            source_id=spec.source_id,
                            source_path=str(path),
                            default_id=str(key).split(":", 1)[-1],
                            field_map=spec.field_map,
                        )
                        if ds is not None:
                            yield ds

        # 2. Block Goose `sessions` + `messages` tables or generic JSON-column session tables
        if "sessions" in tables and "messages" in tables:
            msg_cols = {r[1] for r in cur.execute("PRAGMA table_info(messages)").fetchall() if isinstance(r[1], str) and _SAFE_SQL_IDENT_RE.match(r[1])}
            sess_cols = {r[1] for r in cur.execute("PRAGMA table_info(sessions)").fetchall() if isinstance(r[1], str) and _SAFE_SQL_IDENT_RE.match(r[1])}
            id_col = "id" if "id" in sess_cols else ("session_id" if "session_id" in sess_cols else None)
            fk_col = "session_id" if "session_id" in msg_cols else None
            role_col = "role" if "role" in msg_cols else None
            content_col = next((c for c in ("content_json", "content", "text", "message", "data") if c in msg_cols), None)
            if id_col and fk_col and content_col:
                wd_expr = '"working_dir"' if "working_dir" in sess_cols else ('"cwd"' if "cwd" in sess_cols else "''")
                sess_rows = cur.execute(f'SELECT "{id_col}", {wd_expr} FROM "sessions" LIMIT 500').fetchall()
                for sid_val, wd_val in sess_rows:
                    r_expr = f'"{role_col}"' if role_col else "'assistant'"
                    m_rows = cur.execute(
                        f'SELECT {r_expr}, "{content_col}" FROM "messages" WHERE "{fk_col}" = ?',
                        (sid_val,),
                    ).fetchall()
                    synth_msgs = []
                    for r_val, c_val in m_rows:
                        c_str = c_val.decode("utf-8", errors="replace") if isinstance(c_val, bytes) else str(c_val or "")
                        if c_str.lstrip().startswith(("{", "[")):
                            try:
                                c_parsed = json.loads(c_str)
                            except json.JSONDecodeError:
                                c_parsed = c_str
                        else:
                            c_parsed = c_str
                        synth_msgs.append({"role": str(r_val), "content": c_parsed})
                    ds = _dict_to_discovered_session(
                        {"session_id": str(sid_val), "cwd": str(wd_val or ""), "messages": synth_msgs},
                        source_id=spec.source_id,
                        source_path=str(path),
                        default_id=str(sid_val),
                        field_map=spec.field_map,
                    )
                    if ds is not None:
                        yield ds
    except sqlite3.Error:
        return
    finally:
        conn.close()


def _iter_markdown_chat(path: Path, spec: SessionSourceSpec) -> Iterator[DiscoveredSession]:
    """Parse Markdown session histories (e.g. Aider `.aider.chat.history.md` or SpecStory `.specstory/history/*.md`)."""
    try:
        if path.stat().st_size > MAX_MONOLITHIC_FILE_BYTES:
            return
    except OSError:
        return
    text = path.read_text(encoding="utf-8", errors="replace")
    matches = list(_MARKDOWN_TURN_RE.finditer(text))
    if not matches:
        return
    msgs: list[dict[str, Any]] = []
    for idx, m in enumerate(matches):
        header = m.group(0).strip()
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = _truncate(text[start:end].strip(), MAX_TEXT_SNIPPET)
        lower_h = header.lower()
        is_user = any(tok in lower_h for tok in ("user", "human", "/ask", "/code"))
        inline = ""
        if header.startswith(">") and ":" in header:
            inline = header.split(":", 1)[1].strip()
        elif "/code" in lower_h or "/ask" in lower_h:
            inline = re.sub(r"^#{1,4}\s*/(?:code|ask)\b\s*", "", header, flags=re.IGNORECASE).strip()
        elif ":" in header:
            inline = header.split(":", 1)[1].strip()
        if inline:
            body = _truncate((inline + ("\n" + body if body else "")).strip(), MAX_TEXT_SNIPPET)
        if body:
            msgs.append({"role": "user" if is_user else "assistant", "content": body})
    ds = _dict_to_discovered_session(
        {"session_id": path.stem, "cwd": str(path.parent), "messages": msgs},
        source_id=spec.source_id,
        source_path=str(path),
        default_id=path.stem,
        field_map=spec.field_map,
    )
    if ds is not None:
        try:
            ds.ended_ts_unix = path.stat().st_mtime
        except OSError:
            pass
        yield ds


def _iter_generic_json_or_jsonl(path: Path, spec: SessionSourceSpec) -> Iterator[DiscoveredSession]:
    """Streaming importer for generic JSONL, JSON, ATIF, OTLP, Gemini CLI, OpenCode, or custom CLI logs."""
    if path.suffix.lower() == ".json":
        try:
            if path.stat().st_size > MAX_MONOLITHIC_FILE_BYTES:
                return
            raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, json.JSONDecodeError):
            return
        if isinstance(raw, dict):
            if str(raw.get("schema_version") or "").startswith("ATIF-") or "resourceSpans" in raw or "events" in raw and "episode_id" in raw:
                for ep in iter_traces(path):
                    yield episode_ir_to_discovered_session(ep, source_id=spec.source_id, source_path=str(path))
                return
            ds = _dict_to_discovered_session(
                raw,
                source_id=spec.source_id,
                source_path=str(path),
                default_id=path.stem,
                field_map=spec.field_map,
            )
            if ds is not None:
                yield ds
        elif isinstance(raw, list):
            # Either a list of session dicts OR a single session stored as a list of message dicts
            if raw and isinstance(raw[0], dict) and ("role" in raw[0] or spec.field_map.get("role", "") in raw[0]):
                ds = _dict_to_discovered_session(
                    {"session_id": path.stem, "messages": raw},
                    source_id=spec.source_id,
                    source_path=str(path),
                    default_id=path.stem,
                    field_map=spec.field_map,
                )
                if ds is not None:
                    yield ds
            else:
                for idx, item in enumerate(raw):
                    if isinstance(item, dict):
                        ds = _dict_to_discovered_session(
                            item,
                            source_id=spec.source_id,
                            source_path=str(path),
                            default_id=f"{path.stem}_{idx}",
                            field_map=spec.field_map,
                        )
                        if ds is not None:
                            yield ds
        return

    # Streaming JSONL: detect whether lines are full sessions or turn events belonging to one file/session
    grouped_turns: dict[str, list[dict[str, Any]]] = {}
    grouped_meta: dict[str, dict[str, Any]] = {}
    sid_field = spec.field_map.get("session_id", "")

    with path.open("rb") as fh:
        for idx, raw_bytes in enumerate(fh):
            if len(raw_bytes) > MAX_JSONL_LINE_BYTES:
                continue
            stripped = raw_bytes.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if not isinstance(obj, dict):
                continue

            # Auto-dispatch if a user pointed custom path at Claude, Codex, or Antigravity JSONL
            if idx == 0 and spec.format == "auto":
                if obj.get("type") in {"queue-operation", "user", "assistant", "last-prompt"} and "sessionId" in obj:
                    yield from _iter_claude_code_jsonl(path, spec)
                    return
                if obj.get("type") in {"session_meta", "response_item", "turn_context"} and "payload" in obj:
                    yield from _iter_codex_jsonl(path, spec)
                    return
                if obj.get("type") in {"USER_INPUT", "PLANNER_RESPONSE"} and "step_index" in obj:
                    yield from _iter_antigravity_jsonl(path, spec)
                    return

            if any(k in obj for k in ("messages", "turns", "conversation", "resourceSpans")) or str(obj.get("schema_version") or "").startswith("ATIF-"):
                if str(obj.get("schema_version") or "").startswith("ATIF-") or "resourceSpans" in obj or ("events" in obj and "episode_id" in obj):
                    for ep in iter_traces(path):
                        yield episode_ir_to_discovered_session(ep, source_id=spec.source_id, source_path=str(path))
                    return
                ds = _dict_to_discovered_session(
                    obj,
                    source_id=spec.source_id,
                    source_path=str(path),
                    default_id=f"{path.stem}_{idx}",
                    field_map=spec.field_map,
                )
                if ds is not None:
                    yield ds
            else:
                gid = str((obj.get(sid_field) if sid_field else None) or obj.get("session_id") or obj.get("sessionId") or path.stem)
                if len(grouped_turns.setdefault(gid, [])) < 300:
                    grouped_turns[gid].append(obj)
                meta = grouped_meta.setdefault(gid, {})
                for mk in ("cwd", "workspace", "model", spec.field_map.get("cwd", ""), spec.field_map.get("model", "")):
                    if mk and mk in obj and not meta.get(mk):
                        meta[mk] = obj[mk]

    for gid, turns in grouped_turns.items():
        meta = grouped_meta.get(gid, {})
        ds = _dict_to_discovered_session(
            {"session_id": gid, **meta, "messages": turns},
            source_id=spec.source_id,
            source_path=str(path),
            default_id=gid,
            field_map=spec.field_map,
        )
        if ds is not None:
            yield ds


def episode_ir_to_discovered_session(ep: EpisodeIR, *, source_id: str, source_path: str) -> DiscoveredSession:
    """Adapt an existing Habit/ATIF/OTLP EpisodeIR into a DiscoveredSession."""
    compact: list[CompactTurnEvent] = []
    if ep.instruction:
        compact.append(CompactTurnEvent(role="user", text=_truncate(ep.instruction, MAX_TEXT_SNIPPET)))
    tool_calls = 0
    tool_errs = 0
    in_tok = 0
    out_tok = 0
    for ev in ep.events:
        in_tok += ev.input_tokens
        out_tok += ev.output_tokens
        if ev.kind == "model_turn":
            compact.append(
                CompactTurnEvent(
                    role="assistant",
                    text=_truncate(ev.response_text, MAX_TEXT_SNIPPET),
                    thought=_truncate(ev.thought, 1024),
                    input_tokens=ev.input_tokens,
                    output_tokens=ev.output_tokens,
                    cost_usd=ev.cost_usd,
                )
            )
        elif ev.kind in {"tool_call", "submit"}:
            tool_calls += 1
            compact.append(CompactTurnEvent(role="assistant", tool_name=ev.tool_name or "tool", tool_args=dict(ev.arguments)))
        elif ev.kind == "tool_result":
            out_s = _truncate(json.dumps(ev.output) if not isinstance(ev.output, str) else ev.output, MAX_TOOL_OUTPUT_SNIPPET)
            is_err = bool(_NONZERO_EXIT_RE.search(out_s))
            if is_err:
                tool_errs += 1
            compact.append(CompactTurnEvent(role="tool", tool_name=ev.tool_name or "tool", tool_output=out_s, is_error=is_err))
    if ep.human_rescue:
        compact.append(CompactTurnEvent(role="user", text=f"No, stop: {ep.human_rescue.reason}"))
    sess = DiscoveredSession(
        session_id=ep.episode_id,
        source_id=source_id,
        source_path=source_path,
        model=ep.model,
        instruction=ep.instruction,
        turn_count=max(1, len(compact)),
        tool_call_count=tool_calls,
        tool_error_count=tool_errs,
        input_tokens=in_tok,
        output_tokens=out_tok,
        cost_usd=ep.total_cost_usd,
        compact_events=compact[:240],
    )
    return _finalize_discovered_session(sess) or sess


def iter_source_sessions(file_path: Path, spec: SessionSourceSpec) -> Iterator[DiscoveredSession]:
    """Dispatch a single file to the matching built-in or `@register_importer` streaming parser."""
    fmt = spec.format.lower()
    if fmt in _CUSTOM_IMPORTERS:
        yield from _CUSTOM_IMPORTERS[fmt](file_path, spec)
        return

    suffix = file_path.suffix.lower()
    if fmt == "claude_jsonl":
        yield from _iter_claude_code_jsonl(file_path, spec)
    elif fmt == "codex_jsonl":
        yield from _iter_codex_jsonl(file_path, spec)
    elif fmt == "antigravity_jsonl":
        yield from _iter_antigravity_jsonl(file_path, spec)
    elif fmt in {"sqlite", "cursor_sqlite", "goose_sqlite"} or suffix in {".db", ".sqlite", ".vscdb"}:
        yield from _iter_sqlite_sessions(file_path, spec)
    elif fmt == "markdown" or suffix == ".md":
        yield from _iter_markdown_chat(file_path, spec)
    elif fmt in {"atif", "otlp"}:
        for ep in iter_traces(file_path):
            yield episode_ir_to_discovered_session(ep, source_id=spec.source_id, source_path=str(file_path))
    else:
        yield from _iter_generic_json_or_jsonl(file_path, spec)


def _load_repo_commits_cached(cwd: str, cache: dict[str, list[tuple[float, str, str, list[str]]]]) -> list[tuple[float, str, str, list[str]]]:
    """Run `git log` AT MOST ONCE per repository cwd for fast O(repos) commit correlation."""
    if not cwd:
        return []
    norm = str(Path(cwd).resolve()) if os.path.isdir(cwd) else ""
    if not norm:
        return []
    if norm in cache:
        return cache[norm]

    commits: list[tuple[float, str, str, list[str]]] = []
    try:
        proc = subprocess.run(
            ["git", "-C", norm, "log", "-n", "120", "--name-only", "--pretty=format:__HABIT_COMMIT__%ct|%H|%P"],
            capture_output=True,
            text=True,
            timeout=2.5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            cur_ts = 0.0
            cur_sha = ""
            cur_parent = ""
            cur_files: list[str] = []
            for ln in proc.stdout.splitlines():
                if ln.startswith("__HABIT_COMMIT__"):
                    if cur_sha:
                        commits.append((cur_ts, cur_sha, cur_parent, cur_files))
                    meta = ln[len("__HABIT_COMMIT__") :].split("|")
                    cur_ts = float(meta[0]) if meta and meta[0].isdigit() else 0.0
                    cur_sha = meta[1] if len(meta) > 1 else ""
                    cur_parent = meta[2].split()[0] if len(meta) > 2 and meta[2].strip() else ""
                    cur_files = []
                elif ln.strip() and cur_sha:
                    cur_files.append(ln.strip())
            if cur_sha:
                commits.append((cur_ts, cur_sha, cur_parent, cur_files))
    except Exception:
        pass

    cache[norm] = commits
    return commits


def _correlate_git_fix(session: DiscoveredSession, git_cache: dict[str, list[tuple[float, str, str, list[str]]]]) -> None:
    """Match a session's workspace & touched files against a subsequent human/steered git commit."""
    if not session.cwd:
        return
    commits = _load_repo_commits_cached(session.cwd, git_cache)
    if not commits:
        return

    touched_basenames = {Path(p).name for p in session.touched_files if p}
    end_ts = session.ended_ts_unix
    best_match: tuple[float, str, str, list[str]] | None = None

    for c_ts, sha, parent, c_files in commits:
        if end_ts > 0:
            # Look for commits made during the session or within 3 hours after session end
            delta = c_ts - end_ts
            if delta < -7200 or delta > 10800:
                continue
        if touched_basenames:
            c_basenames = {Path(f).name for f in c_files}
            if not (touched_basenames & c_basenames):
                continue
        best_match = (c_ts, sha, parent, c_files)
        break

    if best_match is None and commits:
        # Still record latest HEAD as baseline commit anchor for repo sandbox tasks
        _, head_sha, head_parent, _ = commits[0]
        session.git_base_commit = head_parent or head_sha
        return

    if best_match is not None:
        _, fix_sha, parent_sha, fix_files = best_match
        session.git_fix_commit = fix_sha
        session.git_base_commit = parent_sha or fix_sha
        session.git_fix_files = fix_files[:25]
        if session.signals and "git_human_fix_correlated" not in session.signals:
            session.signals.append("git_human_fix_correlated")
            session.priority_score = round(session.priority_score + 14.0, 3)


def discover_sessions(
    sources: list[SessionSourceSpec] | None = None,
    *,
    extra_paths: list[str] | None = None,
    source_overrides: list[str] | None = None,
    custom_sources: list[str] | None = None,
    only_sources: set[str] | None = None,
    exclude_sources: set[str] | None = None,
    only_flagged: bool = True,
    max_files_per_source: int = 60,
    limit: int = 50,
    correlate_git: bool = True,
    config_path: str | Path | None = None,
) -> tuple[list[DiscoveredSession], list[ResolvedSourceStatus]]:
    """Scan configured local paths in O(limit) bounded memory and return top actionable sessions."""
    resolved_specs, statuses, files_by_source = _resolve_session_sources_with_files(
        sources,
        extra_paths=extra_paths,
        source_overrides=source_overrides,
        custom_sources=custom_sources,
        only_sources=only_sources,
        exclude_sources=exclude_sources,
        config_path=config_path,
    )

    git_cache: dict[str, list[tuple[float, str, str, list[str]]]] = {}
    heap: list[tuple[float, int, DiscoveredSession]] = []
    seq = 0

    for spec in resolved_specs:
        if not spec.enabled:
            continue
        files = files_by_source.get(spec.source_id, [])[:max_files_per_source]
        for fpath in files:
            try:
                for sess in iter_source_sessions(fpath, spec):
                    if correlate_git and sess.cwd:
                        _correlate_git_fix(sess, git_cache)
                    if only_flagged and not sess.signals:
                        continue
                    seq += 1
                    item = (sess.priority_score, -seq, sess)
                    if limit > 0 and len(heap) >= limit:
                        if item[0] > heap[0][0]:
                            heapq.heapreplace(heap, item)
                    else:
                        heapq.heappush(heap, item)
            except Exception:
                continue

    ordered = [entry[2] for entry in sorted(heap, key=lambda x: (x[0], x[1]), reverse=True)]
    return ordered, statuses


def session_to_episode_ir(session: DiscoveredSession) -> EpisodeIR:
    """Convert a DiscoveredSession into a canonical Habit EpisodeIR with HumanRescueDelta & metadata."""
    events: list[EventRecord] = []
    step = 0
    init_files: dict[str, Any] = {}
    post_files: dict[str, Any] = {}
    recorded_tool_outputs: dict[str, Any] = {}

    for idx, cev in enumerate(session.compact_events):
        if cev.role == "assistant" and not cev.tool_name:
            events.append(
                EventRecord(
                    step_index=step,
                    actor="agent",
                    kind="model_turn",
                    thought=cev.thought,
                    response_text=cev.text,
                    input_tokens=cev.input_tokens,
                    output_tokens=cev.output_tokens,
                    cost_usd=cev.cost_usd,
                )
            )
            step += 1
        elif cev.role == "assistant" and cev.tool_name:
            kind = "submit" if cev.tool_name in {"submit", "answer_task", "finish"} else "tool_call"
            events.append(
                EventRecord(
                    step_index=step,
                    actor="agent",
                    kind=kind,  # type: ignore[arg-type]
                    tool_name=cev.tool_name,
                    arguments=dict(cev.tool_args),
                )
            )
            step += 1
        elif cev.role == "tool":
            t_key = f"{cev.tool_name}:{idx}"
            recorded_tool_outputs[t_key] = cev.tool_output
            events.append(
                EventRecord(
                    step_index=step,
                    actor="tool",
                    kind="tool_result",
                    tool_name=cev.tool_name or "tool",
                    output=cev.tool_output,
                    tags=["error"] if cev.is_error else [],
                )
            )
            step += 1

    norm_candidates: list[str] = []
    cwd_prefix = session.cwd.rstrip("/") + "/" if session.cwd else ""
    for raw_f in session.touched_files[:25]:
        clean_f = raw_f.strip().strip('"').strip("'")
        if cwd_prefix and clean_f.startswith(cwd_prefix):
            clean_f = clean_f[len(cwd_prefix) :]
        clean_f = clean_f.strip("/")
        if not clean_f or clean_f in {".", ".."} or ".." in clean_f.split("/"):
            continue
        if clean_f not in norm_candidates:
            norm_candidates.append(clean_f)

    # Exclude any path that acts as a parent directory of another touched file (e.g. Next.js app/foo.md -> app/foo.md/route.ts)
    leaf_files = [
        f_rel
        for f_rel in norm_candidates
        if not any(other != f_rel and other.startswith(f_rel + "/") for other in norm_candidates)
    ][:15]

    for f_rel in leaf_files:
        init_files[f_rel] = f"# Baseline workspace file: {f_rel}"
        post_files[f_rel] = f"# Human-steered verified target: {f_rel}"

    rescue: HumanRescueDelta | None = None
    if session.human_feedback or session.git_fix_commit:
        reason = session.human_feedback[0] if session.human_feedback else f"git_fix:{session.git_fix_commit[:10]}"
        corr_events = [
            EventRecord(
                step_index=step + i,
                actor="human",
                kind="human_rescue",
                tool_name="human_steering_feedback",
                arguments={"feedback": fb},
                response_text=fb,
            )
            for i, fb in enumerate(session.human_feedback or [reason])
        ]
        rescue = HumanRescueDelta(
            pivot_step_index=max(0, min(session.pivot_turn_index, max(0, len(events) - 1))),
            reason=reason,
            corrective_events=corr_events,
            verified_post_state=StateSnapshot(files=post_files),
        )

    slug_base = re.sub(r"[^a-zA-Z0-9_]+", "_", (session.title or session.instruction or session.session_id)[:36]).strip("_").lower()
    task_id = f"{session.source_id.replace('-', '_')}_{slug_base or 'task'}"

    return EpisodeIR(
        episode_id=f"ep_{re.sub(r'[^a-zA-Z0-9_]+', '_', session.session_id)[:24]}",
        task_id=task_id,
        app_name=Path(session.cwd).name if session.cwd else session.source_id,
        vertical="developer_cli",
        instruction=session.instruction or session.title or f"Session {session.session_id}",
        model=session.model,
        source_protocol="mcp",
        initial_state=StateSnapshot(files=init_files),
        final_state=StateSnapshot(files=post_files) if rescue else StateSnapshot(files=init_files),
        artifacts=[ArtifactBlob(artifact_id=f"art_{i}", path=fp, kind="text", content=init_files[fp], authoritative=False) for i, fp in enumerate(init_files)],
        events=events,
        human_rescue=rescue,
        claimed_success="unverified_success_claim" in session.signals,
        verified_success=False if session.signals else True,
        metadata={
            "source_id": session.source_id,
            "source_path": session.source_path,
            "cwd": session.cwd,
            "git_branch": session.git_branch,
            "git_base_commit": session.git_base_commit,
            "git_fix_commit": session.git_fix_commit,
            "git_fix_files": list(session.git_fix_files),
            "signals": list(session.signals),
            "human_feedback": list(session.human_feedback),
            "failure_summary": session.failure_summary,
            "touched_files": list(session.touched_files),
            "test_commands_seen": list(session.test_commands_seen),
            "pivot_turn_index": session.pivot_turn_index,
            "recorded_tool_outputs": recorded_tool_outputs,
        },
    )

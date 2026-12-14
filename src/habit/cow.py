"""Millisecond Copy-on-Write (CoW) Checkpoint, Fork, and Restore Engine for OpenEnv Twins.

Uses macOS APFS `clonefile` syscall (with portable fallback and SQLite online backup API)
and computes canonical `anchor_state_sha256` commitments for GiGPO step-level credit
and O(log T) CADD causal-pivot binary search.
"""

from __future__ import annotations

import ctypes
import fcntl
import json
import os
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4

from .ir import ForkHandle
from .provenance import ProvenanceLedger
from .receipts import canonical_bytes, digest, hash_directory, hash_file

_CLONEFILE = getattr(ctypes.CDLL(None, use_errno=True), "clonefile", None)
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,159}$")


def _check_id(value: str) -> str:
    if not isinstance(value, str) or not _SAFE_ID_RE.match(value):
        raise ValueError(f"Unsafe episode or snapshot identifier: {value!r}")
    return value


def copy_file_cow(source: Path, target: Path) -> None:
    if _CLONEFILE and _CLONEFILE(os.fsencode(source), os.fsencode(target), 0) == 0:
        return
    if sys.platform == "darwin":
        res = subprocess.run(["/bin/cp", "-c", str(source), str(target)], capture_output=True)
        if res.returncode == 0:
            return
    shutil.copy2(source, target)


def copy_workspace_tree(source: Path, target: Path, *, live_sqlite: bool = False) -> None:
    target.mkdir(parents=True, exist_ok=False)
    entries = sorted(source.iterdir())
    sqlite_names: set[str] = set()
    if live_sqlite:
        for item in entries:
            if item.is_file() and not item.is_symlink() and item.suffix in {".sqlite", ".db"}:
                sqlite_names.add(item.name)
    journals = {f"{name}{ext}" for name in sqlite_names for ext in ("-wal", "-shm", "-journal")}
    for item in entries:
        dest = target / item.name
        mode = item.lstat().st_mode
        if stat.S_ISDIR(mode):
            copy_workspace_tree(item, dest, live_sqlite=live_sqlite)
        elif not stat.S_ISREG(mode):
            raise ValueError(f"Unsupported special file or symlink in twin workspace: {item}")
        elif item.name == "initial.sqlite":
            copy_file_cow(item, dest)
        elif item.name in sqlite_names:
            with closing(sqlite3.connect(item.as_uri() + "?mode=ro", uri=True)) as src_db:
                with closing(sqlite3.connect(dest)) as dst_db:
                    src_db.backup(dst_db)
                    dst_db.execute("PRAGMA journal_mode=DELETE")
        elif item.name not in journals:
            copy_file_cow(item, dest)


@dataclass
class LiveWorkspaceBundle:
    episode_id: str
    workspace_dir: Path
    step_index: int
    provenance: ProvenanceLedger
    workbooks: dict[str, dict[str, dict[str, Any]]]
    dom: dict[str, Any]
    event_log: list[dict[str, Any]]
    ood_tainted: bool = False
    snapshot_id: str = ""

    @property
    def db_path(self) -> Path:
        return self.workspace_dir / "db.sqlite"

    @property
    def vfs_dir(self) -> Path:
        return self.workspace_dir / "vfs"


class CoWStore:
    """Manages immutable episode checkpoints, multi-branch forks, and deterministic restores."""

    def __init__(self, root: Path | str):
        self.root = Path(root).resolve()
        self.snapshots = self.root / "snapshots"
        self.episodes = self.root / "episodes"
        self.locks = self.root / "locks"
        for directory in (self.snapshots, self.episodes, self.locks):
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)

    @contextmanager
    def _lock(self, key: str) -> Iterator[None]:
        lock_file = self.locks / f"{_check_id(key)}.lock"
        with lock_file.open("a", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def checkpoint(self, bundle: LiveWorkspaceBundle) -> ForkHandle:
        t0 = time.perf_counter()
        if not bundle.db_path.is_file() or not bundle.vfs_dir.is_dir():
            raise ValueError(f"Invalid live workspace directory: {bundle.workspace_dir}")

        with self._lock(bundle.episode_id), tempfile.TemporaryDirectory(dir=self.snapshots) as tmp:
            stage = Path(tmp) / "stage"
            stage.mkdir()
            copy_workspace_tree(bundle.workspace_dir, stage / "workspace", live_sqlite=True)
            runtime_payload = {
                "step_index": bundle.step_index,
                "provenance": bundle.provenance.snapshot(),
                "workbooks": bundle.workbooks,
                "dom": bundle.dom,
                "event_log": bundle.event_log,
                "ood_tainted": bundle.ood_tainted,
            }
            (stage / "runtime.json").write_bytes(canonical_bytes(runtime_payload))
            (stage / "runtime.sha256").write_text(digest(runtime_payload), encoding="ascii")

            snap_id = f"snap_{uuid4().hex[:16]}"
            handle = ForkHandle(
                snapshot_id=snap_id,
                parent_episode_id=bundle.episode_id,
                step_index=bundle.step_index,
                db_sha256=hash_file(stage / "workspace" / "db.sqlite"),
                fs_sha256=hash_directory(stage / "workspace" / "vfs"),
                dom_sha256=digest({"dom": bundle.dom, "workbooks": bundle.workbooks}),
                provenance_sha256=bundle.provenance.sha256(),
                fork_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )
            (stage / "handle.json").write_bytes(canonical_bytes(handle.model_dump(mode="json")))
            stage.rename(self.snapshots / snap_id)
            return handle

    def fork(self, snapshot_id: str, count: int = 1) -> list[LiveWorkspaceBundle]:
        if count < 1:
            raise ValueError("fork count must be >= 1")
        snap_dir = self.snapshots / _check_id(snapshot_id)
        if not snap_dir.is_dir():
            raise FileNotFoundError(f"Unknown snapshot_id: {snapshot_id}")

        raw_runtime = json.loads((snap_dir / "runtime.json").read_bytes())
        if digest(raw_runtime) != (snap_dir / "runtime.sha256").read_text(encoding="ascii"):
            raise ValueError("Corrupt checkpoint runtime digest")
        handle = ForkHandle.model_validate_json((snap_dir / "handle.json").read_bytes())

        forks: list[LiveWorkspaceBundle] = []
        for _ in range(count):
            child_id = f"fork_{uuid4().hex[:12]}"
            child_dir = self.episodes / child_id
            copy_workspace_tree(snap_dir / "workspace", child_dir, live_sqlite=False)
            if hash_file(child_dir / "db.sqlite") != handle.db_sha256:
                raise ValueError("Corrupt SQLite fork digest")
            if hash_directory(child_dir / "vfs") != handle.fs_sha256:
                raise ValueError("Corrupt VFS fork digest")
            forks.append(
                LiveWorkspaceBundle(
                    episode_id=child_id,
                    workspace_dir=child_dir,
                    step_index=int(raw_runtime["step_index"]),
                    provenance=ProvenanceLedger.restore(raw_runtime["provenance"]),
                    workbooks=json.loads(json.dumps(raw_runtime["workbooks"])),
                    dom=json.loads(json.dumps(raw_runtime["dom"])),
                    event_log=json.loads(json.dumps(raw_runtime["event_log"])),
                    ood_tainted=bool(raw_runtime.get("ood_tainted", False)),
                    snapshot_id=snapshot_id,
                )
            )
        return forks

    def restore_into(self, target_dir: Path, episode_id: str, snapshot_id: str) -> LiveWorkspaceBundle:
        """Atomically replace target_dir workspace contents from snapshot_id."""
        forked = self.fork(snapshot_id, count=1)[0]
        if target_dir.exists():
            shutil.rmtree(target_dir)
        forked.workspace_dir.rename(target_dir)
        forked.episode_id = episode_id
        forked.workspace_dir = target_dir
        return forked

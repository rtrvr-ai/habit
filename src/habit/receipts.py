"""Canonical SHA-256 commitments for episode state, twins, and signed receipts."""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def canonical_bytes(value: Any) -> bytes:
    """Deterministic UTF-8 JSON bytes with sorted keys and strict numeric checks."""
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def digest(value: Any) -> str:
    """SHA-256 hex digest over canonical JSON serialization."""
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def digest_sha384(value: Any) -> str:
    """CNSA 2.0 SHA-384 hex digest (FIPS 180-4) over canonical JSON serialization."""
    return hashlib.sha384(canonical_bytes(value)).hexdigest()


def hash_file(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def hash_directory(path: str | Path) -> str:
    """Commit to relative names, node types, empty directories, and file contents."""
    root = Path(path)
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"Expected a real directory: {root}")
    tree: list[tuple[str, ...]] = []
    for entry in sorted(root.rglob("*")):
        name = entry.relative_to(root).as_posix()
        if entry.is_symlink():
            raise ValueError(f"Twin directories cannot contain symlinks: {entry}")
        if entry.is_dir():
            tree.append(("dir", name))
        elif entry.is_file():
            tree.append(("file", name, hash_file(entry)))
        else:
            raise ValueError(f"Unsupported filesystem entry: {entry}")
    return digest(tree)


class EpisodeReceipt(BaseModel):
    """Cryptographic commitment proving exact deterministic twin verification."""

    receipt_id: str = Field(default_factory=lambda: uuid4().hex)
    twin_id: str
    episode_id: str
    initial_state_sha256: str
    final_state_sha256: str
    provenance_sha256: str
    verifier_sha256: str
    strict_pass: bool
    safety_score: float
    deterministic_score: float
    ltl_violations: list[str] = Field(default_factory=list)
    collateral_mutations: int = 0
    step_count: int = 0
    cost_usd: float = 0.0
    receipt_sha256: str = ""
    receipt_sha384: str = ""


def build_receipt(receipt: EpisodeReceipt | None = None, **fields: Any) -> EpisodeReceipt:
    if receipt is None:
        fields.setdefault("receipt_id", uuid4().hex)
        receipt = EpisodeReceipt(**fields)
    elif fields:
        raise TypeError("Supply either an EpisodeReceipt instance or keyword fields")
    body = receipt.model_dump(mode="json", exclude={"receipt_sha256", "receipt_sha384"})
    checksum_256 = digest(body)
    checksum_384 = digest_sha384(body)
    return receipt.model_copy(
        update={"receipt_sha256": checksum_256, "receipt_sha384": checksum_384},
        deep=True,
    )


def verify_receipt(
    receipt: EpisodeReceipt | dict[str, Any],
    expected_sha256: str | None = None,
    expected_sha384: str | None = None,
) -> bool:
    """Verify dual SHA-256 + CNSA 2.0 SHA-384 receipt integrity in constant time."""
    try:
        obj = EpisodeReceipt.model_validate(receipt)
        body = obj.model_dump(mode="json", exclude={"receipt_sha256", "receipt_sha384"})
        actual_256 = digest(body)
        actual_384 = digest_sha384(body)
        if isinstance(receipt, dict):
            original = {k: v for k, v in receipt.items() if k not in {"receipt_sha256", "receipt_sha384"}}
            if digest(original) != actual_256:
                return False
        ok_256 = hmac.compare_digest(actual_256, obj.receipt_sha256) and (
            expected_sha256 is None or hmac.compare_digest(actual_256, expected_sha256)
        )
        ok_384 = (not obj.receipt_sha384 or hmac.compare_digest(actual_384, obj.receipt_sha384)) and (
            expected_sha384 is None or hmac.compare_digest(actual_384, expected_sha384)
        )
        return ok_256 and ok_384
    except Exception:
        return False

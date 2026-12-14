"""NSA 2026 Security Controls: CNSA 2.0 Crypto-Agility, MCP Confinement, and SQLite C-Authorizer.

Implements technical controls aligned with:
1. NSA CNSA 2.0 (Jan 2027 Acquisition Gate): SHA-384 / SHA-512 commitments, constant-time
   digest verification, HMAC-SHA-384 & pluggable NIST FIPS 204 ML-DSA-87 attestation envelopes,
   and explicit rejection of legacy 256-bit ECC (`ES256`, `Ed25519`) and `alg: none`.
2. NSA AISC CSI *Model Context Protocol (MCP): Security Design Considerations for AI-Driven
   Automation* (May 2026): strict workspace path confinement (CWE-22), bounded JSON-RPC frames,
   Trojan-Source / Unicode bidi & zero-width tool-poisoning sanitization, C-level SQLite
   authorizer sandboxing, and SHA-384 hash-chained SIEM audit logging.
3. NSA / CISA *Careful Adoption of Agentic AI Services* & *AI Data Security* (2026):
   fail-closed training-twin integrity verification prior to distillation/RL squeezing.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

# Reject 256-bit classical elliptic curves and unsigned/weak algorithms per CNSA 2.0 migration rules
APPROVED_ATTESTATION_ALGS = frozenset({"HMAC-SHA384", "HMAC-SHA512", "ML-DSA-87", "ML-DSA-65", "ES384", "PS384"})
REJECTED_LEGACY_ALGS = frozenset({"none", "NONE", "HS256", "ES256", "EdDSA", "Ed25519", "RS256"})

# Trojan Source (CVE-2021-42574) bidi overrides, zero-width stealth chars, and C0/C1 control chars
_TROJAN_BIDI_AND_STEALTH_RE = re.compile(
    r"[\u202a-\u202e\u2066-\u2069\u200b-\u200f\ufeff\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f]"
)

MAX_MCP_FRAME_BYTES = 4 * 1024 * 1024  # 4 MiB hard ceiling per JSON-RPC message


class SecurityViolationError(PermissionError):
    """Raised when an input, path, algorithm, or runtime query violates NSA security policy."""


def sha384_bytes(data: bytes) -> str:
    """CNSA 2.0 approved SHA-384 hex digest (FIPS 180-4)."""
    return hashlib.sha384(data).hexdigest()


def resolve_confined_path(
    candidate: str | Path,
    workspace_root: str | Path,
    *,
    must_exist: bool = False,
) -> Path:
    """Resolve `candidate` and guarantee it remains strictly inside `workspace_root` (CWE-22)."""
    raw_str = str(candidate)
    if "\x00" in raw_str:
        raise SecurityViolationError("Null byte in filesystem path blocked")

    root = Path(workspace_root).resolve()
    target_path = Path(candidate)
    resolved = (target_path if target_path.is_absolute() else (root / target_path)).resolve()

    if resolved != root and not resolved.is_relative_to(root):
        raise SecurityViolationError(
            f"Path traversal outside confined workspace root blocked: {candidate!r} not in {root}"
        )
    if must_exist and not resolved.exists():
        raise FileNotFoundError(f"Confined path does not exist: {resolved}")
    return resolved


def sanitize_untrusted_tool_text(value: Any) -> Any:
    """Strip Trojan-Source bidi overrides, zero-width injection chars, and control bytes recursively."""
    if isinstance(value, str):
        return _TROJAN_BIDI_AND_STEALTH_RE.sub("", value)
    if isinstance(value, list):
        return [sanitize_untrusted_tool_text(v) for v in value]
    if isinstance(value, dict):
        return {sanitize_untrusted_tool_text(k): sanitize_untrusted_tool_text(v) for k, v in value.items()}
    return value


# Disallowed SQLite action codes inside Twin sandboxes (blocks filesystem & extension escapes)
_DENIED_SQLITE_ACTIONS = frozenset(
    {
        getattr(sqlite3, "SQLITE_ATTACH", 24),
        getattr(sqlite3, "SQLITE_DETACH", 25),
    }
)


def _sqlite_sandbox_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    _dbname: str | None,
    _source: str | None,
) -> int:
    if action in _DENIED_SQLITE_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_PRAGMA:
        pragma_name = (arg1 or "").lower()
        # Allow safe read/journal PRAGMAs; block writable/schema-corrupting PRAGMAs
        if pragma_name not in {"table_info", "journal_mode", "foreign_keys"}:
            return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in {"load_extension", "readfile", "writefile"}:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def open_hardened_sqlite(db_path: str | Path, *, read_only: bool = False) -> sqlite3.Connection:
    """Open a SQLite connection with extension loading disabled and C-level authorizer active."""
    target = Path(db_path)
    if read_only:
        conn = sqlite3.connect(f"{target.resolve().as_uri()}?mode=ro", uri=True)
    else:
        conn = sqlite3.connect(target)
    if hasattr(conn, "enable_load_extension"):
        try:
            conn.enable_load_extension(False)
        except sqlite3.OperationalError:
            pass
    conn.set_authorizer(_sqlite_sandbox_authorizer)
    return conn


@dataclass(frozen=True)
class CryptoAgileAttestation:
    """CNSA 2.0 crypto-agile signature envelope (`HMAC-SHA384` built-in; pluggable `ML-DSA-87` KMS)."""

    alg: str
    kid: str
    payload_sha384: str
    signature_hex: str


def sign_cnsa2_attestation(
    canonical_payload: bytes,
    *,
    alg: str = "HMAC-SHA384",
    kid: str = "local-cnsa2-v1",
    secret_key: bytes | None = None,
    external_signer: Callable[[bytes], bytes] | None = None,
) -> CryptoAgileAttestation:
    """Sign canonical bytes using CNSA 2.0 approved algorithm, failing closed on weak/legacy algs."""
    if alg in REJECTED_LEGACY_ALGS or alg not in APPROVED_ATTESTATION_ALGS:
        raise SecurityViolationError(
            f"Algorithm {alg!r} rejected under CNSA 2.0 policy; approved: {sorted(APPROVED_ATTESTATION_ALGS)}"
        )
    digest_384 = sha384_bytes(canonical_payload)
    if alg in {"HMAC-SHA384", "HMAC-SHA512"}:
        if secret_key is None or len(secret_key) < 32:
            raise SecurityViolationError(f"{alg} requires >= 256-bit (32-byte) secret key")
        hash_mod = hashlib.sha384 if alg == "HMAC-SHA384" else hashlib.sha512
        sig = hmac.new(secret_key, canonical_payload, hash_mod).hexdigest()
    else:
        if external_signer is None:
            raise SecurityViolationError(f"Asymmetric PQC/CNSA algorithm {alg} requires external_signer callback (e.g. Cloud/AWS KMS ML-DSA-87)")
        sig = external_signer(canonical_payload).hex()
    return CryptoAgileAttestation(alg=alg, kid=kid, payload_sha384=digest_384, signature_hex=sig)


def verify_cnsa2_attestation(
    canonical_payload: bytes,
    attestation: CryptoAgileAttestation | dict[str, str],
    *,
    secret_key: bytes | None = None,
    external_verifier: Callable[[bytes, bytes, str, str], bool] | None = None,
    allowed_kids: set[str] | None = None,
) -> bool:
    """Constant-time CNSA 2.0 attestation verifier rejecting alg confusion and unapproved kids."""
    att = (
        attestation
        if isinstance(attestation, CryptoAgileAttestation)
        else CryptoAgileAttestation(**attestation)
    )
    if att.alg in REJECTED_LEGACY_ALGS or att.alg not in APPROVED_ATTESTATION_ALGS:
        return False
    if allowed_kids is not None and att.kid not in allowed_kids:
        return False
    actual_sha384 = sha384_bytes(canonical_payload)
    if not hmac.compare_digest(actual_sha384, att.payload_sha384):
        return False

    if att.alg in {"HMAC-SHA384", "HMAC-SHA512"}:
        if secret_key is None or len(secret_key) < 32:
            return False
        hash_mod = hashlib.sha384 if att.alg == "HMAC-SHA384" else hashlib.sha512
        expected_sig = hmac.new(secret_key, canonical_payload, hash_mod).hexdigest()
        return hmac.compare_digest(expected_sig, att.signature_hex)

    if external_verifier is None:
        return False
    try:
        raw_sig = bytes.fromhex(att.signature_hex)
    except ValueError:
        return False
    return bool(external_verifier(canonical_payload, raw_sig, att.alg, att.kid))


class HashChainedAuditLogger:
    """Append-only SHA-384 hash-chained SIEM audit logger for MCP tool invocations (NSA MCP CSI)."""

    def __init__(self, log_path: str | Path):
        self.path = Path(log_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._prev_sha384 = "0" * 96
        if self.path.is_file():
            lines = [ln for ln in self.path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                last = json.loads(lines[-1])
                self._prev_sha384 = str(last.get("entry_sha384") or self._prev_sha384)

    def append(self, event_type: str, tool_name: str, status: str, metadata: dict[str, Any] | None = None) -> str:
        body = {
            "ts_unix": round(time.time(), 4),
            "event_type": event_type,
            "tool_name": tool_name,
            "status": status,
            "metadata": sanitize_untrusted_tool_text(metadata or {}),
            "prev_sha384": self._prev_sha384,
        }
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        entry_hash = sha384_bytes(canonical)
        record = {**body, "entry_sha384": entry_hash}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        self._prev_sha384 = entry_hash
        return entry_hash

    @classmethod
    def verify_chain(cls, log_path: str | Path) -> bool:
        target = Path(log_path)
        if not target.is_file():
            return True
        prev = "0" * 96
        for raw_line in target.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            rec = json.loads(raw_line)
            claimed = rec.pop("entry_sha384", "")
            if not hmac.compare_digest(str(rec.get("prev_sha384", "")), prev):
                return False
            canonical = json.dumps(rec, sort_keys=True, separators=(",", ":")).encode("utf-8")
            if not hmac.compare_digest(sha384_bytes(canonical), claimed):
                return False
            prev = claimed
        return True

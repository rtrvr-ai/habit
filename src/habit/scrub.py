"""Zero-Raw-Leaf Constraint-Preserving De-Identification Engine.

Replaces emails, phones, SSNs, cards, IPs, bearer secrets, free-text PII, and raw financial
magnitudes with deterministic seeded synthetic values while preserving linear accounting
constraints (e.g., subtotal + tax == total) and foreign-key referential integrity.
"""

from __future__ import annotations

import copy
import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any

from .ir import EpisodeIR

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_SECRET_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|Bearer\s+[A-Za-z0-9._-]{16,}|ghp_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{20,}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})\b"
)
_PERSON_FIELD_KEYS = {"name", "full_name", "customer_name", "patient_name", "contact_name", "vendor_name", "owner_name"}
_FREE_TEXT_KEYS = {"notes", "comment", "memo", "description", "clinical_note", "private_note"}
_SAFE_ENUM_VALUES = {
    "pending",
    "approved",
    "rejected",
    "paid",
    "open",
    "closed",
    "active",
    "cancelled",
    "reconciled",
    "error",
    "draft",
    "verified",
}
_ID_LIKE_KEY = re.compile(r"(?:^id$|_id$|_pk$|_code$|_sku$|step_index|tokens|count|seed)", re.IGNORECASE)


@dataclass
class ScrubReport:
    redacted_emails: int = 0
    redacted_phones: int = 0
    redacted_ssns: int = 0
    redacted_secrets: int = 0
    redacted_names: int = 0
    synthesized_numeric_groups: int = 0
    preserved_linear_equalities: int = 0
    scrubbed_tokens: set[str] = field(default_factory=set)


class ConstraintPreservingScrubber:
    """Format-preserving local PII scrubber + linear A + B == C numeric synthesizer."""

    def __init__(self, salt: str = "habit-local-zero-pii", zero_raw_leaf_numbers: bool = True):
        self.salt = salt
        self.zero_raw_leaf_numbers = zero_raw_leaf_numbers
        self._token_map: dict[str, str] = {}

    def _seeded_hash(self, raw: str) -> str:
        return hashlib.sha256(f"{self.salt}:{raw}".encode("utf-8")).hexdigest()

    def _scale_factor(self, namespace: str) -> float:
        """Deterministic factor in [0.65, 1.45] away from 1.0 so raw magnitudes never leak."""
        h = int(self._seeded_hash(namespace)[:8], 16) / 0xFFFFFFFF
        factor = 0.65 + 0.80 * h
        if abs(factor - 1.0) < 0.08:
            factor += 0.14
        return round(factor, 4)

    def scrub_string(self, text: str, report: ScrubReport, *, key_hint: str = "") -> str:
        if not text:
            return text

        low_key = key_hint.lower()
        if low_key in _PERSON_FIELD_KEYS and text.lower() not in _SAFE_ENUM_VALUES:
            clean_raw = text.strip()
            h = self._seeded_hash(clean_raw)[:6].upper()
            synthetic = f"Person_{h}"
            report.redacted_names += 1
            if len(clean_raw) >= 4:
                report.scrubbed_tokens.add(clean_raw)
                self._token_map[clean_raw] = synthetic
            return synthetic

        if low_key in _FREE_TEXT_KEYS and text.lower() not in _SAFE_ENUM_VALUES:
            clean_raw = text.strip()
            h = self._seeded_hash(clean_raw)[:8]
            synthetic = f"[SYNTHETIC_MEMO_{h}]"
            if len(clean_raw) >= 6:
                report.scrubbed_tokens.add(clean_raw)
                self._token_map[clean_raw] = synthetic
            return synthetic

        def _sub_secret(m: re.Match[str]) -> str:
            raw = m.group(0)
            report.redacted_secrets += 1
            report.scrubbed_tokens.add(raw)
            return f"REDACTED_TOKEN_{self._seeded_hash(raw)[:10]}"

        def _sub_email(m: re.Match[str]) -> str:
            raw = m.group(0)
            report.redacted_emails += 1
            report.scrubbed_tokens.add(raw)
            return f"user_{self._seeded_hash(raw)[:8]}@example.test"

        def _sub_ssn(m: re.Match[str]) -> str:
            raw = m.group(0)
            report.redacted_ssns += 1
            report.scrubbed_tokens.add(raw)
            digits = int(self._seeded_hash(raw)[:4], 16) % 9000 + 1000
            return f"000-00-{digits}"

        def _sub_phone(m: re.Match[str]) -> str:
            raw = m.group(0)
            report.redacted_phones += 1
            report.scrubbed_tokens.add(raw)
            line = int(self._seeded_hash(raw)[:4], 16) % 100
            return f"555-01{line:02d}"

        def _sub_ip(m: re.Match[str]) -> str:
            raw = m.group(0)
            if raw.startswith("192.0.2.") or raw == "127.0.0.1":
                return raw
            report.scrubbed_tokens.add(raw)
            host = int(self._seeded_hash(raw)[:2], 16) % 250 + 2
            return f"192.0.2.{host}"

        def _sub_card(m: re.Match[str]) -> str:
            raw = m.group(0)
            digits_only = re.sub(r"\D", "", raw)
            if len(digits_only) < 13 or len(digits_only) > 19:
                return raw
            report.redacted_secrets += 1
            report.scrubbed_tokens.add(raw)
            tail = int(self._seeded_hash(raw)[:4], 16) % 9000 + 1000
            return f"4111-1111-1111-{tail}"

        out = _SECRET_RE.sub(_sub_secret, text)
        out = _EMAIL_RE.sub(_sub_email, out)
        out = _SSN_RE.sub(_sub_ssn, out)
        out = _CARD_RE.sub(_sub_card, out)
        out = _PHONE_RE.sub(_sub_phone, out)
        out = _IPV4_RE.sub(_sub_ip, out)
        for raw_entity, synth_entity in sorted(self._token_map.items(), key=lambda kv: -len(kv[0])):
            if raw_entity in out:
                out = out.replace(raw_entity, synth_entity)
        return out

    def _synthesize_row_numbers(
        self,
        row: dict[str, Any],
        factor: float,
        report: ScrubReport,
    ) -> dict[str, Any]:
        """Scale financial/numeric magnitudes uniformly by `factor`, preserving A + B == C equalities!

        Notice the algebra: if A + B == C (or sum(items) == total), multiplying every additive
        financial term in the episode by a single constant `factor` (and rounding dependent
        sums directly from the scaled summands) preserves exact cent-level equality while
        changing every raw customer figure.
        """
        numeric_keys = [
            k
            for k, v in row.items()
            if isinstance(v, (int, float))
            and not isinstance(v, bool)
            and not _ID_LIKE_KEY.search(k)
            and v != 0
        ]
        if not numeric_keys:
            return row

        # Detect exact additive dependencies k_sum == k_a + k_b (or k_diff == k_a - k_b) inside the row
        relations: list[tuple[str, str, str, str]] = []
        for k_c in numeric_keys:
            val_c = float(row[k_c])
            found = False
            for i, k_a in enumerate(numeric_keys):
                if k_a == k_c:
                    continue
                for k_b in numeric_keys[i + 1 :]:
                    if k_b == k_c:
                        continue
                    if math.isclose(float(row[k_a]) + float(row[k_b]), val_c, abs_tol=1e-2):
                        relations.append(("add", k_c, k_a, k_b))
                        found = True
                        break
                if found:
                    break

        dependent_keys = {rel[1] for rel in relations}
        updated = dict(row)
        for k in numeric_keys:
            if k in dependent_keys:
                continue
            orig = row[k]
            if isinstance(orig, int) and abs(orig) < 12:
                # Preserve small discrete counts/quantities so multiplication or row counts stay intact
                continue
            scaled = round(float(orig) * factor, 2)
            updated[k] = int(round(scaled)) if isinstance(orig, int) else scaled
            report.synthesized_numeric_groups += 1

        for op, k_c, k_a, k_b in relations:
            if op == "add":
                val = round(float(updated[k_a]) + float(updated[k_b]), 2)
                updated[k_c] = int(round(val)) if isinstance(row[k_c], int) else val
                report.preserved_linear_equalities += 1

        return updated

    def _walk(self, node: Any, factor: float, report: ScrubReport, key_hint: str = "") -> Any:
        if isinstance(node, str):
            # Do not corrupt spreadsheet formulas starting with '='
            if node.startswith("="):
                return node
            return self.scrub_string(node, report, key_hint=key_hint)
        if isinstance(node, list):
            return [self._walk(item, factor, report, key_hint=key_hint) for item in node]
        if isinstance(node, dict):
            scrubbed = {
                k: self._walk(v, factor, report, key_hint=str(k))
                for k, v in node.items()
            }
            if self.zero_raw_leaf_numbers:
                scrubbed = self._synthesize_row_numbers(scrubbed, factor, report)
            return scrubbed
        return node

    def scrub_episode(self, episode: EpisodeIR) -> tuple[EpisodeIR, ScrubReport]:
        """Return a deep-scrubbed EpisodeIR and deterministic Zero-Leak ScrubReport."""
        report = ScrubReport()
        factor = self._scale_factor(episode.task_id or episode.episode_id)
        payload = copy.deepcopy(episode.model_dump(mode="json"))

        # 1. Scrub structured state first so entity names populate `_token_map` consistently,
        #    then scrub free-text instruction and event turns so prompt-to-table entity references stay aligned.
        for field_name in ("initial_state", "final_state", "artifacts", "instruction"):
            if payload.get(field_name) is not None:
                payload[field_name] = self._walk(payload[field_name], factor, report, key_hint=field_name)

        for ev in payload.get("events", []):
            for ev_key in ("arguments", "output", "thought", "response_text", "mutated_fields"):
                if ev.get(ev_key) is not None:
                    ev[ev_key] = self._walk(ev[ev_key], factor, report, key_hint=ev_key)

        if payload.get("human_rescue"):
            hr = payload["human_rescue"]
            if hr.get("verified_post_state"):
                hr["verified_post_state"] = self._walk(hr["verified_post_state"], factor, report)
            for cev in hr.get("corrective_events", []):
                for ev_key in ("arguments", "output", "mutated_fields", "response_text"):
                    if cev.get(ev_key) is not None:
                        cev[ev_key] = self._walk(cev[ev_key], factor, report, key_hint=ev_key)

        clean_ep = EpisodeIR.model_validate(payload)
        verify_zero_pii_leak(clean_ep, report.scrubbed_tokens)
        return clean_ep, report


def verify_zero_pii_leak(episode: EpisodeIR, forbidden_raw_tokens: set[str] | None = None) -> None:
    """Canary Zero-Leak Gate: raises ValueError if any raw PII or secret survives scrubbing."""
    serialized = episode.model_dump_json()
    for match in _EMAIL_RE.findall(serialized):
        if not match.lower().endswith("@example.test"):
            raise ValueError(f"Zero-Leak Gate blocked unredacted email: {match}")
    if _SSN_RE.search(serialized) and not all(
        s.startswith("000-00-") for s in _SSN_RE.findall(serialized)
    ):
        raise ValueError("Zero-Leak Gate blocked unredacted SSN")
    if _SECRET_RE.search(serialized):
        raise ValueError("Zero-Leak Gate blocked unredacted API/Bearer secret")
    for raw_tok in forbidden_raw_tokens or set():
        if len(raw_tok) >= 5 and raw_tok in serialized:
            raise ValueError(f"Zero-Leak Gate blocked surviving raw token: {raw_tok[:4]}***")

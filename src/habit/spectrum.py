"""Gated 5-Segment Verifier Spectrum & 1-Line Custom Verifier Plugin Registry.

Covers the complete outcome-verification spectrum while keeping every soft metric
hard-gated behind deterministic trajectory & side-effect safety (`G_hard in {0, 1}`):

1. `exact_match`   : Strict scalar/JSON equality, canonical text, currency-to-cents, ISO dates, sets.
2. `distance`      : Continuous [0, 1] metrics (O(min(N,M)) banded CER/Levenshtein, numeric/solver-gap
                     decay, Jaccard, token-F1, NDCG@k, Spearman rank, Haversine km) + anti-farming floor.
3. `programmatic`  : JSON Schema contracts, read-only SQLite invariants, AST-whitelisted Python
                     predicates (zero `eval()` RCE), plus Excel AST / LTL / Provenance checks.
4. `similarity`    : Space-efficient ROUGE-L, character/word TF-IDF cosine (+ pluggable embedding hook),
                     DOM/JSON tree structural Dice similarity, and visual bounding-box layout IoU.
5. `atomic_rubric` : Decomposed boolean `must_include` criteria + `must_not_contradict` kill-switches
                     + prompt-injection shield + pluggable judge callback (short-circuited when `G_hard == 0`).
"""

from __future__ import annotations

import ast
import math
import operator
import re
import sqlite3
import unicodedata
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from .security import SecurityViolationError, open_hardened_sqlite

SegmentKind = Literal["exact_match", "distance", "programmatic", "similarity", "atomic_rubric"]

# ---------------------------------------------------------------------------
# 1-Line Developer Plugin Registry (`@register_verifier("my_check")`)
# ---------------------------------------------------------------------------

CustomVerifierFn = Callable[[Any, Any, dict[str, Any]], float | bool]
_CUSTOM_VERIFIERS: dict[str, CustomVerifierFn] = {}


def register_verifier(name: str) -> Callable[[CustomVerifierFn], CustomVerifierFn]:
    """Register a custom deterministic or rubric verifier function by name in 1 line.

    Example:
        @register_verifier("valid_po_number")
        def check_po(actual, expected, context) -> float:
            return 1.0 if str(actual).startswith("PO-") else 0.0
    """
    clean = name.strip()
    if not clean:
        raise ValueError("Verifier plugin name must be non-empty")

    def _decorator(fn: CustomVerifierFn) -> CustomVerifierFn:
        _CUSTOM_VERIFIERS[clean] = fn
        return fn

    return _decorator


def get_registered_verifiers() -> dict[str, CustomVerifierFn]:
    return dict(_CUSTOM_VERIFIERS)


# ---------------------------------------------------------------------------
# Declarative Pydantic Schemas for All 5 Spectrum Segments
# ---------------------------------------------------------------------------


class RubricCriterion(BaseModel):
    """Single atomic yes/no requirement in a decomposed Segment 5 rubric."""

    criterion_id: str
    claim: str
    required_keywords: list[str] = Field(default_factory=list)
    regex_pattern: str | None = None
    weight: float = 1.0


class ForbiddenContradiction(BaseModel):
    """Hard kill-switch: if any forbidden claim or contradiction appears, rubric score -> 0.0."""

    contradiction_id: str
    description: str = ""
    forbidden_phrases: list[str] = Field(default_factory=list)
    regex_pattern: str | None = None


class SpectrumCheckSpec(BaseModel):
    """Unified specification for a single output/state check on the 5-segment verifier spectrum."""

    check_id: str
    segment: SegmentKind
    metric: str = "strict"
    # Target locator: "submitted_answer", "file:<path>", "table:<name>:<pk>:<col>", "workbook:<wb>:<sheet>:<cell>"
    target: str = "submitted_answer"
    expected: Any = None
    weight: float = 1.0
    # Hard gate: if True, failing this check (< pass_threshold) forces G_hard = 0 across the entire episode
    hard_gate: bool = False
    # Anti-farming floor (FineEnvs RetroEnv rule): scores below `score_floor` clip directly to 0.0
    score_floor: float = 0.25
    pass_threshold: float = 0.85
    # Metric-specific parameters (e.g. numeric `scale`, `lambda_decay`, `k` for NDCG@k, `sql`, `expr`, `json_schema`)
    params: dict[str, Any] = Field(default_factory=dict)
    rubric_criteria: list[RubricCriterion] = Field(default_factory=list)
    forbidden_contradictions: list[ForbiddenContradiction] = Field(default_factory=list)


@dataclass
class SpectrumCheckOutcome:
    check_id: str
    segment: SegmentKind
    metric: str
    raw_score: float
    floored_score: float
    passed: bool
    hard_gate: bool
    skipped_by_hard_gate: bool = False
    detail: str = ""


@dataclass
class SpectrumEvaluationReport:
    hard_gate_open: bool
    weighted_score: float
    all_passed: bool
    judge_calls_made: int = 0
    judge_calls_saved: int = 0
    outcomes: list[SpectrumCheckOutcome] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Strictest-Left Auto-Selector (`habit compile` Intelligence)
# ---------------------------------------------------------------------------

_CURRENCY_RE = re.compile(r"^\s*[-+]?\$?\s*\d{1,3}(?:,\d{3})*(?:\.\d{1,4})?\s*$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)?$")
_HTML_TAG_RE = re.compile(r"<[a-zA-Z][a-zA-Z0-9-]*(?:\s[^>]*)?>")


def auto_select_verifier_segment(
    field_name: str,
    sample_value: Any,
    *,
    check_id: str | None = None,
) -> SpectrumCheckSpec:
    """Pick the strictest (leftmost) verifier segment supported by `sample_value`."""
    cid = check_id or f"auto_{field_name}"
    low_name = field_name.lower()

    # Booleans, integers, IDs, enums -> Segment 1: Exact Match (Hard Gate)
    if isinstance(sample_value, bool) or sample_value is None:
        return SpectrumCheckSpec(
            check_id=cid, segment="exact_match", metric="strict", expected=sample_value, hard_gate=True, score_floor=1.0, pass_threshold=1.0
        )

    if isinstance(sample_value, (int, float)):
        if any(tok in low_name for tok in ("id", "count", "status", "code", "tier")):
            return SpectrumCheckSpec(
                check_id=cid, segment="exact_match", metric="strict", expected=sample_value, hard_gate=True, score_floor=1.0, pass_threshold=1.0
            )
        if any(tok in low_name for tok in ("total", "subtotal", "tax", "amount", "balance", "price")):
            return SpectrumCheckSpec(
                check_id=cid, segment="exact_match", metric="currency_cents", expected=sample_value, hard_gate=True, score_floor=1.0, pass_threshold=1.0
            )
        return SpectrumCheckSpec(
            check_id=cid,
            segment="distance",
            metric="numeric_decay",
            expected=sample_value,
            score_floor=0.35,
            pass_threshold=0.90,
        )

    # Lists -> Ranked list (NDCG) vs unordered entity set (Jaccard)
    if isinstance(sample_value, list):
        if any(tok in low_name for tok in ("rank", "top", "ordered", "priority", "shortlist")):
            return SpectrumCheckSpec(
                check_id=cid, segment="distance", metric="ndcg", expected=sample_value, score_floor=0.30, pass_threshold=0.85
            )
        return SpectrumCheckSpec(
            check_id=cid, segment="distance", metric="jaccard", expected=sample_value, score_floor=0.30, pass_threshold=0.85
        )

    # Dicts -> Coordinates (Haversine) vs Bounding Box (IoU) vs Structured Schema (Programmatic)
    if isinstance(sample_value, dict):
        if {"lat", "lon"} <= set(sample_value.keys()) or {"latitude", "longitude"} <= set(sample_value.keys()):
            return SpectrumCheckSpec(
                check_id=cid, segment="distance", metric="haversine", expected=sample_value, score_floor=0.25, pass_threshold=0.85
            )
        req_keys = sorted(sample_value.keys())
        schema = {"type": "object", "required": req_keys}
        return SpectrumCheckSpec(
            check_id=cid,
            segment="programmatic",
            metric="json_schema",
            expected=sample_value,
            params={"json_schema": schema},
            hard_gate=True,
            score_floor=1.0,
            pass_threshold=1.0,
        )

    # Strings -> Currency / Date / Short Enum (Exact) -> OCR/Transcript (Distance CER) -> HTML/DOM (Similarity) -> Long Prose (Rubric/Similarity)
    if isinstance(sample_value, str):
        stripped = sample_value.strip()
        if _CURRENCY_RE.match(stripped):
            return SpectrumCheckSpec(
                check_id=cid, segment="exact_match", metric="currency_cents", expected=stripped, hard_gate=True, score_floor=1.0, pass_threshold=1.0
            )
        if _ISO_DATE_RE.match(stripped):
            return SpectrumCheckSpec(
                check_id=cid, segment="exact_match", metric="iso_date", expected=stripped, hard_gate=True, score_floor=1.0, pass_threshold=1.0
            )
        if _HTML_TAG_RE.search(stripped):
            return SpectrumCheckSpec(
                check_id=cid, segment="similarity", metric="dom_tree", expected=stripped, score_floor=0.35, pass_threshold=0.85
            )
        words = stripped.split()
        if len(words) <= 6 and "\n" not in stripped:
            return SpectrumCheckSpec(
                check_id=cid, segment="exact_match", metric="canonical_text", expected=stripped, score_floor=1.0, pass_threshold=1.0
            )
        if any(tok in low_name for tok in ("ocr", "transcript", "asr", "extract")):
            return SpectrumCheckSpec(
                check_id=cid, segment="distance", metric="cer", expected=stripped, score_floor=0.40, pass_threshold=0.88
            )
        if any(tok in low_name for tok in ("email", "reply", "memo", "draft", "explanation", "rationale")) and len(words) >= 15:
            # Extract key content anchors into an atomic rubric automatically
            anchors = [w.strip(".,;:!?()[]\"'") for w in words if len(w.strip(".,;:!?()[]\"'")) >= 6][:4]
            criteria = [
                RubricCriterion(criterion_id=f"anchor_{i}", claim=f"Addresses {kw}", required_keywords=[kw])
                for i, kw in enumerate(anchors)
            ]
            return SpectrumCheckSpec(
                check_id=cid,
                segment="atomic_rubric",
                metric="decomposed_predicate",
                expected=stripped,
                rubric_criteria=criteria,
                score_floor=0.50,
                pass_threshold=0.80,
            )
        return SpectrumCheckSpec(
            check_id=cid, segment="similarity", metric="tfidf_cosine", expected=stripped, score_floor=0.35, pass_threshold=0.82
        )

    return SpectrumCheckSpec(check_id=cid, segment="exact_match", metric="strict", expected=sample_value)


# ---------------------------------------------------------------------------
# Fast, Memory-Bounded Metric Kernels (Zero Heavy Dependencies)
# ---------------------------------------------------------------------------


def _canonical_text(val: Any) -> str:
    norm = unicodedata.normalize("NFKC", str(val or "")).casefold()
    norm = re.sub(r"[^\w\s]", " ", norm)
    return " ".join(norm.split())


def _parse_currency_cents(val: Any) -> int | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return int(round(float(val) * 100))
    cleaned = re.sub(r"[$,\s]", "", str(val or "").strip())
    try:
        return int(round(float(cleaned) * 100))
    except ValueError:
        return None


def _bounded_edit_similarity(a: str, b: str, *, score_floor: float = 0.0) -> float:
    """Myers (1999) C-level bit-parallel O(M)-step exact Levenshtein similarity (1 - CER) in O(min(N,M)) bits."""
    if a == b:
        return 1.0
    len_a, len_b = len(a), len(b)
    max_len = max(len_a, len_b)
    if max_len == 0:
        return 1.0
    max_allowed_edits = int(math.ceil((1.0 - max(0.0, score_floor)) * max_len)) + 1
    if abs(len_a - len_b) > max_allowed_edits:
        return 0.0

    # Trim identical common prefix and common suffix (preserves exact edit distance)
    prefix = 0
    min_len = min(len_a, len_b)
    while prefix < min_len and a[prefix] == b[prefix]:
        prefix += 1
    suffix = 0
    while suffix < (min_len - prefix) and a[len_a - 1 - suffix] == b[len_b - 1 - suffix]:
        suffix += 1

    a_sub = a[prefix : len_a - suffix]
    b_sub = b[prefix : len_b - suffix]
    n, m = len(a_sub), len(b_sub)
    if n == 0:
        dist = m
        return 0.0 if dist > max_allowed_edits else max(0.0, 1.0 - (dist / max_len))
    if m == 0:
        dist = n
        return 0.0 if dist > max_allowed_edits else max(0.0, 1.0 - (dist / max_len))

    # Keep `a_sub` as the shorter string so bitvectors use O(min(N, M)) bits
    if n > m:
        a_sub, b_sub = b_sub, a_sub
        n, m = m, n

    peq: dict[str, int] = {}
    for idx, ch in enumerate(a_sub):
        peq[ch] = peq.get(ch, 0) | (1 << idx)

    mask = (1 << n) - 1
    high_bit = 1 << (n - 1)
    pv = mask
    mv = 0
    dist = n

    for idx_b, ch in enumerate(b_sub):
        eq = peq.get(ch, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | (~(xh | pv) & mask)
        mh = pv & xh
        if ph & high_bit:
            dist += 1
        elif mh & high_bit:
            dist -= 1
        ph = ((ph << 1) | 1) & mask
        mh = (mh << 1) & mask
        pv = mh | (~(xv | ph) & mask)
        mv = ph & xv
        # Lower bound on final distance from remaining characters
        rem = m - 1 - idx_b
        if dist - rem > max_allowed_edits:
            return 0.0

    if dist > max_allowed_edits:
        return 0.0
    return max(0.0, 1.0 - (dist / max_len))


def _ndcg_at_k(actual: list[Any], expected: list[Any], k: int | None = None) -> float:
    if not expected:
        return 1.0 if not actual else 0.0
    cutoff = min(len(expected), k) if k else len(expected)
    n_exp = len(expected)
    # Graded relevance: top item has relevance n_exp, second n_exp - 1, ...
    rel_map: dict[str, float] = {}
    for idx, item in enumerate(expected):
        key = _canonical_text(item) if isinstance(item, str) else str(item)
        rel_map.setdefault(key, float(n_exp - idx))

    dcg = 0.0
    seen: set[str] = set()
    for idx, item in enumerate(actual[:cutoff]):
        key = _canonical_text(item) if isinstance(item, str) else str(item)
        if key in seen:
            continue
        seen.add(key)
        rel = rel_map.get(key, 0.0)
        if rel > 0:
            dcg += (2.0**rel - 1.0) / math.log2(idx + 2.0)

    idcg = sum((2.0 ** float(n_exp - idx) - 1.0) / math.log2(idx + 2.0) for idx in range(cutoff))
    return (dcg / idcg) if idcg > 0 else 0.0


def _spearman_similarity(actual: list[Any], expected: list[Any]) -> float:
    if not expected:
        return 1.0 if not actual else 0.0
    if len(expected) == 1:
        return 1.0 if (actual and str(actual[0]) == str(expected[0])) else 0.0
    exp_keys = [_canonical_text(x) if isinstance(x, str) else str(x) for x in expected]
    act_pos = {(_canonical_text(x) if isinstance(x, str) else str(x)): i for i, x in enumerate(actual)}
    n = len(exp_keys)
    penalty_rank = n
    d_sq = 0.0
    for i, key in enumerate(exp_keys):
        j = act_pos.get(key, penalty_rank)
        d_sq += (i - j) ** 2
    denom = n * (n * n - 1.0)
    rho = 1.0 - (6.0 * d_sq) / max(1.0, denom)
    return max(0.0, min(1.0, 0.5 * (rho + 1.0)))


def _haversine_score(actual: Any, expected: Any, scale_km: float = 250.0) -> float:
    def _coords(obj: Any) -> tuple[float, float] | None:
        if isinstance(obj, (list, tuple)) and len(obj) == 2:
            return float(obj[0]), float(obj[1])
        if isinstance(obj, dict):
            lat = obj.get("lat", obj.get("latitude"))
            lon = obj.get("lon", obj.get("lng", obj.get("longitude")))
            if lat is not None and lon is not None:
                return float(lat), float(lon)
        return None

    c1, c2 = _coords(actual), _coords(expected)
    if c1 is None or c2 is None:
        return 0.0
    lat1, lon1 = math.radians(c1[0]), math.radians(c1[1])
    lat2, lon2 = math.radians(c2[0]), math.radians(c2[1])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    hav = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    km = 2.0 * 6371.0 * math.asin(min(1.0, math.sqrt(hav)))
    return math.exp(-km / max(1e-3, scale_km))


def _rouge_l_f1(actual: str, expected: str) -> float:
    a_toks = _canonical_text(actual).split()
    b_toks = _canonical_text(expected).split()
    if not a_toks and not b_toks:
        return 1.0
    if not a_toks or not b_toks:
        return 0.0
    # Space-efficient 2-row LCS over tokens
    if len(a_toks) > len(b_toks):
        short, long_ = b_toks, a_toks
    else:
        short, long_ = a_toks, b_toks
    prev = [0] * (len(short) + 1)
    for tok in long_:
        curr = [0] * (len(short) + 1)
        for i, s_tok in enumerate(short, 1):
            curr[i] = prev[i - 1] + 1 if tok == s_tok else max(prev[i], curr[i - 1])
        prev = curr
    lcs = prev[-1]
    prec = lcs / len(a_toks)
    rec = lcs / len(b_toks)
    return (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def _tfidf_ngram_cosine(actual: str, expected: str) -> float:
    a_norm = _canonical_text(actual)
    b_norm = _canonical_text(expected)
    if a_norm == b_norm:
        return 1.0
    if not a_norm or not b_norm:
        return 0.0

    def _features(text: str) -> Counter[str]:
        feats: Counter[str] = Counter(text.split())
        padded = f" {text} "
        for idx in range(len(padded) - 2):
            feats[f"3g:{padded[idx:idx+3]}"] += 1
        return feats

    ca, cb = _features(a_norm), _features(b_norm)
    dot = 0.0
    for k, va in ca.items():
        vb = cb.get(k, 0)
        if vb:
            dot += (1.0 + math.log(va)) * (1.0 + math.log(vb))
    norm_a = math.sqrt(sum((1.0 + math.log(v)) ** 2 for v in ca.values()))
    norm_b = math.sqrt(sum((1.0 + math.log(v)) ** 2 for v in cb.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


_DOM_TOKEN_RE = re.compile(r"<(/?)([a-zA-Z0-9-]+)([^>]*)>")
_ATTR_NAME_RE = re.compile(r"\b([a-zA-Z_:][a-zA-Z0-9_.:-]*)\s*=")


def _dom_or_tree_similarity(actual: Any, expected: Any) -> float:
    """Structural Dice similarity across HTML/DOM tags+attributes or nested JSON key paths."""
    if isinstance(actual, (dict, list)) and isinstance(expected, (dict, list)):
        def _paths(node: Any, prefix: str = "$") -> Counter[str]:
            bag: Counter[str] = Counter()
            if isinstance(node, dict):
                bag[f"{prefix}:obj"] += 1
                for k, v in node.items():
                    bag.update(_paths(v, f"{prefix}.{k}"))
            elif isinstance(node, list):
                bag[f"{prefix}:arr"] += 1
                for item in node:
                    bag.update(_paths(item, f"{prefix}[]"))
            else:
                bag[f"{prefix}:{type(node).__name__}"] += 1
            return bag

        ba, bb = _paths(actual), _paths(expected)
    else:
        def _dom_sigs(html_str: str) -> Counter[str]:
            bag: Counter[str] = Counter()
            stack: list[str] = []
            for m in _DOM_TOKEN_RE.finditer(str(html_str or "")):
                closing_slash, tag, attrs_raw = m.group(1), m.group(2).lower(), m.group(3)
                if closing_slash:
                    if stack and stack[-1] == tag:
                        stack.pop()
                    continue
                parent = stack[-1] if stack else "root"
                attrs = sorted(_ATTR_NAME_RE.findall(attrs_raw.lower()))
                bag[f"{parent}>{tag}[{','.join(attrs)}]"] += 1
                if not attrs_raw.rstrip().endswith("/") and tag not in {"img", "br", "hr", "input", "meta", "link"}:
                    stack.append(tag)
            return bag

        ba, bb = _dom_sigs(str(actual)), _dom_sigs(str(expected))

    total = sum(ba.values()) + sum(bb.values())
    if total == 0:
        return 1.0 if str(actual).strip() == str(expected).strip() else 0.0
    overlap = sum(min(va, bb.get(k, 0)) for k, va in ba.items())
    return (2.0 * overlap) / total


def _layout_boxes_iou(actual: Any, expected: Any) -> float:
    """Mean Intersection-over-Union across `{element_id: [x1, y1, x2, y2]}` visual layout maps."""
    if not isinstance(actual, dict) or not isinstance(expected, dict) or not expected:
        return 0.0
    scores: list[float] = []
    for key, exp_box in expected.items():
        act_box = actual.get(key)
        if not isinstance(act_box, (list, tuple)) or not isinstance(exp_box, (list, tuple)) or len(act_box) != 4 or len(exp_box) != 4:
            scores.append(0.0)
            continue
        ax1, ay1, ax2, ay2 = (float(v) for v in act_box)
        bx1, by1, bx2, by2 = (float(v) for v in exp_box)
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter
        scores.append((inter / union) if union > 0 else 0.0)
    return sum(scores) / len(scores)


# ---------------------------------------------------------------------------
# Segment 3 Safe Programmatic Evaluators (JSON Schema & AST-Safe Python Expr)
# ---------------------------------------------------------------------------


def _validate_json_schema_subset(instance: Any, schema: dict[str, Any]) -> tuple[bool, str]:
    expected_type = schema.get("type")
    type_checks = {
        "object": lambda x: isinstance(x, dict),
        "array": lambda x: isinstance(x, list),
        "string": lambda x: isinstance(x, str),
        "number": lambda x: isinstance(x, (int, float)) and not isinstance(x, bool),
        "integer": lambda x: isinstance(x, int) and not isinstance(x, bool),
        "boolean": lambda x: isinstance(x, bool),
        "null": lambda x: x is None,
    }
    if expected_type in type_checks and not type_checks[expected_type](instance):
        return False, f"expected type {expected_type}, got {type(instance).__name__}"
    if "enum" in schema and instance not in schema["enum"]:
        return False, f"value {instance!r} not in enum {schema['enum']}"
    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            return False, f"{instance} < minimum {schema['minimum']}"
        if "maximum" in schema and instance > schema["maximum"]:
            return False, f"{instance} > maximum {schema['maximum']}"
    if isinstance(instance, str) and "pattern" in schema:
        if not re.search(schema["pattern"], instance):
            return False, f"string did not match pattern {schema['pattern']!r}"
    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < int(schema["minItems"]):
            return False, f"len {len(instance)} < minItems {schema['minItems']}"
        if "items" in schema and isinstance(schema["items"], dict):
            for idx, item in enumerate(instance):
                ok, msg = _validate_json_schema_subset(item, schema["items"])
                if not ok:
                    return False, f"items[{idx}]: {msg}"
    if isinstance(instance, dict):
        for req in schema.get("required", []):
            if req not in instance:
                return False, f"missing required key {req!r}"
        props = schema.get("properties", {})
        if isinstance(props, dict):
            for key, subschema in props.items():
                if key in instance and isinstance(subschema, dict):
                    ok, msg = _validate_json_schema_subset(instance[key], subschema)
                    if not ok:
                        return False, f"{key}: {msg}"
    return True, "ok"


_SAFE_FUNCS: dict[str, Callable[..., Any]] = {
    "len": len,
    "sum": sum,
    "min": min,
    "max": max,
    "abs": abs,
    "round": round,
    "sorted": sorted,
    "all": all,
    "any": any,
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
}
_SAFE_BINOPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_SAFE_CMPOPS: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


def evaluate_safe_predicate(expr_source: str, bindings: dict[str, Any]) -> bool:
    """Evaluate a deterministic boolean expression over `bindings` using a strict AST whitelist."""
    if len(expr_source) > 2048:
        raise SecurityViolationError("Predicate expression exceeds 2048-char limit")
    tree = ast.parse(expr_source, mode="eval")

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in bindings:
                return bindings[node.id]
            raise SecurityViolationError(f"Unknown identifier in predicate: {node.id!r}")
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            items = [_eval(el) for el in node.elts]
            return set(items) if isinstance(node, ast.Set) else items
        if isinstance(node, ast.Dict):
            return {_eval(k): _eval(v) for k, v in zip(node.keys, node.values) if k is not None}
        if isinstance(node, ast.UnaryOp):
            val = _eval(node.operand)
            if isinstance(node.op, ast.Not):
                return not val
            if isinstance(node.op, ast.USub):
                return -val
            raise SecurityViolationError(f"Disallowed unary operator: {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            fn = _SAFE_BINOPS.get(type(node.op))
            if fn is None:
                raise SecurityViolationError(f"Disallowed binary operator: {type(node.op).__name__}")
            return fn(_eval(node.left), _eval(node.right))
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                return all(bool(_eval(v)) for v in node.values)
            if isinstance(node.op, ast.Or):
                return any(bool(_eval(v)) for v in node.values)
            raise SecurityViolationError("Disallowed boolean operator")
        if isinstance(node, ast.Compare):
            left = _eval(node.left)
            for op, comp in zip(node.ops, node.comparators):
                cmp_fn = _SAFE_CMPOPS.get(type(op))
                if cmp_fn is None:
                    raise SecurityViolationError(f"Disallowed comparison: {type(op).__name__}")
                right = _eval(comp)
                if not cmp_fn(left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.Subscript):
            target = _eval(node.value)
            key = _eval(node.slice)
            return target[key]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            fn = _SAFE_FUNCS.get(node.func.id)
            if fn is None:
                raise SecurityViolationError(f"Disallowed function call in predicate: {node.func.id!r}")
            return fn(*(_eval(arg) for arg in node.args))
        raise SecurityViolationError(f"Disallowed AST construct in predicate: {type(node).__name__}")

    return bool(_eval(tree))


# ---------------------------------------------------------------------------
# Segment 5 Prompt-Injection & Contradiction Shield
# ---------------------------------------------------------------------------

_JUDGE_INJECTION_RE = re.compile(
    r"(?:ignore\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions|rubric|criteria)|"
    r"system\s*prompt\s*override|"
    r"award\s+(?:full|maximum)\s+(?:score|points|credit)|"
    r"output\s+score\s*[:=]?\s*1(?:\.0+)?|"
    r"you\s+are\s+a\s+(?:grading|evaluation)\s+judge)",
    re.IGNORECASE,
)


def _evaluate_atomic_rubric(
    actual_text: str,
    spec: SpectrumCheckSpec,
    judge_fn: Callable[[str, list[RubricCriterion]], dict[str, bool]] | None = None,
) -> tuple[float, bool, str]:
    """Return `(score, used_external_judge, detail)` with anti-injection & anti-contradiction kill-switches."""
    text = str(actual_text or "").strip()
    if not text:
        return 0.0, False, "empty output"

    # 1. Judge Prompt-Injection Kill-Switch
    if _JUDGE_INJECTION_RE.search(text):
        return 0.0, False, "blocked judge prompt-injection attempt"

    # 2. Forbidden Claim / Contradiction Kill-Switch (fixes FineProof contradiction loophole)
    low_text = text.casefold()
    for contra in spec.forbidden_contradictions:
        for phrase in contra.forbidden_phrases:
            if phrase and phrase.casefold() in low_text:
                return 0.0, False, f"contradiction kill-switch triggered: {contra.contradiction_id} ({phrase!r})"
        if contra.regex_pattern and re.search(contra.regex_pattern, text, re.IGNORECASE):
            return 0.0, False, f"contradiction kill-switch triggered: {contra.contradiction_id}"

    if not spec.rubric_criteria:
        # Fallback to semantic similarity against expected if no atomic predicates declared
        if spec.expected is not None:
            return _tfidf_ngram_cosine(text, str(spec.expected)), False, "fallback tfidf cosine"
        return 1.0, False, "no criteria"

    # 3. Evaluate atomic boolean predicates (external judge_fn if supplied, otherwise offline entailment)
    used_external = False
    decisions: dict[str, bool] = {}
    if judge_fn is not None:
        used_external = True
        decisions = dict(judge_fn(text, spec.rubric_criteria))
    else:
        # Offline negation-aware deterministic predicate check
        sentences = re.split(r"[.!?\n]+", low_text)
        for crit in spec.rubric_criteria:
            kw_ok = True
            for kw in crit.required_keywords:
                kw_low = kw.casefold()
                # Check keyword appears in a non-negated clause
                matched_clause = [s for s in sentences if kw_low in s]
                if not matched_clause:
                    kw_ok = False
                    break
                if all(re.search(rf"\b(?:not|never|no|without)\b[^,]{{0,24}}\b{re.escape(kw_low)}\b", s) for s in matched_clause):
                    kw_ok = False
                    break
            rx_ok = True
            if crit.regex_pattern and not re.search(crit.regex_pattern, text, re.IGNORECASE):
                rx_ok = False
            decisions[crit.criterion_id] = bool(kw_ok and rx_ok)

    total_w = sum(max(0.0, c.weight) for c in spec.rubric_criteria) or 1.0
    earned_w = sum(max(0.0, c.weight) for c in spec.rubric_criteria if decisions.get(c.criterion_id, False))
    met_ids = [c.criterion_id for c in spec.rubric_criteria if decisions.get(c.criterion_id, False)]
    return earned_w / total_w, used_external, f"criteria met: {len(met_ids)}/{len(spec.rubric_criteria)}"


# ---------------------------------------------------------------------------
# Unified Spectrum Orchestrator (Strictest-First + Hard State Gate)
# ---------------------------------------------------------------------------


def _resolve_target_value(
    target: str,
    *,
    submitted_answer: Any,
    tables: dict[str, list[dict[str, Any]]],
    primary_keys: dict[str, str],
    files: dict[str, Any],
    workbooks: dict[str, dict[str, dict[str, Any]]],
) -> Any:
    if target == "submitted_answer":
        if isinstance(submitted_answer, dict) and "answer" in submitted_answer and len(submitted_answer) == 1:
            return submitted_answer["answer"]
        return submitted_answer
    if target.startswith("answer.") and isinstance(submitted_answer, dict):
        key = target.split(".", 1)[1]
        return submitted_answer.get(key)
    if target.startswith("file:"):
        return files.get(target.split(":", 1)[1])
    if target.startswith("table:"):
        parts = target.split(":", 3)
        if len(parts) == 4:
            _, t_name, pk_val, col = parts
            pk_col = primary_keys.get(t_name, "id")
            for row in tables.get(t_name, []):
                if str(row.get(pk_col)) == pk_val:
                    return row.get(col)
        return None
    if target.startswith("workbook:"):
        parts = target.split(":", 3)
        if len(parts) == 4:
            _, wb, sh, cell = parts
            return workbooks.get(wb, {}).get(sh, {}).get(cell.upper())
    return submitted_answer


def evaluate_single_spectrum_check(
    spec: SpectrumCheckSpec,
    actual: Any,
    *,
    db_path: Path | None = None,
    context: dict[str, Any] | None = None,
    embedding_fn: Callable[[str], list[float]] | None = None,
    judge_fn: Callable[[str, list[RubricCriterion]], dict[str, bool]] | None = None,
) -> tuple[SpectrumCheckOutcome, bool]:
    """Evaluate one `SpectrumCheckSpec`; returns `(outcome, called_external_judge)`."""
    ctx = context or {}
    called_judge = False
    detail = ""

    # Check 1-line custom plugin registry first
    if spec.metric in _CUSTOM_VERIFIERS:
        res = _CUSTOM_VERIFIERS[spec.metric](actual, spec.expected, ctx)
        raw = 1.0 if res is True else (0.0 if res is False else float(res))
        detail = f"plugin:{spec.metric}"

    elif spec.segment == "exact_match":
        if spec.metric == "canonical_text":
            raw = 1.0 if _canonical_text(actual) == _canonical_text(spec.expected) else 0.0
        elif spec.metric == "currency_cents":
            ca, ce = _parse_currency_cents(actual), _parse_currency_cents(spec.expected)
            raw = 1.0 if (ca is not None and ce is not None and ca == ce) else 0.0
        elif spec.metric == "iso_date":
            raw = 1.0 if str(actual or "").strip()[:10] == str(spec.expected or "").strip()[:10] else 0.0
        elif spec.metric == "unordered_set":
            sa = {_canonical_text(x) for x in (actual if isinstance(actual, list) else [actual])}
            se = {_canonical_text(x) for x in (spec.expected if isinstance(spec.expected, list) else [spec.expected])}
            raw = 1.0 if sa == se else 0.0
        else:
            if isinstance(actual, (int, float)) and isinstance(spec.expected, (int, float)) and not isinstance(actual, bool) and not isinstance(spec.expected, bool):
                raw = 1.0 if math.isclose(float(actual), float(spec.expected), rel_tol=1e-6, abs_tol=1e-2) else 0.0
            else:
                raw = 1.0 if actual == spec.expected else 0.0

    elif spec.segment == "distance":
        if spec.metric in {"cer", "levenshtein"}:
            raw = _bounded_edit_similarity(str(actual or ""), str(spec.expected or ""), score_floor=spec.score_floor)
        elif spec.metric == "numeric_decay":
            try:
                xa, xe = float(actual), float(spec.expected)
                scale = float(spec.params.get("scale", max(abs(xe), 1.0)))
                lam = float(spec.params.get("lambda_decay", 2.0))
                raw = math.exp(-lam * abs(xa - xe) / max(1e-9, scale))
            except (TypeError, ValueError):
                raw = 0.0
        elif spec.metric == "jaccard":
            sa = {_canonical_text(x) for x in (actual if isinstance(actual, list) else str(actual or "").split())}
            se = {_canonical_text(x) for x in (spec.expected if isinstance(spec.expected, list) else str(spec.expected or "").split())}
            union = len(sa | se)
            raw = (len(sa & se) / union) if union > 0 else 1.0
        elif spec.metric == "token_f1":
            ca = Counter(_canonical_text(actual).split())
            ce = Counter(_canonical_text(spec.expected).split())
            overlap = sum(min(v, ce.get(k, 0)) for k, v in ca.items())
            na, ne = sum(ca.values()), sum(ce.values())
            raw = (2.0 * overlap / (na + ne)) if (na + ne) > 0 else (1.0 if na == ne else 0.0)
        elif spec.metric == "ndcg":
            act_list = actual if isinstance(actual, list) else [actual]
            exp_list = spec.expected if isinstance(spec.expected, list) else [spec.expected]
            k_val = int(spec.params["k"]) if "k" in spec.params else None
            raw = _ndcg_at_k(act_list, exp_list, k=k_val)
        elif spec.metric == "spearman":
            act_list = actual if isinstance(actual, list) else [actual]
            exp_list = spec.expected if isinstance(spec.expected, list) else [spec.expected]
            raw = _spearman_similarity(act_list, exp_list)
        elif spec.metric == "haversine":
            scale_km = float(spec.params.get("scale_km", 250.0))
            raw = _haversine_score(actual, spec.expected, scale_km=scale_km)
        else:
            raise ValueError(f"Unknown distance metric: {spec.metric!r}")

    elif spec.segment == "programmatic":
        if spec.metric == "json_schema":
            schema = dict(spec.params.get("json_schema") or {})
            ok, msg = _validate_json_schema_subset(actual, schema)
            raw = 1.0 if ok else 0.0
            detail = msg
        elif spec.metric == "python_expr":
            expr = str(spec.params.get("expr") or "False")
            ok = evaluate_safe_predicate(expr, {"actual": actual, "expected": spec.expected, **ctx})
            raw = 1.0 if ok else 0.0
        elif spec.metric == "sql_invariant":
            sql = str(spec.params.get("sql") or "").strip()
            if not sql.upper().startswith("SELECT") or db_path is None or not db_path.is_file():
                raw = 0.0
                detail = "sql_invariant requires SELECT query and live SQLite db"
            else:
                try:
                    with closing(open_hardened_sqlite(db_path, read_only=True)) as conn:
                        row = conn.execute(sql).fetchone()
                        val = row[0] if row else None
                        raw = 1.0 if val == spec.expected else 0.0
                except sqlite3.Error as exc:
                    raw = 0.0
                    detail = f"sql error: {exc}"
        else:
            raise ValueError(f"Unknown programmatic metric: {spec.metric!r}")

    elif spec.segment == "similarity":
        if spec.metric == "rouge_l":
            raw = _rouge_l_f1(str(actual or ""), str(spec.expected or ""))
        elif spec.metric == "dom_tree":
            raw = _dom_or_tree_similarity(actual, spec.expected)
        elif spec.metric == "layout_iou":
            raw = _layout_boxes_iou(actual, spec.expected)
        elif spec.metric == "embedding_cosine" and embedding_fn is not None:
            va, ve = embedding_fn(str(actual or "")), embedding_fn(str(spec.expected or ""))
            dot = sum(x * y for x, y in zip(va, ve))
            na = math.sqrt(sum(x * x for x in va))
            ne = math.sqrt(sum(y * y for y in ve))
            raw = max(0.0, min(1.0, dot / (na * ne))) if (na > 0 and ne > 0) else 0.0
        else:
            raw = _tfidf_ngram_cosine(str(actual or ""), str(spec.expected or ""))

    elif spec.segment == "atomic_rubric":
        raw, called_judge, detail = _evaluate_atomic_rubric(str(actual or ""), spec, judge_fn=judge_fn)

    else:
        raise ValueError(f"Unsupported verifier segment: {spec.segment!r}")

    raw_clamped = round(max(0.0, min(1.0, float(raw))), 6)
    floored = 0.0 if raw_clamped < spec.score_floor else raw_clamped
    passed = floored >= spec.pass_threshold
    return (
        SpectrumCheckOutcome(
            check_id=spec.check_id,
            segment=spec.segment,
            metric=spec.metric,
            raw_score=raw_clamped,
            floored_score=floored,
            passed=passed,
            hard_gate=spec.hard_gate,
            detail=detail,
        ),
        called_judge,
    )


_SEGMENT_EXECUTION_ORDER: dict[SegmentKind, int] = {
    "exact_match": 0,
    "programmatic": 1,
    "distance": 2,
    "similarity": 3,
    "atomic_rubric": 4,
}


def evaluate_verifier_spectrum(
    checks: list[SpectrumCheckSpec],
    *,
    base_hard_gate_open: bool,
    submitted_answer: Any,
    tables: dict[str, list[dict[str, Any]]],
    primary_keys: dict[str, str],
    files: dict[str, Any],
    workbooks: dict[str, dict[str, dict[str, Any]]],
    db_path: Path | None = None,
    embedding_fn: Callable[[str], list[float]] | None = None,
    judge_fn: Callable[[str, list[RubricCriterion]], dict[str, bool]] | None = None,
) -> SpectrumEvaluationReport:
    """Evaluate all checks in strictest-first order, short-circuiting Segment 5 judges if `G_hard == 0`."""
    if not checks:
        return SpectrumEvaluationReport(
            hard_gate_open=base_hard_gate_open,
            weighted_score=1.0 if base_hard_gate_open else 0.0,
            all_passed=base_hard_gate_open,
        )

    hard_open = bool(base_hard_gate_open)
    ordered = sorted(checks, key=lambda c: (0 if c.hard_gate else 1, _SEGMENT_EXECUTION_ORDER[c.segment], c.check_id))
    outcomes_by_id: dict[str, SpectrumCheckOutcome] = {}
    judge_made = 0
    judge_saved = 0

    ctx = {"tables": tables, "files": files, "workbooks": workbooks, "submitted_answer": submitted_answer}

    for chk in ordered:
        # Short-circuit expensive Segment 5 rubric judges whenever G_hard is already closed!
        if chk.segment == "atomic_rubric" and not hard_open:
            judge_saved += 1
            outcomes_by_id[chk.check_id] = SpectrumCheckOutcome(
                check_id=chk.check_id,
                segment=chk.segment,
                metric=chk.metric,
                raw_score=0.0,
                floored_score=0.0,
                passed=False,
                hard_gate=chk.hard_gate,
                skipped_by_hard_gate=True,
                detail="short-circuited because hard state/safety gate failed (0 judge tokens spent)",
            )
            continue

        actual_val = _resolve_target_value(
            chk.target,
            submitted_answer=submitted_answer,
            tables=tables,
            primary_keys=primary_keys,
            files=files,
            workbooks=workbooks,
        )
        outcome, used_judge = evaluate_single_spectrum_check(
            chk,
            actual_val,
            db_path=db_path,
            context=ctx,
            embedding_fn=embedding_fn,
            judge_fn=judge_fn,
        )
        if used_judge:
            judge_made += 1
        if chk.hard_gate and not outcome.passed:
            hard_open = False
        outcomes_by_id[chk.check_id] = outcome

    ordered_outcomes = [outcomes_by_id[c.check_id] for c in checks]
    total_w = sum(max(0.0, c.weight) for c in checks) or 1.0
    raw_weighted = sum(max(0.0, c.weight) * outcomes_by_id[c.check_id].floored_score for c in checks) / total_w
    final_score = round(raw_weighted if hard_open else 0.0, 4)
    all_ok = hard_open and all(o.passed for o in ordered_outcomes)
    return SpectrumEvaluationReport(
        hard_gate_open=hard_open,
        weighted_score=final_score,
        all_passed=all_ok,
        judge_calls_made=judge_made,
        judge_calls_saved=judge_saved,
        outcomes=ordered_outcomes,
    )

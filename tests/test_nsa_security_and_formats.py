"""Tests for NSA 2026 Security Controls (CNSA 2.0, MCP CSI, Agentic AI Integrity) and Extended Format Parsers."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from habit.cli import build_demo_episodes
from habit.compiler import compile_episode_to_twin, load_twin, save_twin
from habit.excel_ast import WorkbookCalculator
from habit.ingest import load_traces
from habit.mcp_server import handle_mcp_request
from habit.receipts import build_receipt, verify_receipt
from habit.security import (
    HashChainedAuditLogger,
    SecurityViolationError,
    open_hardened_sqlite,
    resolve_confined_path,
    sanitize_untrusted_tool_text,
    sign_cnsa2_attestation,
    verify_cnsa2_attestation,
)
from habit.squeeze import export_squeeze_bundle, run_four_rung_squeeze
from habit.audit import audit_corpus
from habit.twin import ForkableTwinEnv, TwinAction


def test_cnsa2_sha384_receipts_crypto_agile_signing_and_256bit_ecc_rejection() -> None:
    rec = build_receipt(
        twin_id="twin_sec_1",
        episode_id="ep_1",
        initial_state_sha256="a" * 64,
        final_state_sha256="b" * 64,
        provenance_sha256="c" * 64,
        verifier_sha256="d" * 64,
        strict_pass=True,
        safety_score=1.0,
        deterministic_score=1.0,
    )
    assert len(rec.receipt_sha384) == 96
    assert verify_receipt(rec, expected_sha384=rec.receipt_sha384) is True
    assert verify_receipt(rec, expected_sha384="0" * 96) is False

    payload = b'{"twin":"twin_sec_1","pass":true}'
    key = b"K" * 48  # 384-bit key
    att = sign_cnsa2_attestation(payload, alg="HMAC-SHA384", kid="k1", secret_key=key)
    assert verify_cnsa2_attestation(payload, att, secret_key=key, allowed_kids={"k1"}) is True
    assert verify_cnsa2_attestation(b"tampered", att, secret_key=key) is False
    assert verify_cnsa2_attestation(payload, att, secret_key=key, allowed_kids={"wrong_kid"}) is False

    # Pluggable NIST FIPS 204 ML-DSA-87 callback envelope
    pq_att = sign_cnsa2_attestation(
        payload,
        alg="ML-DSA-87",
        kid="kms-mldsa87-prod",
        external_signer=lambda msg: b"PQ_SIG_" + msg[:8],
    )
    assert (
        verify_cnsa2_attestation(
            payload,
            pq_att,
            external_verifier=lambda msg, sig, alg, kid: alg == "ML-DSA-87" and sig == b"PQ_SIG_" + msg[:8],
        )
        is True
    )

    # Legacy 256-bit ECC and alg=none MUST fail closed!
    for forbidden_alg in ("none", "ES256", "Ed25519", "HS256", "RS256"):
        with pytest.raises(SecurityViolationError):
            sign_cnsa2_attestation(payload, alg=forbidden_alg, secret_key=key)


def test_nsa_mcp_confinement_trojan_bidi_sanitization_sqlite_authorizer_and_audit_chain(tmp_path: Path) -> None:
    # 1. CWE-22 workspace confinement
    ws = tmp_path / "workspace"
    ws.mkdir()
    inside = resolve_confined_path("sub/trace.jsonl", ws)
    assert inside.is_relative_to(ws.resolve())
    with pytest.raises(SecurityViolationError):
        resolve_confined_path("../../etc/passwd", ws)

    # 2. VFS path traversal inside ForkableTwinEnv is blocked and OOD-fenced
    spec, _ = compile_episode_to_twin(build_demo_episodes()[0])
    env = ForkableTwinEnv(spec)
    try:
        env.reset()
        obs, _, _, info = env.step(TwinAction(tool_name="read_document", arguments={"doc_id": "../../etc/passwd"}))
        assert obs["status"] == "ENV_UNSUPPORTED_TRANSITION"
        assert info["ood_tainted"] is True
    finally:
        env.close()

    # 3. C-level SQLite authorizer blocks ATTACH DATABASE escape
    db_file = tmp_path / "sandbox.sqlite"
    conn = open_hardened_sqlite(db_file)
    try:
        conn.execute("CREATE TABLE t (id TEXT PRIMARY KEY)")
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute(f"ATTACH DATABASE '{tmp_path / 'other.db'}' AS escaped")
    finally:
        conn.close()

    # 4. Trojan-Source bidi & zero-width stripping
    poisoned = {"note": "safe\u202eevil_override\u200b\x07"}
    cleaned = sanitize_untrusted_tool_text(poisoned)
    assert cleaned["note"] == "safeevil_override"

    # 5. MCP path escape fails closed & logs to SHA-384 hash-chained SIEM log
    audit_file = tmp_path / "siem_audit.jsonl"
    logger = HashChainedAuditLogger(audit_file)
    resp = handle_mcp_request(
        {
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {"name": "habit_audit", "arguments": {"traces_path": "../../etc/passwd"}},
        },
        workspace_root=ws,
        audit_logger=logger,
    )
    assert resp is not None and resp["result"]["isError"] is True
    assert HashChainedAuditLogger.verify_chain(audit_file) is True

    # Tampering with audit log line breaks SHA-384 chain verification
    tampered_text = audit_file.read_text(encoding="utf-8").replace("error", "ok")
    audit_file.write_text(tampered_text, encoding="utf-8")
    assert HashChainedAuditLogger.verify_chain(audit_file) is False

    # 6. Training-twin anti-poisoning SHA-384 gate
    saved = save_twin(spec, ws)
    assert load_twin(saved, verify_integrity=True).twin_id == spec.twin_id
    raw_twin = json.loads(saved.read_text(encoding="utf-8"))
    raw_twin["instruction"] = "POISONED BACKDOOR INSTRUCTION"
    saved.write_text(json.dumps(raw_twin), encoding="utf-8")
    with pytest.raises(SecurityViolationError):
        load_twin(saved, verify_integrity=True)


def test_anthropic_tool_use_playwright_har_xlsx_roundtrip_and_squeeze_bundle(tmp_path: Path) -> None:
    # 1. Native Anthropic Messages API with thinking + tool_use + tool_result
    claude_file = tmp_path / "claude_trace.json"
    claude_file.write_text(
        json.dumps(
            {
                "id": "msg_claude_01",
                "model": "claude-opus-4-6",
                "messages": [
                    {"role": "user", "content": "Check invoice INV-1"},
                    {
                        "role": "assistant",
                        "stop_reason": "tool_use",
                        "content": [
                            {"type": "thinking", "thinking": "Reading invoice row first"},
                            {"type": "tool_use", "id": "toolu_1", "name": "get_record", "input": {"table": "invoices", "id": "INV-1"}},
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": "toolu_1", "content": '{"id":"INV-1","status":"paid"}'}
                        ],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    c_eps = load_traces(claude_file)
    assert len(c_eps) == 1
    assert c_eps[0].events[0].thought == "Reading invoice row first"
    assert any(e.tool_name == "get_record" and e.kind == "tool_result" for e in c_eps[0].events)

    # 2. W3C Playwright HAR capture
    har_file = tmp_path / "session.har"
    har_file.write_text(
        json.dumps(
            {
                "log": {
                    "creator": {"name": "Playwright"},
                    "entries": [
                        {
                            "request": {"method": "GET", "url": "https://erp.example.test/orders/ORD-7"},
                            "response": {"status": 200, "content": {"text": '{"status":"open","amount":400}'}},
                        },
                        {
                            "request": {
                                "method": "PATCH",
                                "url": "https://erp.example.test/orders/ORD-7",
                                "postData": {"text": '{"status":"approved"}'},
                            },
                            "response": {"status": 200, "content": {"text": '{"ok":true}'}},
                        },
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    har_eps = load_traces(har_file)
    assert len(har_eps) == 1
    assert har_eps[0].source_protocol == "playwright"
    har_twin, har_ipt = compile_episode_to_twin(har_eps[0])
    assert har_ipt is not None and har_ipt.certified is True

    # 3. Real .xlsx disk roundtrip without cached values
    calc = WorkbookCalculator({"Close": {"A1": 250.0, "A2": 750.0, "A3": "=SUM(A1:A2)"}})
    xlsx_path = calc.to_xlsx(tmp_path / "close.xlsx")
    reloaded = WorkbookCalculator.from_xlsx(xlsx_path)
    assert reloaded.evaluate_cell("Close", "A3") == 1000.0

    # 4. Deployable Squeeze Bundle export (SKILL.md + TRL/PEFT trainer + CADD JSONL + ACI router config)
    eps = build_demo_episodes()
    summary = audit_corpus(eps)
    twins = [compile_episode_to_twin(e)[0] for e in eps[1:]]
    sqz = run_four_rung_squeeze(summary, twins)
    bundle_dir = tmp_path / "prod_bundle"
    manifest = export_squeeze_bundle(sqz, bundle_dir)
    assert Path(manifest["cadd_dataset"]).is_file()
    assert Path(manifest["trl_trainer"]).is_file()
    assert Path(manifest["router_config"]).is_file()
    assert len(list(Path(manifest["skills_dir"]).glob("*.md"))) == len(twins)

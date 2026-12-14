# Security Policy & NSA 2026 Compliance Baseline

Habit is engineered for regulated enterprise and national-security-adjacent agent deployments. Every runtime, cryptographic, and protocol boundary aligns with the three current U.S. National Security Agency (NSA) Artificial Intelligence Security Center (AISC) and CNSA 2.0 directives:

## 1. NSA CNSA 2.0 Cryptographic & Post-Quantum Readiness (Jan 2027 Acquisition Gate)

- **SHA-384 Primary Commitments (FIPS 180-4):** Every `EpisodeReceipt` (`receipt_sha384`) and compiled `TwinSpec` (`integrity_sha384`) commits to CNSA 2.0 `SHA-384` digests alongside `SHA-256` interoperability digests, verified exclusively via constant-time `hmac.compare_digest`.
- **Crypto-Agile Attestation & 256-Bit ECC Exit:** `habit.security.sign_cnsa2_attestation` and `verify_cnsa2_attestation` support `HMAC-SHA384`, `HMAC-SHA512`, and pluggable NIST FIPS 204 `ML-DSA-87` / `ML-DSA-65` (plus CNSA-transitional `ES384` / `PS384` KMS callbacks) while **failing closed** on `alg: none`, `HS256`, `RS256`, `ES256` (`P-256`), and `Ed25519`.
- **OpenSSL 3.5+ Hybrid Post-Quantum TLS (`X25519MLKEM768`):** The official `Dockerfile` pins `python:3.12-slim-trixie` (Debian Trixie, OpenSSL `3.5+`) so any Managed Cloud sync negotiates NIST FIPS 203 `X25519MLKEM768` hybrid key exchange rather than silently downgrading on OpenSSL `3.0.x`.

## 2. NSA AISC CSI: *Model Context Protocol (MCP) Security Design Considerations* (May 2026)

- **Workspace Root Confinement (`CWE-22`):** Both `habit mcp --workspace-root <dir>` and `ForkableTwinEnv` virtual filesystem reads enforce canonical `Path.resolve().is_relative_to(root)` checks and null-byte rejection, blocking path traversal escapes.
- **Trojan-Source & Tool-Poisoning Sanitization:** `sanitize_untrusted_tool_text` strips Unicode bidirectional override characters (`CVE-2021-42574`), zero-width stealth tokens, and C0/C1 control characters from untrusted trace and tool payloads before returning MCP responses.
- **C-Level SQLite Authorizer Sandbox:** Every `ForkableTwinEnv` SQLite connection disables `enable_load_extension(False)` and attaches a C-level `sqlite3.Connection.set_authorizer` hook denying `SQLITE_ATTACH`, `SQLITE_DETACH`, writable `PRAGMA` calls, and `readfile`/`writefile` functions.
- **Bounded Frames & Hash-Chained SIEM Audit Trail:** `habit mcp` enforces a hard `4 MiB` JSON-RPC frame ceiling and supports `--audit-log <path.jsonl>`, emitting an append-only `SHA-384` hash-chained SIEM ledger verifiable via `HashChainedAuditLogger.verify_chain`.

## 3. NSA / CISA / Five Eyes: *Careful Adoption of Agentic AI Services* & *AI Data Security* (2026)

- **Airgapped `--network none` Twin Rollouts:** Compiled twins execute locally with zero outbound network sockets.
- **Training-Corpus Anti-Poisoning Gate:** `load_twin(..., verify_integrity=True)` verifies `integrity_sha384` prior to RL or `CADD` squeezing, aborting on tampered `.twin.json` artifacts.
- **Mandatory Escalation Before High-Risk Writes:** `ENV_UNSUPPORTED_TRANSITION` Epistemic OOD Fencing and `<0.2ms` `InlineProductionTripwire` guards intercept unapproved or ungrounded writes before external systems mutate.

## Reporting a Vulnerability

Email security findings privately to `founders@rtrvr.ai` with subject `[SECURITY] Habit`. We acknowledge reports within 24 hours.

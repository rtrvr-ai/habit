# Habit: Train Agents on Production Traces

**Offline Agent Sandboxes & 20x Lower Run Cost by [Retriever AI](https://rtrvr.ai/habit)**

Habit turns production AI agent traces and human-in-the-loop steering into PII-free, forkable sandboxes (`OpenEnv`), audits hidden token waste without an LLM judge, and cuts \$1.20+ frontier runs down to ~\$0.03 on a 9B model.

- **Product Overview:** https://rtrvr.ai/habit
- **PyPI Package:** `pip install rtrvr-habit` / `uvx rtrvr-habit` (exposes `habit` CLI & `import habit`)
- **Technical Guide (Train AI Agents on Logs):** https://rtrvr.ai/train-ai-agents
- **Coding-Agent Skill (`SKILL.md`):** https://rtrvr.ai/habit/skill.md
- **Peer-Reviewed Research Foundation:** [DeepWork (`arXiv:2612.08483`)](https://rtrvr.ai/deepwork)

## Quickstart (Zero Signup, Offline in 60 Seconds)

```bash
# 1. Run an instant end-to-end local demo (generates sample enterprise traces, audits, compiles twins, and runs 4-rung squeeze)
uvx rtrvr-habit demo --out-dir ./habit_demo

# 2. Audit your existing OTel, OpenAI/LangSmith, or MCP JSONL traces for hidden waste & false passes
uvx rtrvr-habit audit ./prod_traces.jsonl --html ./audit_report.html

# 3. Compile failed and human-steered runs into PII-free OpenEnv sandboxes
uvx rtrvr-habit compile ./prod_traces.jsonl --out ./twins/

# 4. Install locally to run zero-LLM-judge pytest gates and 4-rung squeeze bundles
uv pip install rtrvr-habit
pytest --twins ./twins/ --pass-k 4
habit squeeze ./prod_traces.jsonl --twins ./twins/ --out ./squeeze_bundle/
```

## Supported Trace & Artifact Formats Out of the Box

- **OpenAI, LiteLLM, and Anthropic Messages API:** Full support for `<think>` tags, Anthropic `thinking` blocks, `tool_calls`, and `tool_use` / `tool_result` arrays.
- **OpenTelemetry GenAI Spans & LangSmith Run Trees:** Auto-groups `gen_ai.*` spans and nested `child_runs` (`llm` + `tool`).
- **Model Context Protocol (MCP) & Playwright W3C `.har` Captures:** Lowers bidirectional JSON-RPC transcripts and browser HTTP `GET`/`POST`/`PATCH`/`DELETE` recordings directly into relational twins.
- **Native `.xlsx` Workbooks:** Loads and evaluates raw spreadsheet formulas on disk (`WorkbookCalculator.from_xlsx`) without trusting stale cached values.

## Six Core Mechanisms

1. **Zero-Judge 5-Metric Behavioral Auditor + `O(1)` LTL Stream Monitors:** Quantifies Truncation Tax, Zero-Gain Loop Burn, Causal Read-Before-Write Provenance, Neighbor-Row Blast Radius, LTL temporal ordering breaches, and `Cost per Strict Pass^k`.
2. **Zero-Raw-Leaf Constraint-Preserving De-Identification:** Replaces every email, phone, SSN, secret, free-text memo, and raw customer dollar figure locally while preserving exact linear accounting equalities (`subtotal + tax == total`) and spreadsheet formulas.
3. **3-Tier Hybrid SQLite/AST Twins + Epistemic OOD Fencing:** Compiles logs into real SQLite tables, a virtual filesystem, and live `WorkbookCalculator` Excel AST recalculation, returning `ENV_UNSUPPORTED_TRANSITION` on unobserved mutations so RL policies never exploit hallucinated world-model rewards.
4. **Goal-Equivalence Bisimulation + 8-Family `IPT` Shortcut Hardener:** Every compiled verifier must reject 100% of eight adversarial cheat probes (row deletion, zero-read blind guesses, neighbor broadcast writes, disguised Excel tautologies like `=IF(SUM(...)>-1E99, c, c)`, LTL precedence bypasses, and Isomorphic Value Perturbations).
5. **`CADD` (`O(log T)` CoW Binary-Search Distillation) + Sleep-Phase Consolidation:** Isolates exact causal error pivots via copy-on-write forks without requiring closed-teacher token logprobs, pairs anchor-state `GiGPO` + conservative `GSPO`/`O-LoRA`, and compresses verbose skill prompts into rank-16 weights.
6. **Inline `<0.2ms` Runtime Tripwires + Non-Exchangeable Online `ACI` Router:** Hot-swaps mid-trajectory to a frontier teacher before external writes commit whenever an inline invariant trips, maintaining distribution-free risk bounds under real-world portal drift.

## NSA 2026 Security & CNSA 2.0 Post-Quantum Baseline

See [SECURITY.md](SECURITY.md) for the full control matrix:
- **NSA CNSA 2.0 (Jan 2027 Gate):** Dual `SHA-384` + `SHA-256` episode receipts and training-twin anti-poisoning commitments, constant-time `hmac.compare_digest` verification, `HMAC-SHA384` and pluggable NIST FIPS 204 `ML-DSA-87` attestation envelopes (failing closed on `ES256`, `Ed25519`, `RS256`, and `alg: none`), and a Debian Trixie `Dockerfile` (`OpenSSL 3.5+` with hybrid `X25519MLKEM768`).
- **NSA AISC MCP Security Design Considerations (May 2026):** Strict `--workspace-root` `CWE-22` path confinement, `4 MiB` JSON-RPC frame cap, Trojan-Source Unicode bidi and zero-width sanitization, C-level SQLite `set_authorizer` blocking `ATTACH` and `load_extension`, and an append-only `SHA-384` hash-chained SIEM audit log.
- **Airgapped Execution:** Compiled twins execute offline under `--network none --read-only --cap-drop=ALL`.

# Habit: Train Agents on Production Traces

**Offline Agent Sandboxes, 5-Segment Gated Verifiers & 20x Lower Run Cost by [Retriever AI](https://rtrvr.ai/habit)**

Habit turns production AI agent traces and human-in-the-loop steering into PII-free, forkable sandboxes (`OpenEnv` / `Harbor` / Hugging Face `TRL`), grades runs across the full 5-segment verifier spectrum with sealed anti-cheat vaults, queries failure clusters in SQLite, and cuts \$1.20+ frontier runs down to ~\$0.03 on a 9B model.

- **Product Overview:** https://rtrvr.ai/habit
- **PyPI Package:** `pip install rtrvr-habit` / `uvx rtrvr-habit` (exposes `habit` CLI & `import habit`)
- **Technical Guide (Train AI Agents on Logs):** https://rtrvr.ai/train-ai-agents
- **Launch Post:** https://rtrvr.ai/blog/why-we-built-habit
- **Coding-Agent Skill (`SKILL.md`):** https://rtrvr.ai/habit/skill.md
- **Peer-Reviewed Research Foundation:** [DeepWork (`arXiv:2612.08483`)](https://rtrvr.ai/deepwork)

## Quickstart (Zero Signup, Offline in 60 Seconds)

```bash
# 1. Run an instant end-to-end local demo (traces -> SQLite audit -> sealed twins -> 4-rung squeeze)
uvx rtrvr-habit demo --out-dir ./habit_demo

# 2. Audit ATIF, OTel, OpenAI/Anthropic, LangSmith, MCP, or HAR traces & index into SQLite
uvx rtrvr-habit audit ./prod_traces.jsonl --html ./audit_report.html --sqlite ./audit.sqlite
uvx rtrvr-habit query ./audit.sqlite "SELECT failure_bucket, COUNT(*) AS runs, SUM(total_cost_usd) AS spend FROM episodes GROUP BY 1"

# 3. Compile failed and human-steered runs into sealed agent + verifier-vault OpenEnv twins
uvx rtrvr-habit compile ./prod_traces.jsonl --out ./twins/ --sealed
uvx rtrvr-habit export-harbor ./twins/ --out ./harbor_tasks/

# 4. Profile twin learnability (unlock dead 0/4 tasks via CADD CoW binary search) & run pytest / squeeze
uv pip install rtrvr-habit
habit calibrate ./twins/ --traces ./prod_traces.jsonl --k 4
pytest --twins ./twins/ --pass-k 4
habit squeeze ./prod_traces.jsonl --twins ./twins/ --out ./squeeze_bundle/
```

## Developer Plug-In Ergonomics (`v0.2.0`)

```python
from habit import HabitTRLEnv, SpectrumCheckSpec, register_verifier, trl_reward_func

# 1-line custom verifier plugin on any of the 5 verifier segments
@register_verifier("valid_po_code")
def check_po(actual, expected, context) -> float:
    return 1.0 if str(actual).startswith(str(expected)) else 0.0

# Drop-in Hugging Face TRL GRPOTrainer(environment_factory=...) integration
env_factory = HabitTRLEnv.factory("./twins/")
```

Black-box CLI agents (Claude Code, Codex CLI, OpenCode, browser agents) can also stream trajectories without code changes through the keyless Model-Gateway capture proxy:

```bash
habit proxy --port 8787 --max-trial-spend 2.00 --out ./gateway_traces.jsonl
```

## Full 5-Segment Gated Verifier Spectrum (`R = G_hard * S_spectrum`)

Every soft metric is multiplicatively gated behind hard trajectory and side-effect safety (`G_hard in {0, 1}`: zero neighbor-row collateral, causal read-before-write provenance, `O(1)` LTL ordering, and epistemic OOD boundary checks), with an anti-farming score floor (`ClipFloor`) that zeroes out low-effort stubs:

1. **Exact Match (`exact_match`):** Strict scalar/JSON equality, Unicode canonical text, currency-to-cents (`"$1,299.50" == 1299.5`), ISO dates, and unordered entity sets.
2. **Distance (`distance`):** Myers C-level bit-parallel Levenshtein (`1 - CER`) in `O(min(N, M))` bits, exponential numeric/solver-gap decay, Jaccard, token-F1, `NDCG@k`, Spearman rank, and Haversine geodesic decay.
3. **Programmatic (`programmatic`):** JSON Schema validation, read-only SQLite invariants, AST-whitelisted Python predicates (zero `eval()` RCE), and live Excel formula AST verification (`WorkbookCalculator`).
4. **Similarity (`similarity`):** Space-efficient 2-row `ROUGE-L`, word + char-3gram TF-IDF cosine (plus pluggable dense embeddings), HTML/DOM & JSON structural tree Dice similarity, and visual bounding-box layout IoU.
5. **Atomic Rubric (`atomic_rubric`):** Decomposed boolean criteria, negation-aware offline checks or pluggable judge hooks, forbidden-contradiction kill-switches, prompt-injection shields, and automatic judge short-circuiting whenever `G_hard == 0` (`0` judge tokens wasted on unsafe trajectories).

## Core Architecture & Anti-Cheat Guarantees

- **Physical Agent vs. Verifier Sealed Separation:** `TwinSpec.split_sealed()` separates `PublicTwinTask` (initial state, tools, instruction) from `SealedVerifierVault` (expected rows, spectrum checks, reference solutions). `AgentTwinHandle` and `HabitTRLEnv` (`__slots__ = ("__weakref__",)`) keep zero grading targets in `vars(env)` and enforce the single-graded-submit rule.
- **10-Family Anti-Cheat & `IPT` Certification:** Every compiled twin is probed against 10 adversarial shortcut families: early no-op submit, row deletion, zero-read blind guess, neighbor broadcast write, disguised Excel tautology, LTL precedence bypass, Isomorphic Value Perturbation stale replay, epistemic OOD transition taint, partial-credit farming, and rubric prompt-injection + VFS grader-path traversal.
- **Universal Trace & Harbor Compatibility:** Ingests Harbor `ATIF` (`ATIF-v1.4..v1.8`, preserving `reasoning_content` and nested `subagent_trajectories`), OpenTelemetry/OTLP `resourceSpans`, OpenAI/Anthropic Messages, LangSmith run trees, MCP JSON-RPC transcripts, and Playwright W3C `.har` captures in `O(1)` streaming memory (`iter_traces`), and exports spec-compliant separate-sandbox Harbor task packages (`habit export-harbor`).
- **Trial Validity & `<0.1ms` Eval-Awareness Screening:** Separates transient infrastructure failures (`HTTP 429`/`502`/`503`/timeout/OOM) from agent reasoning failures so `Pass^k` denominators and negative RL pairs stay clean, while screening thoughts and tool arguments for grader-file probing (`/tests/`, `reward.txt`, `sealed_verifier`).
- **Pre-Training Learnability Profiler (`habit calibrate`) + `O(log T)` `CADD`:** Partitions twins into `mastered` (`k/k`, skip wasted RL rollouts), `grpo_learnable` (`1..k-1`, direct `GiGPO`/`GSPO`), and `dead_zero_variance` (`0/k`, unlocked via copy-on-write binary-search causal pivot extraction).

## NSA 2026 Security & CNSA 2.0 Post-Quantum Baseline

See [SECURITY.md](SECURITY.md) for the full control matrix:
- **NSA CNSA 2.0 (Jan 2027 Gate):** Dual `SHA-384` + `SHA-256` episode receipts and sealed-vault commitments, constant-time `hmac.compare_digest` verification, `HMAC-SHA384` and pluggable NIST FIPS 204 `ML-DSA-87` attestation envelopes, and a Debian Trixie `Dockerfile` (`OpenSSL 3.5+` with hybrid `X25519MLKEM768`).
- **NSA AISC MCP Security Design Considerations (May 2026):** Strict `--workspace-root` `CWE-22` path confinement, `4 MiB` JSON-RPC frame cap, Trojan-Source Unicode bidi and zero-width sanitization, C-level SQLite `set_authorizer` blocking `ATTACH` and `load_extension`, and an append-only `SHA-384` hash-chained SIEM audit log.

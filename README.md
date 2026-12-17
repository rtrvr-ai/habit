# Habit: Train Agents on Production Traces

**Offline Agent Sandboxes, Model x Harness Arena & 5-Segment Gated Verifiers by [Retriever AI](https://rtrvr.ai/habit)**

Habit turns local coding/MCP sessions, production AI agent traces, and human-in-the-loop steering into de-identified, forkable sandboxes (`OpenEnv` / `Harbor` / Hugging Face `TRL` / zero-history `git archive`). Benchmark closed frontier models against local or cloud open-source models (`ollama/*`, `openrouter/*`, `vllm/*`) across harnesses, prune bloated `CLAUDE.md` and `AGENTS.md` context files empirically, grade runs across 5 verifier types behind sealed anti-cheat vaults, and train small open models to match 44x-larger frontier baselines at a fraction of the run cost (\$0.13 vs. \$2.92 across 12 browser tasks; 4x lower cost per completed task across 24 tasks).

- **Product Overview:** https://rtrvr.ai/habit
- **Habit Spatial (3D CAD & Physics RL Studio):** https://rtrvr.ai/habit/spatial
- **PyPI Package:** `pip install rtrvr-habit` / `uvx rtrvr-habit` (exposes `habit` CLI & `import habit`)
- **Technical Guide (Train AI Agents on Logs):** https://rtrvr.ai/train-ai-agents
- **Launch Post:** https://rtrvr.ai/blog/why-we-built-habit
- **Coding-Agent Skill (`SKILL.md`):** https://rtrvr.ai/habit/skill.md
- **Peer-Reviewed Research Foundation:** [DeepWork (`arXiv:2612.08483`)](https://rtrvr.ai/deepwork)

## Habit Spatial: RL Environments That Train AI on 3D CAD & Real Physics (`v0.4.0`)

Code has SWE-bench to train AI, and **Habit Spatial** brings verified RL environments to **3D CAD and physical engineering**. Point at a 3D car or mechanical part and talk through changes while **GPT-6.3 Astra** watches and listens (`video_read`, `input_image` + `input_audio`, and live WebRTC transcription with vocal barge-in). Inside the verifier, 4 zone agents optimize the assembly together while a non-collapsing neural surrogate (**SADL**, `arXiv:2611.21596`, `0.02% -> 90.0%` 1-epoch encoder variance) and **Gibbs-Candès adaptive conformal router** (`92.6%` fast offload on whole-car aero) route uncertain designs to the exact physics solver and export ready-to-train **Harbor v1.4** RL environments, **Codex `SKILL.md`**, and watertight **ISO `.STEP`** CAD:

```bash
# Launch the interactive 3D Spatial & GPT-6.3 Astra studio locally (works offline or with OPENAI_API_KEY / Codex CLI)
uvx rtrvr-habit spatial

# Or run a headless coupled multi-zone campaign & export a sealed Harbor v1.4 RL package + ISO STEP solid
habit spatial --assembly cx5_aero_vehicle --export-harbor ./spatial_harbor_out
```

Includes three watertight 2-manifold 3D benchmarks (`cx5_aero_vehicle` whole-car aerodynamics `-14.3%` drag vs. `+21.5%` single-zone trap and `+138.4%` unguarded predictor hack, `axial_crash_can` `+39.4%` absorbed energy under `<= 82 kN` peak force with M8 flange lock, and `cantilever_actuator_bracket` `-15.0%` mass at safety factor `2.56 >= 2.4` under `1.16x` load overload), `6/6` `IPT-3D` anti-cheat probes, `SHA-384` receipts, and `.STEP` / `.GLB` / `.STL` / 4-view `.SVG` blueprint / Codex `SKILL.md` / Harbor v1.4 `.zip` exports. Across 4 paired REINFORCE training seeds on the exported vehicle RL task, valid passing 3D designs rise from **`4.5%` (`18/400`) to `98%` (`392/400`)** with zero access to reference parameters.

## Personal Session Discovery & Model x Harness Arena (`v0.3.0`)

Turn daily CLI and app failures or human steering across **Claude Code, Codex, Antigravity, Cursor, Gemini CLI, Goose, OpenCode, or any custom CLI path** into a private regression suite and benchmark closed frontier models alongside open-source models (`ollama/*`, `openrouter/*`, `vllm/*`) without needing to fine-tune weights:

```bash
# 1. Discover failed, looping, or human-steered local sessions offline & inspect resolved paths
uvx rtrvr-habit discover --max-files 60 --compile-out ./.habit/tasks

# Override any detected path or add any niche CLI (JSONL, JSON, SQLite, Markdown, ATIF, OTLP)
habit sources --set claude-code=/custom/logs --add "aider=.aider.chat.history.md:markdown"

# 2. Wire 3ms git pre-turn snapshot hooks & habit_save_feedback MCP tool into Claude Code, Cursor & Codex
habit connect

# 3. Benchmark Model x Harness matrix (frontier + local Ollama + cloud OSS) & export Release-Day SVG Scorecard
habit arena ./.habit/tasks \
  --harnesses habit-mcp,claude-code,codex,opencode \
  --models claude-sonnet-4-6,openrouter/deepseek/deepseek-v4,ollama/qwen4:35b \
  --custom-harness "my-cli=my-cli run --model {model} {prompt}:openai" \
  --svg ./scorecard.svg --theme obsidian

# Or run a 2-second zero-API-key Arena demo locally:
uvx rtrvr-habit arena --demo --out-dir ./habit_arena_demo

# 4. Empirically A/B test & prune dead token bloat from CLAUDE.md / AGENTS.md
habit optimize-rules ./CLAUDE.md --tasks ./.habit/tasks --out ./CLAUDE.optimized.md

# 5. Launch the local offline Habit Arena web workspace (127.0.0.1, Sources, Inbox, Matrix, Rules A/B & SVG Scorecard)
habit ui
```

## Production Trace Audit, Twins & 4-Rung Cost Squeeze

```bash
# 1. Run an instant end-to-end local demo (traces -> SQLite audit -> sealed twins -> 4-rung squeeze)
uvx rtrvr-habit demo --out-dir ./habit_demo

# 2. Audit ATIF, OTel, OpenAI/Anthropic, LangSmith, MCP, or HAR traces & index into SQLite
uvx rtrvr-habit audit ./prod_traces.jsonl --html ./audit_report.html --sqlite ./audit.sqlite
uvx rtrvr-habit query ./audit.sqlite "SELECT failure_bucket, COUNT(*) AS runs, SUM(total_cost_usd) AS spend FROM episodes GROUP BY 1"

# 3. Compile failed and human-steered runs into sealed agent + verifier-vault OpenEnv twins
uvx rtrvr-habit compile ./prod_traces.jsonl --out ./twins/ --sealed
uvx rtrvr-habit export-harbor ./twins/ --out ./harbor_tasks/

# 4. Profile twin learnability (recover dead 0/4 tasks via CADD CoW binary search) & run pytest / squeeze
uv pip install rtrvr-habit
habit calibrate ./twins/ --traces ./prod_traces.jsonl --k 4
pytest --twins ./twins/ --pass-k 4
habit squeeze ./prod_traces.jsonl --twins ./twins/ --out ./squeeze_bundle/
```

## Developer Plug-In Ergonomics (`v0.3.0`)

```python
from habit import HabitTRLEnv, register_harness, register_importer, register_verifier

# 1-line custom verifier, custom session importer, or custom Arena harness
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
- **Pre-Training Learnability Profiler (`habit calibrate`) + `O(log T)` `CADD`:** Partitions twins into `mastered` (`k/k`, skip wasted RL rollouts), `grpo_learnable` (`1..k-1`, direct `GiGPO`/`GSPO`), and `dead_zero_variance` (`0/k`, recovered via copy-on-write binary-search causal pivot extraction).
- **Dual-Mode Personal Arena & Bi-Directional `V4V` Calibration:** Compiles coding failures into zero-history orphan `git archive` sandboxes (blocking `git log` time-travel, untracked diff bypasses, and test deletion) and non-git MCP sessions into decision-point continuation twins, verifying both `V(Failed Baseline) == 0.0` and `V(Human Fix) == 1.0`, while `HabitModelGatewayProxy` provides a full 2-way cross-protocol bridge (`Anthropic /v1/messages <-> OpenAI /v1/chat/completions` for Ollama, OpenRouter, vLLM, and Claude) and enforces Ollama `num_ctx >= 32768`.
- **Localhost CSRF & DNS-Rebinding Hardened Workspace (`habit ui`):** Confined to `127.0.0.1` by default with strict `Host`, `Origin`, `Sec-Fetch-Site`, and `Content-Type: application/json` guards, `4 MiB` frame caps, `X-Frame-Options: DENY`, and XSS-escaped bootstrap/SVG rendering.

## NSA 2026 Security & CNSA 2.0 Post-Quantum Baseline

See [SECURITY.md](SECURITY.md) for the full control matrix:
- **NSA CNSA 2.0 (Jan 2027 Gate):** Dual `SHA-384` + `SHA-256` episode receipts and sealed-vault commitments, constant-time `hmac.compare_digest` verification, `HMAC-SHA384` and pluggable NIST FIPS 204 `ML-DSA-87` attestation envelopes, and a Debian Trixie `Dockerfile` (`OpenSSL 3.5+` with hybrid `X25519MLKEM768`).
- **NSA AISC MCP Security Design Considerations (May 2026):** Strict `--workspace-root` `CWE-22` path confinement, `4 MiB` JSON-RPC frame cap, Trojan-Source Unicode bidi and zero-width sanitization, C-level SQLite `set_authorizer` blocking `ATTACH` and `load_extension`, and an append-only `SHA-384` hash-chained SIEM audit log.

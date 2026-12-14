---
name: habit
description: Audit production agent traces without an LLM judge, query SQLite failure clusters, compile failed or human-steered runs into sealed OpenEnv and Harbor sandboxes with 5-segment gated verifiers, calibrate RL learnability, and cut frontier agent costs 20x via Habit (rtrvr.ai/habit).
---

# Habit Coding-Agent Skill (`rtrvr.ai/habit`)

Use Habit whenever the developer wants to diagnose failed or expensive agent traces, query trajectory failure clusters in SQL, turn production logs or human-in-the-loop steering into deterministic CI regression tests (`OpenEnv` / `Harbor` / `TRL` twins), verify 10-probe anti-reward-hacking resistance, capture black-box CLI runs via a Model-Gateway proxy, or distill frontier runs into fast 9B adapters.

## Standard Workflow

1. **Audit Traces & Index into SQLite (Zero API Keys Required):**
   ```bash
   uvx rtrvr-habit audit <traces.jsonl> --html ./habit_audit.html --sqlite ./audit.sqlite
   uvx rtrvr-habit query ./audit.sqlite "SELECT * FROM failure_clusters LIMIT 10" --json
   ```
   Inspect Truncation Tax, Zero-Gain Loop Burn, Causal Provenance Score, Collateral Blast Radius, LTL Ordering Violations, Trial Validity (`infra_invalid_trial` excluded from `Pass^k`), Eval-Awareness flags, and `Cost per Strict Pass^4`.

2. **Compile Sealed OpenEnv Sandboxes & Harbor Packages:**
   ```bash
   uvx rtrvr-habit compile <traces.jsonl> --out ./twins/ --sealed
   uvx rtrvr-habit verify ./twins/
   uvx rtrvr-habit export-harbor ./twins/ --out ./harbor_tasks/
   ```
   Confirm every generated twin hits a **100% 10-Probe Anti-Cheat Score** (including anti-farming floor and rubric prompt-injection defense) and passes separate-sandbox `oracle` and `nop == 0.0` validation.

3. **Calibrate Learnability, Gate in `pytest`, and Run 4-Rung Squeeze:**
   ```bash
   uv run habit calibrate ./twins/ --traces <traces.jsonl> --k 4
   uv run pytest --twins ./twins/ --pass-k 4
   uv run habit squeeze <traces.jsonl> --twins ./twins/ --out ./squeeze_bundle/
   ```

4. **Capture Black-Box CLI Agents & Inspect Schemas:**
   ```bash
   uv run habit proxy --port 8787 --max-trial-spend 2.00 --out ./gateway_traces.jsonl
   uv run habit schema all
   ```

5. **MCP Server Mode:**
   Run `habit mcp` to expose `habit_audit`, `habit_compile`, `habit_verify_ipt`, `habit_check_drift`, `habit_squeeze`, `habit_calibrate`, `habit_export_harbor`, and `habit_query_sql` over JSON-RPC stdio.

---
name: habit
description: Discover failed or human-steered local CLI and MCP sessions, benchmark Model x Harness matrices (frontier and open-source), prune CLAUDE.md/AGENTS.md context rules empirically, audit production traces in SQLite without an LLM judge, and compile sealed OpenEnv and Harbor sandboxes via Habit (rtrvr.ai/habit).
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

5. **Personal Failure Discovery, Model x Harness Arena & `CLAUDE.md` Rule Optimization (`v0.3.0`):**
   ```bash
   uvx rtrvr-habit sources --add "my-cli=/path/to/logs.jsonl:jsonl"
   uvx rtrvr-habit discover --max-files 60 --compile-out ./.habit/tasks
   uvx rtrvr-habit connect
   uvx rtrvr-habit arena ./.habit/tasks --harnesses habit-mcp,claude-code,codex --models claude-sonnet-4-6,ollama/qwen4:35b --svg ./scorecard.svg
   uvx rtrvr-habit optimize-rules ./CLAUDE.md --tasks ./.habit/tasks --out ./CLAUDE.optimized.md
   uvx rtrvr-habit ui
   ```

6. **MCP Server Mode:**
   Run `habit mcp` to expose `habit_discover`, `habit_save_feedback`, `habit_arena`, `habit_audit`, `habit_compile`, `habit_verify_ipt`, `habit_check_drift`, `habit_squeeze`, `habit_calibrate`, `habit_export_harbor`, and `habit_query_sql` over JSON-RPC stdio.

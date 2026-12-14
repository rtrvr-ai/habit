---
name: habit
description: Audit production agent traces without an LLM judge, compile failed or human-steered runs into PII-free OpenEnv sandboxes, run pytest --twins regression checks, detect live portal drift, and cut frontier agent costs 20x via Habit (rtrvr.ai/habit).
---

# Habit Coding-Agent Skill (`rtrvr.ai/habit`)

Use Habit whenever the developer wants to diagnose failed or expensive agent traces, turn production logs or human-in-the-loop steering into deterministic CI regression tests (`OpenEnv` twins), verify anti-reward-hacking resistance, or distill frontier runs into smaller fast models.

## Standard Workflow

1. **Audit Traces First (Zero API Keys Required):**
   ```bash
   uvx rtrvr-habit audit <traces.jsonl> --html ./habit_audit.html
   ```
   Inspect the five non-LLM metrics: Truncation Tax, Zero-Gain Loop Burn, Causal Provenance Score, Collateral Blast Radius, LTL Ordering Violations, and `Cost per Strict Pass^4`.

2. **Compile Failed & Human-Steered Runs into Verified Sandboxes:**
   ```bash
   uvx rtrvr-habit compile <traces.jsonl> --out ./twins/
   uvx rtrvr-habit verify ./twins/
   ```
   Confirm every generated `*.twin.json` hits a **100% IPT Verifier Mutation Score** across all 8 cheat families.

3. **Gate Harness & Prompt Fixes in `pytest`:**
   ```bash
   uv run pytest --twins ./twins/ --pass-k 4
   ```

4. **Run the 4-Rung Continual Cost-Squeeze Pipeline:**
   ```bash
   uv run habit squeeze <traces.jsonl> --twins ./twins/ --out ./squeeze_report.json
   ```

5. **MCP Server Mode:**
   Run `habit mcp` to expose `habit_audit`, `habit_compile`, `habit_verify_ipt`, `habit_check_drift`, and `habit_squeeze` over JSON-RPC stdio.

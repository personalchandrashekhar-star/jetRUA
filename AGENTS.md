# Agent Integration Guide (`AGENTS.md`)

**jetRUA** is built for ultra-low tool-call efficiency: coding agents (`Claude Code`, `Codex`, `Cursor`) don't waste 30 round-trips nudging joints—one call to `jetrua_run_task` (paired with `jetrua_observe` & `jetrua_dryrun_12ms`) executes full `50 Hz` CPU manipulation (`robo.*` Python policies + open-vocabulary `box_2d` DAGs) out of the box with `0 MB` GPU VRAM and no depth sensor.

## 1-Line MCP Registration
```bash
claude mcp add jetrua -- jetrua mcp   # Claude Code
codex mcp add jetrua -- jetrua mcp    # OpenAI Codex CLI
```

## Tools Exposed by `jetrua mcp`
1. `jetrua_info` — check active LLM provider, memory (`< 1 GB`), and available robots.
2. `jetrua_connect_llm` — configure Anthropic / OpenAI / OpenRouter / Gemini / LAN Ollama / `agy` from a single pasted key or URL.
3. `jetrua_load_robot` — inspect DoFs, TCP site, and wrist/top cameras for `rebot`, `so101`, or any `.xml` / `.urdf` / `.usd` robot.
4. `jetrua_observe` — capture RGB camera detections & OBBs across `so101`, `rebot`, or custom `.usd`/`.urdf`/`.xml` scenes.
5. `jetrua_dryrun_12ms` — run a `d_sandbox` `mj_step` contact/IK dry-run (`reachable`, `safe_above_table`, `collision`, `ik_err_mm`, `safe`, `wall_ms`, `max_disturb_m`).
6. `jetrua_run_task` — execute Turn-0 Python/JSON plan + `d_sandbox` dry-run + `50 Hz` joint & jaw-stall controller across `so101`, `rebot`, or custom `.usd`/`.urdf`/`.xml`.

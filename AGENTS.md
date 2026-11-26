# Agent Integration Guide (`AGENTS.md`)

**jetRUA** gives coding agents (`Claude Code`, `Codex`, `Cursor`, `Antigravity`) sub-20s physical manipulation control without depth sensors or heavy GPU checkpoints.

## 1-Line MCP Registration
```bash
claude mcp add jetrua -- jetrua mcp   # Claude Code
codex mcp add jetrua -- jetrua mcp    # OpenAI Codex CLI
agy mcp add jetrua -- jetrua mcp      # Antigravity CLI
```

## Tools Exposed by `jetrua mcp`
1. `jetrua_info` — check active LLM provider, memory (`< 1 GB`), and available robots.
2. `jetrua_connect_llm` — configure Anthropic / OpenAI / OpenRouter / Gemini / Ollama / Gemini Ultra from a single pasted key or URL.
3. `jetrua_load_robot` — inspect DoFs, TCP site, and wrist/top cameras for `bimanual_yam`, `so101`, or any `.xml` / `.urdf` / `.usd` robot.
4. `jetrua_run_task` — execute Turn-0 DAG + 12 ms `d_sandbox` dry-run + 50 Hz visual servo with persistent `priors.json` healing.

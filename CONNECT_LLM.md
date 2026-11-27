# 1-Paste LLM Setup

**jetRUA** works with **every major cloud and local VLM** from a single pasted API key or endpoint URL — zero config boilerplate.

## Option A — One CLI Command
```bash
jetrua auth "<PASTE_ANY_KEY_OR_URL>"
```

## Option B — In the Interactive Studio
Click **`Connect LLM — 1 Paste`** in the top bar, paste your key or URL, and click **`Save`**.

## Auto-Detection Table
| Input Prefix / Keyword | Provider | Default Model | API Billing |
| :--- | :--- | :--- | :--- |
| `sk-ant-...` | Anthropic Messages | `claude-sonnet-4-5` | Token API |
| `sk-or-...` | OpenRouter | `google/gemini-2.5-flash` | Token API |
| `sk-...` | OpenAI | `gpt-4.1` | Token API |
| `AIza...` | Google Gemini REST | `gemini-2.5-flash` | Token API |
| `ollama` / `moondream` / `molmo` / `<OPENAI_BASE_URL>` | Local Ollama / vLLM (`< 8 GB` VRAM) | `qwen2.5-vl:3b` (`~2.4 GB` VRAM) | Free (local) |
| `ultra` | Google Gemini CLI | `gemini-2.5-flash` | Plan auth |

- **Local `< 8 GB` VLMs:** Paste `"ollama"` for `qwen2.5-vl:3b` (`~2.4 GB` VRAM), or paste `"moondream"` / `"molmo"` directly to target `http://localhost:11434/v1/chat/completions` with that local model name.

All keys are saved with `0600` permissions in `.env` (gitignored).

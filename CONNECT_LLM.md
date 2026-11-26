# 1-Paste LLM Setup

**jetRUA** works with **every major cloud and local VLM** from a single pasted API key or endpoint URL — zero config boilerplate.

## Option A — One CLI Command
```bash
jetrua auth "<PASTE_ANY_KEY_OR_URL>"
```

## Option B — In the Browser Studio (`http://127.0.0.1:8080`)
Click **`Connect LLM — 1 Paste`** in the top bar, paste your key or URL, and click **`Save`**.

## Auto-Detection Table
| Input Prefix / Keyword | Provider | Default Model | API Billing |
| :--- | :--- | :--- | :--- |
| `sk-ant-...` | Anthropic Messages | `claude-sonnet-4-5` | Token API |
| `sk-or-...` | OpenRouter | `google/gemini-2.5-flash` | Token API |
| `sk-...` | OpenAI | `gpt-4.1` | Token API |
| `AIza...` | Google Gemini REST | `gemini-2.5-flash` | Token API |
| `http://localhost:11434/v1` / `ollama` | Local Ollama / vLLM | `qwen2.5-vl` | Free (local) |
| `ultra` / `agy` | Google Gemini Ultra (`agy`) | `gemini-4-neon-low` | `$0` on Ultra plan |

All keys are saved with `0600` permissions in `.env` (gitignored).

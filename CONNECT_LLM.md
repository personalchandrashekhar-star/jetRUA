# 1-Paste LLM Setup

**jetRUA** works out of the box with **every major cloud AI and small local Ollama models** from one pasted API key or endpoint URL—zero config files. Since each task takes **one AI call** (`1.15` on average with auto-retry), cloud runs cost fractions of a cent and small local models (`moondream`, `qwen2.5vl:3b`) run comfortably on everyday laptops.

## Configure via Studio App, CLI, or Python

Click **AI** in the top bar of the `jetrua` window and paste any API key or Ollama URL directly—or set it via CLI/Python:

```bash
jetrua auth "<PASTE_ANY_KEY_OR_URL>"
```

```python
import jetrua
jetrua.connect("<PASTE_ANY_KEY_OR_URL>")
```

## Auto-Detection Table
| Input Prefix / Keyword | Provider | Default Model | API Billing |
| :--- | :--- | :--- | :--- |
| `sk-ant-...` | Anthropic Messages | `claude-sonnet-4-5` | Token API |
| `sk-or-...` | OpenRouter | `google/gemini-2.5-flash` | Token API |
| `sk-...` | OpenAI | `gpt-4.1` | Token API |
| `AIza...` | Google Gemini REST | `gemini-2.5-flash` | Token API |
| `ollama` / `local` / `vllm` / `<HTTP_OR_HTTPS_URL>` | Local / LAN / Tailscale Ollama or vLLM (`< 8 GB` VRAM) | `qwen2.5:3b` (`~2.0 GB` VRAM) | Free (local / LAN) |
| `moondream` / `qwen-vl` | Ultra-light `2B–3B` local VLM + `384×384` WebP (`3.6×` smaller) | `moondream:latest` (`~1.4 GB`) / `qwen2.5vl:3b` | Free (local / LAN) |
| `ultra` | Local `agy` stream-json bridge (when `agy` CLI is installed) | `gemini-2.5-flash` | Plan auth |

Local `http://` endpoints work out of the box on `localhost`, RFC1918 LAN (`192.168.x.x`, `10.x.x.x`, `172.16-31.x.x`), Tailscale (`100.64.0.0/10`, `*.ts.net`), `host.docker.internal`, and `*.local`; public remote hosts require `https://`. Cloud API keys (`sk-ant-`, `sk-or-`, `sk-`, `AIza`) are pinned strictly to their canonical `https://` provider hosts and saved with `0600` permissions in `.env` (gitignored).

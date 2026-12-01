"""1-paste universal LLM connector & REST router (Anthropic, OpenAI, OpenRouter, Gemini, Ollama, Ultra)."""
from __future__ import annotations

import base64
import ipaddress
import json
import os
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"

PROVIDER_DEFAULTS: dict[str, tuple[str, str]] = {
    "anthropic": ("claude-sonnet-4-5", "https://api.anthropic.com/v1/messages"),
    "openrouter": ("google/gemini-2.5-flash", "https://openrouter.ai/api/v1/chat/completions"),
    "openai": ("gpt-4.1", "https://api.openai.com/v1/chat/completions"),
    "gemini": ("gemini-2.5-flash", "https://generativelanguage.googleapis.com/v1beta/models"),
    "local": ("qwen2.5:3b", "http://localhost:11434/v1/chat/completions"),
    "ultra": ("gemini-2.5-flash", "agy://stream-json"),
}

CANONICAL_HOSTS: dict[str, frozenset[str]] = {
    "anthropic": frozenset({"api.anthropic.com"}),
    "openrouter": frozenset({"openrouter.ai"}),
    "openai": frozenset({"api.openai.com"}),
    "gemini": frozenset({"generativelanguage.googleapis.com"}),
}
_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")


def _is_trusted_local_host(host: str) -> bool:
    """Allow http:// on loopback, RFC1918 LAN, Tailscale CGNAT (100.64/10), Docker, and mDNS/Tailnet names."""
    h = host.strip("[]").lower()
    if h in {"localhost", "host.docker.internal", "gateway.docker.internal"} or h.endswith(
        (".local", ".lan", ".internal", ".home.arpa", ".ts.net")
    ):
        return True
    try:
        ip = ipaddress.ip_address(h)
        return bool(ip.is_loopback or ip.is_private or ip.is_link_local or (ip.version == 4 and ip in _CGNAT_NET))
    except ValueError:
        return False


def validate_endpoint_url(provider: str, url: str) -> str:
    """Ensure API credentials never flow to untrusted or mismatched hosts."""
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    allowed = CANONICAL_HOSTS.get(provider)
    if provider in ("anthropic", "openrouter", "openai", "gemini"):
        if parsed.scheme != "https" or not allowed or host not in allowed:
            raise ValueError(f"Refusing to send {provider} credentials to non-canonical URL: {url}")
    elif provider == "local":
        if parsed.scheme not in ("http", "https") or not host:
            raise ValueError(f"Invalid local LLM endpoint URL: {url}")
        if parsed.scheme != "https" and not _is_trusted_local_host(host):
            raise ValueError(f"Public remote custom LLM endpoint must use https:// (got {url})")
    return url


def load_dotenv(path: Path = ENV_PATH) -> dict[str, str]:
    loaded: dict[str, str] = {}
    if not path.exists():
        return loaded
    for line in path.read_text(errors="ignore").splitlines():
        s = line.strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            os.environ.setdefault(k, v)
            loaded[k] = v
    return loaded


def detect_provider(paste: str) -> tuple[str, str, str]:
    """Infer (provider, api_key, base_url) from a single pasted key or URL."""
    s = paste.strip()
    low = s.lower()
    if low in ("ultra", "agy", "gemini-ultra", "gemini-cli"):
        return "ultra", "ultra", PROVIDER_DEFAULTS["ultra"][1]
    if low in ("ollama", "local", "vllm", "moondream", "moondream2", "qwen-vl", "qwen2.5vl", "qwen3-vl"):
        return "local", "ollama", PROVIDER_DEFAULTS["local"][1]
    if s.startswith(("http://", "https://")):
        url = s.rstrip("/")
        if not url.endswith("/chat/completions"):
            url = f"{url}/v1/chat/completions" if not url.endswith("/v1") else f"{url}/chat/completions"
        return "local", "local", url
    if s.startswith("sk-ant-"):
        return "anthropic", s, PROVIDER_DEFAULTS["anthropic"][1]
    if s.startswith("sk-or-"):
        return "openrouter", s, PROVIDER_DEFAULTS["openrouter"][1]
    if s.startswith("AIza"):
        return "gemini", s, PROVIDER_DEFAULTS["gemini"][1]
    if s.startswith("sk-"):
        return "openai", s, PROVIDER_DEFAULTS["openai"][1]
    return "openai", s, PROVIDER_DEFAULTS["openai"][1]


def connect(paste: str, model: str | None = None, env_path: Path = ENV_PATH) -> dict[str, Any]:
    """Configure any LLM from ONE pasted key/URL and persist safely to gitignored .env."""
    prov, key, base_url = detect_provider(paste)
    low_p = paste.strip().lower()
    preset_mdl = "moondream:latest" if low_p.startswith("moondream") else ("qwen2.5vl:3b" if low_p in ("qwen-vl", "qwen2.5vl", "qwen3-vl") else None)
    mdl = model or preset_mdl or PROVIDER_DEFAULTS[prov][0]
    os.environ["JETRUA_PROVIDER"] = prov
    os.environ["JETRUA_MODEL"] = mdl
    os.environ["JETRUA_BASE_URL"] = base_url
    if prov == "gemini":
        os.environ["GEMINI_API_KEY"] = key
        os.environ["JETRUA_API_KEY"] = key
    elif prov == "ultra":
        os.environ.pop("GEMINI_API_KEY", None)
        os.environ.pop("JETRUA_API_KEY", None)
    else:
        os.environ.pop("GEMINI_API_KEY", None)
        os.environ["JETRUA_API_KEY"] = key
    os.environ["REFLEX_ROBOT_MODEL"] = mdl
    os.environ["REFLEX_VLM_MODE"] = "live"

    lines = [
        f"JETRUA_PROVIDER={prov}",
        f"JETRUA_MODEL={mdl}",
        f"JETRUA_BASE_URL={base_url}",
        f"JETRUA_API_KEY={key}",
        *(["GEMINI_API_KEY=" + key] if prov == "gemini" else []),
        "REFLEX_VLM_MODE=live",
    ]
    env_path.write_text("\n".join(lines) + "\n")
    try:
        os.chmod(env_path, 0o600)
    except Exception:
        pass
    masked = key if key in ("ultra", "local", "ollama") else (f"{key[:6]}...{key[-4:]}" if len(key) > 12 else "****")
    return {"ok": True, "provider": prov, "model": mdl, "base_url": base_url, "key_masked": masked}


def active_config() -> dict[str, Any]:
    load_dotenv()
    prov = os.environ.get("JETRUA_PROVIDER")
    if not prov:
        if os.environ.get("GEMINI_API_KEY"):
            prov = "gemini"
        elif os.environ.get("JETRUA_API_KEY"):
            prov = detect_provider(os.environ["JETRUA_API_KEY"])[0]
        else:
            prov = "ultra"
    mdl = os.environ.get("JETRUA_MODEL") or PROVIDER_DEFAULTS.get(prov, PROVIDER_DEFAULTS["ultra"])[0]
    key = os.environ.get("JETRUA_API_KEY") or os.environ.get("GEMINI_API_KEY") or ""
    base_url = os.environ.get("JETRUA_BASE_URL") or PROVIDER_DEFAULTS.get(prov, ("", ""))[1]
    return {"provider": prov, "model": mdl, "base_url": base_url, "configured": bool(key) or prov == "ultra"}


def call_configured_llm(
    system_prompt: str, user_prompt: str, jpg_bytes: bytes | None = None
) -> tuple[str, int, dict[str, Any]] | None:
    """Invoke active 1-paste REST provider (Anthropic / OpenAI / OpenRouter / Gemini / Ollama)."""
    cfg = active_config()
    prov, mdl, base_url = cfg["provider"], cfg["model"], cfg["base_url"]
    if prov == "ultra":
        return None
    b64 = base64.b64encode(jpg_bytes).decode() if jpg_bytes else ""
    mime = "image/webp" if (jpg_bytes and len(jpg_bytes) >= 12 and jpg_bytes[:4] == b"RIFF" and jpg_bytes[8:12] == b"WEBP") else "image/jpeg"

    if prov == "gemini":
        gem_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("JETRUA_API_KEY") or ""
        if not gem_key:
            return None
        validate_endpoint_url("gemini", "https://generativelanguage.googleapis.com/v1beta/models")
        parts: list[dict[str, Any]] = ([{"inline_data": {"mime_type": mime, "data": b64}}] if b64 else []) + [{"text": user_prompt}]
        body = json.dumps({
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"parts": parts}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 512, "responseMimeType": "application/json"},
        }).encode()
        req = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{urllib.parse.quote(mdl, safe='-._')}:generateContent",
            data=body,
            headers={"Content-Type": "application/json", "x-goog-api-key": gem_key},
        )
        with urllib.request.urlopen(req, timeout=12.0) as r:
            res = json.loads(r.read().decode())
        txt = res["candidates"][0]["content"]["parts"][0]["text"]
        tok = int(res.get("usageMetadata", {}).get("totalTokenCount", 0) or 0)
        return txt, tok, {"provider": prov, "model": mdl, "source": "gemini-api"}

    api_key = os.environ.get("JETRUA_API_KEY") or ""
    if not api_key:
        return None

    if prov == "anthropic":
        validate_endpoint_url("anthropic", "https://api.anthropic.com/v1/messages")
        content: list[dict[str, Any]] = (
            [{"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}}] if b64 else []
        ) + [{"type": "text", "text": user_prompt}]
        body = json.dumps({"model": mdl, "max_tokens": 512, "temperature": 0.0, "system": system_prompt,
                           "messages": [{"role": "user", "content": content}]}).encode()
        req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=body, headers={
            "Content-Type": "application/json", "x-api-key": api_key, "anthropic-version": "2023-06-01",
        })
        with urllib.request.urlopen(req, timeout=12.0) as r:
            res = json.loads(r.read().decode())
        txt = res["content"][0]["text"]
        u = res.get("usage", {})
        tok = int(u.get("input_tokens", 0)) + int(u.get("output_tokens", 0))
        return txt, tok, {"provider": prov, "model": mdl, "source": "anthropic-api"}

    msg_parts: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
    if b64:
        msg_parts.insert(0, {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
    body = json.dumps({
        "model": mdl, "temperature": 0.0, "max_tokens": 512,
        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": msg_parts}],
    }).encode()

    if prov == "openai":
        validate_endpoint_url("openai", "https://api.openai.com/v1/chat/completions")
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        )
    elif prov == "openrouter":
        validate_endpoint_url("openrouter", "https://openrouter.ai/api/v1/chat/completions")
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        )
    else:
        checked_url = validate_endpoint_url("local", base_url)
        headers = {"Content-Type": "application/json"}
        if api_key not in ("local", "ollama") and not api_key.startswith(("AIza", "sk-ant-", "sk-or-", "sk-")):
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(checked_url, data=body, headers=headers)

    with urllib.request.urlopen(req, timeout=15.0) as r:
        res = json.loads(r.read().decode())
    txt = res["choices"][0]["message"]["content"]
    u = res.get("usage") or {}
    tok = int(u.get("total_tokens") or (int(u.get("prompt_tokens", 0) or 0) + int(u.get("completion_tokens", 0) or 0)))
    return txt, tok, {"provider": prov, "model": mdl, "source": f"{prov}-api"}

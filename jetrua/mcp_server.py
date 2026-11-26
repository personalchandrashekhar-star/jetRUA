"""Minimal stdio JSON-RPC 2.0 MCP server exposing jetRUA to Claude Code, Codex, Cursor & AGY."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from jetrua.llm import active_config, connect
from jetrua.universal import Harness, from_robot
from reflex.sim_bench import TASKS, query_memory_mb

TOOLS = [
    {"name": "jetrua_info", "description": "Inspect jetRUA runtime, active 1-paste LLM, memory, and supported embodiments.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "jetrua_connect_llm", "description": "Configure Anthropic/OpenAI/Gemini/OpenRouter/Ollama/Ultra from ONE pasted key or URL.",
     "inputSchema": {"type": "object", "properties": {"key_or_url": {"type": "string"}, "model": {"type": "string"}}, "required": ["key_or_url"]}},
    {"name": "jetrua_load_robot", "description": "Load bimanual_yam, so101, or any .xml/.urdf/.usd robot articulation.",
     "inputSchema": {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]}},
    {"name": "jetrua_run_task", "description": "Execute a Turn-0 + 50Hz closed-loop manipulation task on SO-101, YAM, or custom USD/MJCF.",
     "inputSchema": {"type": "object", "properties": {"robot": {"type": "string"}, "instruction": {"type": "string"}, "seed": {"type": "integer"}}, "required": ["robot"]}},
]


def handle_rpc(req: dict[str, Any]) -> dict[str, Any] | None:
    mid, method, params = req.get("id"), req.get("method"), req.get("params") or {}
    if method == "notifications/initialized":
        return None
    if method == "initialize":
        res = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "jetrua", "version": "0.1.0"}}
    elif method == "tools/list":
        res = {"tools": TOOLS}
    elif method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        if name == "jetrua_info":
            ram, vram = query_memory_mb()
            payload: Any = {"llm": active_config(), "ram_mb": ram, "vram_mb": vram, "tasks": list(TASKS), "robots": ["bimanual_yam", "so101", "libero_10", "*.usd/*.urdf/*.xml"]}
        elif name == "jetrua_connect_llm":
            payload = connect(args["key_or_url"], model=args.get("model"))
        elif name == "jetrua_load_robot":
            info = from_robot(args["target"])
            payload = {"kind": info["kind"], "arm_joints": info["arm_joints"], "tcp_site": info["tcp_site"], "wrist_cam": info["wrist_cam"], "top_cam": info["top_cam"]}
            if "env" in info and hasattr(info["env"], "close"):
                info["env"].close()
        elif name == "jetrua_run_task":
            h = Harness.from_robot(args["robot"])
            r = h.run(args.get("instruction", "so101_pick_place"), seed=int(args.get("seed", 0)))
            payload = r.__dict__
            if isinstance(h.backend, dict) and "env" in h.backend and hasattr(h.backend["env"], "close"):
                h.backend["env"].close()
        else:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Unknown tool: {name}"}}
        res = {"content": [{"type": "text", "text": json.dumps(payload, indent=2)}]}
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Unknown method: {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": res}


def serve_stdio() -> int:
    for raw in sys.stdin:
        s = raw.strip()
        if not s:
            continue
        resp = handle_rpc(json.loads(s))
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(serve_stdio())

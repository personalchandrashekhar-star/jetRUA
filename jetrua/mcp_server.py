"""Minimal stdio JSON-RPC 2.0 MCP server exposing jetRUA to Claude Code, Codex & Cursor."""
from __future__ import annotations

import gc
import json
import sys
from typing import Any

import numpy as np

from jetrua.llm import active_config, connect
from jetrua.universal import Harness, _trim_ram, load_robot_spec
from reflex.eyes import Eyes
from reflex.sim_bench import SO101BenchEnv, TASKS, query_memory_mb
from reflex.spine import Spine

def _ann(ro: bool, destr: bool = False, idem: bool = True, ow: bool = False) -> dict[str, bool]:
    return {"readOnlyHint": ro, "destructiveHint": destr, "idempotentHint": idem, "openWorldHint": ow}


TOOLS = [
    {"name": "jetrua_info", "description": "Inspect jetRUA runtime, active 1-paste LLM, memory, and supported embodiments.",
     "annotations": _ann(True), "inputSchema": {"type": "object", "properties": {}}},
    {"name": "jetrua_connect_llm", "description": "Configure Anthropic/OpenAI/Gemini/OpenRouter/Ollama/Ultra from ONE pasted key or URL.",
     "annotations": _ann(False, destr=False, idem=True, ow=False),
     "inputSchema": {"type": "object", "properties": {"key_or_url": {"type": "string"}, "model": {"type": "string"}}, "required": ["key_or_url"]}},
    {"name": "jetrua_load_robot", "description": "Load bimanual_yam, so101, rebot, or any .xml/.urdf/.usd robot articulation.",
     "annotations": _ann(True), "inputSchema": {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]}},
    {"name": "jetrua_observe", "description": "Capture overhead/wrist cameras and oriented bounding boxes (OBBs) from SO-101.",
     "annotations": _ann(True, idem=False), "inputSchema": {"type": "object", "properties": {"task": {"type": "string"}, "seed": {"type": "integer"}}}},
    {"name": "jetrua_dryrun_12ms", "description": "Run dual-MjData d_sandbox IK + tabletop collision preflight check for [x,y,z].",
     "annotations": _ann(True), "inputSchema": {"type": "object", "properties": {"xyz": {"type": "array", "items": {"type": "number"}}, "yaw": {"type": "number"}}, "required": ["xyz"]}},
    {"name": "jetrua_run_task", "description": "Execute a Turn-0 + 50Hz closed-loop manipulation task on SO-101, reBot, YAM, or custom USD/MJCF.",
     "annotations": _ann(False, destr=True, idem=False, ow=True),
     "inputSchema": {"type": "object", "properties": {"robot": {"type": "string"}, "instruction": {"type": "string"}, "seed": {"type": "integer"}}, "required": ["robot"]}},
]


_STATE: dict[str, Any] = {}


def close_state() -> None:
    """Release any cached environments or harnesses held by the MCP server."""
    for key in list(_STATE):
        obj = _STATE.pop(key)
        if hasattr(obj, "close"):
            obj.close()
    _trim_ram()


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
            _trim_ram()
            ram, vram = query_memory_mb()
            payload: Any = {"llm": active_config(), "ram_mb": ram, "vram_mb": vram, "tasks": list(TASKS), "robots": ["bimanual_yam", "so101", "rebot", "*.usd/*.urdf/*.xml"]}
        elif name == "jetrua_connect_llm":
            payload = connect(args["key_or_url"], model=args.get("model"))
        elif name == "jetrua_load_robot":
            info = load_robot_spec(args["target"])
            payload = {"kind": info["kind"], "arm_joints": info["arm_joints"], "tcp_site": info["tcp_site"], "wrist_cam": info["wrist_cam"], "top_cam": info["top_cam"]}
            if "env" in info and hasattr(info["env"], "close"):
                info["env"].close()
        elif name == "jetrua_observe":
            env = SO101BenchEnv(args.get("task") if args.get("task") in TASKS else "so101_pick_place")
            try:
                obs = env.reset(seed=int(args.get("seed", 0)))
                obbs = Eyes(env.nominal_cameras()).extract_top_obbs(obs["top_rgb"])
                payload = {"obbs": obbs}
            finally:
                env.close()
                _trim_ram()
        elif name == "jetrua_dryrun_12ms":
            env = SO101BenchEnv("so101_pick_place")
            try:
                env.reset(seed=int(args.get("seed", 0)))
                sp = Spine(env)
                xyz, yaw = np.asarray(args["xyz"], dtype=np.float64), float(args.get("yaw", 0.0))
                q_hi, _ = sp.solve_ik(xyz + np.array([0.0, 0.0, 0.065]), yaw)
                q, err = sp.solve_ik(xyz, yaw)
                safe_table, col_reason = sp._preflight_detail(q, sp.jaw_lo)
                dr = sp.dryrun_waypoints([np.append(q_hi, sp.jaw_lo), np.append(q, sp.jaw_lo)])
                payload = {"reachable": bool(safe_table and dr["safe"] and err < 0.01), "safe_above_table": safe_table,
                           "collision": None if safe_table else col_reason, "ik_err_mm": round(err * 1000.0, 2),
                           "safe": dr["safe"], "wall_ms": dr["wall_ms"], "max_disturb_m": dr["max_disturb_m"]}
            finally:
                env.close()
                _trim_ram()
        elif name == "jetrua_run_task":
            h = Harness.from_robot(args["robot"])
            try:
                r = h.run(args.get("instruction", "so101_pick_place"), seed=int(args.get("seed", 0)))
                payload = r.__dict__
            finally:
                h.close()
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

"""jetRUA — Control simulated or USB robot arms in plain English from any laptop."""
from __future__ import annotations

import argparse
import sys

from jetrua.brain import Brain, is_noop_instruction, mock_neon_plan, parse_and_clamp_dag
from jetrua.dsl import RoboEscalate, RoboProxy, execute_policy_code, validate_policy_ast
from jetrua.eyes import Eyes
from jetrua.feetech import FeetechSO101
from jetrua.llm import active_config, connect
from jetrua.robots import (
    ASSETS_DIR,
    JOINTS,
    TASKS,
    EpisodeMetrics,
    Harness,
    LeRobotAdapter,
    RebotArena,
    RunResult,
    SO101BenchEnv,
    auto_calibrate_from_frames,
    build_so101_world,
    calibrate_top_camera,
    detect_gripper_motion_uv,
    explain_failure,
    from_lerobot,
    from_robot,
    load_camera_calibration,
    load_robot_spec,
    query_memory_mb,
)
from jetrua.spine import HOME_DEG, SO101_CFG, Spine, solve_ik_generic
from jetrua.viewer import probe_hardware_summary, run_viewer, start_viewer_server

__all__ = [
    "ASSETS_DIR",
    "Brain",
    "EpisodeMetrics",
    "Eyes",
    "FeetechSO101",
    "HOME_DEG",
    "Harness",
    "JOINTS",
    "LeRobotAdapter",
    "RebotArena",
    "RoboEscalate",
    "RoboProxy",
    "RunResult",
    "SO101BenchEnv",
    "SO101_CFG",
    "Spine",
    "TASKS",
    "active_config",
    "auto_calibrate_from_frames",
    "build_so101_world",
    "calibrate_top_camera",
    "connect",
    "detect_gripper_motion_uv",
    "execute_policy_code",
    "explain_failure",
    "from_lerobot",
    "from_robot",
    "is_noop_instruction",
    "load_camera_calibration",
    "load_robot_spec",
    "main",
    "mock_neon_plan",
    "parse_and_clamp_dag",
    "query_memory_mb",
    "run_viewer",
    "solve_ik_generic",
    "start_viewer_server",
    "validate_policy_ast",
]


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(prog="jetrua", description="Control simulated or USB robot arms in plain English from any laptop (no GPU needed).")
    sub = p.add_subparsers(dest="cmd")

    sub.add_parser("info", help="Print active LLM config and RAM/VRAM usage")

    ap_auth = sub.add_parser("auth", help="Save an API key or base URL to .env")
    ap_auth.add_argument("key_or_url", help="API key, Ollama/vLLM URL, or Ultra endpoint")
    ap_auth.add_argument("--model", default=None, help="Optional model name override")

    sub.add_parser("mcp", help="Run stdio JSON-RPC 2.0 MCP server")

    ap_view = sub.add_parser("view", aliases=["studio", "run"], help="Launch jetRUA Studio viewer")
    ap_view.add_argument("--robot", default="so101", help="so101, rebot, or path to .usd/.urdf/.xml")
    ap_view.add_argument("--port", type=int, default=8765)
    ap_view.add_argument("--no-browser", action="store_true")

    if not args or (args[0].startswith("-") and args[0] not in ("-h", "--help")):
        args = ["view", *args]
    ns = p.parse_args(args)
    if ns.cmd == "info":
        import json

        ram_mb, vram_mb = query_memory_mb()
        hw = probe_hardware_summary()
        print(json.dumps({"llm": active_config(), "ram_mb": ram_mb, "vram_mb": vram_mb, "robots": ["so101", "rebot", "*.usd/*.urdf/*.xml"], **hw}, indent=2))
        return 0
    if ns.cmd == "auth":
        import json

        print(json.dumps(connect(ns.key_or_url, model=ns.model), indent=2))
        return 0
    if ns.cmd == "mcp":
        from jetrua.mcp_server import serve_stdio

        return serve_stdio()
    return run_viewer(port=getattr(ns, "port", 8765), headless=bool(getattr(ns, "no_browser", False)), robot=getattr(ns, "robot", "so101"))

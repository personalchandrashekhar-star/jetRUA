"""reflex: 50 Hz Self-Calibrating Robot Manipulation Harness."""
from __future__ import annotations

import argparse
import json
import sys

from reflex.brain import Brain, parse_and_clamp_dag
from reflex.dsl import RoboEscalate, RoboProxy, execute_policy_code, validate_policy_ast
from reflex.eyes import Eyes
from reflex.sim_bench import EpisodeMetrics, SO101BenchEnv, TASKS
from reflex.spine import SO101_CFG, Spine

__all__ = [
    "Brain", "EpisodeMetrics", "Eyes", "RoboEscalate", "RoboProxy",
    "SO101BenchEnv", "SO101_CFG", "Spine", "TASKS",
    "execute_policy_code", "main", "parse_and_clamp_dag", "validate_policy_ast",
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="jetrua", description="jetRUA: 1-Call Turn-0 Robot Harness for Any LLM")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("info", help="Print installed embodiments, reBot/USD & active 1-paste LLM")
    a_cmd = sub.add_parser("auth", help="Configure any LLM from 1 pasted API key or URL")
    a_cmd.add_argument("paste"); a_cmd.add_argument("--model", default=None)
    sub.add_parser("mcp", help="Run stdio MCP server for Claude Code, Codex & Cursor")
    b = sub.add_parser("bench", help="Run 0-token Tier 0 80-ep DR benchmark"); b.add_argument("--n", type=int, default=20)
    e = sub.add_parser("eval", help="Run Ep 1 -> Ep 5 compounding Tier 2 eval"); e.add_argument("--dump-packets", action="store_true")
    for name in ("view", "studio", "run"):
        v = sub.add_parser(name, help="Launch native Rerun-style jetRUA Viewer (port-agnostic)")
        v.add_argument("--host", default="127.0.0.1")
        v.add_argument("--port", type=int, default=0)
        v.add_argument("--headless", action="store_true")
        v.add_argument("--robot", default="so101", help="Robot name (so101, rebot, bimanual_yam) or path to .urdf/.usd/.xml")
    argv_use = list(sys.argv[1:] if argv is None else argv)
    args = ap.parse_args(["view", *argv_use] if (not argv_use or argv_use[0].startswith("-")) else argv_use)
    if args.cmd == "info":
        import cv2
        from jetrua.llm import active_config
        from jetrua.viewer import _find_serial_ports
        from reflex.sim_bench import query_memory_mb
        ram, vram = query_memory_mb()
        ports = _find_serial_ports()
        cams = []
        for idx in range(3):
            cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                ok, fr = cap.read()
                if ok and fr is not None:
                    cams.append({"id": f"cam_{idx}", "resolution": f"{fr.shape[1]}x{fr.shape[0]}"})
                cap.release()
        print(json.dumps({
            "jetrua": "0.1.0", "llm": active_config(),
            "serial_ports": ports, "detected_cameras": cams,
            "ram_mb": ram, "vram_mb": vram,
            "robots": ["rebot", "bimanual_yam", "so101", "*.usd/*.urdf/*.xml"],
        }, indent=2))
    elif args.cmd == "auth":
        from jetrua.llm import connect
        print(json.dumps(connect(args.paste, model=args.model), indent=2))
    elif args.cmd == "mcp":
        from jetrua.mcp_server import serve_stdio
        return serve_stdio()
    elif args.cmd == "bench":
        from tests.test_tier0_bench import run_tier0_80
        print(json.dumps({k: v for k, v in run_tier0_80(args.n).items() if k != "rows"}, indent=2))
    elif args.cmd == "eval":
        from tests.run_tier2_eval import dump_turn0_packets, run_tier2
        print(dump_turn0_packets() if args.dump_packets else json.dumps({k: v for k, v in run_tier2().items() if k != "episodes"}, indent=2))
    else:
        from jetrua.viewer import run_viewer
        return run_viewer(host=getattr(args, "host", "127.0.0.1"), port=getattr(args, "port", 0), headless=bool(getattr(args, "headless", False)), robot=getattr(args, "robot", "so101"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

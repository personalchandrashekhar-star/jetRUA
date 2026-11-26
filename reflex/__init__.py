"""reflex: Sub-20s Domain-Randomized Manipulation Harness Powered by Gemini Neon."""
from __future__ import annotations

import argparse
import json
import sys

from reflex.brain import Brain, parse_and_clamp_dag
from reflex.eyes import Eyes
from reflex.sim_bench import EpisodeMetrics, SO101BenchEnv, TASKS
from reflex.spine import SO101_CFG, Spine

__all__ = ["Brain", "EpisodeMetrics", "Eyes", "SO101BenchEnv", "SO101_CFG", "Spine", "TASKS", "main", "parse_and_clamp_dag"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="jetrua", description="jetRUA: LLM Robot Use Agent, 20x Faster")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("info", help="Print installed embodiments, LIBERO/USD & active 1-paste LLM")
    a_cmd = sub.add_parser("auth", help="Configure any LLM from 1 pasted API key or URL")
    a_cmd.add_argument("paste"); a_cmd.add_argument("--model", default=None)
    sub.add_parser("mcp", help="Run stdio MCP server for Claude Code, Codex, Cursor & AGY")
    b = sub.add_parser("bench", help="Run 0-token Tier 0 80-ep DR benchmark"); b.add_argument("--n", type=int, default=20)
    e = sub.add_parser("eval", help="Run Ep 1 -> Ep 5 compounding Tier 2 eval"); e.add_argument("--dump-packets", action="store_true")
    for name in ("run", "race"):
        r = sub.add_parser(name, help="Launch anyact.ai Editorial Live Studio"); r.add_argument("--host", default="127.0.0.1"); r.add_argument("--port", type=int, default=8080)
    argv_use = list(sys.argv[1:] if argv is None else argv)
    args = ap.parse_args(["run", *argv_use] if (not argv_use or argv_use[0].startswith("-")) else argv_use)
    if args.cmd == "info":
        from jetrua.llm import active_config
        from reflex.sim_bench import query_memory_mb
        ram, vram = query_memory_mb()
        print(json.dumps({"jetrua": "0.1.0", "llm": active_config(), "ram_mb": ram, "vram_mb": vram, "robots": ["bimanual_yam", "so101", "libero_10..90", "*.usd/*.urdf/*.xml"]}, indent=2))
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
        from reflex.web_race import run_server
        run_server(host=getattr(args, "host", "127.0.0.1"), port=getattr(args, "port", 8080))
    return 0


if __name__ == "__main__":
    sys.exit(main())

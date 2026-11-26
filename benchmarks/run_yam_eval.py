#!/usr/bin/env python3
"""20-seed closed-loop RGB-only Bimanual YAM evaluation (10 packing + 10 shape_sorting)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jetrua.universal import BimanualYAMArena


def main() -> int:
    episodes: list[dict[str, Any]] = []
    summary: dict[str, dict[str, Any]] = {}

    for task in ("packing", "shape_sorting"):
        arena = BimanualYAMArena(task=task)
        passes = 0
        sim_times: list[float] = []
        wall_times: list[float] = []
        try:
            for seed in range(10):
                t0 = time.perf_counter()
                ok, sim_s, details = arena.run_closed_loop(task=task, seed=seed)
                wall_s = round(time.perf_counter() - t0, 3)
                passes += int(ok)
                sim_times.append(sim_s)
                wall_times.append(wall_s)
                episodes.append({
                    "task": task,
                    "seed": seed,
                    "success": bool(ok),
                    "sim_motion_s": sim_s,
                    "wall_s": wall_s,
                    "details": details,
                })
                print(f"{task:13s} seed={seed}: {'PASS' if ok else 'FAIL'} sim={sim_s:.2f}s wall={wall_s:.2f}s {details}")
        finally:
            arena.close()
        summary[task] = {
            "passed": passes,
            "total": 10,
            "pass_rate": round(passes / 10.0, 3),
            "mean_sim_motion_s": round(sum(sim_times) / len(sim_times), 3),
            "mean_wall_s": round(sum(wall_times) / len(wall_times), 3),
        }

    total_passed = sum(1 for ep in episodes if ep["success"])
    report = {
        "benchmark": "bimanual_yam_closed_loop_rgb_mink",
        "total_passed": total_passed,
        "total_episodes": len(episodes),
        "overall_pass_rate": round(total_passed / max(1, len(episodes)), 3),
        "tasks": summary,
        "episodes": episodes,
    }
    out_path = ROOT / "artifacts" / "yam_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved {out_path} -> {total_passed}/{len(episodes)} ({report['overall_pass_rate'] * 100:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

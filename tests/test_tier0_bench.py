"""Tier 0 deterministic 80-episode (4 tasks x 20 seeds) 4-worker parallel DR gate."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reflex.eyes import Eyes
from reflex.sim_bench import SO101BenchEnv, TASKS, query_memory_mb
from reflex.spine import Spine
from jetrua.mock_oracle import mock_neon_plan


def _worker(pairs: list[tuple[str, int]]) -> list[dict]:
    import cv2
    cv2.setNumThreads(1)
    envs: dict[str, tuple[SO101BenchEnv, Spine]] = {}
    rows = []
    for task, s in pairs:
        if task not in envs:
            e = SO101BenchEnv(task)
            envs[task] = (e, Spine(e))
        env, spine = envs[task]
        t0 = time.perf_counter()
        obs = env.reset(seed=s)
        eyes = Eyes(env.nominal_cameras())
        obbs = eyes.extract_top_obbs(obs["top_rgb"])
        _, obb_json = eyes.build_turn0_packet(obs["top_rgb"], obs["wrist_rgb"], obbs)
        dag = mock_neon_plan(task, obb_json)
        res = spine.execute_dag(dag, eyes=eyes)
        ok, msg = env.check_success()
        rows.append({
            "task": task, "seed": s, "ok": ok, "misses": res["misses"],
            "motion_s": round(env.ctrl_steps * 0.02, 2),
            "cpu_s": round(time.perf_counter() - t0, 3),
            "msg": msg,
        })
    for e, _ in envs.values():
        e.close()
    return rows


def run_tier0_80(n_per_task: int = 20) -> dict:
    t0 = time.perf_counter()
    all_pairs = [(t, s) for s in range(n_per_task) for t in TASKS]
    jobs = [all_pairs[i::4] for i in range(4)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(4) as pool:
        nested = pool.map(_worker, jobs)
    rows = [r for grp in nested for r in grp]
    wall_s = round(time.perf_counter() - t0, 2)
    ram_mb, vram_mb = query_memory_mb()
    summary = {}
    for t in TASKS:
        sub = [r for r in rows if r["task"] == t]
        summary[t] = {
            "pass_rate": round(sum(r["ok"] for r in sub) / len(sub), 3),
            "mean_motion_s": round(sum(r["motion_s"] for r in sub) / len(sub), 2),
            "passed": sum(r["ok"] for r in sub),
            "total": len(sub),
        }
    overall = round(sum(r["ok"] for r in rows) / len(rows), 3)
    out = {"overall_pass_rate": overall, "batch_wall_s": wall_s, "ram_mb": ram_mb, "vram_mb": vram_mb, "tasks": summary, "rows": rows}
    art = ROOT / "artifacts" / "tier0_bench.json"
    art.parent.mkdir(parents=True, exist_ok=True)
    art.write_text(json.dumps(out, indent=2) + "\n")
    return out


def test_tier0_80_episodes() -> None:
    out = run_tier0_80(20)
    print(f"Tier0 80-ep: overall={out['overall_pass_rate']*100:.1f}% wall={out['batch_wall_s']}s tasks={out['tasks']}")
    assert out["overall_pass_rate"] >= 0.80
    assert out["batch_wall_s"] < 120.0
    assert out["ram_mb"] < 1000.0
    for t, info in out["tasks"].items():
        assert info["pass_rate"] >= 0.55, f"{t} pass_rate {info['pass_rate']} < 0.55"


if __name__ == "__main__":
    res = run_tier0_80(20)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=2))

"""Real LIBERO benchmark evaluation runner (outputs honest per-episode metrics to artifacts/libero_eval.json)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
LIBERO_PY = ROOT / ".libero-venv" / "bin" / "python"
DEFAULT_OUT = ROOT / "artifacts" / "libero_eval.json"
DEFAULT_PRIORS = ROOT / ".libero-venv" / "libero_priors.json"


def _run_via_subprocess(suite: str, task_id: int, seed: int, priors_path: Path) -> dict[str, Any]:
    if not LIBERO_PY.exists():
        raise FileNotFoundError(f"Missing isolated LIBERO interpreter at {LIBERO_PY}")
    cmd = [
        str(LIBERO_PY),
        "-m",
        "jetrua.libero_runner",
        "--suite",
        suite,
        "--task-id",
        str(task_id),
        "--seed",
        str(seed),
        "--priors-path",
        str(priors_path),
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Subprocess failed (exit={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    for line in reversed(proc.stdout.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            return json.loads(s)
    raise RuntimeError(f"No JSON payload found on stdout:\n{proc.stdout}\n{proc.stderr}")


def run_eval(
    suite: str = "libero_object",
    num_tasks: int = 10,
    num_seeds: int = 3,
    out_path: Path = DEFAULT_OUT,
    priors_path: Path = DEFAULT_PRIORS,
    force_subprocess: bool = False,
) -> dict[str, Any]:
    if priors_path.exists():
        priors_path.unlink()

    use_inproc = False
    if not force_subprocess:
        try:
            sys.path.insert(0, str(ROOT))
            from jetrua.libero_runner import run_libero_episode  # type: ignore

            use_inproc = True
        except Exception:
            use_inproc = False

    t_start = time.perf_counter()
    episodes: list[dict[str, Any]] = []
    for task_id in range(num_tasks):
        for seed in range(num_seeds):
            if use_inproc:
                ep = run_libero_episode(
                    suite=suite, task_id=task_id, seed=seed, priors_path=priors_path
                )
            else:
                ep = _run_via_subprocess(suite, task_id, seed, priors_path)
            episodes.append(ep)
            print(
                f"[{len(episodes):02d}/{num_tasks * num_seeds:02d}] "
                f"task={task_id} seed={seed} success={ep['success']} held={ep['held']} "
                f"wall={ep['wall_s']}s steps={ep['sim_steps']} | {ep['task_desc']}",
                flush=True,
            )

    passed = sum(1 for e in episodes if e["success"])
    held_cnt = sum(1 for e in episodes if e.get("held"))
    total = len(episodes)
    summary = {
        "suite": suite,
        "num_tasks": num_tasks,
        "num_seeds": num_seeds,
        "total_episodes": total,
        "passed_episodes": passed,
        "held_episodes": held_cnt,
        "pass_rate": round(passed / max(total, 1), 4),
        "grasp_rate": round(held_cnt / max(total, 1), 4),
        "mean_wall_s": round(sum(e["wall_s"] for e in episodes) / max(total, 1), 3),
        "mean_sim_steps": round(sum(e["sim_steps"] for e in episodes) / max(total, 1), 1),
        "total_wall_s": round(time.perf_counter() - t_start, 2),
        "final_priors_residual_mm": episodes[-1]["priors_residual_mm"] if episodes else [0.0, 0.0],
        "episodes": episodes,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run real LIBERO visual closed-loop benchmark.")
    ap.add_argument("--suite", default="libero_object")
    ap.add_argument("--tasks", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--priors-path", type=Path, default=DEFAULT_PRIORS)
    ap.add_argument("--subprocess", action="store_true")
    args = ap.parse_args(argv)
    res = run_eval(
        suite=args.suite,
        num_tasks=args.tasks,
        num_seeds=args.seeds,
        out_path=args.out,
        priors_path=args.priors_path,
        force_subprocess=args.subprocess,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "episodes"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

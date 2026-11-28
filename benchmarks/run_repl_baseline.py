#!/usr/bin/env python3
"""Fair Multi-Turn REPL RUA Baseline (AMP1 / world-use style) on SO101BenchEnv.

Runs all 4 SO-101 tasks x 3 seeds (seed=0, 1, 2; rig_seed=100 + t_idx matching Rig 0 of Tier 2)
using live Gemini via AgyNeonStream without jetRUA's priors, Turn-0 DAG, 2-height wrist
parallax depth solver, or automatic retry/singulate orchestration.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reflex.brain import REFLEX_ROBOT_MODEL, AgyNeonStream, find_agy_bin
from reflex.eyes import Eyes
from reflex.sim_bench import SO101BenchEnv, TASKS
from reflex.spine import Spine

MAX_TURNS = 6
SEEDS = (0, 1, 2)
OUT_PATH = ROOT / "artifacts" / "repl_baseline.json"

REPL_SYSTEM_PROMPT = (
    "You are a multi-turn SO-101 robot REPL controller. Do NOT call any tools. "
    "On each turn you receive task, turn/max_turns, tcp_xyz (meters), jaw_deg (6=closed, 58=open), "
    "held (bool), uncalibrated top_cam OBBs ([{c,k,xyz,y}]), and previous turn history. "
    "Reply ONLY with a single minified JSON object for ONE next move: "
    '{"move_xyz":[x,y,z],"yaw":rad,"jaw":"open"|"close","done":bool}. '
    "Coordinate frame: table is z=0.0, cubes are 3.5cm tall (center z=0.0175), x in [0.14,0.33], y in [-0.18,0.18]. "
    "Task rules: "
    "(1) so101_pick_place: move to red cube (z=0.018) with jaw=\"close\" to grasp, move above green bin (z=0.065) keeping jaw=\"close\", then move to bin drop (z=0.045) with jaw=\"open\", then retreat up (z=0.11) with done=true. "
    "(2) so101_stack_cubes: move to red cube (z=0.018) with jaw=\"close\" to grasp, move above blue cube (z=0.09) keeping jaw=\"close\", lower onto blue cube (z=0.056) with jaw=\"open\", then retreat up (z=0.11) with done=true. "
    "(3) so101_sort_two: place red cube into red zone (zone_red, ~[0.22,0.125,0.025]) and blue cube into blue zone (zone_blue, ~[0.22,-0.125,0.025]), set done=true after releasing the second cube. "
    "(4) so101_push_sweep: keep jaw=\"close\" and push yellow cube along the table (z=0.020, NEVER lift above 0.032) from behind it through the green zone_sweep, set done=true once inside green zone. "
    "Important: setting jaw=\"close\" moves to move_xyz first and then closes until stall; setting jaw=\"open\" moves to move_xyz first and then opens the gripper. "
    "Success checks require TCP > 0.035m away from the placed/stacked cube, so lift or move away when finished."
)


class ReplNeonStream(AgyNeonStream):
    """Warm AgyNeonStream configured for single-step multi-turn REPL control."""

    def _spawn(self) -> None:
        agy = find_agy_bin()
        if not agy:
            raise FileNotFoundError("agy CLI not found")
        self.close_proc()
        self._proc = subprocess.Popen(
            [
                agy,
                "--dangerously-skip-permissions",
                "--model",
                self.model,
                "--effort",
                "low",
                "--disable-slash-commands",
                "--input-format",
                "stream-json",
                "--output-format",
                "stream-json",
            ],
            cwd=self._cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self.turns = 0
        self.prev_usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0}
        res = self._send_raw(f'{REPL_SYSTEM_PROMPT}\nReply ONLY {{"ready":true}}.')
        self._update_delta(res.get("usage") or {})

    def ensure_warm(self, respawn_if_turns_ge: int = 12) -> None:
        from jetrua.llm import active_config
        cfg = active_config()
        if cfg.get("provider") != "ultra" and cfg.get("configured"):
            self.status = "ready"
            return
        with self._lock:
            if self._proc is None or self._proc.poll() is not None or self.turns >= respawn_if_turns_ge:
                self._spawn()
                self.status = "ready"

    def ask_next_step(self, obs_payload: dict[str, Any]) -> tuple[str, dict[str, int], float]:
        t0 = time.perf_counter()
        prompt = (
            "Do NOT call tools. Reply ONLY minified JSON "
            '{"move_xyz":[x,y,z],"yaw":rad,"jaw":"open"|"close","done":bool}. '
            f"obs={json.dumps(obs_payload, separators=(',', ':'))}"
        )
        from jetrua.llm import call_configured_llm
        rest = call_configured_llm(REPL_SYSTEM_PROMPT, prompt, None)
        if rest is not None:
            txt, tok, _meta = rest
            return txt, {"fresh_tokens": tok, "cached_tokens": 0, "output_tokens": 0}, time.perf_counter() - t0
        with self._lock:
            if self._proc is None or self._proc.poll() is not None or self.turns >= 24:
                self._spawn()
            res = self._send_raw(prompt)
            self.status = "ready"
            dt = time.perf_counter() - t0
            usage = self._update_delta(res.get("usage") or {})
            return str(res.get("response", "{}")), usage, dt


def parse_repl_action(raw: str, fallback_xyz: np.ndarray) -> dict[str, Any]:
    """Parse and workspace-clamp a single REPL move JSON."""
    txt = re.sub(r"```(?:json)?|```", "", str(raw)).strip()
    start = txt.find("{")
    txt = re.sub(r",\s*([}\]])", r"\1", txt[start:] if start >= 0 else "{}")
    data: dict[str, Any] | None = None
    for suffix in ("", "}", "]}", '"}'):
        try:
            cand = json.loads(txt + suffix)
            if isinstance(cand, dict):
                data = cand
                break
        except Exception:
            pass
    if data is None:
        return {
            "move_xyz": [round(float(v), 4) for v in fallback_xyz],
            "yaw": 0.0,
            "jaw": "open",
            "done": False,
            "parse_ok": False,
        }

    raw_xyz = data.get("move_xyz", data.get("xyz", fallback_xyz.tolist()))
    try:
        arr = np.asarray(raw_xyz, dtype=np.float64)
        if arr.shape != (3,) or not np.all(np.isfinite(arr)):
            arr = fallback_xyz.copy()
    except Exception:
        arr = fallback_xyz.copy()
    arr = np.clip(arr, [0.12, -0.20, 0.012], [0.34, 0.20, 0.22])

    try:
        yaw = float(data.get("yaw", 0.0))
        if not np.isfinite(yaw):
            yaw = 0.0
    except Exception:
        yaw = 0.0

    jaw_raw = str(data.get("jaw", "open")).strip().lower()
    jaw = "close" if jaw_raw.startswith("close") else "open"
    done = bool(data.get("done", False))
    return {
        "move_xyz": [round(float(v), 4) for v in arr],
        "yaw": round(yaw, 4),
        "jaw": jaw,
        "done": done,
        "parse_ok": True,
    }


def _compact_obbs(obbs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "c": o["color"],
            "k": o["kind"],
            "xyz": o["xyz"],
            "y": o["yaw"],
            **({"gap": o["min_gap_m"]} if "min_gap_m" in o else {}),
        }
        for o in obbs
    ]


def run_episode(
    t_idx: int,
    task: str,
    seed: int,
    stream: ReplNeonStream,
    print_lock: threading.Lock,
) -> dict[str, Any]:
    rig_seed = 100 + t_idx
    env = SO101BenchEnv(task)
    try:
        obs = env.reset(seed=seed, rig_seed=rig_seed)
        eyes = Eyes(env.nominal_cameras())  # Uncalibrated nominal cameras; NO priors.json
        spine = Spine(env)
        stream.ensure_warm(respawn_if_turns_ge=12)

        vlm_wall_s = 0.0
        tokens = 0
        turns_used = 0
        held = False
        history: list[dict[str, Any]] = []
        trace: list[dict[str, Any]] = []
        ok, msg = False, ""

        for turn in range(1, MAX_TURNS + 1):
            obs = env.observe()
            obbs = eyes.extract_top_obbs(obs["top_rgb"])  # Raw uncalibrated OBBs
            tcp_xyz, _ = spine.fk_tcp(obs["q_rad"])
            jaw_deg = round(float(spine.jaw_value()), 1)

            payload = {
                "episode": f"{task}#seed{seed}",
                "new_episode": turn == 1,
                "task": task,
                "turn": turn,
                "max_turns": MAX_TURNS,
                "tcp_xyz": [round(float(v), 4) for v in tcp_xyz],
                "jaw_deg": jaw_deg,
                "held": bool(held),
                "obbs": _compact_obbs(obbs),
                "history": history[-4:],
            }

            raw_resp, usage, dt = stream.ask_next_step(payload)
            fresh_tok = int(usage.get("fresh_tokens", 0))
            vlm_wall_s += dt
            tokens += fresh_tok
            turns_used = turn

            action = parse_repl_action(raw_resp, tcp_xyz)
            target_xyz = np.asarray(action["move_xyz"], dtype=np.float64)
            yaw = float(action["yaw"])
            jaw_cmd = action["jaw"]

            cur_jaw = spine.jaw_value()
            was_closed = cur_jaw < 35.0
            # Keep current jaw during travel so a held cube is not dropped before reaching target_xyz.
            travel_jaw = spine.cfg.jaw_min if was_closed else spine.cfg.jaw_max
            spine.move_tcp(target_xyz, yaw, jaw_val=travel_jaw)

            if jaw_cmd == "close":
                held, _stalled = spine.grasp_until_stall()
            else:
                if was_closed:
                    q_arm = spine.d_real.qpos[spine.qadr[: spine.n_arm]].copy()
                    j_start = spine.jaw_value()
                    for t in range(1, 13):
                        frac = min(t / 8.0, 1.0)
                        spine.env.step_ctrl(
                            np.append(q_arm, spine.jaw_to_ctrl(j_start + (spine.cfg.jaw_max - j_start) * frac))
                        )
                held = False

            ok, msg = env.check_success()
            post_tcp, _ = spine.fk_tcp(env.data.qpos[env.qadr])
            post_jaw = round(float(spine.jaw_value()), 1)

            history.append({
                "t": turn,
                "cmd": {"move_xyz": action["move_xyz"], "yaw": action["yaw"], "jaw": jaw_cmd, "done": action["done"]},
                "tcp_after": [round(float(v), 4) for v in post_tcp],
                "jaw_after": post_jaw,
                "held": bool(held),
            })
            trace.append({
                "turn": turn,
                "dt_s": round(dt, 3),
                "tokens": fresh_tok,
                "action": action,
                "tcp_after": [round(float(v), 4) for v in post_tcp],
                "jaw_after": post_jaw,
                "held": bool(held),
                "ok": bool(ok),
                "msg": msg,
            })

            if ok or action["done"]:
                break

        sim_motion_s = round(env.ctrl_steps * 0.02, 2)
        vlm_wall_r = round(vlm_wall_s, 2)
        total_wall_s = round(vlm_wall_r + sim_motion_s, 2)

        ep_rec = {
            "task": task,
            "seed": seed,
            "rig_seed": rig_seed,
            "success": bool(ok),
            "turns_used": turns_used,
            "vlm_wall_s": vlm_wall_r,
            "sim_motion_s": sim_motion_s,
            "total_wall_s": total_wall_s,
            "tokens": tokens,
            "msg": msg,
            "trace": trace,
        }
        with print_lock:
            status = "PASS" if ok else "FAIL"
            print(
                f"{task:18s} seed={seed} rig={rig_seed}: {status} "
                f"turns={turns_used} vlm={vlm_wall_r:.2f}s sim={sim_motion_s:.2f}s "
                f"total={total_wall_s:.2f}s tok={tokens} | {msg}",
                flush=True,
            )
        return ep_rec
    finally:
        env.close()


def main() -> int:
    if find_agy_bin() is None:
        raise FileNotFoundError("agy CLI binary not found via find_agy_bin()")

    t_bench0 = time.perf_counter()
    print_lock = threading.Lock()
    streams = [ReplNeonStream(REFLEX_ROBOT_MODEL), ReplNeonStream(REFLEX_ROBOT_MODEL)]
    stream_pool: Queue[ReplNeonStream] = Queue(maxsize=2)

    # Pre-warm both worker streams in parallel before running episodes.
    with ThreadPoolExecutor(max_workers=2) as warm_ex:
        list(warm_ex.map(lambda s: s.ensure_warm(respawn_if_turns_ge=12), streams))
    for s in streams:
        stream_pool.put(s)

    jobs = [(t_idx, task, seed) for t_idx, task in enumerate(TASKS) for seed in SEEDS]

    def _worker(job: tuple[int, str, int]) -> tuple[int, int, dict[str, Any]]:
        t_idx, task, seed = job
        s = stream_pool.get()
        try:
            rec = run_episode(t_idx, task, seed, s, print_lock)
            return t_idx, seed, rec
        finally:
            stream_pool.put(s)

    try:
        with ThreadPoolExecutor(max_workers=2) as ex:
            results = list(ex.map(_worker, jobs))
    finally:
        for s in streams:
            s.close()

    results.sort(key=lambda x: (x[0], x[1]))
    episodes = [r[2] for r in results]

    n = len(episodes)
    passed = sum(1 for e in episodes if e["success"])
    per_task: dict[str, Any] = {}
    for task in TASKS:
        teps = [e for e in episodes if e["task"] == task]
        tn = len(teps)
        tp = sum(1 for e in teps if e["success"])
        per_task[task] = {
            "episodes": tn,
            "passed": tp,
            "pass_rate": round(tp / max(tn, 1), 3),
            "mean_turns": round(sum(e["turns_used"] for e in teps) / max(tn, 1), 2),
            "mean_vlm_wall_s": round(sum(e["vlm_wall_s"] for e in teps) / max(tn, 1), 2),
            "mean_sim_motion_s": round(sum(e["sim_motion_s"] for e in teps) / max(tn, 1), 2),
            "mean_total_wall_s": round(sum(e["total_wall_s"] for e in teps) / max(tn, 1), 2),
            "mean_tokens": round(sum(e["tokens"] for e in teps) / max(tn, 1), 1),
        }

    summary = {
        "total_episodes": n,
        "passed_episodes": passed,
        "pass_rate": round(passed / max(n, 1), 3),
        "mean_turns": round(sum(e["turns_used"] for e in episodes) / max(n, 1), 2),
        "mean_vlm_wall_s": round(sum(e["vlm_wall_s"] for e in episodes) / max(n, 1), 2),
        "mean_sim_motion_s": round(sum(e["sim_motion_s"] for e in episodes) / max(n, 1), 2),
        "mean_total_wall_s": round(sum(e["total_wall_s"] for e in episodes) / max(n, 1), 2),
        "mean_tokens": round(sum(e["tokens"] for e in episodes) / max(n, 1), 1),
        "total_tokens": sum(e["tokens"] for e in episodes),
        "bench_wall_s": round(time.perf_counter() - t_bench0, 2),
        "per_task": per_task,
        "episodes": episodes,
        "model": "gemini-cli",
        "vlm_source": "gemini-stream",
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {OUT_PATH}")
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

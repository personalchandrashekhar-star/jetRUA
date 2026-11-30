"""Tier 2 Ep 1 -> Ep 5 compounding learning-curve benchmark across all 4 SO-101 tasks."""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reflex.brain import AgyNeonStream, Brain, find_agy_bin, save_priors
from reflex.eyes import Eyes
from reflex.sim_bench import SO101BenchEnv, TASKS, query_memory_mb
from reflex.spine import Spine
from jetrua.mock_oracle import mock_neon_plan

VLM_TIMEOUT_S = 45.0


def _fresh_priors(path: Path) -> None:
    save_priors(path, {
        "version": 1,
        "active": {
            "cam_xy_residual_m": [0.0, 0.0],
            "cruise_speed_mps": 0.135,
            "parallax_mode": "two_stop",
            "episodes_calibrated": 0,
            "residual_std_m": 1.0,
            "residual_history": [],
        },
        "last_good_snapshot": {},
        "canary": {"promoted": False, "rollback_count": 0, "last_event": "init"},
    })


def dump_turn0_packets() -> Path:
    pkt_dir = ROOT / "artifacts" / "turn0_packets"
    pkt_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for t_idx, task in enumerate(TASKS):
        env = SO101BenchEnv(task)
        rig_seed = 100 + t_idx
        for ep in range(1, 6):
            ep_seed = t_idx * 10 + ep - 1
            obs = env.reset(seed=ep_seed, rig_seed=rig_seed)
            eyes = Eyes(env.nominal_cameras())
            obbs = eyes.extract_top_obbs(obs["top_rgb"])
            jpg, obb_json = eyes.build_turn0_packet(obs["top_rgb"], obs["wrist_rgb"], obbs)
            key = f"{task}__ep{ep}"
            jpath = pkt_dir / f"{key}.jpg"
            jpath.write_bytes(jpg)
            index.append({"key": key, "task": task, "ep": ep, "seed": ep_seed, "rig_seed": rig_seed, "jpg": str(jpath.relative_to(ROOT)), "obbs": obb_json})
        env.close()
    idx_path = pkt_dir / "index.json"
    idx_path.write_text(json.dumps(index, indent=2) + "\n")
    return idx_path


def _new_warm_stream() -> AgyNeonStream | None:
    if find_agy_bin() is None:
        return None
    stream = AgyNeonStream()
    try:
        stream._spawn()
        stream.status = "ready"
    except Exception as exc:
        stream.last_error, stream.status = str(exc), "error"
    return stream


def _kill_and_close_stream(stream: AgyNeonStream | None) -> None:
    if stream is None:
        return
    proc = getattr(stream, "_proc", None)
    if proc is not None and proc.poll() is None:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        stream.close()
    except Exception:
        pass


def _compile_with_timeout(
    brain: Brain,
    task: str,
    jpg: bytes,
    obb_json: str,
    bridge_plans: dict[str, Any] | None,
    episode_key: str | None,
    stream: AgyNeonStream | None,
) -> tuple[dict[str, Any], float, int]:
    result_box: dict[str, Any] = {}
    err_box: list[BaseException] = []

    def _call() -> None:
        try:
            result_box["res"] = brain.compile_dag(
                task,
                jpg,
                obb_json,
                oracle_fn=mock_neon_plan,
                bridge_plans=bridge_plans,
                episode_key=episode_key,
                stream=stream,
            )
        except BaseException as exc:
            err_box.append(exc)

    th = threading.Thread(target=_call, daemon=True)
    th.start()
    th.join(timeout=VLM_TIMEOUT_S)
    if th.is_alive():
        raise TimeoutError(f"VLM Turn-0 timed out after {VLM_TIMEOUT_S}s")
    if err_box:
        raise err_box[0]
    return result_box["res"]


def run_tier2(use_bridge: bool = False, n_rigs: int = 3, live_vlm: bool = True) -> dict:
    plans_path = ROOT / "artifacts" / "turn0_plans.json"
    bridge_plans = json.loads(plans_path.read_text()) if (use_bridge and plans_path.exists()) else None

    prev_vlm_mode = os.environ.get("REFLEX_VLM_MODE")
    os.environ["REFLEX_VLM_MODE"] = "live" if live_vlm else "mock"

    priors_dir = ROOT / "artifacts" / "tier2_priors"
    priors_dir.mkdir(parents=True, exist_ok=True)

    thread_local = threading.local()
    streams_lock = threading.Lock()
    all_streams: list[AgyNeonStream] = []

    def _get_worker_stream() -> AgyNeonStream | None:
        if not live_vlm:
            return None
        stream = getattr(thread_local, "stream", None)
        if stream is None:
            stream = _new_warm_stream()
            if stream is not None:
                thread_local.stream = stream
                with streams_lock:
                    all_streams.append(stream)
        return stream

    def _reset_worker_stream() -> AgyNeonStream | None:
        old = getattr(thread_local, "stream", None)
        if old is not None:
            _kill_and_close_stream(old)
            thread_local.stream = None
        return _get_worker_stream()

    def _run_rig(rig_run: int) -> list[dict[str, Any]]:
        rig_episodes: list[dict[str, Any]] = []
        for t_idx, task in enumerate(TASKS):
            p_path = priors_dir / f"{task}_rig{rig_run}_priors.json"
            _fresh_priors(p_path)
            brain = Brain(priors_path=p_path)
            env = SO101BenchEnv(task)
            spine = Spine(env)
            rig_seed = 100 + rig_run * 10 + t_idx

            try:
                for ep in range(1, 6):
                    ep_seed = rig_run * 100 + t_idx * 10 + ep - 1
                    obs = env.reset(seed=ep_seed, rig_seed=rig_seed)
                    eyes = Eyes(env.nominal_cameras(), priors=brain.priors["active"])
                    obbs = eyes.extract_top_obbs(obs["top_rgb"])
                    jpg, obb_json = eyes.build_turn0_packet(obs["top_rgb"], obs["wrist_rgb"], obbs)

                    key = f"{task}__ep{ep}" if rig_run == 0 else None
                    dag: dict[str, Any] = {"task": task, "steps": []}
                    vlm_s = 0.0
                    tok = 0
                    vlm_fallback = False

                    if live_vlm:
                        stream = _get_worker_stream()
                        succeeded_live = False
                        for attempt in range(2):
                            try:
                                dag, vlm_s, tok = _compile_with_timeout(
                                    brain, task, jpg, obb_json, bridge_plans, key, stream
                                )
                                if dag.get("steps"):
                                    succeeded_live = True
                                    break
                            except Exception:
                                pass
                            if attempt == 0 and stream is not None:
                                stream = _reset_worker_stream()
                        if not succeeded_live:
                            dag = mock_neon_plan(task, obb_json, brain.priors["active"])
                            vlm_fallback = True
                    else:
                        dag, vlm_s, tok = brain.compile_dag(
                            task,
                            jpg,
                            obb_json,
                            oracle_fn=mock_neon_plan,
                            bridge_plans=bridge_plans,
                            episode_key=key,
                            stream=None,
                        )
                        if not dag.get("steps"):
                            dag = mock_neon_plan(task, obb_json, brain.priors["active"])
                        vlm_fallback = str(brain.last_usage.get("source", "mock")) == "mock"

                    if bridge_plans and key and key in bridge_plans:
                        res_xy = brain.priors["active"]["cam_xy_residual_m"]
                        for st in dag.get("steps", []):
                            if not st.get("world_frame", False):
                                st["xyz"][0] += res_xy[0]
                                st["xyz"][1] += res_xy[1]
                                if "goal_xyz" in st:
                                    st["goal_xyz"][0] += res_xy[0]
                                    st["goal_xyz"][1] += res_xy[1]

                    t_cpu0 = time.perf_counter()
                    res = spine.execute_dag(dag, eyes=eyes, priors=brain.priors["active"])
                    cpu_exec_s = time.perf_counter() - t_cpu0

                    ok, msg = env.check_success()
                    brain.submit_episode_async(ok, res, obbs)
                    brain.flush_watchdog()

                    usage = brain.last_usage if isinstance(brain.last_usage, dict) else {}
                    ep_vlm_source = "mock" if vlm_fallback else str(usage.get("source", "mock"))
                    if ep_vlm_source == "mock":
                        vlm_fallback = True

                    sim_motion_s = round(env.ctrl_steps * 0.02, 2)
                    cv_ms = round(eyes.last_cv_wall_s * 1000, 1)
                    motion_plus_cv_s = round(sim_motion_s + eyes.last_cv_wall_s, 2)
                    vlm_wall_s = round(vlm_s, 3)
                    real_wall_s = round(vlm_s + eyes.last_cv_wall_s + sim_motion_s, 2)
                    tok_int = int(tok)
                    fresh_tokens = int(usage.get("fresh_tokens", tok_int) or 0) if not vlm_fallback else 0
                    cached_tokens = int(usage.get("cached_tokens", 0) or 0) if not vlm_fallback else 0
                    ram_mb, vram_mb = query_memory_mb()

                    rig_episodes.append({
                        "task": task,
                        "rig_run": rig_run,
                        "ep": ep,
                        "seed": ep_seed,
                        "rig_seed": rig_seed,
                        "success": ok,
                        "misses": res["misses"],
                        "sim_motion_s": sim_motion_s,
                        "cv_ms": cv_ms,
                        "motion_plus_cv_s": motion_plus_cv_s,
                        "vlm_wall_s": vlm_wall_s,
                        "real_equiv_wall_s": real_wall_s,
                        "cpu_exec_s": round(cpu_exec_s, 2),
                        "tokens": tok_int,
                        "fresh_tokens": fresh_tokens,
                        "cached_tokens": cached_tokens,
                        "vlm_source": ep_vlm_source,
                        "vlm_fallback": vlm_fallback,
                        "parallax_mode": brain.priors["active"]["parallax_mode"],
                        "cam_residual_m": brain.priors["active"]["cam_xy_residual_m"],
                        "canary_promoted": brain.priors["canary"]["promoted"],
                        "ram_mb": ram_mb,
                        "vram_mb": vram_mb,
                        "msg": msg,
                    })
            finally:
                env.close()
                gc.collect()
        return rig_episodes

    episodes: list[dict[str, Any]] = []
    try:
        workers = 1 if sys.platform == "darwin" else 2
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_run_rig, r) for r in range(n_rigs)]
            for fut in futures:
                episodes.extend(fut.result())
    finally:
        with streams_lock:
            for stream in all_streams:
                _kill_and_close_stream(stream)
            all_streams.clear()
        if prev_vlm_mode is None:
            os.environ.pop("REFLEX_VLM_MODE", None)
        else:
            os.environ["REFLEX_VLM_MODE"] = prev_vlm_mode

    task_order = {t: i for i, t in enumerate(TASKS)}
    episodes.sort(key=lambda e: (e["rig_run"], task_order[e["task"]], e["ep"]))

    ep1 = [e for e in episodes if e["ep"] == 1]
    ep5 = [e for e in episodes if e["ep"] == 5]
    live_vlm_episodes = sum(1 for e in episodes if not e["vlm_fallback"] and e["vlm_source"] != "mock")

    summary = {
        "total_episodes": len(episodes),
        "ep1_pass_rate": round(sum(e["success"] for e in ep1) / len(ep1), 3) if ep1 else 0.0,
        "ep5_pass_rate": round(sum(e["success"] for e in ep5) / len(ep5), 3) if ep5 else 0.0,
        "overall_pass_rate": round(sum(e["success"] for e in episodes) / len(episodes), 3) if episodes else 0.0,
        "ep1_mean_wall_s": round(sum(e["real_equiv_wall_s"] for e in ep1) / len(ep1), 2) if ep1 else 0.0,
        "ep5_mean_wall_s": round(sum(e["real_equiv_wall_s"] for e in ep5) / len(ep5), 2) if ep5 else 0.0,
        "ep1_mean_motion_s": round(sum(e["sim_motion_s"] for e in ep1) / len(ep1), 2) if ep1 else 0.0,
        "ep5_mean_motion_s": round(sum(e["sim_motion_s"] for e in ep5) / len(ep5), 2) if ep5 else 0.0,
        "mean_vlm_wall_s": round(sum(e["vlm_wall_s"] for e in episodes) / len(episodes), 3) if episodes else 0.0,
        "total_tokens": sum(e["tokens"] for e in episodes),
        "live_vlm_episodes": live_vlm_episodes,
        "vlm_source": "gemini-ultra-live" if live_vlm_episodes > 0 else ("multimodal-bridge" if bridge_plans else "mock-fallback"),
        "peak_ram_mb": max((e["ram_mb"] for e in episodes), default=0.0),
        "vram_mb": max((e["vram_mb"] for e in episodes), default=0.0),
        "episodes": episodes,
    }
    out_path = ROOT / "artifacts" / "tier2_eval.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-packets", action="store_true")
    ap.add_argument("--mock", action="store_true", help="Run with mock_neon_plan instead of live VLM")
    args = ap.parse_args()
    if args.dump_packets:
        print("PACKETS:", dump_turn0_packets())
    else:
        res = run_tier2(live_vlm=not args.mock)
        print(json.dumps({k: v for k, v in res.items() if k != "episodes"}, indent=2))

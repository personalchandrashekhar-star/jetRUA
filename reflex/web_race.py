"""Solo jetRUA Live Studio (1 Turn-0 Gemini Ultra call + 50Hz local servo, all 4 SO-101 tasks)."""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from aiohttp import WSMsgType, web

from reflex.brain import REFLEX_ROBOT_MODEL, AgyNeonStream, Brain, find_agy_bin, load_priors, save_priors
from reflex.eyes import Eyes
from reflex.sim_bench import HOME_DEG, SO101BenchEnv, TASKS, query_memory_mb
from reflex.spine import Spine
from tests.mock_neon import mock_neon_plan

ROOT = Path(__file__).resolve().parent.parent


class EpisodeAborted(RuntimeError):
    """Raised immediately when reset/stop interrupts an active episode."""


def _fresh_priors(path: Path) -> dict[str, Any]:
    data = {
        "version": 1,
        "active": {
            "cam_xy_residual_m": [0.0, 0.0],
            "cruise_speed_mps": 0.145,
            "parallax_mode": "two_stop",
            "episodes_calibrated": 0,
            "residual_std_m": 1.0,
            "residual_history": [],
        },
        "last_good_snapshot": {},
        "canary": {"promoted": False, "rollback_count": 0, "last_event": "init"},
    }
    save_priors(path, data)
    return data


@dataclass
class AgentState:
    latest_ctrl: np.ndarray
    top_rgb: np.ndarray = field(default_factory=lambda: np.zeros((480, 640, 3), np.uint8))
    som_rgb: np.ndarray | None = None
    wrist_rgb: np.ndarray = field(default_factory=lambda: np.zeros((480, 640, 3), np.uint8))
    persp_rgb: np.ndarray = field(default_factory=lambda: np.zeros((480, 640, 3), np.uint8))
    q_rad: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float64))
    api_calls: int = 0
    fresh_tokens: int = 0
    cached_tokens: int = 0
    vlm_ms: float = 0.0
    vlm_source: str = "idle"
    dag_json: str = "{}"
    status_line: str = "Ready"
    success: bool | None = None
    win_streak: int = 0
    obs_req: bool = False
    pending_steps: int = 0


class _SyncedMjData:
    def __init__(self, m: Any) -> None:
        self.qpos = np.zeros(m.nq, dtype=np.float64)
        self.ctrl = np.zeros(m.nu, dtype=np.float64)
        self.site_xpos = np.zeros((m.nsite, 3), dtype=np.float64)


class RealtimeEnvProxy:
    """Thread-safe MuJoCo proxy routing steps and frames through the single CGL loop."""

    def __init__(self, arena: SoloArena, real_env: SO101BenchEnv, run_id: int) -> None:
        self.arena, self.run_id, self.model = arena, run_id, real_env.model
        self.data = _SyncedMjData(self.model)
        self.cam_pos0, self.cam_quat0 = real_env.cam_pos0.copy(), real_env.cam_quat0.copy()
        self._nom_cams = real_env.nominal_cameras()
        self.ctrl_steps = 0

    def sync_from_real(self, real_env: SO101BenchEnv) -> None:
        self.data.qpos[:] = real_env.data.qpos
        self.data.ctrl[:] = real_env.data.ctrl
        self.data.site_xpos[:] = real_env.data.site_xpos

    def nominal_cameras(self) -> dict[str, Any]:
        return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self._nom_cams.items()}

    def step_ctrl(self, q_rad: np.ndarray) -> None:
        self.arena._worker_step(self.run_id, np.asarray(q_rad, dtype=np.float64))
        self.ctrl_steps += 1

    def observe(self) -> dict[str, Any]:
        return self.arena._worker_observe(self.run_id)


def _draw_som(top_rgb: np.ndarray, obbs: list[dict[str, Any]]) -> np.ndarray:
    img = top_rgb.copy()
    for o in obbs:
        u, v = int(o["uv"][0]), int(o["uv"][1])
        cv2.circle(img, (u, v), 14, (31, 224, 134), 2)
        cv2.putText(img, f"[{o['id']}:{o['color'][0].upper()}]", (max(4, u - 22), max(20, v - 16)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 25, 35), 3)
        cv2.putText(img, f"[{o['id']}:{o['color'][0].upper()}]", (max(4, u - 22), max(20, v - 16)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 240, 90), 1)
    return img


class SoloArena:
    """Token-efficient Solo jetRUA Studio (`1` Turn-0 Ultra call + `50 Hz` local servo)."""

    def __init__(self, priors_path: Path | None = None, fast_sim: bool = False) -> None:
        self.priors_path = priors_path or (ROOT / "artifacts" / "solo_priors.json")
        if not self.priors_path.exists():
            _fresh_priors(self.priors_path)
        self.fast_sim = fast_sim
        self.state_lock = threading.Lock()
        self._ctrl_lock = threading.Lock()
        self.tick_cv = threading.Condition(self.state_lock)
        self.done_event = threading.Event()
        self.cancel_event = threading.Event()
        self._stop_sim = threading.Event()
        self._reset_req = threading.Event()

        self.task = "so101_pick_place"
        self.seed = 42
        self.rig_seed = 1042
        self.episode_num = 1
        self.model_name = REFLEX_ROBOT_MODEL
        self.live_mode = (not fast_sim) and (find_agy_bin() is not None)
        self.status = "idle"
        self.wall_s = 0.0
        self.run_id = 0
        self.auto_left = 0
        self.total_fresh_tokens = 0
        self.ep_history: list[dict[str, Any]] = []
        self.ram_mb, self.vram_mb = query_memory_mb()
        self.agent = AgentState(np.deg2rad(HOME_DEG))
        self.stream: AgyNeonStream | None = None if fast_sim else AgyNeonStream(self.model_name)
        if self.stream is not None and self.live_mode:
            self.stream.warmup_async()

        self._env: SO101BenchEnv | None = None
        self._proxy: RealtimeEnvProxy | None = None
        self._worker: threading.Thread | None = None
        self._frame_seq = 0
        self._sim_ready = threading.Event()
        self._sim_thread = threading.Thread(target=self._arena_loop, daemon=True)
        self._sim_thread.start()
        self._sim_ready.wait(timeout=10.0)

    def _init_env(self) -> None:
        self._env = SO101BenchEnv(self.task, width=640, height=480)
        self._reset_world_locked()

    def _reset_world_locked(self) -> None:
        assert self._env is not None
        if self._env.task != self.task:
            self._env.task = self.task
        self._env.reset(seed=self.seed, rig_seed=self.rig_seed)
        self.wall_s = 0.0
        self._proxy = RealtimeEnvProxy(self, self._env, self.run_id)
        self._proxy.sync_from_real(self._env)
        self.agent = AgentState(self._env.data.ctrl[self._env.act_ids].copy(), status_line="Ready")
        self._capture_views(self._env, include_cams=True, include_persp=True)
        try:
            eyes = Eyes(self._env.nominal_cameras())
            self.agent.som_rgb = _draw_som(self.agent.top_rgb, eyes.extract_top_obbs(self.agent.top_rgb))
        except Exception:
            self.agent.som_rgb = None

    def _capture_views(self, env: SO101BenchEnv, include_cams: bool = True, include_persp: bool = True) -> None:
        if include_cams:
            env.renderer.update_scene(env.data, camera="top_cam")
            self.agent.top_rgb = env.renderer.render().copy()
            env.renderer.update_scene(env.data, camera="wrist_cam")
            self.agent.wrist_rgb = env.renderer.render().copy()
        if include_persp:
            env.renderer.update_scene(env.data, camera="persp_cam")
            self.agent.persp_rgb = env.renderer.render().copy()
        self.agent.q_rad = env.data.qpos[env.qadr].copy()

    def _arena_loop(self) -> None:
        self._init_env()
        self._sim_ready.set()
        next_t = time.perf_counter()
        while not self._stop_sim.is_set():
            with self.state_lock:
                if self._reset_req.is_set():
                    self._reset_world_locked()
                    self._reset_req.clear()
                    self.tick_cv.notify_all()
                    next_t = time.perf_counter()
                if self.status == "running" and not self.done_event.is_set():
                    assert self._env is not None
                    self._env.step_ctrl(self.agent.latest_ctrl)
                    self.wall_s += 0.02
                    self.agent.pending_steps = max(0, self.agent.pending_steps - 1)
                    self._frame_seq += 1
                    cams = self.agent.obs_req or (not self.fast_sim and self._frame_seq % 2 == 0)
                    persp = (not self.fast_sim) and (self._frame_seq % 2 == 0)
                    self._capture_views(self._env, include_cams=cams, include_persp=persp)
                    self.agent.obs_req = False
                    if self._proxy is not None:
                        self._proxy.sync_from_real(self._env)
                    ok, _ = self._env.check_success()
                    self.agent.win_streak = (self.agent.win_streak + 1) if ok else 0
                    if self.agent.win_streak >= 10:
                        self._capture_views(self._env, include_cams=True, include_persp=True)
                        self.agent.success = True
                        self.agent.status_line = f"COMPLETED in {self.wall_s:.2f}s (1 VLM call)"
                        self.status = "finished"
                        self.cancel_event.set()
                        self.done_event.set()
                    self.tick_cv.notify_all()
            if self.fast_sim and self.status == "running":
                time.sleep(0.0002)
            else:
                next_t += 0.02
                rem = next_t - time.perf_counter()
                if rem > 0:
                    time.sleep(min(rem, 0.02))
                else:
                    next_t = time.perf_counter()

    def _worker_step(self, run_id: int, q_rad: np.ndarray) -> None:
        with self.state_lock:
            if run_id != self.run_id or self.done_event.is_set() or self.cancel_event.is_set():
                raise EpisodeAborted()
            self.agent.latest_ctrl = q_rad.copy()
            self.agent.pending_steps += 1
            while self.agent.pending_steps > 0:
                if run_id != self.run_id or self.done_event.is_set() or self.cancel_event.is_set():
                    raise EpisodeAborted()
                self.tick_cv.wait(timeout=0.05)

    def _worker_observe(self, run_id: int) -> dict[str, Any]:
        with self.state_lock:
            if run_id != self.run_id or self.done_event.is_set() or self.cancel_event.is_set():
                raise EpisodeAborted()
            if self.fast_sim:
                self.agent.obs_req = True
                while self.agent.obs_req:
                    if run_id != self.run_id or self.done_event.is_set() or self.cancel_event.is_set():
                        raise EpisodeAborted()
                    self.tick_cv.wait(timeout=0.05)
            return {"top_rgb": self.agent.top_rgb.copy(), "wrist_rgb": self.agent.wrist_rgb.copy(), "q_rad": self.agent.q_rad.copy()}

    def _run_episode(self, proxy: RealtimeEnvProxy, run_id: int, task: str, use_live: bool) -> None:
        brain = Brain(priors_path=self.priors_path, model=self.model_name)
        spine = Spine(proxy)
        obbs: list[dict[str, Any]] = []
        saved = False

        def _commit(ok: bool, res: dict[str, Any] | None = None) -> None:
            nonlocal saved
            with self.state_lock:
                if saved or run_id != self.run_id:
                    return
                saved = True
                ru = res or {"misses": 0, "grasp_history": list(spine.grasp_history)}
                upd = brain.update_priors_sync(ok, ru, obbs)
                self.ep_history.append({
                    "ep": self.episode_num, "task": task, "seed": self.seed,
                    "ok": ok, "wall_s": round(self.wall_s, 2),
                    "fresh_tokens": self.agent.fresh_tokens,
                    "speed": upd["active"]["cruise_speed_mps"],
                    "parallax_mode": upd["active"]["parallax_mode"],
                })
                self.ep_history = self.ep_history[-8:]

        try:
            eyes = Eyes(proxy.nominal_cameras(), priors=brain.priors["active"])
            obs = proxy.observe()
            obbs = eyes.extract_top_obbs(obs["top_rgb"])
            jpg, obb_json = eyes.build_turn0_packet(obs["top_rgb"], obs["wrist_rgb"], obbs)
            som_img = _draw_som(obs["top_rgb"], obbs)

            vlm_box: dict[str, Any] = {}
            vlm_done = threading.Event()

            def _compile_bg() -> None:
                try:
                    d, dt, tk = brain.compile_dag(
                        task, jpg, obb_json,
                        oracle_fn=mock_neon_plan,
                        stream=(self.stream if use_live else None),
                    )
                    vlm_box.update({"dag": d, "dt": dt, "tok": tk, "usage": dict(brain.last_usage)})
                except Exception as exc:
                    vlm_box["err"] = str(exc)
                finally:
                    vlm_done.set()

            with self.state_lock:
                self.agent.som_rgb = som_img
                self.agent.status_line = f"Pre-hover + Turn-0 VLM ({self.model_name if use_live else 'MockNeon'})..."
            threading.Thread(target=_compile_bg, daemon=True).start()

            # Arm immediately glides to ready hover over the workspace while Turn-0 VLM compiles
            t_v0 = time.perf_counter()
            if use_live:
                spine.move_tcp(np.array([0.20, 0.0, 0.145]), 0.0, jaw_val=spine.cfg.jaw_max, speed=0.14)
                while not vlm_done.is_set():
                    if run_id != self.run_id or self.done_event.is_set() or self.cancel_event.is_set():
                        raise EpisodeAborted()
                    with self.state_lock:
                        self.agent.status_line = f"Ultra Turn-0 ({self.model_name})... {time.perf_counter() - t_v0:.1f}s"
                    proxy.step_ctrl(self.agent.latest_ctrl)
            else:
                vlm_done.wait(timeout=2.0)

            dag = vlm_box.get("dag") or {"steps": []}
            if not dag.get("steps"):
                dag = mock_neon_plan(task, obb_json, brain.priors["active"])
            vlm_s = float(vlm_box.get("dt", time.perf_counter() - t_v0))
            tok = int(vlm_box.get("tok", 0))
            usage = vlm_box.get("usage", {})

            with self.state_lock:
                if run_id != self.run_id:
                    return
                self.agent.api_calls = 1
                self.agent.fresh_tokens = tok
                self.total_fresh_tokens += tok
                self.agent.cached_tokens = int(usage.get("cached_tokens", 0))
                self.agent.vlm_ms = round(vlm_s * 1000.0, 1)
                self.agent.vlm_source = str(usage.get("source", "mock"))
                self.agent.dag_json = json.dumps(dag, separators=(",", ":"))
                pm, spd = brain.priors["active"]["parallax_mode"], brain.priors["active"]["cruise_speed_mps"]
                self.agent.status_line = f"50Hz Servo ({pm} @ {spd:.2f}m/s)"

            res = spine.execute_dag(dag, eyes=eyes, priors=brain.priors["active"])
            for _ in range(12):
                if run_id != self.run_id or self.done_event.is_set():
                    break
                proxy.step_ctrl(self.agent.latest_ctrl)
            with self.state_lock:
                ok = bool(self.agent.success) if self.done_event.is_set() else (self._env is not None and self._env.check_success()[0])
                self.agent.success = ok
                if not self.done_event.is_set():
                    self.agent.status_line = f"{'COMPLETED' if ok else 'FINISHED'} in {self.wall_s:.2f}s"
                    self.status = "finished"
                    self.done_event.set()
            _commit(ok, res)
        except EpisodeAborted:
            _commit(bool(self.agent.success))
        except Exception as exc:
            with self.state_lock:
                if run_id == self.run_id:
                    self.agent.status_line = f"Error: {exc}"
                    self.status = "finished"
                    self.done_event.set()
        finally:
            if self.auto_left > 1 and not self.cancel_event.is_set():
                with self.state_lock:
                    self.auto_left -= 1
                threading.Thread(target=lambda: self.start_episode(next_ep=True), daemon=True).start()

    def _stop_worker(self) -> None:
        with self.state_lock:
            self.cancel_event.set()
            self.tick_cv.notify_all()
        w = self._worker
        if w is not None and w.is_alive():
            if self.stream is not None:
                self.stream.abort_and_rewarm()
            w.join(timeout=1.5)
        self._worker = None

    def _swap_stream_if_needed(self, model: str | None, live: bool) -> None:
        old_stream = None
        with self.state_lock:
            if model and model != self.model_name:
                self.model_name = model
                if self.stream is not None:
                    old_stream = self.stream
                    self.stream = AgyNeonStream(self.model_name)
        if old_stream is not None:
            threading.Thread(target=old_stream.close, daemon=True).start()
        if self.stream is not None and live and self.stream.status == "idle":
            self.stream.warmup_async()

    def start_episode(
        self, task: str | None = None, seed: int | None = None, next_ep: bool = False,
        live_mode: bool | None = None, model: str | None = None, auto_count: int | None = None,
    ) -> dict[str, Any]:
        with self._ctrl_lock:
            self._stop_worker()
            use_live = self.live_mode if live_mode is None else bool(live_mode)
            self._swap_stream_if_needed(model, use_live)
            with self.state_lock:
                if task in TASKS:
                    self.task = task
                if next_ep:
                    self.episode_num += 1
                    if seed is None:
                        self.seed += 1
                if seed is not None:
                    self.seed = int(seed)
                if not next_ep:
                    self.rig_seed = 1000 + (self.seed % 100)
                if live_mode is not None:
                    self.live_mode = bool(live_mode)
                if auto_count is not None:
                    self.auto_left = max(0, int(auto_count))
                self.run_id += 1
                rid, cur_task = self.run_id, self.task
                self.done_event.clear()
                self.cancel_event.clear()
                self.status = "idle"
                self._reset_req.set()
                self.tick_cv.notify_all()
            while self._reset_req.is_set():
                time.sleep(0.005)
            with self.state_lock:
                assert self._proxy is not None
                self.status = "running"
                px = self._proxy
                self.tick_cv.notify_all()
            self._worker = threading.Thread(target=self._run_episode, args=(px, rid, cur_task, use_live), daemon=True)
            self._worker.start()
            return self.snapshot_json()

    def reset_priors(self) -> dict[str, Any]:
        with self._ctrl_lock:
            self.auto_left = 0
            self._stop_worker()
            with self.state_lock:
                self.run_id += 1
                self.episode_num = 1
                self.ep_history.clear()
                _fresh_priors(self.priors_path)
                self.status = "idle"
                self.done_event.clear()
                self.cancel_event.clear()
                self._reset_req.set()
                self.tick_cv.notify_all()
            while self._reset_req.is_set():
                time.sleep(0.005)
            return self.snapshot_json()

    def configure(self, live_mode: bool | None = None, model: str | None = None, task: str | None = None) -> dict[str, Any]:
        with self._ctrl_lock:
            use_live = self.live_mode if live_mode is None else bool(live_mode)
            self._swap_stream_if_needed(model, use_live)
            with self.state_lock:
                if task in TASKS:
                    self.task = task
                    self._reset_req.set()
                if live_mode is not None:
                    self.live_mode = bool(live_mode)
                self.tick_cv.notify_all()
        return self.snapshot_json()

    def snapshot_json(self, include_frames: bool = False) -> dict[str, Any]:
        priors = load_priors(self.priors_path)
        self.ram_mb, self.vram_mb = query_memory_mb()
        with self.state_lock:
            out = {
                "status": self.status, "task": self.task, "seed": self.seed, "rig_seed": self.rig_seed,
                "episode": self.episode_num, "live_mode": self.live_mode, "model": self.model_name,
                "ultra_status": (self.stream.status if self.stream else "mock-test"),
                "wall_s": round(self.wall_s, 2), "ram_mb": self.ram_mb, "vram_mb": self.vram_mb,
                "total_fresh_tokens": self.total_fresh_tokens,
                "priors": priors["active"], "canary": priors["canary"], "ep_history": list(self.ep_history),
                "agent": {
                    "api_calls": self.agent.api_calls, "fresh_tokens": self.agent.fresh_tokens,
                    "cached_tokens": self.agent.cached_tokens, "vlm_ms": self.agent.vlm_ms,
                    "vlm_source": self.agent.vlm_source, "dag_json": self.agent.dag_json,
                    "status_line": self.agent.status_line, "success": self.agent.success,
                },
            }
            if include_frames:
                out["frame_b64"] = _encode_studio_frame(self.agent)
            return out

    def close(self) -> None:
        self.auto_left = 0
        self._stop_worker()
        self._stop_sim.set()
        self._sim_thread.join(timeout=2.0)
        if self.stream is not None:
            self.stream.close()
        if self._env is not None:
            self._env.close()


RaceArena = SoloArena
RaceAborted = EpisodeAborted


def _encode_studio_frame(a: AgentState) -> str:
    persp = cv2.resize(a.persp_rgb, (512, 384), interpolation=cv2.INTER_AREA)
    top_src = a.som_rgb if a.som_rgb is not None else a.top_rgb
    top = cv2.resize(top_src, (256, 192), interpolation=cv2.INTER_AREA)
    wrist = cv2.resize(a.wrist_rgb, (256, 192), interpolation=cv2.INTER_AREA)
    cv2.putText(persp, "3D ARENA (SO-101)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 245, 255), 1, cv2.LINE_AA)
    cv2.rectangle(persp, (0, 356), (512, 384), (12, 18, 26), -1)
    cv2.putText(persp, a.status_line[:54], (10, 375), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (31, 224, 134), 1, cv2.LINE_AA)
    cv2.putText(top, "TOP_CAM (SoM)", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 245, 255), 1, cv2.LINE_AA)
    cv2.putText(wrist, "WRIST_CAM (50Hz)", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 245, 255), 1, cv2.LINE_AA)
    canvas = np.hstack([persp, np.vstack([top, wrist])])
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 76])
    return base64.b64encode(jpg.tobytes()).decode("ascii") if ok else ""


STUDIO_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>jetRUA // Gemini Ultra SO-101 Studio</title>
<style>
  :root{--bg:#0b0f14;--card:#121923;--bd:#223042;--txt:#e6edf5;--mut:#8fa3ba;--grn:#1fe086;--amb:#f7b955;--cyn:#4dc4ff;--red:#ff4d5a}
  *{box-sizing:border-box;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,monospace}
  body{margin:0;background:var(--bg);color:var(--txt);padding:16px}
  .bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between;background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:12px 16px;margin-bottom:12px}
  .title{font-size:17px;font-weight:700}.sub{font-size:12px;color:var(--mut)}
  .ctrls{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
  button,select,input{background:#192331;color:var(--txt);border:1px solid var(--bd);border-radius:6px;padding:7px 10px;font-size:12px;cursor:pointer}
  button.primary{background:#12382b;border-color:var(--grn);color:var(--grn);font-weight:700}
  button.fast{background:#14283d;border-color:var(--cyn);color:var(--cyn);font-weight:700}
  button.warn{background:#2d2112;border-color:var(--amb);color:var(--amb)}
  input[type=number]{width:70px;cursor:text}
  .kpis{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin-bottom:12px}
  .kpi{background:var(--card);border:1px solid var(--bd);border-radius:8px;padding:9px 12px}
  .kpi .k{font-size:11px;color:var(--mut)}.kpi .v{font-size:17px;font-weight:700;margin-top:2px}
  .main{display:grid;grid-template-columns:1.55fr 1fr;gap:12px}
  .card{background:var(--card);border:1px solid var(--bd);border-radius:10px;overflow:hidden}
  .vp img{display:block;width:100%;height:auto;background:#06090d}
  .side{padding:14px;display:flex;flex-direction:column;gap:10px}
  pre{margin:0;background:#090d12;border:1px solid var(--bd);border-radius:8px;padding:10px;font-size:11px;white-space:pre-wrap;word-break:break-word;max-height:190px;overflow:auto;color:var(--cyn)}
  .hist{font-size:12px;line-height:1.6}
  .pill{display:inline-block;padding:2px 8px;border-radius:99px;font-size:11px;background:#192638;color:var(--grn)}
</style></head>
<body>
<div class="bar">
  <div><div class="title">jetRUA // Solo Gemini Ultra SO-101 Live Studio</div>
  <div class="sub">Warm stream-json Ultra pipe (0 API keys) + 1 Turn-0 DAG + 12ms d_sandbox + 50Hz local servo</div></div>
  <div class="ctrls">
    <select id="task"><option value="so101_pick_place">so101_pick_place</option><option value="so101_stack_cubes">so101_stack_cubes</option><option value="so101_sort_two">so101_sort_two</option><option value="so101_push_sweep">so101_push_sweep</option></select>
    <select id="model"><option value="gemini-4-neon-low">gemini-4-neon-low</option><option value="gemini-4-hydrogen-low">gemini-4-hydrogen-low</option><option value="gemini-3.8-flash-low">gemini-3.8-flash-low</option></select>
    <label class="sub">Seed <input id="seed" type="number" value="42"></label>
    <button id="runBtn" class="primary">Run Episode 1</button>
    <button id="fastBtn" class="fast">Instant Run (0 Tok)</button>
    <button id="nextBtn">Next Ep (n+1)</button>
    <button id="autoBtn">Auto Ep 1->5</button>
    <button id="resetBtn" class="warn">Reset Priors</button>
    <button id="modeBtn">Mode: Gemini Ultra Live</button>
  </div>
</div>
<div class="kpis">
  <div class="kpi"><div class="k">Wall-Clock</div><div class="v" id="wall">0.00s</div></div>
  <div class="kpi"><div class="k">Ep / Seed</div><div class="v" id="epseed">Ep 1 / #42</div></div>
  <div class="kpi"><div class="k">Ultra Pipe</div><div class="v" id="ust">warming</div></div>
  <div class="kpi"><div class="k">Turn-0 VLM</div><div class="v" id="vlm">0 ms</div></div>
  <div class="kpi"><div class="k">Fresh / Cached Tok</div><div class="v" id="tok">0 / 0</div></div>
  <div class="kpi"><div class="k">RAM / VRAM</div><div class="v" id="mem">0 / 0 MB</div></div>
</div>
<div class="main">
  <div class="card"><div class="vp"><img id="cam"></div></div>
  <div class="card side">
    <div><b>Status:</b> <span class="pill" id="st">Ready</span></div>
    <div><span class="sub">priors.json:</span> <b id="pr">residual [0.0,0.0]mm | two_stop | 0.145 m/s</b></div>
    <div><span class="sub">Turn-0 PrimitiveDAG JSON:</span><pre id="dag">{}</pre></div>
    <div><span class="sub">Episode Compounding Log:</span><div class="hist" id="hist">No episodes run yet.</div></div>
  </div>
</div>
<script>
const $ = (id) => document.getElementById(id);
const setTxt = (id, v) => { const el = $(id); const s = String(v); if (el && el.textContent !== s) el.textContent = s; };
let dirtyUntil = 0;

async function act(kind, extra = {}) {
  dirtyUntil = Date.now() + 700;
  setTxt('st', kind === 'reset_priors' ? 'Resetting priors...' : 'Dispatching...');
  try {
    const seed = parseInt($('seed').value || '42', 10);
    const task = $('task').value;
    const model = $('model').value;
    const res = await fetch('/api/control', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({action: kind, seed, task, model, ...extra}),
    });
    if (!res.ok) setTxt('st', 'HTTP error ' + res.status);
  } catch (e) {
    setTxt('st', 'Control error: ' + e);
  }
}

$('runBtn').addEventListener('click', () => act('start'));
$('fastBtn').addEventListener('click', () => act('start', {live_mode: false}));
$('nextBtn').addEventListener('click', () => act('next_ep'));
$('autoBtn').addEventListener('click', () => act('auto5'));
$('resetBtn').addEventListener('click', () => act('reset_priors'));
$('modeBtn').addEventListener('click', () => act('toggle_mode'));
$('task').addEventListener('change', () => act('set_cfg'));
$('model').addEventListener('change', () => act('set_cfg'));

const ws = new WebSocket((location.protocol === 'https:' ? 'wss' : 'ws') + '://' + location.host + '/ws');
ws.onmessage = (ev) => {
  const d = JSON.parse(ev.data);
  if (d.frame_b64) $('cam').src = 'data:image/jpeg;base64,' + d.frame_b64;
  if (Date.now() > dirtyUntil) {
    if (document.activeElement !== $('seed') && String($('seed').value) !== String(d.seed)) $('seed').value = d.seed;
    if (document.activeElement !== $('task') && $('task').value !== d.task) $('task').value = d.task;
    if (document.activeElement !== $('model') && $('model').value !== d.model) $('model').value = d.model;
  }
  setTxt('runBtn', 'Run Episode ' + d.episode);
  setTxt('wall', d.wall_s.toFixed(2) + 's');
  setTxt('epseed', 'Ep ' + d.episode + ' / #' + d.seed);
  setTxt('ust', d.live_mode ? ('Ultra: ' + d.ultra_status) : 'MockNeon (0 tok)');
  setTxt('vlm', d.agent.vlm_ms + 'ms (' + d.agent.api_calls + ' call)');
  setTxt('tok', d.agent.fresh_tokens + ' / ' + d.agent.cached_tokens);
  setTxt('mem', d.ram_mb + ' / ' + d.vram_mb + ' MB');
  setTxt('modeBtn', d.live_mode ? 'Mode: Gemini Ultra Live' : 'Mode: MockNeon (0 Tok)');
  setTxt('st', d.agent.status_line);
  const r = d.priors.cam_xy_residual_m;
  setTxt('pr', 'Δxy=[' + (r[0]*1000).toFixed(1) + ',' + (r[1]*1000).toFixed(1) + ']mm | ' + d.priors.parallax_mode + ' | ' + d.priors.cruise_speed_mps.toFixed(3) + 'm/s | Canary=' + (d.canary.promoted ? 'ON' : d.canary.last_event));
  setTxt('dag', d.agent.dag_json);
  const h = d.ep_history.length ? d.ep_history.map(e => `Ep${e.ep} [${e.task}] #${e.seed}: ${e.ok?'PASS':'MISS'} in ${e.wall_s}s (${e.fresh_tokens} tok, ${e.parallax_mode})`).join('<br>') : 'No episodes run yet.';
  if ($('hist').innerHTML !== h) $('hist').innerHTML = h;
};
</script></body></html>"""

ARENA_KEY = web.AppKey("arena", SoloArena)


def create_app(arena: SoloArena) -> web.Application:
    app = web.Application()
    app[ARENA_KEY] = arena

    async def index(_: web.Request) -> web.Response:
        return web.Response(text=STUDIO_HTML, content_type="text/html")

    async def api_state(_: web.Request) -> web.Response:
        return web.json_response(arena.snapshot_json(include_frames=False))

    async def api_control(req: web.Request) -> web.Response:
        b = await req.json()
        act, seed, task, model, live = b.get("action"), b.get("seed"), b.get("task"), b.get("model"), b.get("live_mode")
        if act == "start":
            snap = await asyncio.to_thread(arena.start_episode, task, seed, False, live, model, 1)
        elif act == "next_ep":
            snap = await asyncio.to_thread(arena.start_episode, task, None, True, live, model, 1)
        elif act == "auto5":
            snap = await asyncio.to_thread(arena.start_episode, task, seed, False, live, model, 5)
        elif act == "reset_priors":
            snap = await asyncio.to_thread(arena.reset_priors)
        elif act == "toggle_mode":
            snap = await asyncio.to_thread(arena.configure, not arena.live_mode, model, task)
        elif act == "set_cfg":
            snap = await asyncio.to_thread(arena.configure, live, model, task)
        else:
            return web.json_response({"error": "unknown action"}, status=400)
        return web.json_response(snap)

    async def ws_handler(req: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(req)
        alive = True

        async def _recv() -> None:
            nonlocal alive
            async for m in ws:
                if m.type in (WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.ERROR):
                    alive = False
                    break

        rt = asyncio.create_task(_recv())
        try:
            while alive and not ws.closed:
                await ws.send_str(json.dumps(await asyncio.to_thread(arena.snapshot_json, True)))
                await asyncio.sleep(1.0 / 30.0)
        except Exception:
            pass
        finally:
            rt.cancel()
        return ws

    async def _cleanup(_: web.Application) -> None:
        arena.close()

    app.on_cleanup.append(_cleanup)
    app.router.add_get("/", index)
    app.router.add_get("/api/state", api_state)
    app.router.add_post("/api/control", api_control)
    app.router.add_get("/ws", ws_handler)
    return app


def run_server(host: str = "127.0.0.1", port: int = 8080) -> None:
    arena = SoloArena()
    web.run_app(create_app(arena), host=host, port=port, print=lambda s: print(f"[jetRUA.studio] {s}"))


def main() -> int:
    ap = argparse.ArgumentParser(description="jetRUA Solo Gemini Ultra SO-101 Live Studio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()
    run_server(host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

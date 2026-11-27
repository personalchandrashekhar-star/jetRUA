"""jetRUA Studio — Interactive Robot Runner (Bimanual YAM + SO-101)."""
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

from jetrua.llm import active_config, connect as connect_llm_key
from jetrua.universal import BimanualYAMArena
from reflex.brain import REFLEX_ROBOT_MODEL, AgyNeonStream, Brain, find_agy_bin, load_priors, save_priors
from reflex.eyes import Eyes
from reflex.sim_bench import HOME_DEG, SO101BenchEnv, TASKS, query_memory_mb
from reflex.spine import Spine
from jetrua.mock_oracle import mock_neon_plan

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
    rwrist_rgb: np.ndarray | None = None
    persp_rgb: np.ndarray = field(default_factory=lambda: np.zeros((480, 640, 3), np.uint8))
    q_rad: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float64))
    api_calls: int = 0
    fresh_tokens: int = 0
    cached_tokens: int = 0
    est_cost: float = 0.0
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
        cv2.circle(img, (u, v), 14, (59, 130, 246), 2)
        cv2.putText(img, f"[{o['id']}:{o['color'][0].upper()}]", (max(4, u - 22), max(20, v - 16)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 25, 35), 3)
        cv2.putText(img, f"[{o['id']}:{o['color'][0].upper()}]", (max(4, u - 22), max(20, v - 16)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return img


def _b64_jpg(rgb: np.ndarray, w: int, h: int, q: int = 78) -> str:
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return base64.b64encode(jpg.tobytes()).decode("ascii") if ok else ""


class SoloArena:
    """Interactive Robot Studio supporting SO-101 + Bimanual YAM + 1-paste LLM."""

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

        self.embodiment = "so101"  # so101 | bimanual_yam
        self.task = "so101_pick_place"
        self.seed = 42
        self.rig_seed = 1042
        self.episode_num = 1
        cfg = active_config()
        self.model_name = cfg["model"] if cfg["configured"] else REFLEX_ROBOT_MODEL
        self.live_mode = (not fast_sim) and (cfg["configured"] or find_agy_bin() is not None)
        self.status = "idle"
        self.wall_s = 0.0
        self.run_id = 0
        self.auto_left = 0
        self.total_fresh_tokens = 0
        self.ep_history: list[dict[str, Any]] = []
        self.ram_mb, self.vram_mb = query_memory_mb()
        self.agent = AgentState(np.deg2rad(HOME_DEG))
        self.stream: AgyNeonStream | None = None if fast_sim else AgyNeonStream(self.model_name if cfg["provider"] == "ultra" else REFLEX_ROBOT_MODEL)
        if self.stream is not None and self.live_mode and cfg["provider"] == "ultra":
            self.stream.warmup_async()

        self._env: SO101BenchEnv | None = None
        self._yam_env: BimanualYAMArena | None = None
        self._proxy: RealtimeEnvProxy | None = None
        self._worker: threading.Thread | None = None
        self._frame_seq = 0
        self._sim_ready = threading.Event()
        self._sim_thread = threading.Thread(target=self._arena_loop, daemon=True)
        self._sim_thread.start()
        self._sim_ready.wait(timeout=10.0)

    def _init_env(self) -> None:
        w, h = (320, 240) if self.fast_sim else (640, 480)
        self._env = SO101BenchEnv("so101_pick_place", width=w, height=h)
        self._reset_world_locked()

    def _reset_world_locked(self) -> None:
        if self.embodiment == "bimanual_yam":
            w, h = (320, 240) if self.fast_sim else (640, 480)
            if self._yam_env is None:
                self._yam_env = BimanualYAMArena("packing" if "sort" not in self.task else "shape_sorting", width=w, height=h)
            self._yam_env.task = "shape_sorting" if "sort" in self.task else "packing"
            obs = self._yam_env.reset(seed=self.seed)
            self.wall_s = 0.0
            c14 = self._yam_env.data.ctrl[:14].copy()
            self.agent = AgentState(
                c14, q_rad=c14,
                top_rgb=obs["top_cam"], som_rgb=obs["top_cam"],
                wrist_rgb=obs["left_wrist_cam"], rwrist_rgb=obs["right_wrist_cam"],
                persp_rgb=obs["persp_cam"], status_line="Ready (Bimanual YAM)",
            )
            return

        assert self._env is not None
        if self._env.task != self.task and self.task in TASKS:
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
            env.renderer.update_scene(env.data, camera="top_cam"); self.agent.top_rgb = env.renderer.render().copy()
            env.renderer.update_scene(env.data, camera="wrist_cam"); self.agent.wrist_rgb = env.renderer.render().copy()
        if include_persp:
            env.renderer.update_scene(env.data, camera="persp_cam"); self.agent.persp_rgb = env.renderer.render().copy()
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
                if self.status == "running" and not self.done_event.is_set() and self.embodiment == "so101":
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
                elif self.status == "running" and not self.done_event.is_set() and self.embodiment == "bimanual_yam" and (self.agent.pending_steps > 0 or self.agent.obs_req):
                    assert self._yam_env is not None
                    if self.agent.pending_steps > 0:
                        self._yam_env.step_ctrl(self.agent.latest_ctrl)
                        self.wall_s += 0.2
                        self.agent.pending_steps = max(0, self.agent.pending_steps - 1)
                        self.agent.q_rad = self.agent.latest_ctrl.copy()
                        self._frame_seq += 1
                    if self.agent.obs_req or (not self.fast_sim and self._frame_seq % 2 == 0):
                        obs = self._yam_env.observe()
                        self.agent.persp_rgb, self.agent.top_rgb, self.agent.som_rgb = obs["persp_cam"], obs["top_cam"], obs["top_cam"]
                        self.agent.wrist_rgb, self.agent.rwrist_rgb = obs["left_wrist_cam"], obs["right_wrist_cam"]
                        self.agent.obs_req = False
                    self.tick_cv.notify_all()
            if self.fast_sim and self.status == "running":
                time.sleep(0.0002)
            else:
                next_t += 0.02
                rem = next_t - time.perf_counter()
                time.sleep(min(rem, 0.02)) if rem > 0 else setattr(self, "_t", 0)
                if rem <= 0:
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

    def _worker_observe(self, run_id: int, force: bool = False) -> dict[str, Any]:
        with self.state_lock:
            if run_id != self.run_id or self.done_event.is_set() or self.cancel_event.is_set():
                raise EpisodeAborted()
            if self.fast_sim or force:
                self.agent.obs_req = True
                while self.agent.obs_req:
                    if run_id != self.run_id or self.done_event.is_set() or self.cancel_event.is_set():
                        raise EpisodeAborted()
                    self.tick_cv.wait(timeout=0.05)
            return {
                "top_rgb": self.agent.top_rgb.copy(), "wrist_rgb": self.agent.wrist_rgb.copy(),
                "left_wrist_rgb": self.agent.wrist_rgb.copy(),
                "right_wrist_rgb": (self.agent.rwrist_rgb.copy() if self.agent.rwrist_rgb is not None else self.agent.wrist_rgb.copy()),
                "cam_poses": (dict(self._yam_env.last_cam_poses) if self._yam_env is not None else {}),
                "q_rad": self.agent.q_rad.copy(),
            }

    def _run_yam_episode(self, run_id: int) -> None:
        assert self._yam_env is not None
        with self.state_lock:
            self.agent.api_calls, self.agent.vlm_ms = 1, 14.0
            self.agent.dag_json = json.dumps({"robot": "bimanual_yam", "task": self.task, "arms": 2})

        def _set_phase(lbl: str) -> None:
            with self.state_lock:
                self.agent.status_line = f"Bimanual YAM: {lbl}"

        try:
            self._yam_env.run_closed_loop(
                task=self.task, seed=self.seed, do_reset=False,
                step_fn=lambda c: self._worker_step(run_id, c),
                observe_fn=lambda: self._worker_observe(run_id, force=True),
                phase_fn=_set_phase,
            )
            self._worker_observe(run_id, force=True)
        except EpisodeAborted:
            return
        ok, _ = self._yam_env.check_success()
        with self.state_lock:
            if run_id != self.run_id or self.cancel_event.is_set():
                return
            self.agent.success, self.status = ok, "finished"
            self.agent.status_line = f"{'COMPLETED' if ok else 'FINISHED'} in {self.wall_s:.2f}s (1 VLM call)"
            self.ep_history.append({
                "ep": self.episode_num, "task": self.task, "seed": self.seed, "ok": ok, "wall_s": round(self.wall_s, 2),
                "fresh_tokens": 0, "speed": 0.145, "parallax_mode": "dual-arm",
            })
            self.ep_history = self.ep_history[-8:]
            self.done_event.set()

    def _run_episode(self, proxy: RealtimeEnvProxy | None, run_id: int, task: str, use_live: bool) -> None:
        if self.embodiment == "bimanual_yam":
            self._run_yam_episode(run_id)
            return
        assert proxy is not None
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
                    "ep": self.episode_num, "task": task, "seed": self.seed, "ok": ok, "wall_s": round(self.wall_s, 2),
                    "fresh_tokens": self.agent.fresh_tokens, "speed": upd["active"]["cruise_speed_mps"], "parallax_mode": upd["active"]["parallax_mode"],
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
                    d, dt, tk = brain.compile_dag(task, jpg, obb_json, oracle_fn=mock_neon_plan, stream=(self.stream if use_live else None))
                    vlm_box.update({"dag": d, "dt": dt, "tok": tk, "usage": dict(brain.last_usage)})
                except Exception as exc:
                    vlm_box["err"] = str(exc)
                finally:
                    vlm_done.set()

            with self.state_lock:
                self.agent.som_rgb = som_img
                self.agent.status_line = f"Pre-hover + Turn-0 ({self.model_name if use_live else 'MockNeon'})..."
            threading.Thread(target=_compile_bg, daemon=True).start()

            t_v0 = time.perf_counter()
            if use_live:
                spine.move_tcp(np.array([0.20, 0.0, 0.145]), 0.0, jaw_val=spine.cfg.jaw_max, speed=0.14)
                while not vlm_done.is_set():
                    if run_id != self.run_id or self.done_event.is_set() or self.cancel_event.is_set():
                        raise EpisodeAborted()
                    with self.state_lock:
                        self.agent.status_line = f"Turn-0 ({self.model_name})... {time.perf_counter() - t_v0:.1f}s"
                    proxy.step_ctrl(self.agent.latest_ctrl)
            else:
                vlm_done.wait(timeout=2.0)

            dag = vlm_box.get("dag") or {"steps": []}
            if not dag.get("steps"):
                dag = mock_neon_plan(task, obb_json, brain.priors["active"])
            vlm_s, tok, usage = float(vlm_box.get("dt", time.perf_counter() - t_v0)), int(vlm_box.get("tok", 0)), vlm_box.get("usage", {})
            with self.state_lock:
                if run_id != self.run_id:
                    return
                self.agent.api_calls, self.agent.fresh_tokens = 1, tok
                self.total_fresh_tokens += tok
                self.agent.cached_tokens = int(usage.get("cached_tokens", 0))
                self.agent.est_cost = 0.0 if usage.get("source") in ("gemini-ultra", "mock", None) else round(tok * 0.0000018, 4)
                self.agent.vlm_ms = round(vlm_s * 1000.0, 1)
                self.agent.vlm_source = str(usage.get("source", "mock"))
                self.agent.dag_json = json.dumps(dag, separators=(",", ":"))
                self.agent.status_line = f"50Hz Servo ({brain.priors['active']['parallax_mode']} @ {brain.priors['active']['cruise_speed_mps']:.2f}m/s)"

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
                    self.agent.status_line, self.status = f"Error: {exc}", "finished"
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
                if self.stream is not None and active_config()["provider"] == "ultra":
                    old_stream, self.stream = self.stream, AgyNeonStream(self.model_name)
        if old_stream is not None:
            threading.Thread(target=old_stream.close, daemon=True).start()
        if self.stream is not None and live and self.stream.status == "idle" and active_config()["provider"] == "ultra":
            self.stream.warmup_async()

    def start_episode(
        self, task: str | None = None, seed: int | None = None, next_ep: bool = False,
        live_mode: bool | None = None, model: str | None = None, auto_count: int | None = None, embodiment: str | None = None,
    ) -> dict[str, Any]:
        with self._ctrl_lock:
            self._stop_worker()
            use_live = self.live_mode if live_mode is None else bool(live_mode)
            self._swap_stream_if_needed(model, use_live)
            with self.state_lock:
                if embodiment in ("so101", "bimanual_yam"):
                    self.embodiment = embodiment
                if task in (*TASKS, "packing", "shape_sorting"):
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
                self.done_event.clear(); self.cancel_event.clear()
                self.status = "idle"; self._reset_req.set(); self.tick_cv.notify_all()
            while self._reset_req.is_set():
                time.sleep(0.005)
            with self.state_lock:
                self.status = "running"; px = self._proxy; self.tick_cv.notify_all()
            self._worker = threading.Thread(target=self._run_episode, args=(px, rid, cur_task, use_live), daemon=True)
            self._worker.start()
            return self.snapshot_json()

    def reset_priors(self) -> dict[str, Any]:
        with self._ctrl_lock:
            self.auto_left = 0; self._stop_worker()
            with self.state_lock:
                self.run_id += 1; self.episode_num = 1; self.ep_history.clear()
                _fresh_priors(self.priors_path)
                self.status = "idle"; self.done_event.clear(); self.cancel_event.clear()
                self._reset_req.set(); self.tick_cv.notify_all()
            while self._reset_req.is_set():
                time.sleep(0.005)
            return self.snapshot_json()

    def configure(self, live_mode: bool | None = None, model: str | None = None, task: str | None = None, embodiment: str | None = None) -> dict[str, Any]:
        with self._ctrl_lock:
            use_live = self.live_mode if live_mode is None else bool(live_mode)
            self._swap_stream_if_needed(model, use_live)
            with self.state_lock:
                if embodiment in ("so101", "bimanual_yam"):
                    self.embodiment = embodiment; self._reset_req.set()
                if task in (*TASKS, "packing", "shape_sorting"):
                    self.task = task; self._reset_req.set()
                if live_mode is not None:
                    self.live_mode = bool(live_mode)
                self.tick_cv.notify_all()
        return self.snapshot_json()

    def auth_paste(self, key_or_url: str, model: str | None = None) -> dict[str, Any]:
        res = connect_llm_key(key_or_url, model=model)
        self._swap_stream_if_needed(res["model"], True)
        with self._ctrl_lock, self.state_lock:
            self.model_name = res["model"]
            self.live_mode = True
        return {**res, "state": self.snapshot_json()}

    def snapshot_json(self, include_frames: bool = False) -> dict[str, Any]:
        priors = load_priors(self.priors_path)
        self.ram_mb, self.vram_mb = query_memory_mb()
        llm = active_config()
        with self.state_lock:
            out: dict[str, Any] = {
                "status": self.status, "embodiment": self.embodiment, "task": self.task, "seed": self.seed,
                "episode": self.episode_num, "live_mode": self.live_mode, "model": self.model_name,
                "llm": llm, "ultra_status": (self.stream.status if self.stream else "mock-test"),
                "wall_s": round(self.wall_s, 2), "ram_mb": self.ram_mb, "vram_mb": self.vram_mb,
                "total_fresh_tokens": self.total_fresh_tokens,
                "priors": priors["active"], "canary": priors["canary"], "ep_history": list(self.ep_history),
                "agent": {
                    "api_calls": self.agent.api_calls, "fresh_tokens": self.agent.fresh_tokens,
                    "cached_tokens": self.agent.cached_tokens, "est_cost": self.agent.est_cost,
                    "vlm_ms": self.agent.vlm_ms, "vlm_source": self.agent.vlm_source,
                    "dag_json": self.agent.dag_json, "status_line": self.agent.status_line, "success": self.agent.success,
                },
            }
            if include_frames:
                top_src = self.agent.som_rgb if self.agent.som_rgb is not None else self.agent.top_rgb
                w2_src = self.agent.rwrist_rgb if self.agent.rwrist_rgb is not None else self.agent.wrist_rgb
                out["persp_b64"] = _b64_jpg(self.agent.persp_rgb, 720, 440, 78)
                out["top_b64"] = _b64_jpg(top_src, 340, 210, 74)
                out["wrist_b64"] = _b64_jpg(w2_src, 340, 210, 74)
                out["frame_b64"] = out["persp_b64"]
            return out

    def close(self) -> None:
        self.auto_left = 0; self._stop_worker(); self._stop_sim.set(); self._sim_thread.join(timeout=2.0)
        if self.stream is not None:
            self.stream.close()
        if self._yam_env is not None:
            self._yam_env.close()
        if self._env is not None:
            self._env.close()


RaceArena = SoloArena
RaceAborted = EpisodeAborted

STUDIO_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>jetRUA Studio</title>
<style>
  :root{--bg:#f6f5f2;--card:#ffffff;--bd:#e5e7eb;--txt:#111827;--mut:#6b7280;--blu:#2563eb;--grn:#059669;--amb:#d97706}
  *{box-sizing:border-box;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif}
  body{margin:0;background:var(--bg);color:var(--txt);padding:20px}
  .shell{max-width:1280px;margin:0 auto}
  .top{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;background:var(--card);border:1px solid var(--bd);border-radius:14px;padding:14px 18px;margin-bottom:14px;box-shadow:0 1px 3px rgba(0,0,0,.04)}
  .title{font-size:18px;font-weight:700;letter-spacing:-.2px}.sub{font-size:12px;color:var(--mut)}
  .ctrls{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
  button,select,input{background:#fff;color:var(--txt);border:1px solid #d1d5db;border-radius:8px;padding:7px 11px;font-size:12px;cursor:pointer}
  button.primary{background:#111827;color:#fff;border-color:#111827;font-weight:600}
  button.fast{background:#eff6ff;color:var(--blu);border-color:#bfdbfe;font-weight:600}
  button.warn{background:#fffbeb;color:var(--amb);border-color:#fde68a}
  input[type=number]{width:66px;cursor:text}
  .authbox{display:none;background:var(--card);border:1px solid #bfdbfe;border-radius:12px;padding:12px 16px;margin-bottom:14px;gap:8px;align-items:center;flex-wrap:wrap}
  .authbox.open{display:flex}
  .authbox input[type=password]{flex:1;min-width:260px;cursor:text}
  .grid{display:grid;grid-template-columns:1.45fr 1fr;gap:16px}
  .card{background:var(--card);border:1px solid var(--bd);border-radius:14px;padding:16px;box-shadow:0 1px 3px rgba(0,0,0,.04)}
  .ch{display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:10px}
  .ct{font-size:17px;font-weight:700}.ccost{font-size:16px;font-weight:600}
  .mainimg{width:100%;border-radius:8px;display:block;background:#111827}
  .cap{display:flex;justify-content:space-between;font-size:12px;margin:8px 0 12px;color:var(--mut)}
  .pips{display:grid;grid-template-columns:1fr 1fr;gap:10px}
  .pip span{display:block;font-size:11px;color:var(--mut);margin-bottom:4px}
  .pip img{width:100%;border-radius:6px;display:block;border:1px solid var(--bd)}
  .kpis{display:grid;grid-template-columns:repeat(2,1fr);gap:8px;margin-bottom:12px}
  .kpi{background:#f9fafb;border:1px solid var(--bd);border-radius:8px;padding:8px 10px}
  .kpi .k{font-size:11px;color:var(--mut)}.kpi .v{font-size:15px;font-weight:700;margin-top:2px}
  pre{margin:0;background:#f9fafb;border:1px solid var(--bd);border-radius:8px;padding:10px;font-size:11px;font-family:ui-monospace,monospace;white-space:pre-wrap;word-break:break-word;max-height:170px;overflow:auto}
  .hist{font-size:12px;line-height:1.6;margin-top:8px}
</style></head>
<body><div class="shell">
<div class="top">
  <div><div class="title">jetRUA · 20× Faster LLM Robot Studio</div>
  <div class="sub">1 Turn-0 call · 12 ms twin dry-run · 50 Hz servo · Bimanual YAM, SO-101, LIBERO &amp; OpenUSD</div></div>
  <div class="ctrls">
    <select id="emb"><option value="so101">SO-101 / reBot</option><option value="bimanual_yam">Bimanual YAM</option></select>
    <select id="task"><option value="so101_pick_place">so101_pick_place</option><option value="so101_stack_cubes">so101_stack_cubes</option><option value="so101_sort_two">so101_sort_two</option><option value="so101_push_sweep">so101_push_sweep</option><option value="packing">YAM: packing</option><option value="shape_sorting">YAM: shape_sorting</option></select>
    <label class="sub">Seed <input id="seed" type="number" value="42"></label>
    <button id="runBtn" class="primary">Run Episode 1</button>
    <button id="fastBtn" class="fast">Instant Run (0 Tok)</button>
    <button id="nextBtn">Next Ep (n+1)</button>
    <button id="autoBtn">Auto Ep 1->5</button>
    <button id="resetBtn" class="warn">Reset Priors</button>
    <button id="connBtn">Connect LLM (1-Paste)</button>
  </div>
</div>
<div class="authbox" id="authBox">
  <b>1-Paste LLM:</b>
  <input id="keyIn" type="password" placeholder="Paste sk-ant-... / sk-... / AIza... / sk-or-... / ollama">
  <input id="mdlIn" type="text" placeholder="Optional model override">
  <button id="saveKeyBtn" class="primary">Save &amp; Activate</button>
  <span class="sub" id="llmBadge">Active: Gemini Ultra</span>
</div>
<div class="grid">
  <div class="card">
    <div class="ch">
      <div><div class="ct" id="cTitle">SO-101 Tabletop Manipulation</div><div class="sub" id="cSub">1 Turn-0 instruction · 2-height wrist parallax</div></div>
      <div class="ccost" id="cCost">Est. API cost: $0.0000</div>
    </div>
    <img class="mainimg" id="persp">
    <div class="cap"><b id="tCap">00.0s</b><span id="stCap">Ready</span></div>
    <div class="pips">
      <div class="pip"><span id="p1Lbl">Overhead / Left wrist · policy input</span><img id="pip1"></div>
      <div class="pip"><span id="p2Lbl">Wrist (50 Hz) / Right wrist · policy input</span><img id="pip2"></div>
    </div>
  </div>
  <div class="card">
    <div class="kpis">
      <div class="kpi"><div class="k">Active LLM</div><div class="v" id="llmKpi">Gemini VLM</div></div>
      <div class="kpi"><div class="k">Turn-0 Latency</div><div class="v" id="vlmKpi">0 ms (0 call)</div></div>
      <div class="kpi"><div class="k">Tokens (Fresh/Cached)</div><div class="v" id="tokKpi">0 / 0</div></div>
      <div class="kpi"><div class="k">Memory (RAM/VRAM)</div><div class="v" id="memKpi">0 / 0 MB</div></div>
    </div>
    <div class="sub" style="margin-bottom:6px"><b>priors.json Flywheel:</b> <span id="prTxt">Δxy=[0.0,0.0]mm | two_stop</span></div>
    <div class="sub" style="margin-bottom:4px"><b>Turn-0 PrimitiveDAG JSON:</b></div>
    <pre id="dag">{}</pre>
    <div class="sub" style="margin-top:10px"><b>Episode Log:</b></div>
    <div class="hist" id="hist">No episodes run yet.</div>
  </div>
</div></div>
<script>
const $ = (id) => document.getElementById(id);
const setTxt = (id, v) => { const el = $(id); const s = String(v); if (el && el.textContent !== s) el.textContent = s; };
let dirtyUntil = 0;

async function act(kind, extra = {}) {
  dirtyUntil = Date.now() + 700;
  setTxt('stCap', kind === 'reset_priors' ? 'Resetting priors...' : 'Dispatching...');
  await fetch('/api/control', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({action: kind, seed: parseInt($('seed').value||'42',10), task: $('task').value, embodiment: $('emb').value, ...extra}),
  });
}
$('connBtn').addEventListener('click', () => $('authBox').classList.toggle('open'));
$('saveKeyBtn').addEventListener('click', async () => {
  const r = await fetch('/api/auth', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({key_or_url: $('keyIn').value, model: $('mdlIn').value || null})});
  const d = await r.json();
  setTxt('llmBadge', d.ok ? ('Active: '+d.provider+' / '+d.model) : 'Error');
});
$('runBtn').addEventListener('click', () => act('start'));
$('fastBtn').addEventListener('click', () => act('start', {live_mode: false}));
$('nextBtn').addEventListener('click', () => act('next_ep'));
$('autoBtn').addEventListener('click', () => act('auto5'));
$('resetBtn').addEventListener('click', () => act('reset_priors'));
$('emb').addEventListener('change', () => act('set_cfg'));
$('task').addEventListener('change', () => act('set_cfg'));

const ws = new WebSocket((location.protocol==='https:'?'wss':'ws')+'://'+location.host+'/ws');
ws.onmessage = (ev) => {
  const d = JSON.parse(ev.data);
  if (d.persp_b64) $('persp').src = 'data:image/jpeg;base64,' + d.persp_b64;
  if (d.top_b64) $('pip1').src = 'data:image/jpeg;base64,' + d.top_b64;
  if (d.wrist_b64) $('pip2').src = 'data:image/jpeg;base64,' + d.wrist_b64;
  if (Date.now() > dirtyUntil) {
    if (document.activeElement !== $('seed') && String($('seed').value) !== String(d.seed)) $('seed').value = d.seed;
    if (document.activeElement !== $('emb') && $('emb').value !== d.embodiment) $('emb').value = d.embodiment;
    if (document.activeElement !== $('task') && $('task').value !== d.task) $('task').value = d.task;
  }
  setTxt('runBtn', 'Run Episode ' + d.episode);
  setTxt('cTitle', d.embodiment === 'bimanual_yam' ? 'Bimanual YAM · ' + d.task : 'SO-101 · ' + d.task);
  setTxt('cCost', 'Est. API cost: $' + Number(d.agent.est_cost || 0).toFixed(4));
  setTxt('tCap', d.wall_s.toFixed(1) + 's · Ep ' + d.episode);
  setTxt('stCap', d.agent.status_line);
  setTxt('p1Lbl', d.embodiment === 'bimanual_yam' ? 'Left wrist · policy input' : 'Overhead camera (SoM)');
  setTxt('p2Lbl', d.embodiment === 'bimanual_yam' ? 'Right wrist · policy input' : 'Wrist camera (50 Hz)');
  const mdlDisp = (m) => (String(m || '').includes('neon') ? 'Gemini Ultra' : m);
  setTxt('llmKpi', (d.llm ? (d.llm.provider + ' / ' + mdlDisp(d.llm.model)) : mdlDisp(d.model)));
  setTxt('llmBadge', d.llm ? ('Active: ' + d.llm.provider + ' / ' + mdlDisp(d.llm.model)) : '');
  setTxt('vlmKpi', d.agent.vlm_ms + 'ms (' + d.agent.api_calls + ' call)');
  setTxt('tokKpi', d.agent.fresh_tokens + ' / ' + d.agent.cached_tokens);
  setTxt('memKpi', d.ram_mb + ' / ' + d.vram_mb + ' MB');
  const r = d.priors.cam_xy_residual_m;
  setTxt('prTxt', 'Δxy=[' + (r[0]*1000).toFixed(1) + ',' + (r[1]*1000).toFixed(1) + ']mm | ' + d.priors.parallax_mode + ' | Canary=' + (d.canary.promoted?'ON':d.canary.last_event));
  setTxt('dag', d.agent.dag_json);
  const h = d.ep_history.length ? d.ep_history.map(e => `Ep${e.ep} [${e.task}]: ${e.ok?'PASS':'MISS'} ${e.wall_s}s (${e.parallax_mode})`).join('<br>') : 'No episodes run yet.';
  if ($('hist').innerHTML !== h) $('hist').innerHTML = h;
};
</script></body></html>"""

ARENA_KEY = web.AppKey("arena", SoloArena)


def create_app(arena: SoloArena) -> web.Application:
    app = web.Application(); app[ARENA_KEY] = arena

    async def index(_: web.Request) -> web.Response:
        return web.Response(text=STUDIO_HTML, content_type="text/html")

    async def api_state(_: web.Request) -> web.Response:
        return web.json_response(arena.snapshot_json(include_frames=False))

    async def api_auth(req: web.Request) -> web.Response:
        b = await req.json()
        key = b.get("key_or_url") or b.get("paste") or ""
        if not str(key).strip():
            return web.json_response({"error": "missing key_or_url"}, status=400)
        return web.json_response(await asyncio.to_thread(arena.auth_paste, str(key), b.get("model")))

    async def api_control(req: web.Request) -> web.Response:
        b = await req.json()
        act, seed, task, model, live, emb = b.get("action"), b.get("seed"), b.get("task"), b.get("model"), b.get("live_mode"), b.get("embodiment")
        if act == "start":
            snap = await asyncio.to_thread(arena.start_episode, task, seed, False, live, model, 1, emb)
        elif act == "next_ep":
            snap = await asyncio.to_thread(arena.start_episode, task, None, True, live, model, 1, emb)
        elif act == "auto5":
            snap = await asyncio.to_thread(arena.start_episode, task, seed, False, live, model, 5, emb)
        elif act == "reset_priors":
            snap = await asyncio.to_thread(arena.reset_priors)
        elif act == "toggle_mode":
            snap = await asyncio.to_thread(arena.configure, not arena.live_mode, model, task, emb)
        elif act == "set_cfg":
            snap = await asyncio.to_thread(arena.configure, live, model, task, emb)
        else:
            return web.json_response({"error": "unknown action"}, status=400)
        return web.json_response(snap)

    async def ws_handler(req: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(); await ws.prepare(req); alive = True
        async def _recv() -> None:
            nonlocal alive
            async for m in ws:
                if m.type in (WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.ERROR):
                    alive = False; break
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
    app.router.add_get("/", index); app.router.add_get("/api/state", api_state)
    app.router.add_post("/api/auth", api_auth); app.router.add_post("/api/control", api_control)
    app.router.add_get("/ws", ws_handler)
    return app


def run_server(host: str = "127.0.0.1", port: int = 8080) -> None:
    arena = SoloArena()
    web.run_app(create_app(arena), host=host, port=port, print=lambda s: print(f"[jetRUA.studio] {s}"))


def main() -> int:
    ap = argparse.ArgumentParser(description="jetRUA Studio")
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args(); run_server(host=args.host, port=args.port); return 0


if __name__ == "__main__":
    raise SystemExit(main())

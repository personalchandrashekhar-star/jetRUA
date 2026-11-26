"""Apples-to-Apples SO-101 Sudden-Death Web Race GUI (Raw Gemini Neon vs Reflex)."""
from __future__ import annotations

import argparse
import asyncio
import base64
import copy
import json
import os
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np
from aiohttp import WSMsgType, web

from reflex.brain import REFLEX_ROBOT_MODEL, Brain, load_priors, save_priors
from reflex.eyes import Eyes
from reflex.sim_bench import HOME_DEG, SO101BenchEnv, query_memory_mb
from reflex.spine import Spine
from tests.mock_neon import mock_neon_plan

ROOT = Path(__file__).resolve().parent.parent


class RaceAborted(RuntimeError):
    """Raised immediately when sudden-death or user reset halts a worker."""


def _fresh_race_priors(path: Path) -> dict[str, Any]:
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
class PanelRuntime:
    name: str
    label: str
    latest_ctrl: np.ndarray
    top_rgb: np.ndarray = field(default_factory=lambda: np.zeros((480, 640, 3), np.uint8))
    wrist_rgb: np.ndarray = field(default_factory=lambda: np.zeros((480, 640, 3), np.uint8))
    persp_rgb: np.ndarray = field(default_factory=lambda: np.zeros((360, 480, 3), np.uint8))
    q_rad: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float64))
    cube_pos: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    bin_pos: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    tcp_pos: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    cube_vel: float = 0.0
    jaw_deg: float = 45.0
    win_streak: int = 0
    waiting_on_cloud: bool = False
    frozen_cloud_s: float = 0.0
    api_calls: int = 0
    api_turn: int = 0
    tokens_used: int = 0
    status_line: str = "Idle"
    winner: bool | None = None
    halt_reason: str = ""
    dist_to_goal_cm: float = 0.0
    obs_req: bool = False
    pending_steps: int = 0


class _SyncedMjData:
    """Thread-safe MuJoCo data mirror exposing qpos/ctrl needed by Spine & Eyes."""

    def __init__(self, m: mujoco.MjModel) -> None:
        self.qpos = np.zeros(m.nq, dtype=np.float64)
        self.ctrl = np.zeros(m.nu, dtype=np.float64)
        self.site_xpos = np.zeros((m.nsite, 3), dtype=np.float64)


class RealtimeEnvProxy:
    """Thread-safe proxy routing control & observations through the single CGL physics loop."""

    def __init__(self, arena: RaceArena, panel: PanelRuntime, real_env: SO101BenchEnv, run_id: int) -> None:
        self.arena = arena
        self.panel = panel
        self.run_id = run_id
        self.model = real_env.model
        self.data = _SyncedMjData(self.model)
        self.cam_pos0 = real_env.cam_pos0.copy()
        self.cam_quat0 = real_env.cam_quat0.copy()
        self._nom_cams = real_env.nominal_cameras()
        self.cube_dof = int(self.model.jnt_dofadr[self.model.body_jntadr[self.model.body("cube_red").id]])
        self.ctrl_steps = 0

    def sync_from_real(self, real_env: SO101BenchEnv) -> None:
        self.data.qpos[:] = real_env.data.qpos
        self.data.ctrl[:] = real_env.data.ctrl
        self.data.site_xpos[:] = real_env.data.site_xpos

    def nominal_cameras(self) -> dict[str, Any]:
        return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self._nom_cams.items()}

    def step_ctrl(self, q_rad: np.ndarray) -> None:
        self.arena._worker_step(self.panel, self.run_id, np.asarray(q_rad, dtype=np.float64))
        self.ctrl_steps += 1

    def observe(self) -> dict[str, Any]:
        return self.arena._worker_observe(self.panel, self.run_id)

    def body_pos(self, name: str) -> np.ndarray:
        with self.arena.state_lock:
            return self.panel.cube_pos.copy() if name == "cube_red" else self.panel.bin_pos.copy()


def _live_raw_neon_waypoint(
    top_rgb: np.ndarray, obbs: list[dict[str, Any]], jaw_deg: float, held: bool, model_name: str
) -> tuple[dict[str, Any] | None, int]:
    """Call Live Gemini Neon for a single synchronous naive Cartesian waypoint (no parallax/priors)."""
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        return None, 0
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(cv2.resize(top_rgb, (512, 512)), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 75])
    if not ok:
        return None, 0
    prompt = (
        f"You control an SO-101 arm step-by-step (no wrist servo). jaw_deg={jaw_deg:.1f} held={held} obbs={json.dumps(obbs)}. "
        "Return ONLY JSON {\"op\":\"move|pick|place\",\"xyz\":[x,y,z],\"yaw\":rad}."
    )
    body = json.dumps({
        "contents": [{"parts": [
            {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(jpg.tobytes()).decode()}},
            {"text": prompt},
        ]}],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 120},
    }).encode()
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}",
        data=body, headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=6.0) as resp:
        data = json.loads(resp.read().decode())
    txt = data["candidates"][0]["content"]["parts"][0]["text"]
    tok = int(data.get("usageMetadata", {}).get("totalTokenCount", 520) or 520)
    m = json.loads(txt[txt.find("{"):txt.rfind("}") + 1])
    return m, tok


class RaceArena:
    """Dual unpaused 50Hz SO-101 race arena with atomic sudden-death termination."""

    def __init__(self, priors_path: Path | None = None, fast_sim: bool = False) -> None:
        self.priors_path = priors_path or (ROOT / "artifacts" / "web_race_priors.json")
        if not self.priors_path.exists():
            _fresh_race_priors(self.priors_path)
        self.fast_sim = fast_sim
        self.state_lock = threading.Lock()
        self.sudden_death_lock = threading.Lock()
        self._ctrl_lock = threading.Lock()
        self._right_commit_fn: Any = None
        self.tick_cv = threading.Condition(self.state_lock)
        self.race_finished_event = threading.Event()
        self.cancel_event = threading.Event()
        self._stop_sim = threading.Event()
        self._reset_req = threading.Event()

        self.seed = 42
        self.rig_seed = 1042
        self.episode_num = 1
        self.live_mode = False
        self.status = "idle"  # idle | running | finished
        self.winner: str | None = None
        self.finish_wall_s: float = 0.0
        self.wall_s: float = 0.0
        self.run_id: int = 0
        self.ep_history: list[dict[str, Any]] = []
        self.ram_mb, self.vram_mb = query_memory_mb()

        home_rad = np.deg2rad(HOME_DEG)
        self.left = PanelRuntime("left", "Raw Gemini Neon (Sync Loop)", home_rad.copy())
        self.right = PanelRuntime("right", "Gemini Neon + jetRUA", home_rad.copy())

        self._left_env: SO101BenchEnv | None = None
        self._right_env: SO101BenchEnv | None = None
        self._persp_renderer: mujoco.Renderer | None = None
        self._left_proxy: RealtimeEnvProxy | None = None
        self._right_proxy: RealtimeEnvProxy | None = None
        self._worker_threads: list[threading.Thread] = []
        self._frame_seq = 0
        self._sim_ready = threading.Event()
        self._sim_thread = threading.Thread(target=self._arena_loop, daemon=True)
        self._sim_thread.start()
        self._sim_ready.wait(timeout=10.0)

    def _init_envs(self) -> None:
        self._left_env = SO101BenchEnv("so101_pick_place", width=640, height=480)
        self._right_env = SO101BenchEnv("so101_pick_place", width=640, height=480)
        # Share 1 offscreen OpenGL renderer across both worlds to keep RSS well under 1 GB
        self._right_env.renderer.close()
        self._right_env.renderer = self._left_env.renderer
        self._persp_renderer = self._left_env.renderer
        self._reset_worlds_locked(self.seed, self.rig_seed)

    def _reset_worlds_locked(self, seed: int, rig_seed: int) -> None:
        assert self._left_env is not None and self._right_env is not None
        self._left_env.reset(seed=seed, rig_seed=rig_seed)
        self._right_env.reset(seed=seed, rig_seed=rig_seed)
        self.wall_s = 0.0
        self.finish_wall_s = 0.0
        self.winner = None
        self._left_proxy = RealtimeEnvProxy(self, self.left, self._left_env, self.run_id)
        self._right_proxy = RealtimeEnvProxy(self, self.right, self._right_env, self.run_id)
        self._left_proxy.sync_from_real(self._left_env)
        self._right_proxy.sync_from_real(self._right_env)
        for panel, env in ((self.left, self._left_env), (self.right, self._right_env)):
            panel.latest_ctrl = env.data.ctrl[env.act_ids].copy()
            panel.win_streak = 0
            panel.waiting_on_cloud = False
            panel.frozen_cloud_s = 0.0
            panel.api_calls = 0
            panel.api_turn = 0
            panel.tokens_used = 0
            panel.status_line = "Ready"
            panel.winner = None
            panel.halt_reason = ""
            panel.pending_steps = 0
            self._capture_panel_views(panel, env, include_persp=True)

    def _capture_panel_views(self, panel: PanelRuntime, env: SO101BenchEnv, include_cams: bool = True, include_persp: bool = True) -> None:
        if include_cams:
            env.renderer.update_scene(env.data, camera="top_cam")
            panel.top_rgb = env.renderer.render().copy()
            env.renderer.update_scene(env.data, camera="wrist_cam")
            panel.wrist_rgb = env.renderer.render().copy()
        if include_persp and self._persp_renderer is not None:
            self._persp_renderer.update_scene(env.data, camera="persp_cam")
            panel.persp_rgb = self._persp_renderer.render().copy()
        panel.q_rad = env.data.qpos[env.qadr].copy()
        panel.cube_pos = env.body_pos("cube_red")
        panel.bin_pos = env.body_pos("bin")
        panel.tcp_pos = env.data.site_xpos[env.grip_site_id].copy()
        panel.dist_to_goal_cm = round(float(np.linalg.norm(panel.cube_pos[:2] - panel.bin_pos[:2]) * 100.0), 1)
        dof = int(env.model.jnt_dofadr[env.model.body_jntadr[env.model.body("cube_red").id]])
        panel.cube_vel = float(np.linalg.norm(env.data.qvel[dof : dof + 3]))
        q_g = float(env.data.qpos[env.qadr[-1]])
        panel.jaw_deg = float(6.0 + np.rad2deg(q_g - float(env.model.actuator_ctrlrange[env.act_ids[-1], 0])))

    def _check_sudden_death(self, panel: PanelRuntime, other: PanelRuntime) -> bool:
        c, b, tcp = panel.cube_pos, panel.bin_pos, panel.tcp_pos
        cube_in_zone = abs(c[0] - b[0]) < 0.045 and abs(c[1] - b[1]) < 0.045 and 0.005 <= c[2] < 0.055
        gripper_open = panel.jaw_deg > 22.0 and float(np.linalg.norm(tcp - c)) > 0.032
        settled = panel.cube_vel < 0.01
        panel.win_streak = (panel.win_streak + 1) if (cube_in_zone and gripper_open and settled) else 0
        if panel.win_streak < 10:
            return False

        with self.sudden_death_lock:
            if self.race_finished_event.is_set() or self.status != "running":
                return True
            self.race_finished_event.set()
            self.cancel_event.set()
            self.status = "finished"
            self.winner = panel.name
            self.finish_wall_s = round(self.wall_s, 3)
            panel.winner = True
            panel.status_line = f"WINNER in {self.finish_wall_s:.2f}s"
            other.winner = False
            turn_tag = max(1, other.api_turn)
            if other.waiting_on_cloud:
                other.halt_reason = f"HALTED MID-TASK (Distance to goal: {other.dist_to_goal_cm:.1f} cm | Frozen in API Turn #{turn_tag})"
            else:
                other.halt_reason = f"HALTED MID-TASK (Distance to goal: {other.dist_to_goal_cm:.1f} cm | Halted in API Turn #{turn_tag})"
            other.status_line = other.halt_reason
            if panel is self.right and self._right_commit_fn is not None:
                self._right_commit_fn()
            self._capture_panel_views(self.left, self._left_env, include_persp=True)
            self._capture_panel_views(self.right, self._right_env, include_persp=True)
            self.race_finished_event.set()
            self.tick_cv.notify_all()
            return True

    def _arena_loop(self) -> None:
        self._init_envs()
        self._sim_ready.set()
        next_t = time.perf_counter()
        while not self._stop_sim.is_set():
            with self.state_lock:
                if self._reset_req.is_set():
                    self._reset_worlds_locked(self.seed, self.rig_seed)
                    self._reset_req.clear()
                    self.tick_cv.notify_all()
                    next_t = time.perf_counter()

                if self.status == "running" and not self.race_finished_event.is_set():
                    assert self._left_env is not None and self._right_env is not None
                    self._left_env.step_ctrl(self.left.latest_ctrl)
                    self._right_env.step_ctrl(self.right.latest_ctrl)
                    self.wall_s += 0.02
                    if self.left.waiting_on_cloud:
                        self.left.frozen_cloud_s += 0.02
                    if self.right.waiting_on_cloud:
                        self.right.frozen_cloud_s += 0.02
                    self.left.pending_steps = max(0, self.left.pending_steps - 1)
                    self.right.pending_steps = max(0, self.right.pending_steps - 1)
                    self._frame_seq += 1
                    l_cam = self.left.obs_req or (not self.fast_sim and self._frame_seq % 2 == 0)
                    r_cam = self.right.obs_req or (not self.fast_sim and self._frame_seq % 2 == 0)
                    render_persp = (not self.fast_sim) and (self._frame_seq % 2 == 0)
                    self._capture_panel_views(self.left, self._left_env, include_cams=l_cam, include_persp=render_persp)
                    self._capture_panel_views(self.right, self._right_env, include_cams=r_cam, include_persp=render_persp)
                    self.left.obs_req = False
                    self.right.obs_req = False
                    if self._left_proxy is not None:
                        self._left_proxy.sync_from_real(self._left_env)
                    if self._right_proxy is not None:
                        self._right_proxy.sync_from_real(self._right_env)

                    # Simultaneous tie-break favors closer cube-to-bin distance cleanly inside lock
                    l_ready = abs(self.left.cube_pos[0] - self.left.bin_pos[0]) < 0.045 and self.left.win_streak >= 9
                    order = ((self.left, self.right), (self.right, self.left)) if (
                        l_ready and self.left.dist_to_goal_cm <= self.right.dist_to_goal_cm
                    ) else ((self.right, self.left), (self.left, self.right))
                    for a, b in order:
                        if self._check_sudden_death(a, b):
                            break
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

    def _worker_step(self, panel: PanelRuntime, run_id: int, q_rad: np.ndarray) -> None:
        with self.state_lock:
            if run_id != self.run_id or self.race_finished_event.is_set() or self.cancel_event.is_set():
                raise RaceAborted()
            panel.latest_ctrl = q_rad.copy()
            panel.pending_steps += 1
            while panel.pending_steps > 0:
                if run_id != self.run_id or self.race_finished_event.is_set() or self.cancel_event.is_set():
                    raise RaceAborted()
                self.tick_cv.wait(timeout=0.05)

    def _worker_observe(self, panel: PanelRuntime, run_id: int) -> dict[str, Any]:
        with self.state_lock:
            if run_id != self.run_id or self.race_finished_event.is_set() or self.cancel_event.is_set():
                raise RaceAborted()
            if self.fast_sim:
                panel.obs_req = True
                while panel.obs_req:
                    if run_id != self.run_id or self.race_finished_event.is_set() or self.cancel_event.is_set():
                        raise RaceAborted()
                    self.tick_cv.wait(timeout=0.05)
            return {"top_rgb": panel.top_rgb.copy(), "wrist_rgb": panel.wrist_rgb.copy(), "q_rad": panel.q_rad.copy()}

    def _cancellable_cloud_wait(self, panel: PanelRuntime, run_id: int, duration_s: float) -> None:
        with self.state_lock:
            panel.waiting_on_cloud = True
            start_wall = self.wall_s
        target_s = 0.35 if self.fast_sim else duration_s
        try:
            with self.state_lock:
                while (self.wall_s - start_wall) < target_s:
                    if run_id != self.run_id or self.race_finished_event.is_set() or self.cancel_event.is_set():
                        raise RaceAborted()
                    self.tick_cv.wait(timeout=0.05)
        finally:
            with self.state_lock:
                if run_id == self.run_id:
                    panel.waiting_on_cloud = False

    def _run_left_raw_neon(self, proxy: RealtimeEnvProxy, run_id: int) -> None:
        """Left Panel: Naive synchronous Gemini Neon stop-and-think waypoint loop."""
        panel = self.left
        try:
            spine = Spine(proxy)
            eyes = Eyes(proxy.nominal_cameras())  # Raw uncalibrated projection only (NO parallax, NO priors)
            phase = "approach_cube"
            held = False
            while not (self.race_finished_event.is_set() or self.cancel_event.is_set()):
                if run_id != self.run_id:
                    return
                obs = proxy.observe()
                with self.state_lock:
                    panel.api_calls += 1
                    panel.api_turn += 1
                    panel.status_line = f"Frozen waiting on Cloud Turn #{panel.api_turn}..."
                    turn_no = panel.api_turn

                if self.live_mode and (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
                    with self.state_lock:
                        panel.waiting_on_cloud = True
                    try:
                        obbs = eyes.extract_top_obbs(obs["top_rgb"])
                        wp, tok = _live_raw_neon_waypoint(obs["top_rgb"], obbs, panel.jaw_deg, held, REFLEX_ROBOT_MODEL)
                    finally:
                        with self.state_lock:
                            if run_id == self.run_id:
                                panel.waiting_on_cloud = False
                    if wp and run_id == self.run_id:
                        with self.state_lock:
                            if run_id == self.run_id:
                                panel.tokens_used += tok
                else:
                    self._cancellable_cloud_wait(panel, run_id, 1.35)
                    obbs = eyes.extract_top_obbs(obs["top_rgb"])
                    wp = None

                if run_id != self.run_id or self.race_finished_event.is_set() or self.cancel_event.is_set():
                    return

                red = next((o for o in obbs if o["color"] == "red" and o["kind"] == "cube"), None)
                green_bin = next((o for o in obbs if o["kind"] == "bin"), None)
                c_xyz = wp["xyz"] if (wp and "xyz" in wp) else (red["xyz"] if red else [0.22, -0.04, 0.018])
                b_xyz = green_bin["xyz"] if green_bin else [0.22, 0.12, 0.036]
                yaw = float(wp.get("yaw", 0.0)) if wp else float(red["yaw"] if red else 0.0)

                with self.state_lock:
                    panel.status_line = f"Executing open-loop Turn #{turn_no} ({phase})"

                if phase == "approach_cube":
                    spine.move_tcp(np.array([c_xyz[0], c_xyz[1], 0.12]), yaw, jaw_val=spine.cfg.jaw_max, speed=0.14)
                    phase = "descend_grasp"
                elif phase == "descend_grasp":
                    spine.move_tcp(np.array([c_xyz[0], c_xyz[1], 0.018]), yaw, jaw_val=spine.cfg.jaw_max, speed=0.10)
                    held, _ = spine.grasp_until_stall()
                    phase = "lift_cube" if held else "recover_hover"
                elif phase == "recover_hover":
                    spine.move_tcp(np.array([0.19, -0.02, 0.15]), 0.0, jaw_val=spine.cfg.jaw_max, speed=0.15)
                    phase = "approach_cube"
                elif phase == "lift_cube":
                    spine.move_tcp(np.array([c_xyz[0], c_xyz[1], 0.125]), yaw, jaw_val=spine.cfg.jaw_min, speed=0.14)
                    held = spine.jaw_value() > (spine.cfg.jaw_min + spine.cfg.stall_delta)
                    phase = "move_to_bin" if held else "approach_cube"
                elif phase == "move_to_bin":
                    spine.move_tcp(np.array([b_xyz[0], b_xyz[1], 0.125]), 0.0, jaw_val=spine.cfg.jaw_min, speed=0.14)
                    phase = "place_release"
                elif phase == "place_release":
                    spine.move_tcp(np.array([b_xyz[0], b_xyz[1], 0.042]), 0.0, jaw_val=spine.cfg.jaw_min, speed=0.09)
                    q_arm = spine.d_real.qpos[spine.qadr[: spine.n_arm]].copy()
                    for _ in range(14):
                        proxy.step_ctrl(np.append(q_arm, spine.jaw_to_ctrl(spine.cfg.jaw_max * 0.7)))
                    spine.move_tcp(np.array([b_xyz[0], b_xyz[1], 0.125]), 0.0, jaw_val=spine.cfg.jaw_max, speed=0.14)
                    phase = "done_wait"
                else:
                    proxy.step_ctrl(panel.latest_ctrl)
        except RaceAborted:
            return
        except Exception as exc:
            with self.state_lock:
                if run_id == self.run_id and not self.race_finished_event.is_set():
                    panel.status_line = f"Error: {exc}"

    def _run_right_reflex(self, proxy: RealtimeEnvProxy, run_id: int) -> None:
        """Right Panel: Turn-0 Gemini Neon + 12ms d_sandbox + 50Hz parallax wrist servo + priors.json."""
        panel = self.right
        brain = Brain(priors_path=self.priors_path)
        spine = Spine(proxy)
        obbs: list[dict[str, Any]] = []
        priors_saved = False

        def _commit_winner_priors(ok: bool = True, res: dict[str, Any] | None = None) -> None:
            nonlocal priors_saved
            res_use = res or {"misses": 0, "grasp_history": list(spine.grasp_history)}
            if priors_saved or run_id != self.run_id or not res_use.get("grasp_history"):
                return
            priors_saved = True
            updated = brain.update_priors_sync(ok, res_use, obbs)
            self.ep_history.append({
                "ep": self.episode_num,
                "seed": self.seed,
                "wall_s": round(self.wall_s, 2),
                "residual": list(updated["active"]["cam_xy_residual_m"]),
                "speed": updated["active"]["cruise_speed_mps"],
                "parallax_mode": updated["active"]["parallax_mode"],
                "canary_promoted": updated["canary"]["promoted"],
            })
            self.ep_history = self.ep_history[-8:]

        self._right_commit_fn = _commit_winner_priors

        try:
            eyes = Eyes(proxy.nominal_cameras(), priors=brain.priors["active"])
            obs = proxy.observe()
            obbs = eyes.extract_top_obbs(obs["top_rgb"])
            jpg, obb_json = eyes.build_turn0_packet(obs["top_rgb"], obs["wrist_rgb"], obbs)

            with self.state_lock:
                panel.api_calls = 1
                panel.api_turn = 1
                panel.status_line = "Turn-0 Gemini Neon DAG compile..."

            has_key = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
            if self.live_mode and has_key:
                with self.state_lock:
                    panel.waiting_on_cloud = True
                try:
                    dag, _, tok = brain.compile_dag("so101_pick_place", jpg, obb_json, oracle_fn=mock_neon_plan)
                finally:
                    with self.state_lock:
                        if run_id == self.run_id:
                            panel.waiting_on_cloud = False
                with self.state_lock:
                    if run_id == self.run_id:
                        panel.tokens_used += tok
            else:
                self._cancellable_cloud_wait(panel, run_id, 1.15)
                dag = mock_neon_plan("so101_pick_place", obb_json, brain.priors["active"])

            if run_id != self.run_id or self.race_finished_event.is_set() or self.cancel_event.is_set():
                return

            with self.state_lock:
                pm = brain.priors["active"]["parallax_mode"]
                spd = brain.priors["active"]["cruise_speed_mps"]
                panel.status_line = f"jetRUA 50Hz ({pm} @ {spd:.2f}m/s)"

            res = spine.execute_dag(dag, eyes=eyes, priors=brain.priors["active"])
            ok = abs(panel.cube_pos[0] - panel.bin_pos[0]) < 0.045 and abs(panel.cube_pos[1] - panel.bin_pos[1]) < 0.045
            with self.state_lock:
                _commit_winner_priors(ok, res)
            while not (self.race_finished_event.is_set() or self.cancel_event.is_set() or run_id != self.run_id):
                proxy.step_ctrl(panel.latest_ctrl)
        except RaceAborted:
            with self.state_lock:
                if panel.winner is True:
                    _commit_winner_priors(True, {"misses": 0, "grasp_history": list(spine.grasp_history)})
            return
        except Exception as exc:
            with self.state_lock:
                if run_id == self.run_id and not self.race_finished_event.is_set():
                    panel.status_line = f"Error: {exc}"

    def _stop_workers(self) -> None:
        with self.state_lock:
            self.cancel_event.set()
            self.tick_cv.notify_all()
        for th in self._worker_threads:
            th.join(timeout=1.5)
        self._worker_threads.clear()

    def start_race(self, seed: int | None = None, next_ep: bool = False, live_mode: bool | None = None) -> dict[str, Any]:
        with self._ctrl_lock:
            self._stop_workers()
            with self.state_lock:
                if next_ep:
                    self.episode_num += 1
                    if seed is None:
                        self.seed += 1
                if seed is not None:
                    self.seed = int(seed)
                # Fixed calibrated camera bump across Ep 1 -> Ep 5 for priors.json compounding
                if not next_ep:
                    self.rig_seed = 1000 + (self.seed % 100)
                if live_mode is not None:
                    self.live_mode = bool(live_mode)
                self.run_id += 1
                rid = self.run_id
                self._right_commit_fn = None
                self.race_finished_event.clear()
                self.cancel_event.clear()
                self.status = "idle"
                self._reset_req.set()
                self.tick_cv.notify_all()
            while self._reset_req.is_set():
                time.sleep(0.005)
            with self.state_lock:
                assert self._left_proxy is not None and self._right_proxy is not None
                self.status = "running"
                lp, rp = self._left_proxy, self._right_proxy
                self.tick_cv.notify_all()
            t_left = threading.Thread(target=self._run_left_raw_neon, args=(lp, rid), daemon=True)
            t_right = threading.Thread(target=self._run_right_reflex, args=(rp, rid), daemon=True)
            self._worker_threads = [t_left, t_right]
            t_left.start()
            t_right.start()
            return self.snapshot_json()

    def reset_priors(self) -> dict[str, Any]:
        with self._ctrl_lock:
            self._stop_workers()
            with self.state_lock:
                self.run_id += 1
                self.episode_num = 1
                self.ep_history.clear()
                _fresh_race_priors(self.priors_path)
                self.status = "idle"
                self.race_finished_event.clear()
                self.cancel_event.clear()
                self._reset_req.set()
                self.tick_cv.notify_all()
            while self._reset_req.is_set():
                time.sleep(0.005)
            return self.snapshot_json()

    def set_live_mode(self, live: bool) -> dict[str, Any]:
        with self._ctrl_lock, self.state_lock:
            self.live_mode = bool(live)
        return self.snapshot_json()

    def snapshot_json(self, include_frames: bool = False) -> dict[str, Any]:
        priors = load_priors(self.priors_path)
        self.ram_mb, self.vram_mb = query_memory_mb()
        with self.state_lock:
            def _panel_dict(p: PanelRuntime) -> dict[str, Any]:
                fpct = round(100.0 * p.frozen_cloud_s / max(self.wall_s, 0.02), 1)
                d: dict[str, Any] = {
                    "name": p.name, "label": p.label,
                    "frozen_s": round(p.frozen_cloud_s, 2), "frozen_pct": fpct,
                    "api_calls": p.api_calls, "api_turn": p.api_turn, "tokens": p.tokens_used,
                    "waiting_on_cloud": p.waiting_on_cloud, "dist_to_goal_cm": p.dist_to_goal_cm,
                    "status_line": p.status_line, "winner": p.winner, "halt_reason": p.halt_reason,
                }
                if include_frames:
                    d["frame_b64"] = _encode_panel_strip(p)
                return d

            return {
                "status": self.status, "seed": self.seed, "rig_seed": self.rig_seed,
                "episode": self.episode_num, "live_mode": self.live_mode,
                "has_api_key": bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
                "model": REFLEX_ROBOT_MODEL, "wall_s": round(self.wall_s, 2),
                "winner": self.winner, "finish_wall_s": self.finish_wall_s,
                "ram_mb": self.ram_mb, "vram_mb": self.vram_mb,
                "priors": priors["active"], "canary": priors["canary"],
                "ep_history": list(self.ep_history),
                "left": _panel_dict(self.left), "right": _panel_dict(self.right),
            }

    def close(self) -> None:
        self._stop_workers()
        self._stop_sim.set()
        self._sim_thread.join(timeout=2.0)
        if self._left_env is not None:
            self._left_env.close()


def _encode_panel_strip(p: PanelRuntime) -> str:
    """Compose 3D persp + top + wrist camera views into a crisp 640x240 JPEG for 30FPS WS."""
    persp = cv2.resize(p.persp_rgb, (384, 288), interpolation=cv2.INTER_AREA)
    top = cv2.resize(p.top_rgb, (256, 144), interpolation=cv2.INTER_AREA)
    wrist = cv2.resize(p.wrist_rgb, (256, 144), interpolation=cv2.INTER_AREA)
    cv2.putText(persp, "3D ARENA", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 245, 255), 1, cv2.LINE_AA)
    cv2.putText(top, "TOP_CAM", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 245, 255), 1, cv2.LINE_AA)
    cv2.putText(wrist, "WRIST_CAM", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 245, 255), 1, cv2.LINE_AA)
    canvas = np.hstack([persp, np.vstack([top, wrist])])
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 74])
    return base64.b64encode(jpg.tobytes()).decode("ascii") if ok else ""


HUD_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>jetRUA // SO-101 Sudden-Death Race</title>
<style>
  :root { --bg:#0b0f14; --card:#121923; --bd:#223042; --txt:#e6edf5; --mut:#8fa3ba; --red:#ff4d5a; --grn:#1fe086; --amb:#f7b955; --cyn:#4dc4ff; }
  *{box-sizing:border-box;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,monospace}
  body{margin:0;background:var(--bg);color:var(--txt);padding:16px}
  .top{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:12px 16px;margin-bottom:14px}
  .title{font-size:17px;font-weight:700;letter-spacing:.3px}.sub{font-size:12px;color:var(--mut)}
  .ctrls{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
  button,input{background:#192331;color:var(--txt);border:1px solid var(--bd);border-radius:6px;padding:7px 12px;font-size:12px;cursor:pointer}
  button.primary{background:#12382b;border-color:#1fe086;color:var(--grn);font-weight:700}
  button.warn{background:#2d2112;border-color:var(--amb);color:var(--amb)}
  input[type=number]{width:76px;cursor:text}
  .stats{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin-bottom:14px}
  .kpi{background:var(--card);border:1px solid var(--bd);border-radius:8px;padding:9px 12px}
  .kpi .k{font-size:11px;color:var(--mut)}.kpi .v{font-size:18px;font-weight:700;margin-top:2px}
  .grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}
  .panel{position:relative;background:var(--card);border:2px solid var(--bd);border-radius:10px;overflow:hidden}
  .panel.win{border-color:var(--grn)}.panel.lose{border-color:var(--red)}
  .ph{display:flex;justify-content:space-between;align-items:center;padding:10px 14px;border-bottom:1px solid var(--bd)}
  .tag{font-size:11px;padding:2px 8px;border-radius:99px;background:#1d2838;color:var(--cyn)}
  .vp{position:relative;background:#070a0e}
  .vp img{display:block;width:100%;height:auto}
  .overlay{position:absolute;inset:0;display:none;align-items:center;justify-content:center;flex-direction:column;text-align:center;padding:18px;backdrop-filter:blur(2px)}
  .overlay.show{display:flex}
  .overlay.win{background:rgba(10,36,24,.45)} .overlay.lose{background:rgba(46,10,16,.62)}
  .badge{font-size:24px;font-weight:800;padding:8px 18px;border-radius:8px;letter-spacing:.8px}
  .win .badge{background:var(--grn);color:#061a10}.lose .badge{background:var(--red);color:#fff}
  .ovsub{margin-top:8px;font-size:14px;font-weight:600;background:rgba(0,0,0,.7);padding:6px 12px;border-radius:6px}
  .tgrid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;padding:10px 14px;border-top:1px solid var(--bd);font-size:12px}
  .priors{margin-top:14px;background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:12px 14px;font-size:12px;display:flex;flex-wrap:wrap;gap:18px;justify-content:space-between}
</style></head>
<body>
<div class="top">
  <div><div class="title">jetRUA // Apples-to-Apples SO-101 Sudden-Death Race</div>
  <div class="sub">Identical seed + DR camera jitter + exact same Gemini Neon VLM | Unpaused 1.0x real-time physics</div></div>
  <div class="ctrls">
    <label class="sub">Seed <input id="seed" type="number" value="42"></label>
    <button class="primary" onclick="act('start')">Start Race (Ep <span id="epn">1</span>)</button>
    <button onclick="act('next_ep')">Next Episode (n+1 — Keep jetRUA Priors)</button>
    <button class="warn" onclick="act('reset_priors')">Reset Priors</button>
    <button id="modeBtn" onclick="act('toggle_mode')">Mode: MockNeon (0 Tokens)</button>
  </div>
</div>
<div class="stats">
  <div class="kpi"><div class="k">Wall-Clock</div><div class="v" id="wall">0.00s</div></div>
  <div class="kpi"><div class="k">Episode / Seed</div><div class="v" id="epseed">Ep 1 / #42</div></div>
  <div class="kpi"><div class="k">Model</div><div class="v" id="mdl">gemini-neon</div></div>
  <div class="kpi"><div class="k">Token Spend</div><div class="v" id="tok">0</div></div>
  <div class="kpi"><div class="k">RAM / VRAM</div><div class="v" id="mem">0 / 0 MB</div></div>
  <div class="kpi"><div class="k">Race State</div><div class="v" id="rstate">IDLE</div></div>
</div>
<div class="grid">
  <div class="panel" id="p_left">
    <div class="ph"><b>LEFT — Raw Gemini Neon (Naive Sync Loop)</b><span class="tag" id="l_stat">Ready</span></div>
    <div class="vp"><img id="img_left"><div class="overlay" id="ov_left"><div class="badge" id="bd_left"></div><div class="ovsub" id="sub_left"></div></div></div>
    <div class="tgrid">
      <div><span class="sub">Frozen on Cloud</span><br><b id="l_frz">0.0s (0%)</b></div>
      <div><span class="sub">Neon Calls / Turn</span><br><b id="l_calls">0 / #0</b></div>
      <div><span class="sub">Cube->Bin Dist</span><br><b id="l_dist">0.0 cm</b></div>
      <div><span class="sub">Stack</span><br><b>Open-Loop</b></div>
    </div>
  </div>
  <div class="panel" id="p_right">
    <div class="ph"><b>RIGHT — Gemini Neon + jetRUA</b><span class="tag" id="r_stat">Ready</span></div>
    <div class="vp"><img id="img_right"><div class="overlay" id="ov_right"><div class="badge" id="bd_right"></div><div class="ovsub" id="sub_right"></div></div></div>
    <div class="tgrid">
      <div><span class="sub">Frozen on Cloud</span><br><b id="r_frz">0.0s (0%)</b></div>
      <div><span class="sub">Neon Calls / Turn</span><br><b id="r_calls">0 / #0</b></div>
      <div><span class="sub">Cube->Bin Dist</span><br><b id="r_dist">0.0 cm</b></div>
      <div><span class="sub">Stack</span><br><b>jetRUA Turn-0 + 50Hz Servo</b></div>
    </div>
  </div>
</div>
<div class="priors">
  <div><span class="sub">priors.json Δxy Residual:</span> <b id="pr_xy">[0.0, 0.0] mm</b></div>
  <div><span class="sub">Parallax Mode:</span> <b id="pr_par">two_stop</b></div>
  <div><span class="sub">Cruise Speed:</span> <b id="pr_spd">0.145 m/s</b></div>
  <div><span class="sub">Canary:</span> <b id="pr_can">pending</b></div>
  <div><span class="sub">Ep 1->5 History:</span> <b id="pr_hist">none</b></div>
</div>
<script>
const ws = new WebSocket((location.protocol==='https:'?'wss':'ws')+'://'+location.host+'/ws');
async function act(kind){
  const seed = parseInt(document.getElementById('seed').value||'42',10);
  await fetch('/api/control',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action:kind,seed})});
}
function updSide(pfx, s, finished, winTime){
  const card = document.getElementById('p_'+pfx), ov = document.getElementById('ov_'+pfx);
  const bd = document.getElementById('bd_'+pfx), sb = document.getElementById('sub_'+pfx);
  if(s.frame_b64) document.getElementById('img_'+pfx).src='data:image/jpeg;base64,'+s.frame_b64;
  document.getElementById(pfx[0]+'_stat').textContent = s.status_line;
  document.getElementById(pfx[0]+'_frz').textContent = s.frozen_s.toFixed(2)+'s ('+s.frozen_pct+'%)';
  document.getElementById(pfx[0]+'_calls').textContent = s.api_calls+' / #'+s.api_turn;
  document.getElementById(pfx[0]+'_dist').textContent = s.dist_to_goal_cm.toFixed(1)+' cm';
  card.classList.remove('win','lose'); ov.classList.remove('show','win','lose');
  if(finished && s.winner===true){ card.classList.add('win'); ov.classList.add('show','win'); bd.textContent='WINNER'; sb.textContent='Finished in '+winTime.toFixed(2)+'s'; }
  else if(finished && s.winner===false){ card.classList.add('lose'); ov.classList.add('show','lose'); bd.textContent='HALTED MID-TASK'; sb.textContent=s.halt_reason; }
}
ws.onmessage = (ev)=>{
  const d = JSON.parse(ev.data);
  const seedEl = document.getElementById('seed');
  if(document.activeElement !== seedEl) seedEl.value = d.seed;
  document.getElementById('epn').textContent = d.episode;
  document.getElementById('wall').textContent = d.wall_s.toFixed(2)+'s';
  document.getElementById('epseed').textContent = 'Ep '+d.episode+' / #'+d.seed;
  document.getElementById('mdl').textContent = d.model;
  document.getElementById('tok').textContent = (d.left.tokens + d.right.tokens);
  document.getElementById('mem').textContent = d.ram_mb+' / '+d.vram_mb+' MB';
  document.getElementById('rstate').textContent = d.status.toUpperCase();
  document.getElementById('modeBtn').textContent = 'Mode: '+(d.live_mode?'Live Gemini Neon':'MockNeon (0 Tokens)');
  const r = d.priors.cam_xy_residual_m;
  document.getElementById('pr_xy').textContent = '['+(r[0]*1000).toFixed(1)+', '+(r[1]*1000).toFixed(1)+'] mm';
  document.getElementById('pr_par').textContent = d.priors.parallax_mode;
  document.getElementById('pr_spd').textContent = d.priors.cruise_speed_mps.toFixed(3)+' m/s';
  document.getElementById('pr_can').textContent = d.canary.promoted?'PROMOTED ('+d.canary.last_event+')':d.canary.last_event;
  document.getElementById('pr_hist').textContent = d.ep_history.length?d.ep_history.map(e=>'Ep'+e.ep+':'+e.wall_s+'s').join(' | '):'none';
  const fin = d.status==='finished';
  updSide('left', d.left, fin, d.finish_wall_s);
  updSide('right', d.right, fin, d.finish_wall_s);
};
</script></body></html>"""


ARENA_KEY = web.AppKey("arena", RaceArena)


def create_app(arena: RaceArena) -> web.Application:
    app = web.Application()
    app[ARENA_KEY] = arena

    async def index(_: web.Request) -> web.Response:
        return web.Response(text=HUD_HTML, content_type="text/html")

    async def api_state(_: web.Request) -> web.Response:
        return web.json_response(arena.snapshot_json(include_frames=False))

    async def api_control(req: web.Request) -> web.Response:
        body = await req.json()
        act = body.get("action")
        seed = body.get("seed")
        if act == "start":
            snap = await asyncio.to_thread(arena.start_race, seed, False, None)
        elif act == "next_ep":
            snap = await asyncio.to_thread(arena.start_race, None, True, None)
        elif act == "reset_priors":
            snap = await asyncio.to_thread(arena.reset_priors)
        elif act == "toggle_mode":
            snap = await asyncio.to_thread(arena.set_live_mode, not arena.live_mode)
        else:
            return web.json_response({"error": "unknown action"}, status=400)
        return web.json_response(snap)

    async def ws_handler(req: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(req)
        stream_alive = True

        async def _recv_loop() -> None:
            nonlocal stream_alive
            async for msg in ws:
                if msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.ERROR):
                    stream_alive = False
                    break

        recv_task = asyncio.create_task(_recv_loop())
        try:
            while stream_alive and not ws.closed:
                payload = await asyncio.to_thread(arena.snapshot_json, True)
                await ws.send_str(json.dumps(payload))
                await asyncio.sleep(1.0 / 30.0)
        except Exception:
            pass
        finally:
            recv_task.cancel()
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
    arena = RaceArena()
    web.run_app(create_app(arena), host=host, port=port, print=lambda s: print(f"[jetRUA.web_race] {s}"))


def main() -> int:
    ap = argparse.ArgumentParser(description="jetRUA Apples-to-Apples SO-101 Sudden-Death Web GUI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()
    run_server(host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

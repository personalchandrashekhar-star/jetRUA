"""Unified SO-101, Seeed reBot B601, LeRobot, and drop-in USD/URDF/MJCF backends + Harness API."""
from __future__ import annotations

import ctypes
import gc
import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.sax.saxutils import quoteattr

import cv2
import mujoco
import numpy as np

from jetrua.brain import Brain, default_cache_path, is_noop_instruction, mock_neon_plan
from jetrua.eyes import Eyes
from jetrua.llm import active_config
from jetrua.spine import HOME_DEG, Spine, solve_ik_generic

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets" / "so101"
REBOT_SCENE = ROOT / "assets" / "rebot" / "scene.xml"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
TASKS = ("so101_pick_place", "so101_stack_cubes", "so101_sort_two", "so101_push_sweep")

ROBOT_SPECS: dict[str, dict[str, Any]] = {
    "so101": {
        "aliases": ("so101", "so101_pick_place"),
        "tcp_site": "gripperframe",
        "wrist_cam": "wrist_cam",
        "top_cam": "top_cam",
        "arm_joints": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
    },
    "rebot": {
        "aliases": ("rebot", "rebot_b601", "rebot_devarm"),
        "tcp_site": "grasp_site",
        "wrist_cam": "wrist_cam",
        "top_cam": "top_cam",
        "arm_joints": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
    },
}

_REBOT_R_DOWN = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)


def _want_webp() -> bool:
    return os.environ.get("JETRUA_TURN0_WEBP") == "1" or active_config().get("provider") == "local"


def _vlm_calls(br: Brain) -> int:
    return 0 if str(br.last_usage.get("source") or "mock") in ("mock", "direct", "skill-cache", "llm-error", "ultra-error") else 1


def _trim_ram() -> None:
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    out = np.zeros(4, dtype=np.float64)
    mujoco.mju_mulQuat(out, q1, q2)
    return out


def _euler_to_quat(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(r / 2), np.sin(r / 2), np.cos(p / 2), np.sin(p / 2), np.cos(y / 2), np.sin(y / 2)
    return np.array(
        [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy],
        dtype=np.float64,
    )


def _rot_z_down(deg: float, base: np.ndarray = _REBOT_R_DOWN) -> np.ndarray:
    t = np.deg2rad(deg)
    return np.array([[np.cos(t), -np.sin(t), 0.0], [np.sin(t), np.cos(t), 0.0], [0.0, 0.0, 1.0]], dtype=np.float64) @ base


def query_memory_mb() -> tuple[float, float]:
    """Read process RSS/peak RAM using stdlib (`/proc/self/statm` on Linux, `resource` on macOS) + optional GPU VRAM."""
    rss_mb = 0.0
    try:
        statm = Path("/proc/self/statm")
        if statm.exists():
            pages = int(statm.read_text().split()[1])
            rss_mb = (pages * os.sysconf("SC_PAGE_SIZE")) / (1024.0 * 1024.0)
        else:
            import resource
            val = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            rss_mb = val / (1024.0 * 1024.0) if sys.platform == "darwin" else val / 1024.0
    except Exception:
        pass
    vram_mb = 0.0
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, text=True, timeout=1.0,
        ).strip().splitlines()
        if out:
            vram_mb = float(out[0])
    except Exception:
        pass
    return round(rss_mb, 1), round(vram_mb, 1)


@dataclass
class EpisodeMetrics:
    task: str
    seed: int
    success: bool
    sim_motion_s: float = 0.0
    cv_wall_s: float = 0.0
    vlm_wall_s: float = 0.0
    compute_wall_s: float = 0.0
    real_equiv_wall_s: float = 0.0
    peak_ram_mb: float = 0.0
    vram_mb: float = 0.0
    tokens_used: int = 0
    reason: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunResult:
    success: bool
    wall_s: float
    vlm_calls: int
    tokens: int
    robot: str
    task: str
    priors_residual_mm: list[float] = field(default_factory=lambda: [0.0, 0.0])
    details: str = ""
    message: str = ""


def build_so101_world(assets_dir: Path = ASSETS_DIR) -> mujoco.MjModel:
    scene = mujoco.MjSpec.from_file(str(assets_dir / "tabletop.xml"))
    arm = mujoco.MjSpec.from_file(str(assets_dir / "so101.xml"))
    for name in ("timestep", "integrator", "cone", "iterations", "ls_iterations", "impratio"):
        setattr(scene.option, name, getattr(arm.option, name))
    scene.attach(arm, site="so101_mount", prefix="")
    return scene.compile()


class SO101BenchEnv:
    """Domain-randomized 4-task SO-101 MuJoCo benchmark without ground-truth depth."""

    def __init__(self, task: str = "so101_pick_place", width: int = 640, height: int = 480) -> None:
        if task not in TASKS:
            raise ValueError(f"Unknown task {task!r}; expected {TASKS}")
        self.task, self.width, self.height = task, width, height
        self.model = build_so101_world()
        self.substeps = max(1, round(0.02 / self.model.opt.timestep))
        self.model.opt.timestep = 0.02 / self.substeps
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height, width)
        self.qadr = np.array([self.model.joint(n).qposadr[0] for n in JOINTS], dtype=int)
        self.vadr = np.array([self.model.joint(n).dofadr[0] for n in JOINTS], dtype=int)
        self.act_ids = np.array([self.model.actuator(n).id for n in JOINTS], dtype=int)
        self.grip_site_id = self.model.site("gripperframe").id
        self.top_cam_id, self.wrist_cam_id = self.model.camera("top_cam").id, self.model.camera("wrist_cam").id
        self.table_geom_id = self.model.geom("table").id
        self.body_pos0, self.body_quat0 = self.model.body_pos.copy(), self.model.body_quat.copy()
        self.cam_pos0, self.cam_quat0 = self.model.cam_pos.copy(), self.model.cam_quat.copy()
        self.geom_friction0, self.mat_spec0 = self.model.geom_friction.copy(), self.model.mat_specular.copy()
        self.light_dir0, self.dof_damping0 = self.model.light_dir.copy(), self.model.dof_damping.copy()
        self.ctrl_steps, self.max_yellow_z, self.touching_spawn = 0, 0.0, False
        self.applied_top_cam_jitter: dict[str, list[float]] = {}

    def nominal_cameras(self) -> dict[str, Any]:
        return {
            "width": self.width, "height": self.height,
            "top_pos": self.cam_pos0[self.top_cam_id].copy(), "top_quat": self.cam_quat0[self.top_cam_id].copy(),
            "top_fovy": float(self.model.cam_fovy[self.top_cam_id]), "wrist_fovy": float(self.model.cam_fovy[self.wrist_cam_id]),
        }

    def _hide_body(self, name: str, free: bool = True) -> None:
        bid = self.model.body(name).id
        if free:
            j = int(self.model.body_jntadr[bid])
            qa, va = int(self.model.jnt_qposadr[j]), int(self.model.jnt_dofadr[j])
            self.data.qpos[qa : qa + 3] = np.array([-3.0 - 0.8 * bid, -3.0, -0.5])
            self.data.qpos[qa + 3 : qa + 7] = np.array([1.0, 0.0, 0.0, 0.0])
            self.data.qvel[va : va + 6] = 0.0
        else:
            self.model.body_pos[bid] = np.array([-3.0 - 0.8 * bid, -3.0, -1.0])

    def _set_free_pose(self, name: str, xy: np.ndarray, yaw: float, z: float = 0.0175) -> None:
        qa = int(self.model.jnt_qposadr[self.model.body_jntadr[self.model.body(name).id]])
        self.data.qpos[qa : qa + 3] = np.array([xy[0], xy[1], z])
        self.data.qpos[qa + 3 : qa + 7] = _euler_to_quat(0.0, 0.0, yaw)

    def reset(self, seed: int = 0, rig_seed: int | None = None, touching: bool | None = None, adversarial: bool = False) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        rig_rng = np.random.default_rng(seed if rig_seed is None else rig_seed)
        m, d = self.model, self.data
        m.body_pos[:], m.body_quat[:] = self.body_pos0, self.body_quat0
        m.cam_pos[:], m.cam_quat[:] = self.cam_pos0, self.cam_quat0
        m.geom_friction[:], m.mat_specular[:] = self.geom_friction0, self.mat_spec0
        m.light_dir[:], m.dof_damping[:] = self.light_dir0, self.dof_damping0
        mujoco.mj_resetData(m, d)
        home = np.deg2rad(HOME_DEG + rng.uniform(-1.5, 1.5, 6))
        home[5] = np.clip(home[5], *m.actuator_ctrlrange[self.act_ids[5]])
        d.qpos[self.qadr], d.ctrl[self.act_ids] = home, home
        fric = 0.40 if adversarial else float(rng.uniform(0.45, 1.10))
        m.geom_friction[self.table_geom_id, 0] = fric
        for gn in ("cube_red_geom", "cube_blue_geom", "cube_yellow_geom"):
            m.geom_friction[m.geom(gn).id, 0] = fric
        m.mat_specular[:] = 0.92 if adversarial else float(rng.uniform(0.10, 0.85))
        ldir = np.array([rng.uniform(-0.45, 0.45), rng.uniform(-0.45, 0.45), -1.0])
        m.light_dir[0] = ldir / np.linalg.norm(ldir)
        m.dof_damping[self.vadr] = self.dof_damping0[self.vadr] * float(rng.uniform(0.75, 1.35))
        t_pos = np.array([0.020, -0.018, 0.015]) if adversarial else rig_rng.uniform(-0.020, 0.020, 3)
        t_rpy = np.deg2rad([3.5, -3.5, 3.0] if adversarial else rig_rng.uniform(-3.5, 3.5, 3))
        m.cam_pos[self.top_cam_id] = self.cam_pos0[self.top_cam_id] + t_pos
        m.cam_quat[self.top_cam_id] = _quat_mul(self.cam_quat0[self.top_cam_id], _euler_to_quat(*t_rpy))
        w_pos, w_rpy = rig_rng.uniform(-0.004, 0.004, 3), np.deg2rad(rig_rng.uniform(-1.0, 1.0, 3))
        m.cam_pos[self.wrist_cam_id] = self.cam_pos0[self.wrist_cam_id] + w_pos
        m.cam_quat[self.wrist_cam_id] = _quat_mul(self.cam_quat0[self.wrist_cam_id], _euler_to_quat(*w_rpy))
        self.applied_top_cam_jitter = {"pos_m": t_pos.tolist(), "rpy_deg": np.rad2deg(t_rpy).tolist()}
        for cn in ("cube_red", "cube_blue", "cube_yellow", "bin"):
            self._hide_body(cn, free=True)
        for sn in ("zone_red", "zone_blue", "zone_sweep"):
            self._hide_body(sn, free=False)
        self.touching_spawn = False
        if self.task == "so101_pick_place":
            self._set_free_pose("bin", np.array([rng.uniform(0.20, 0.25), rng.uniform(0.10, 0.14)]), 0.0, z=0.0)
            self._set_free_pose("cube_red", np.array([rng.uniform(0.18, 0.27), rng.uniform(-0.12, 0.00)]), float(rng.uniform(-np.pi / 4, np.pi / 4)))
        elif self.task == "so101_stack_cubes":
            b_xy = np.array([0.295 if adversarial else rng.uniform(0.19, 0.27), rng.uniform(0.02, 0.11)])
            for _ in range(50):
                r_xy = np.array([rng.uniform(0.18, 0.27), rng.uniform(-0.12, -0.02)])
                if np.linalg.norm(r_xy - b_xy) > 0.08:
                    break
            self._set_free_pose("cube_blue", b_xy, float(rng.uniform(-np.pi / 4, np.pi / 4)))
            self._set_free_pose("cube_red", r_xy, float(rng.uniform(-np.pi / 4, np.pi / 4)))
        elif self.task == "so101_sort_two":
            m.body_pos[m.body("zone_red").id] = np.array([0.22, 0.125, 0.0005])
            m.body_pos[m.body("zone_blue").id] = np.array([0.22, -0.125, 0.0005])
            is_touch = touching if touching is not None else (adversarial or bool(rng.random() < 0.45))
            self.touching_spawn = bool(is_touch)
            r_xy = np.array([rng.uniform(0.19, 0.26), rng.uniform(-0.04, 0.04)])
            if is_touch:
                gap = 0.004 if adversarial else float(rng.uniform(0.004, 0.013))
                ang = float(rng.uniform(0, 2 * np.pi))
                b_xy = r_xy + (0.035 + gap) * np.array([np.cos(ang), np.sin(ang)])
                yaw = np.pi / 4 if adversarial else float(rng.uniform(-np.pi / 4, np.pi / 4))
                self._set_free_pose("cube_red", r_xy, yaw)
                self._set_free_pose("cube_blue", b_xy, yaw)
            else:
                for _ in range(50):
                    b_xy = np.array([rng.uniform(0.19, 0.27), rng.uniform(-0.05, 0.05)])
                    if np.linalg.norm(b_xy - r_xy) > 0.065:
                        break
                self._set_free_pose("cube_red", r_xy, float(rng.uniform(-np.pi / 4, np.pi / 4)))
                self._set_free_pose("cube_blue", b_xy, float(rng.uniform(-np.pi / 4, np.pi / 4)))
        elif self.task == "so101_push_sweep":
            z_xy = np.array([rng.uniform(0.21, 0.26), rng.uniform(0.09, 0.13)])
            m.body_pos[m.body("zone_sweep").id] = np.array([z_xy[0], z_xy[1], 0.0005])
            y_xy = np.array([z_xy[0] + rng.uniform(-0.025, 0.025), rng.uniform(-0.06, 0.00)])
            self._set_free_pose("cube_yellow", y_xy, float(rng.uniform(-np.pi / 4, np.pi / 4)))
        mujoco.mj_forward(m, d)
        mujoco.mj_step(m, d, nstep=10)
        self.ctrl_steps = 0
        self.max_yellow_z = float(self.body_pos("cube_yellow")[2]) if self.task == "so101_push_sweep" else 0.0
        return self.observe()

    def body_pos(self, name: str) -> np.ndarray:
        return self.data.xpos[self.model.body(name).id].copy()

    def step_ctrl(self, q_rad: np.ndarray) -> None:
        self.data.ctrl[self.act_ids] = np.clip(q_rad, self.model.actuator_ctrlrange[self.act_ids, 0], self.model.actuator_ctrlrange[self.act_ids, 1])
        mujoco.mj_step(self.model, self.data, nstep=self.substeps)
        self.ctrl_steps += 1
        if self.task == "so101_push_sweep":
            self.max_yellow_z = max(self.max_yellow_z, float(self.data.xpos[self.model.body("cube_yellow").id, 2]))

    def observe(self) -> dict[str, Any]:
        self.renderer.update_scene(self.data, camera="top_cam")
        top_rgb = self.renderer.render().copy()
        self.renderer.update_scene(self.data, camera="wrist_cam")
        wrist_rgb = self.renderer.render().copy()
        return {"top_rgb": top_rgb, "wrist_rgb": wrist_rgb, "q_rad": self.data.qpos[self.qadr].copy()}

    def check_success(self) -> tuple[bool, str]:
        tcp = self.data.site_xpos[self.grip_site_id]
        if self.task == "so101_pick_place":
            c, b = self.body_pos("cube_red"), self.body_pos("bin")
            ok = abs(c[0] - b[0]) < 0.045 and abs(c[1] - b[1]) < 0.045 and c[2] < 0.055 and np.linalg.norm(tcp - c) > 0.035
            return bool(ok), f"cube_to_bin_xy={np.linalg.norm(c[:2] - b[:2]):.3f} z={c[2]:.3f}"
        if self.task == "so101_stack_cubes":
            r, b = self.body_pos("cube_red"), self.body_pos("cube_blue")
            xy_err = float(np.linalg.norm(r[:2] - b[:2]))
            ok = xy_err < 0.022 and r[2] >= 0.048 and b[2] < 0.030 and np.linalg.norm(tcp - r) > 0.035
            return bool(ok), f"stack_xy_err={xy_err:.3f} r_z={r[2]:.3f}"
        if self.task == "so101_sort_two":
            r, b, zr, zb = self.body_pos("cube_red"), self.body_pos("cube_blue"), self.body_pos("zone_red"), self.body_pos("zone_blue")
            dr, db = float(np.linalg.norm(r[:2] - zr[:2])), float(np.linalg.norm(b[:2] - zb[:2]))
            return bool(dr < 0.052 and db < 0.052 and r[2] < 0.032 and b[2] < 0.032), f"dr={dr:.3f} db={db:.3f}"
        if self.task == "so101_push_sweep":
            y, zy = self.body_pos("cube_yellow"), self.body_pos("zone_sweep")
            dy = float(np.linalg.norm(y[:2] - zy[:2]))
            return bool(dy < 0.065 and self.max_yellow_z < 0.032), f"dy={dy:.3f} max_z={self.max_yellow_z:.3f}"
        return False, "unknown"

    def close(self) -> None:
        self.renderer.close()


def _project_pixel(u: float, v: float, w: int, h: int, cam_pos: np.ndarray, cam_rot: np.ndarray, fovy_deg: float, z_plane: float) -> np.ndarray:
    fy = (h / 2.0) / np.tan(np.deg2rad(fovy_deg) / 2.0)
    d_cam = np.array([(u - w / 2.0) / fy, -(v - h / 2.0) / fy, -1.0], dtype=np.float64)
    d_w = cam_rot @ (d_cam / np.linalg.norm(d_cam))
    p = cam_pos + ((z_plane - cam_pos[2]) / (d_w[2] if abs(d_w[2]) > 1e-5 else -1.0)) * d_w
    return np.array([float(p[0]), float(p[1]), float(z_plane)], dtype=np.float64)


def _contour_uv(mask: np.ndarray, min_area: float) -> tuple[float, float] | None:
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = max((c for c in cnts if cv2.contourArea(c) >= min_area), key=cv2.contourArea, default=None)
    if best is None:
        return None
    mom = cv2.moments(best)
    return (mom["m10"] / mom["m00"], mom["m01"] / mom["m00"]) if mom["m00"] > 1e-6 else cv2.minAreaRect(best)[0]


def _nominal_cam_pose(model: mujoco.MjModel, cam_name: str, qpos: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute nominal camera pose from model kinematics only (never reading live simulation state)."""
    d0 = mujoco.MjData(model)
    if qpos is not None:
        n = min(len(qpos), model.nq)
        d0.qpos[:n] = qpos[:n]
    mujoco.mj_kinematics(model, d0)
    mujoco.mj_camlight(model, d0)
    cid = model.camera(cam_name).id
    return d0.cam_xpos[cid].copy(), d0.cam_xmat[cid].reshape(3, 3).copy(), model.cam_quat[cid].copy(), float(model.cam_fovy[cid])


@dataclass(frozen=True)
class _UnivCfg:
    jaw_min: float = 0.0
    jaw_max: float = 0.040
    stall_delta: float = 0.002
    is_linear_jaw: bool = True
    open_jaw_offset_m: float = 0.0


class _ObsEnvProxy:
    def __init__(self, obs_fn: Any) -> None:
        self._obs_fn = obs_fn

    def observe(self) -> dict[str, Any]:
        raw = self._obs_fn() or {}
        top = raw.get("top_rgb")
        if top is None:
            top = raw.get("top_cam")
        return {"top_rgb": top}


class UniversalRoboBackend:
    """Adapter exposing Spine-equivalent safety preflight, IK & grip receipts across arbitrary MuJoCo arms."""

    def __init__(
        self, model: mujoco.MjModel, data: mujoco.MjData, tcp_site: str, arm_joints: list[str] | tuple[str, ...],
        solve_ik_fn: Any, move_fn: Any, obs_fn: Any, grip_qadr: int | None = None,
        grip_open: float = 0.040, grip_close: float = 0.0, z_floor_m: float = 0.005,
        step_once_fn: Any = None, skills: dict[str, Any] | None = None,
    ) -> None:
        self.m, self.d_real = model, data
        self.sid = model.site(tcp_site).id
        self.arm_qadr = np.array([int(model.joint(n).qposadr[0]) for n in arm_joints], dtype=int)
        self.n_arm = len(arm_joints)
        lo_l, hi_l = [], []
        for n in arm_joints:
            jid = int(model.joint(n).id)
            lo_l.append(float(model.jnt_range[jid, 0]) if model.jnt_limited[jid] else -3.14)
            hi_l.append(float(model.jnt_range[jid, 1]) if model.jnt_limited[jid] else 3.14)
        self.arm_lo, self.arm_hi = np.asarray(lo_l, dtype=np.float64), np.asarray(hi_l, dtype=np.float64)
        self._arm_bids = {int(model.jnt_bodyid[model.joint(n).id]) for n in arm_joints}
        for _ in range(2):
            for b_i in range(model.nbody):
                if int(model.body_parentid[b_i]) in self._arm_bids:
                    self._arm_bids.add(b_i)
        self._table_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
        self._bin_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bin")
        self._bin_qadr = (
            int(model.jnt_qposadr[model.body_jntadr[self._bin_bid]])
            if (self._bin_bid >= 0 and model.body_jntnum[self._bin_bid] > 0 and model.jnt_type[model.body_jntadr[self._bin_bid]] == mujoco.mjtJoint.mjJNT_FREE)
            else None
        )
        self._free_bids = [int(model.jnt_bodyid[j]) for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        self._free_qadr = [int(model.jnt_qposadr[j]) for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        self.d_sandbox = mujoco.MjData(model)
        self._solve_ik_fn, self._move_fn = solve_ik_fn, move_fn
        self._step_once_fn = step_once_fn or move_fn
        self.env = _ObsEnvProxy(obs_fn)
        self._grip_qadr = grip_qadr
        self._grip_open, self._grip_close = float(grip_open), float(grip_close)
        span = max(abs(self._grip_open - self._grip_close), 0.010)
        self.cfg = _UnivCfg(jaw_min=0.0, jaw_max=span, stall_delta=max(0.0012, 0.06 * span), is_linear_jaw=True)
        self._cur_jaw = span
        self._jaw_closed_cmd = False
        self._thin_rim_latched = False
        self.z_floor_m = float(z_floor_m)
        self._dynamic_keepouts: list[tuple[list[float], list[float], str]] = []
        self._rgb_bin_pose: tuple[float, float, float] | None = None
        self.grasp_history: list[dict[str, Any]] = []
        self.last_receipt: dict[str, Any] = {}
        self.skills: dict[str, Any] = dict(skills or {})

    def register_skill(self, name: str, policy: Any) -> None:
        self.skills[str(name)] = policy

    def current_tcp_xyz(self) -> np.ndarray:
        return self.d_real.site_xpos[self.sid].copy()

    def jaw_value(self) -> float:
        if self._grip_qadr is None:
            return float(self._cur_jaw)
        q_g = float(self.d_real.qpos[self._grip_qadr])
        sign = 1.0 if self._grip_open >= self._grip_close else -1.0
        return float(np.clip(sign * (q_g - self._grip_close), 0.0, self.cfg.jaw_max))

    def _jaw_to_ctrl(self, jaw_val: float) -> float:
        frac = float(np.clip(jaw_val / max(self.cfg.jaw_max, 1e-6), 0.0, 1.0))
        return float(self._grip_close + frac * (self._grip_open - self._grip_close))

    def is_holding(self, thin_rim: bool = False) -> bool:
        if not self._jaw_closed_cmd or self._grip_qadr is None:
            return False
        req = 0.0004 if (thin_rim or self._thin_rim_latched) else self.cfg.stall_delta
        return bool(self.jaw_value() > req)

    def set_obstacle_obbs(self, obbs: list[dict[str, Any]] | None, active_target: str | None = None) -> None:
        self._dynamic_keepouts.clear()
        self._rgb_bin_pose = None
        if not obbs or str(active_target or "").lower() in ("bin", "tray", "green_tray", "green_bin"):
            return
        for o in obbs:
            if o.get("kind") == "bin":
                self._rgb_bin_pose = (float(o["xyz"][0]), float(o["xyz"][1]), float(o.get("yaw", 0.0)))
                corners = o.get("corners_xy")
                if isinstance(corners, list) and len(corners) == 4:
                    for k in range(4):
                        c0, c1 = corners[k], corners[(k + 1) % 4]
                        self._dynamic_keepouts.append((
                            [min(float(c0[0]), float(c1[0])) - 0.008, min(float(c0[1]), float(c1[1])) - 0.008, 0.0],
                            [max(float(c0[0]), float(c1[0])) + 0.008, max(float(c0[1]), float(c1[1])) + 0.008, 0.036],
                            "bin_wall",
                        ))

    def _preflight(self, q_arm: np.ndarray) -> tuple[bool, str]:
        q_arr = np.asarray(q_arm, dtype=np.float64)
        if q_arr.shape != (self.n_arm,) or not np.all(np.isfinite(q_arr)):
            return False, "non_finite"
        self.d_sandbox.qpos[:] = self.d_real.qpos[:]
        for idx, qa in enumerate(self._free_qadr):
            self.d_sandbox.qpos[qa : qa + 3] = np.array([-5.0 - 0.5 * idx, -5.0, 0.5])
        if self._rgb_bin_pose is not None and self._bin_qadr is not None:
            bx, by, byaw = self._rgb_bin_pose
            self.d_sandbox.qpos[self._bin_qadr : self._bin_qadr + 7] = np.array([bx, by, 0.0, np.cos(0.5 * byaw), 0.0, 0.0, np.sin(0.5 * byaw)])
        self.d_sandbox.qpos[self.arm_qadr] = q_arr
        mujoco.mj_forward(self.m, self.d_sandbox)
        p = self.d_sandbox.site_xpos[self.sid].copy()
        if float(p[2]) < self.z_floor_m:
            return False, "z_floor"
        for lo, hi, tag in self._dynamic_keepouts:
            if lo[0] <= p[0] <= hi[0] and lo[1] <= p[1] <= hi[1] and lo[2] <= p[2] <= hi[2]:
                return False, f"collision:{tag}"
        for ci in range(int(self.d_sandbox.ncon)):
            c = self.d_sandbox.contact[ci]
            b1, b2 = int(self.m.geom_bodyid[c.geom1]), int(self.m.geom_bodyid[c.geom2])
            if b1 not in self._arm_bids and b2 not in self._arm_bids:
                continue
            if self._bin_bid >= 0 and self._bin_bid in (b1, b2) and float(c.dist) < -0.0015:
                return False, "collision:bin_wall"
            if self._table_gid >= 0 and self._table_gid in (c.geom1, c.geom2) and float(c.dist) < -0.004:
                return False, "collision:table"
        return True, "ok"

    def move_pose(
        self, xyz: list[float] | np.ndarray, yaw: float = 0.0, pitch_deg: float | None = None,
        jaw: float | None = None, speed: float | None = None, wrap_mod90: bool = False,
    ) -> dict[str, Any]:
        tgt = np.asarray(xyz, dtype=np.float64)
        q_arm = self._solve_ik_fn(tgt, float(yaw))
        ok_pf, reason = self._preflight(q_arm)
        err = float(np.linalg.norm(self.d_sandbox.site_xpos[self.sid] - tgt))
        if not ok_pf:
            tcp = self.current_tcp_xyz()
            self.last_receipt = {
                "ok": False, "ik_err_mm": round(err * 1000.0, 2), "collision": reason,
                "jaw_deg": round(self.jaw_value(), 4), "held": self.is_holding(), "tcp_xyz": [round(float(v), 4) for v in tcp],
            }
            return self.last_receipt
        if jaw is None:
            jaw_cmd = 0.0 if self._jaw_closed_cmd else self.jaw_value()
        else:
            jf = float(jaw)
            jaw_cmd = float(np.clip((jf - 6.0) / 52.0, 0.0, 1.0)) * self.cfg.jaw_max if jf >= 1.0 else min(self.cfg.jaw_max, max(0.0, jf))
            if jaw_cmd <= 0.15 * self.cfg.jaw_max:
                self._jaw_closed_cmd = True
            else:
                self._jaw_closed_cmd = False
                self._thin_rim_latched = False
        self._cur_jaw = float(np.clip(jaw_cmd, 0.0, self.cfg.jaw_max))
        self._move_fn(q_arm, self._jaw_to_ctrl(self._cur_jaw))
        tcp = self.current_tcp_xyz()
        real_err = float(np.linalg.norm(tcp - tgt))
        self.last_receipt = {
            "ok": bool(real_err <= 0.025), "ik_err_mm": round(real_err * 1000.0, 2),
            "collision": None, "jaw_deg": round(self.jaw_value(), 4),
            "held": self.is_holding(), "tcp_xyz": [round(float(v), 4) for v in tcp],
        }
        return self.last_receipt

    def grasp_until_stall(self, thin_rim: bool = False) -> tuple[bool, float]:
        self._jaw_closed_cmd = True
        self._thin_rim_latched = bool(thin_rim)
        self._cur_jaw = 0.0
        self._move_fn(self.d_real.qpos[self.arm_qadr].copy(), self._jaw_to_ctrl(0.0))
        stalled = self.jaw_value()
        return self.is_holding(thin_rim=thin_rim), stalled

    def open_jaw_to(self, deg: float | None = None) -> dict[str, Any]:
        self._jaw_closed_cmd = False
        self._thin_rim_latched = False
        jv = self.cfg.jaw_max if deg is None else min(self.cfg.jaw_max, max(0.0, float(deg)))
        self._cur_jaw = jv
        self._move_fn(self.d_real.qpos[self.arm_qadr].copy(), self._jaw_to_ctrl(jv))
        tcp = self.current_tcp_xyz()
        self.last_receipt = {"ok": True, "collision": None, "jaw_deg": round(self.jaw_value(), 4), "held": False, "tcp_xyz": [round(float(v), 4) for v in tcp]}
        return self.last_receipt

    def pick(self, xyz: np.ndarray, yaw: float = 0.0, eyes: Any = None, target_hint: str | None = None,
             parallax: bool = True, parallax_mode: str = "two_stop", pitch: float | None = None, wrap_mod90: bool = True) -> tuple[bool, np.ndarray]:
        tgt = np.asarray(xyz, dtype=np.float64).copy()
        self.move_pose([tgt[0], tgt[1], max(0.13, float(tgt[2]) + 0.09)], yaw=yaw, jaw=self.cfg.jaw_max)
        self.move_pose([tgt[0], tgt[1], max(0.020, float(tgt[2]))], yaw=yaw, jaw=self.cfg.jaw_max)
        held, stalled = self.grasp_until_stall(thin_rim=(str(target_hint or "") in ("bin", "tray", "green_tray")))
        tcp_stall = self.current_tcp_xyz()
        self.move_pose([tgt[0], tgt[1], max(0.14, float(tgt[2]) + 0.10)], yaw=yaw, jaw=0.0)
        tcp = self.current_tcp_xyz()
        self.grasp_history.append({
            "held": bool(held), "stalled": float(stalled), "triangulated": False,
            "raw_xy": [float(tgt[0]), float(tgt[1])], "fk_xy": [round(float(tcp_stall[0]), 5), round(float(tcp_stall[1]), 5)],
            "tcp_z": float(tcp[2]),
        })
        return bool(held), tgt

    def place(self, xyz: np.ndarray, yaw: float = 0.0, eyes: Any = None, stack_align: bool = False,
              target_hint: str | None = None, pitch: float | None = None, wrap_mod90: bool = True) -> None:
        tgt = np.asarray(xyz, dtype=np.float64).copy()
        pz = max(0.056 if stack_align else 0.042, float(tgt[2]))
        self.move_pose([tgt[0], tgt[1], max(0.14, pz + 0.09)], yaw=yaw, jaw=0.0)
        self.move_pose([tgt[0], tgt[1], pz], yaw=yaw, jaw=0.0)
        self.open_jaw_to(self.cfg.jaw_max)
        self.move_pose([tgt[0], tgt[1], max(0.15, pz + 0.10)], yaw=yaw, jaw=self.cfg.jaw_max)

    def push(self, start_xyz: np.ndarray, goal_xyz: np.ndarray, yaw: float = 0.0) -> None:
        s, g = np.asarray(start_xyz, dtype=np.float64), np.asarray(goal_xyz, dtype=np.float64)
        u = g[:2] - s[:2]
        u = u / max(float(np.linalg.norm(u)), 1e-4)
        p0 = s[:2] - 0.04 * u
        zp = max(0.020, float(s[2]))
        self.move_pose([p0[0], p0[1], zp + 0.08], yaw=yaw, jaw=0.0)
        self.move_pose([p0[0], p0[1], zp], yaw=yaw, jaw=0.0)
        self.move_pose([g[0], g[1], zp], yaw=yaw, jaw=0.0)
        self.move_pose([g[0], g[1], zp + 0.08], yaw=yaw, jaw=self.cfg.jaw_max)

    def pull(self, start_xyz: np.ndarray, goal_xyz: np.ndarray, yaw: float = 0.0, pitch: float | None = None) -> bool:
        s, g = np.asarray(start_xyz, dtype=np.float64), np.asarray(goal_xyz, dtype=np.float64)
        zp = max(0.020, float(s[2]))
        self.move_pose([s[0], s[1], zp + 0.08], yaw=yaw, jaw=self.cfg.jaw_max)
        self.move_pose([s[0], s[1], zp], yaw=yaw, jaw=self.cfg.jaw_max)
        held, _ = self.grasp_until_stall()
        self.move_pose([g[0], g[1], zp], yaw=yaw, jaw=0.0)
        self.open_jaw_to(self.cfg.jaw_max)
        self.move_pose([g[0], g[1], zp + 0.08], yaw=yaw, jaw=self.cfg.jaw_max)
        return held

    def run_skill(self, name: str, max_steps: int = 150) -> dict[str, Any]:
        policy = self.skills.get(str(name))
        if policy is None:
            raise ValueError(f"unknown_skill:{name}")
        steps_run, blocked = 0, None
        q_cur = self.d_real.qpos[self.arm_qadr].copy()
        j_val = self._jaw_to_ctrl(self.jaw_value())
        for _ in range(max(1, min(int(max_steps), 300))):
            obs = self.env.observe()
            obs_dict = dict(obs) if isinstance(obs, dict) else {}
            obs_dict["qpos_rad"] = q_cur.copy()
            obs_dict["tcp_xyz"] = self.current_tcp_xyz().copy()
            obs_dict["jaw_deg"] = self.jaw_value()
            act = policy.select_action(obs_dict) if hasattr(policy, "select_action") else policy(obs_dict)
            if act is None or (isinstance(act, dict) and act.get("done")):
                break
            if isinstance(act, dict) and "xyz" in act:
                tgt_xyz = np.asarray(act["xyz"], dtype=np.float64)
                yaw_v = float(act.get("yaw", 0.0))
                if tgt_xyz.shape != (3,) or not np.all(np.isfinite(tgt_xyz)) or not np.isfinite(yaw_v):
                    blocked = "invalid_action"
                    break
                if float(tgt_xyz[2]) < self.z_floor_m:
                    blocked = "z_floor"
                    break
                if "jaw" in act:
                    jv = float(act["jaw"])
                    if not np.isfinite(jv):
                        blocked = "invalid_action"
                        break
                    j_val = self._jaw_to_ctrl(jv)
                q_tgt = np.clip(self._solve_ik_fn(tgt_xyz, yaw_v), self.arm_lo, self.arm_hi)
            else:
                arr = np.asarray(act, dtype=np.float64).ravel()
                n_chk = self.n_arm + (1 if len(arr) > self.n_arm else 0)
                if len(arr) < self.n_arm or not np.all(np.isfinite(arr[:n_chk])):
                    blocked = "invalid_action"
                    break
                q_tgt = np.clip(arr[: self.n_arm], self.arm_lo, self.arm_hi)
                if len(arr) > self.n_arm:
                    j_val = self._jaw_to_ctrl(float(arr[self.n_arm]))
            q_next = np.clip(q_cur + np.clip(q_tgt - q_cur, -0.12, 0.12), self.arm_lo, self.arm_hi)
            ok_pf, reason = self._preflight(q_next)
            if not ok_pf:
                blocked = reason
                break
            self._step_once_fn(q_next, j_val)
            q_cur = self.d_real.qpos[self.arm_qadr].copy()
            steps_run += 1
        tcp = self.current_tcp_xyz()
        self.last_receipt = {"ok": blocked is None, "collision": blocked, "steps": steps_run, "jaw_deg": round(self.jaw_value(), 4), "tcp_xyz": [round(float(v), 4) for v in tcp]}
        return self.last_receipt

    def run_policy_code(
        self, code: str, eyes: Any, workspace_bounds: tuple[tuple[float, float, float], tuple[float, float, float]],
        replan_fn: Any = None,
    ) -> tuple[bool, str, dict[str, Any]]:
        from jetrua.dsl import execute_policy_code

        p0_free = {bid: self.d_real.xpos[bid].copy() for bid in self._free_bids if float(self.d_real.xpos[bid][0]) > -1.0}
        top = self.env.observe().get("top_rgb")
        obs_obbs = eyes.extract_top_obbs(top) if (eyes is not None and top is not None) else []
        self.set_obstacle_obbs(obs_obbs, active_target=None)
        res = execute_policy_code(code, self, eyes=eyes, workspace_bounds=workspace_bounds, init_obbs=obs_obbs)
        self.set_obstacle_obbs(None)
        if (res.get("escalated") or res.get("misses", 0) > 0) and callable(replan_fn):
            new_dag = replan_fn(res)
            if isinstance(new_dag, dict) and new_dag.get("code"):
                return self.run_policy_code(str(new_dag["code"]), eyes, workspace_bounds, replan_fn=None)
        if res.get("escalated"):
            return False, f"escalated:{res.get('escalate_reason', '')}", res
        moved_dz = max((float(self.d_real.xpos[b][2] - p0[2]) for b, p0 in p0_free.items()), default=0.0)
        moved_dxy = max((float(np.linalg.norm(self.d_real.xpos[b][:2] - p0[:2])) for b, p0 in p0_free.items()), default=0.0)
        if self.grasp_history:
            ok = any(bool(g.get("held")) for g in self.grasp_history) or moved_dz > 0.020 or moved_dxy > 0.025
        else:
            ok = bool(self.last_receipt.get("ok", True))
        tcp_l = [round(float(v), 3) for v in self.current_tcp_xyz()]
        return ok, f"code_exec ok={ok} tcp={tcp_l} dz={moved_dz:.3f} dxy={moved_dxy:.3f}", res


class RebotArena:
    """Seeed reBot B601 6-DoF tabletop pick-and-place arena (RGB-only + pure-MuJoCo DLS IK)."""

    def __init__(self, task: str = "pick_place", width: int = 640, height: int = 480) -> None:
        self.task, self.width, self.height = task, width, height
        self.model = mujoco.MjModel.from_xml_path(str(REBOT_SCENE))
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height, width)
        self.arm_jnt = tuple(ROBOT_SPECS["rebot"]["arm_joints"])
        self.ctrl_steps = 0

    def reset(self, seed: int = 0) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        for nm in ("cube_red", "cube_blue"):
            qa = int(self.model.jnt_qposadr[self.model.body_jntadr[self.model.body(nm).id]])
            self.data.qpos[qa : qa + 2] += rng.uniform(-0.022, 0.022, size=2)
        mujoco.mj_forward(self.model, self.data)
        self.ctrl_steps = 0
        return self.observe()

    def detect_targets_from_rgb(self, top_rgb: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Segment red/blue cubes and green tray strictly from top_cam RGB (zero xpos)."""
        if top_rgb is None:
            self.renderer.update_scene(self.data, camera="top_cam")
            top_rgb = self.renderer.render().copy()
        hsv = cv2.cvtColor(top_rgb, cv2.COLOR_RGB2HSV)
        cpos, crot, _, fovy = _nominal_cam_pose(self.model, "top_cam")
        masks = {
            "red": cv2.inRange(hsv, (0, 120, 80), (12, 255, 255)) | cv2.inRange(hsv, (168, 120, 80), (180, 255, 255)),
            "blue": cv2.inRange(hsv, (100, 120, 80), (130, 255, 255)),
            "tray": cv2.inRange(hsv, (50, 70, 70), (88, 255, 255)),
        }
        return {k: _project_pixel(uv[0], uv[1], self.width, self.height, cpos, crot, fovy, 0.020) for k, m in masks.items() if (uv := _contour_uv(m, 60.0)) is not None}

    def solve_ik(self, target_xyz: np.ndarray | list[float], yaw_override: float | None = None) -> np.ndarray:
        """Solve 6-DoF IK for `grasp_site` pointing downward using pure MuJoCo Jacobians."""
        tgt = np.asarray(target_xyz, dtype=np.float64)
        pan_yaw = float(np.arctan2(tgt[1], max(tgt[0], 0.05)))
        ee_yaw = pan_yaw if yaw_override is None else float(yaw_override)
        return solve_ik_generic(
            self.model, self.data, "grasp_site", self.arm_jnt, tgt,
            tgt_rot=_rot_z_down(float(np.rad2deg(ee_yaw)), _REBOT_R_DOWN),
            seed_q=[pan_yaw, -1.8, -1.5, 1.0, 0.0, ee_yaw],
        )

    solve_mink = solve_ik

    def step_ctrl(self, ctrl8: np.ndarray) -> None:
        self.data.ctrl[:] = np.clip(ctrl8, self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1])
        mujoco.mj_step(self.model, self.data, nstep=10)
        self.ctrl_steps += 1

    def _move_smooth(self, q_arm: np.ndarray, grip: float, n_steps: int = 28, settle: int = 10, step_fn: Any = None) -> None:
        c0, c1, fn = self.data.ctrl[:8].copy(), np.concatenate([q_arm, [grip, -grip]]), step_fn or self.step_ctrl
        n_use = max(n_steps, int(np.ceil(float(np.max(np.abs(q_arm - c0[:6]))) / (1.15 * 0.02))))
        for i in range(1, n_use + 1):
            s = 0.5 - 0.5 * np.cos(np.pi * i / n_use)
            fn((1.0 - s) * c0 + s * c1)
        for _ in range(settle):
            fn(c1)

    def observe(self) -> dict[str, Any]:
        imgs = {}
        for cam in ("persp_cam", "top_cam", "wrist_cam"):
            self.renderer.update_scene(self.data, camera=cam)
            imgs[cam] = self.renderer.render().copy()
        return {**imgs, "qpos": self.data.qpos[14:22].copy()}

    def check_success(self, targets: tuple[str, ...] = ("red", "blue")) -> tuple[bool, str]:
        """Ground-truth evaluation only (reads body xpos strictly for scoring)."""
        if not targets:
            return False, "noop_targets"
        pr, pb = self.data.xpos[self.model.body("cube_red").id], self.data.xpos[self.model.body("cube_blue").id]
        ok_r = bool(0.365 <= pr[0] <= 0.475 and abs(pr[1]) <= 0.068 and pr[2] < 0.055)
        ok_b = bool(0.365 <= pb[0] <= 0.475 and abs(pb[1]) <= 0.068 and pb[2] < 0.055)
        by_c = {"red": ok_r, "blue": ok_b}
        ok = all(by_c[t] for t in targets if t in by_c) and all(not by_c[o] for o in ("red", "blue") if o not in targets)
        return ok, f"red={pr.round(3).tolist()} blue={pb.round(3).tolist()}"

    def _make_robo_backend(self, step_fn: Any = None, skills: dict[str, Any] | None = None) -> tuple[UniversalRoboBackend, Eyes]:
        def _solve_rb(tgt_xyz: np.ndarray, yaw: float = 0.0) -> np.ndarray:
            return self.solve_ik(tgt_xyz, yaw_override=(None if abs(yaw) < 1e-6 else yaw))

        def _move_rb(q_a: np.ndarray, g_v: float) -> None:
            self._move_smooth(q_a, g_v, 32, 8, step_fn)

        def _step_rb(q_a: np.ndarray, g_v: float) -> None:
            (step_fn or self.step_ctrl)(np.concatenate([q_a, [g_v, -g_v]]))

        t_pos, t_rot, t_quat, t_fovy = _nominal_cam_pose(self.model, "top_cam")
        eyes = Eyes({"width": self.width, "height": self.height, "top_pos": t_pos, "top_rot": t_rot, "top_quat": t_quat, "top_fovy": t_fovy, "wrist_fovy": 60.0}, workspace_bounds=((0.10, 0.55), (-0.30, 0.30)))
        grip_qa = int(self.model.jnt_qposadr[self.model.actuator_trnid[6, 0]])
        return UniversalRoboBackend(self.model, self.data, "grasp_site", self.arm_jnt, _solve_rb, _move_rb, self.observe, grip_qadr=grip_qa, grip_open=0.042, grip_close=0.002, step_once_fn=_step_rb, skills=skills), eyes

    def run_closed_loop(
        self, seed: int = 0, do_reset: bool = True, step_fn: Any = None, phase_fn: Any = None,
        targets: tuple[str, ...] = ("red", "blue"), dag: dict[str, Any] | None = None, replan_fn: Any = None,
        skills: dict[str, Any] | None = None,
    ) -> tuple[bool, float, str]:
        """RGB-only closed-loop execution of `robo.*` code, Turn-0 DAG ops, or tray sort."""
        if do_reset:
            self.reset(seed=seed)
        if isinstance(dag, dict) and dag.get("code"):
            ub, eyes_r = self._make_robo_backend(step_fn=step_fn, skills=skills)
            ok_c, msg_c, _ = ub.run_policy_code(str(dag["code"]), eyes_r, ((0.10, -0.30, 0.005), (0.55, 0.30, 0.30)), replan_fn=replan_fn)
            if targets and self.check_success(targets=targets)[0]:
                ok_c = True
            return ok_c, round(self.ctrl_steps * 0.02, 2), msg_c
        det = self.detect_targets_from_rgb()
        steps = list((dag or {}).get("steps") or [])
        has_custom_dag = bool(steps) and any(
            s.get("op") in ("move", "pose", "push", "sweep", "inspect")
            or s.get("stack_align")
            or (s.get("op") == "place" and str(s.get("target") or "") not in ("bin", "tray", "goal", ""))
            for s in steps
        )
        if has_custom_dag:
            cur_grip, picked_col, last_op, last_goal = 0.042, None, "", np.array([0.30, 0.0, 0.02])
            for st in steps:
                op, tgt_s = str(st.get("op") or ""), str(st.get("target") or "")
                xyz = np.asarray(st.get("xyz") or [0.28, 0.0, 0.022], dtype=np.float64).copy()
                if tgt_s in det and "box_2d" not in st:
                    xyz[:2] = det[tgt_s][:2]
                elif tgt_s in ("bin", "tray") and "tray" in det:
                    xyz[:2] = det["tray"][:2]
                if op == "pick":
                    picked_col = tgt_s if tgt_s in ("red", "blue") else picked_col
                    self._move_smooth(self.solve_ik([xyz[0], xyz[1], 0.14]), 0.042, 42, 8, step_fn)
                    q_g = self.solve_ik([xyz[0], xyz[1], max(0.022, float(xyz[2]))])
                    self._move_smooth(q_g, 0.042, 32, 8, step_fn)
                    self._move_smooth(q_g, 0.002, 22, 10, step_fn)
                    self._move_smooth(self.solve_ik([xyz[0], xyz[1], 0.15]), 0.002, 32, 8, step_fn)
                    cur_grip = 0.002
                elif op == "place":
                    pz = 0.058 if st.get("stack_align") else max(0.040, float(xyz[2]))
                    self._move_smooth(self.solve_ik([xyz[0], xyz[1], 0.15]), cur_grip, 42, 8, step_fn)
                    q_p = self.solve_ik([xyz[0], xyz[1], pz])
                    self._move_smooth(q_p, cur_grip, 32, 10, step_fn)
                    self._move_smooth(q_p, 0.042, 20, 8, step_fn)
                    self._move_smooth(self.solve_ik([xyz[0], xyz[1], 0.16]), 0.042, 26, 6, step_fn)
                    cur_grip, last_goal = 0.042, np.array([xyz[0], xyz[1], pz])
                elif op in ("move", "pose"):
                    self._move_smooth(self.solve_ik([xyz[0], xyz[1], float(xyz[2])], yaw_override=st.get("yaw")), cur_grip, 34, 8, step_fn)
                    last_goal = xyz.copy()
                elif op in ("push", "sweep"):
                    g = np.asarray(st.get("goal_xyz") or [xyz[0] + 0.08, xyz[1], 0.022], dtype=np.float64)
                    if tgt_s in det:
                        xyz[:2] = det[tgt_s][:2]
                    u = g[:2] - xyz[:2]
                    u = u / max(float(np.linalg.norm(u)), 1e-4)
                    p0 = xyz[:2] - 0.04 * u
                    self._move_smooth(self.solve_ik([p0[0], p0[1], 0.12]), 0.002, 32, 6, step_fn)
                    self._move_smooth(self.solve_ik([p0[0], p0[1], 0.022]), 0.002, 26, 6, step_fn)
                    self._move_smooth(self.solve_ik([g[0], g[1], 0.022]), 0.002, 38, 8, step_fn)
                    self._move_smooth(self.solve_ik([g[0], g[1], 0.12]), 0.042, 24, 6, step_fn)
                    cur_grip, last_goal = 0.042, g.copy()
                elif op == "inspect":
                    self._move_smooth(self.solve_ik([xyz[0], xyz[1], max(0.12, float(xyz[2]))]), cur_grip, 30, 6, step_fn)
                    last_goal = np.array([xyz[0], xyz[1], max(0.12, float(xyz[2]))])
                last_op = op
            pr, pb = self.data.xpos[self.model.body("cube_red").id], self.data.xpos[self.model.body("cube_blue").id]
            p_act = pr if picked_col == "red" else (pb if picked_col == "blue" else pr)
            if last_op == "move" and cur_grip < 0.01:
                ok_c = bool(p_act[2] > 0.08)
            elif any(s.get("stack_align") for s in steps):
                ok_c = bool(max(pr[2], pb[2]) > 0.045 and np.linalg.norm(pr[:2] - pb[:2]) < 0.035)
            elif last_op in ("place", "push", "sweep"):
                ok_c = bool(np.linalg.norm(p_act[:2] - last_goal[:2]) < 0.065 and p_act[2] > 0.005)
            else:
                ok_c = bool(np.linalg.norm(self.data.site_xpos[self.model.site("grasp_site").id] - last_goal) < 0.035)
            return ok_c, round(self.ctrl_steps * 0.02, 2), f"dag_op={last_op} red={pr.round(3).tolist()} blue={pb.round(3).tolist()}"

        if not targets:
            return False, round(self.ctrl_steps * 0.02, 2), "noop_instruction"
        if not all(k in det for k in (*targets, "tray")):
            return False, round(self.ctrl_steps * 0.02, 2), f"missing_rgb_targets:{list(det)}"
        tx, ty = float(det["tray"][0]), float(det["tray"][1])
        slot_y = {"red": ty - 0.028, "blue": ty + 0.028}
        for key in targets:
            place_y = slot_y.get(key, ty)
            cx, cy = float(det[key][0]), float(det[key][1])
            if phase_fn:
                phase_fn(f"Pick {key} cube")
            self._move_smooth(self.solve_ik([cx, cy, 0.14]), 0.042, 46, 10, step_fn)
            q_grasp = self.solve_ik([cx, cy, 0.022])
            self._move_smooth(q_grasp, 0.042, 34, 10, step_fn)
            self._move_smooth(q_grasp, 0.002, 22, 10, step_fn)
            self._move_smooth(self.solve_ik([cx, cy, 0.15]), 0.002, 34, 8, step_fn)
            if phase_fn:
                phase_fn(f"Place {key} cube into tray")
            self._move_smooth(self.solve_ik([tx, place_y, 0.15]), 0.002, 46, 10, step_fn)
            q_pl = self.solve_ik([tx, place_y, 0.042])
            self._move_smooth(q_pl, 0.002, 32, 10, step_fn)
            self._move_smooth(q_pl, 0.042, 20, 8, step_fn)
            self._move_smooth(self.solve_ik([tx, place_y, 0.16]), 0.042, 28, 8, step_fn)
        ok, msg = self.check_success(targets=targets)
        return ok, round(self.ctrl_steps * 0.02, 2), msg

    def close(self) -> None:
        if getattr(self, "renderer", None) is not None:
            self.renderer.close()
        self.renderer = self.data = self.model = None  # type: ignore[assignment]
        _trim_ram()


def _usd_link_geoms(prim: Any, mass_attr: float | None, default_len: float, mesh_assets: list[str] | None = None) -> list[str]:
    """Convert UsdGeom shapes (including `UsdGeom.Mesh` convex hulls) under a link prim into colliding MuJoCo geoms."""
    from pxr import Usd, UsdGeom  # type: ignore

    geoms, rgba = [], 'contype="2" conaffinity="2" rgba="0.88 0.90 0.94 1"'
    for gp in [prim, *(c for c in prim.GetChildren() if "Joint" not in c.GetTypeName() and not c.IsA(UsdGeom.Xform) and not c.IsA(UsdGeom.Camera))]:
        ms = f' mass="{mass_attr:.4f}"' if (mass_attr and not geoms) else ""
        if gp.IsA(UsdGeom.Mesh) and mesh_assets is not None:
            pts = UsdGeom.Mesh(gp).GetPointsAttr().Get()
            if pts is not None and len(pts) >= 4:
                arr = np.asarray([[float(p[0]), float(p[1]), float(p[2])] for p in pts], dtype=np.float64)
                if arr.ndim == 2 and arr.shape[1] == 3 and np.all(np.isfinite(arr)):
                    if len(arr) > 200:
                        arr = arr[np.linspace(0, len(arr) - 1, 200, dtype=int)]
                    mname = f"m_{re.sub(r'[^a-zA-Z0-9_]', '_', gp.GetPath().pathString.strip('/'))}"
                    vtxt = " ".join(f"{x:.4f} {y:.4f} {z:.4f}" for x, y, z in arr)
                    mesh_assets.append(f'<mesh name="{mname}" vertex="{vtxt}"/>')
                    geoms.append(f'<geom type="mesh" mesh="{mname}"{ms} {rgba}/>')
                    continue
        if gp.IsA(UsdGeom.Cube):
            sz = float(UsdGeom.Cube(gp).GetSizeAttr().Get() or 0.05) / 2.0
            geoms.append(f'<geom type="box" size="{sz:.4f} {sz:.4f} {sz:.4f}"{ms} {rgba}/>')
        elif gp.IsA(UsdGeom.Sphere):
            geoms.append(f'<geom type="sphere" size="{float(UsdGeom.Sphere(gp).GetRadiusAttr().Get() or 0.025):.4f}"{ms} {rgba}/>')
        elif gp.IsA(UsdGeom.Capsule) or gp.IsA(UsdGeom.Cylinder):
            kind = "capsule" if gp.IsA(UsdGeom.Capsule) else "cylinder"
            sh = (UsdGeom.Capsule if kind == "capsule" else UsdGeom.Cylinder)(gp)
            r, h = float(sh.GetRadiusAttr().Get() or (0.020 if kind == "capsule" else 0.022)), float(sh.GetHeightAttr().Get() or default_len) / 2.0
            geoms.append(f'<geom type="{kind}" size="{r:.4f} {h:.4f}" pos="0 0 {h:.4f}"{ms} {rgba}/>')
        elif gp.IsA(UsdGeom.Boundable) and gp != prim:
            if (ext := UsdGeom.Boundable(gp).ComputeExtent(Usd.TimeCode.Default())) and len(ext) == 2:
                half = np.maximum(np.abs(np.array(ext[1]) - np.array(ext[0])) / 2.0, 0.008)
                geoms.append(f'<geom type="box" size="{half[0]:.4f} {half[1]:.4f} {half[2]:.4f}"{ms} {rgba}/>')
    return geoms or [f'<geom type="capsule" fromto="0 0 0 0 0 {default_len:.4f}" size="0.020" mass="{mass_attr or 0.4:.4f}" {rgba}/>']


def _parse_usd_with_pxr(usd_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from pxr import Usd, UsdGeom, UsdPhysics  # type: ignore

    try:
        stage = Usd.Stage.Open(str(usd_path))
    except Exception as exc:
        raise ValueError(f"Failed to open OpenUSD stage {usd_path}: {exc}") from exc
    if stage is None:
        raise ValueError(f"Failed to open OpenUSD stage {usd_path}")
    all_j = [p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint) or p.IsA(UsdPhysics.PrismaticJoint) or "Joint" in p.GetTypeName()]
    if not all_j:
        all_j = [p for p in stage.Traverse() if p.IsA(UsdGeom.Xform) and re.match(r"^(joint|shoulder|elbow|wrist)", p.GetName(), re.I)]
    arm_j_prims = [p for p in all_j if "grip" not in p.GetName().lower() and "finger" not in p.GetName().lower()]
    grip_j_prims = [p for p in all_j if "grip" in p.GetName().lower() or "finger" in p.GetName().lower()]
    parsed, mesh_assets = [], []
    for i, jp in enumerate(arm_j_prims[:7]):
        is_slide = jp.IsA(UsdPhysics.PrismaticJoint)
        j_api = (UsdPhysics.PrismaticJoint if is_slide else UsdPhysics.RevoluteJoint)(jp)
        default_ax = "0 0 1" if i == 0 else "0 1 0"
        ax_a = j_api.GetAxisAttr() if hasattr(j_api, "GetAxisAttr") else None
        axis = {"X": "1 0 0", "Y": "0 1 0", "Z": "0 0 1"}.get(str(ax_a.Get() or "").upper(), default_ax) if (ax_a and ax_a.HasAuthoredValue()) else default_ax
        lo_v = j_api.GetLowerLimitAttr().Get() if hasattr(j_api, "GetLowerLimitAttr") else None
        hi_v = j_api.GetUpperLimitAttr().Get() if hasattr(j_api, "GetUpperLimitAttr") else None
        lo, hi = (-0.2, 0.2) if is_slide else (-2.8, 2.8)
        if lo_v is not None and hi_v is not None and np.isfinite(lo_v) and np.isfinite(hi_v):
            c_lo, c_hi = (float(np.deg2rad(lo_v)), float(np.deg2rad(hi_v))) if (not is_slide and (abs(hi_v) > 6.3 or abs(lo_v) > 6.3)) else (float(lo_v), float(hi_v))
            if c_lo < c_hi:
                lo, hi = c_lo, c_hi
        lp = jp.GetParent()
        if hasattr(j_api, "GetBody1Rel") and (tgts := j_api.GetBody1Rel().GetTargets()) and (tp := stage.GetPrimAtPath(tgts[0])) and tp.IsValid():
            lp = tp
        if not lp or not lp.IsValid() or lp == stage.GetPseudoRoot():
            lp = jp
        xf = UsdGeom.Xformable(lp)
        tr = xf.GetLocalTransformation().ExtractTranslation() if xf else (0.0, 0.0, 0.0)
        mass = float(UsdPhysics.MassAPI(lp).GetMassAttr().Get()) if lp.HasAPI(UsdPhysics.MassAPI) else None
        mass = mass if (mass is not None and np.isfinite(mass) and mass > 0.0) else None
        parsed.append({"name": jp.GetName(), "jtype": "slide" if is_slide else "hinge", "axis": axis, "range": (lo, hi), "pos": [float(tr[0]), float(tr[1]), float(tr[2])], "mass": mass, "geoms": _usd_link_geoms(lp, mass, 0.14 if i > 0 else 0.08, mesh_assets=mesh_assets)})
    extras: dict[str, Any] = {"cameras": [], "tcp_pos": None, "grip_joints": [p.GetName() for p in grip_j_prims[:2]], "mesh_assets": mesh_assets}
    for cp in stage.Traverse():
        if cp.IsA(UsdGeom.Camera):
            xf = UsdGeom.Xformable(cp)
            tr = xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation() if xf else (0.22, 0.0, 0.55)
            fl = float(UsdGeom.Camera(cp).GetFocalLengthAttr().Get() or 24.0)
            va = float(UsdGeom.Camera(cp).GetVerticalApertureAttr().Get() or 20.955)
            fovy = float(np.clip(2.0 * np.rad2deg(np.arctan2(va * 0.5, max(fl, 1.0))), 35.0, 90.0))
            extras["cameras"].append({"name": cp.GetName(), "pos": [float(tr[0]), float(tr[1]), float(tr[2])], "fovy": fovy})
        elif cp.IsA(UsdGeom.Xform) and any(t in cp.GetName().lower() for t in ("tcp", "grasp_site", "gripperframe", "ee_site")):
            xf = UsdGeom.Xformable(cp)
            tr = xf.GetLocalTransformation().ExtractTranslation() if xf else (0.0, 0.0, 0.05)
            extras["tcp_pos"] = [float(tr[0]), float(tr[1]), float(tr[2])]
    specs_out = parsed or [{"name": jn, "jtype": "hinge", "axis": "0 0 1" if i == 0 else "0 1 0", "range": (-2.8, 2.8), "pos": [0.0, 0.0, 0.0], "mass": None, "geoms": None} for i, jn in enumerate(("j1", "j2", "j3", "j4", "j5"))]
    return specs_out, extras


def _parse_usd_regex_fallback(usd_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw = usd_path.read_bytes()
    if raw.startswith(b"PXR-USDC"):
        raise ValueError("Binary .usdc OpenUSD requires `pip install usd-core`, or export as ASCII .usda.")
    txt = raw.decode("utf-8", errors="ignore")
    names = re.findall(r'def\s+Physics(?:Revolute|Prismatic)?Joint\s+"([^"]+)"', txt) or re.findall(r'def\s+Xform\s+"(joint[^"]+|shoulder[^"]+|elbow[^"]+|wrist[^"]+)"', txt) or ["j1", "j2", "j3", "j4", "j5"]
    arm_n = [n for n in names if "grip" not in n.lower() and "finger" not in n.lower()] or names
    return [{"name": jn, "jtype": "hinge", "axis": "0 0 1" if i == 0 else "0 1 0", "range": (-2.8, 2.8), "pos": [0.0, 0.0, 0.0], "mass": None, "geoms": None} for i, jn in enumerate(arm_n[:7])], {"cameras": [], "tcp_pos": None, "grip_joints": []}


def _usda_to_mjcf(usd_path: Path) -> str:
    try:
        import pxr  # type: ignore  # noqa: F401
        specs, extras = _parse_usd_with_pxr(usd_path)
    except ImportError:
        specs, extras = _parse_usd_regex_fallback(usd_path)
    n, has_real_pos = len(specs), any(float(np.linalg.norm(s["pos"])) > 1e-4 for s in specs)
    default_offsets = [0.06, 0.08] + [0.14] * max(0, n - 3) + ([0.06] if n >= 3 else [])
    nested_open, nested_close, acts = [], [], []
    for i, sp in enumerate(specs):
        jn, (lo, hi) = sp["name"], sp["range"]
        pos = sp["pos"] if has_real_pos else [0.0, 0.0, default_offsets[i]]
        next_len = float(np.linalg.norm(specs[i + 1]["pos"])) if (has_real_pos and i + 1 < n and float(np.linalg.norm(specs[i + 1]["pos"])) > 1e-4) else (default_offsets[i + 1] if i + 1 < len(default_offsets) else 0.06)
        geoms = sp["geoms"] if sp["geoms"] is not None else [f'<geom type="capsule" fromto="0 0 0 0 0 {next_len:.4f}" size="0.020" mass="0.4" contype="2" conaffinity="2" rgba="0.88 0.90 0.94 1"/>']
        nested_open.append(f'<body name="link_{jn}" pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}"><joint name="{jn}" type="{sp["jtype"]}" axis="{sp["axis"]}" range="{lo:.4f} {hi:.4f}" damping="0.5"/>{"".join(geoms)}')
        nested_close.append("</body>")
        acts.append(f'<position name="{jn}" joint="{jn}" ctrlrange="{lo:.4f} {hi:.4f}" kp="140" kv="14"/>')
    if nested_open and extras.get("tcp_pos"):
        tp = extras["tcp_pos"]
        nested_open[-1] += f'<site name="tcp_site" pos="{tp[0]:.4f} {tp[1]:.4f} {tp[2]:.4f}" size="0.008"/>'
    cam_xml = ""
    for c in extras.get("cameras") or []:
        cp = c["pos"]
        if "top" in c["name"].lower() or cp[2] > 0.35:
            cam_xml += f'<camera name="{c["name"]}" pos="{cp[0]:.4f} {cp[1]:.4f} {cp[2]:.4f}" xyaxes="0 -1 0 1 0 0" fovy="{c["fovy"]:.1f}"/>'
        elif nested_open:
            nested_open[-1] += f'<camera name="{c["name"]}" pos="0.03 0 0.02" xyaxes="0 -1 0 0.3 0 0.95" fovy="{c["fovy"]:.1f}"/>'
    mesh_xml = f'<asset>{"".join(extras.get("mesh_assets") or [])}</asset>' if extras.get("mesh_assets") else ""
    raw_xml = (
        f'<mujoco model="usd_{usd_path.stem}"><compiler angle="radian"/><option timestep="0.002" integrator="implicitfast" cone="elliptic" iterations="40"/>'
        f'{mesh_xml}<worldbody>{cam_xml}{"".join(nested_open)}{"".join(reversed(nested_close))}</worldbody><actuator>{"".join(acts)}</actuator></mujoco>'
    )
    return _rig_custom_spec(mujoco.MjSpec.from_string(raw_xml)).to_xml()


def _rpy_to_quat_str(rpy_str: str) -> str:
    vals = [float(v) for v in rpy_str.split()[:3]]
    q = _euler_to_quat(*((vals + [0.0, 0.0, 0.0])[:3]))
    return f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}"


def _urdf_to_mjcf(urdf_path: Path) -> str:
    root = ET.fromstring(urdf_path.read_text(encoding="utf-8", errors="ignore"))
    links = {el.attrib["name"]: el for el in root.findall("link") if "name" in el.attrib}
    children_of: dict[str, list[ET.Element]] = {}
    child_names: set[str] = set()
    for j in root.findall("joint"):
        p_el, c_el = j.find("parent"), j.find("child")
        if p_el is not None and c_el is not None and "link" in p_el.attrib and "link" in c_el.attrib:
            children_of.setdefault(p_el.attrib["link"], []).append(j)
            child_names.add(c_el.attrib["link"])

    def _link_geoms(lname: str) -> str:
        el = links.get(lname)
        if el is None:
            return '<geom type="capsule" fromto="0 0 0 0 0 0.08" size="0.020" mass="0.4" contype="2" conaffinity="2" rgba="0.88 0.90 0.94 1"/>'
        m_el = el.find("inertial/mass")
        mass = float(m_el.attrib.get("value", 0.4)) if m_el is not None else 0.4
        mass = mass if mass > 1e-4 else 0.4
        geoms: list[str] = []
        for vis in el.findall("visual") or el.findall("collision"):
            geom_el = vis.find("geometry")
            if geom_el is None:
                continue
            orig = vis.find("origin")
            xyz = orig.attrib.get("xyz", "0 0 0") if orig is not None else "0 0 0"
            q_attr = f' quat="{_rpy_to_quat_str(orig.attrib["rpy"])}"' if (orig is not None and "rpy" in orig.attrib) else ""
            ms = f' mass="{mass:.4f}"' if not geoms else ""
            rgba = 'contype="2" conaffinity="2" rgba="0.88 0.90 0.94 1"'
            if (b := geom_el.find("box")) is not None:
                sx, sy, sz = [max(0.004, float(v) / 2.0) for v in b.attrib.get("size", "0.04 0.04 0.08").split()[:3]]
                geoms.append(f'<geom type="box" pos="{xyz}"{q_attr} size="{sx:.4f} {sy:.4f} {sz:.4f}"{ms} {rgba}/>')
            elif (cy := geom_el.find("cylinder")) is not None:
                r, h = float(cy.attrib.get("radius", 0.022)), float(cy.attrib.get("length", 0.08)) / 2.0
                geoms.append(f'<geom type="cylinder" pos="{xyz}"{q_attr} size="{r:.4f} {h:.4f}"{ms} {rgba}/>')
            elif (sp := geom_el.find("sphere")) is not None:
                geoms.append(f'<geom type="sphere" pos="{xyz}"{q_attr} size="{float(sp.attrib.get("radius", 0.025)):.4f}"{ms} {rgba}/>')
            else:
                geoms.append(f'<geom type="capsule" fromto="0 0 0 0 0 0.08" size="0.020"{ms} {rgba}/>')
        return "".join(geoms) or f'<geom type="capsule" fromto="0 0 0 0 0 0.08" size="0.020" mass="{mass:.4f}" contype="2" conaffinity="2" rgba="0.88 0.90 0.94 1"/>'

    def _build_body(lname: str, j_el: ET.Element | None = None) -> str:
        pos, quat, j_xml = "0 0 0", "1 0 0 0", ""
        if j_el is not None:
            orig = j_el.find("origin")
            if orig is not None:
                pos = orig.attrib.get("xyz", "0 0 0")
                quat = _rpy_to_quat_str(orig.attrib.get("rpy", "0 0 0"))
            jtype = j_el.attrib.get("type", "revolute")
            if jtype != "fixed":
                jn = j_el.attrib.get("name", f"j_{lname}")
                ax = j_el.find("axis").attrib.get("xyz", "0 0 1") if j_el.find("axis") is not None else "0 0 1"
                lim = j_el.find("limit")
                lo, hi = (float(lim.attrib.get("lower", -2.8)), float(lim.attrib.get("upper", 2.8))) if lim is not None else (-2.8, 2.8)
                if lo >= hi:
                    lo, hi = -2.8, 2.8
                mj_t = "slide" if jtype == "prismatic" else "hinge"
                j_xml = f'<joint name="{jn}" type="{mj_t}" axis="{ax}" range="{lo:.4f} {hi:.4f}" damping="0.5"/>'
        kids = "".join(_build_body(cj.find("child").attrib["link"], cj) for cj in children_of.get(lname, []))
        return f'<body name={quoteattr(lname)} pos="{pos}" quat="{quat}">{j_xml}{_link_geoms(lname)}{kids}</body>'

    roots = [ln for ln in links if ln not in child_names] or (list(links)[:1])
    bodies_xml = "".join(_build_body(r) for r in roots)
    return f'<mujoco model={quoteattr("urdf_" + urdf_path.stem)}><compiler angle="radian"/><worldbody>{bodies_xml}</worldbody></mujoco>'


def _add_pos_actuator(spec: mujoco.MjSpec, name: str, joint: str, lo: float, hi: float, kp: float = 140.0, kv: float = 14.0) -> None:
    act = spec.add_actuator(name=name, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT)
    act.dyntype, act.gaintype, act.biastype = mujoco.mjtDyn.mjDYN_NONE, mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
    act.gainprm[0], act.biasprm[1], act.biasprm[2] = kp, -kp, -kv
    act.ctrllimited, act.ctrlrange = mujoco.mjtLimited.mjLIMITED_TRUE, [float(lo), float(hi)]


def _rig_custom_spec(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.iterations = max(int(spec.option.iterations), 40)
    for b in spec.bodies:
        if b.name != "world" and b.mass <= 0 and all((np.isnan(g.mass) or g.mass <= 0) and (np.isnan(g.density) or g.density <= 0) for g in b.geoms):
            b.mass, b.inertia, b.explicitinertial = 0.4, [0.001, 0.001, 0.001], True
    if len(spec.actuators) == 0:
        for j in spec.joints:
            if j.type in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE) and j.name:
                lo, hi = (float(j.range[0]), float(j.range[1])) if j.range[0] < j.range[1] else (-3.1416, 3.1416)
                _add_pos_actuator(spec, j.name, j.name, lo, hi)
    if len(spec.excludes) == 0:
        for b in spec.bodies:
            if b.name != "world" and b.parent and b.parent.name != "world" and b.name and b.parent.name:
                spec.add_exclude(bodyname1=b.parent.name, bodyname2=b.name)

    def _depth(body: Any) -> int:
        d = 0
        while body.parent and body.parent.name != "world":
            body, d = body.parent, d + 1
        return d

    arm_bodies = [b for b in spec.bodies if b.name != "world" and any(j.type in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE) for j in b.joints)]
    has_tcp = any(s.name in ("tcp_site", "grasp_site", "gripperframe", "attachment_site") for s in spec.sites if s.name)
    has_grip = any("grip" in j.name.lower() or "finger" in j.name.lower() for j in spec.joints if j.name)
    has_wcam = any("wrist" in c.name.lower() for c in spec.cameras if c.name)
    if arm_bodies and (not has_tcp or not has_grip or not has_wcam):
        leaf = max(arm_bodies, key=_depth)
        z_max = 0.0
        for g in leaf.geoms:
            if any(abs(v) > 1e-6 for v in g.fromto):
                z_max = max(z_max, float(g.fromto[2]), float(g.fromto[5]))
            else:
                hz = float(g.size[2]) if g.type == mujoco.mjtGeom.mjGEOM_BOX else (float(g.size[1]) if g.type in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER) else float(g.size[0]))
                z_max = max(z_max, float(g.pos[2]) + hz)
        ee_z = float(np.clip(z_max if z_max > 0.01 else 0.06, 0.02, 0.25))
        if not has_grip:
            ee = leaf.add_body(name="ee_gripper", pos=[0.0, 0.0, ee_z])
            palm = ee.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.012, 0.036, 0.008], pos=[0.0, 0.0, 0.008], mass=0.08, rgba=[0.2, 0.2, 0.25, 1.0])
            palm.contype = palm.conaffinity = 0
            if leaf.name:
                spec.add_exclude(bodyname1=leaf.name, bodyname2="ee_gripper")
            if not has_tcp:
                ee.add_site(name="tcp_site", pos=[0.0, 0.0, 0.050], size=[0.008, 0.008, 0.008])
            if not has_wcam:
                wc = ee.add_camera(name="wrist_cam", pos=[0.03, 0.0, 0.02], fovy=60.0)
                wc.alt.type, wc.alt.xyaxes = mujoco.mjtOrientation.mjORIENTATION_XYAXES, [0.0, -1.0, 0.0, 0.3, 0.0, 0.95]
            for side, sy, ax in (("grip_left", 0.030, [0.0, -1.0, 0.0]), ("grip_right", -0.030, [0.0, 1.0, 0.0])):
                fb = ee.add_body(name=f"{side}_body", pos=[0.0, sy, 0.016])
                spec.add_exclude(bodyname1="ee_gripper", bodyname2=f"{side}_body")
                if leaf.name:
                    spec.add_exclude(bodyname1=leaf.name, bodyname2=f"{side}_body")
                fb.add_joint(name=side, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=ax, range=[0.0, 0.030], damping=1.0)
                fg = fb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.010, 0.004, 0.024], pos=[0.0, 0.0, 0.024], mass=0.03, rgba=[0.15, 0.15, 0.2, 1.0])
                fg.condim, fg.friction = 6, [2.2, 0.05, 0.01]
                _add_pos_actuator(spec, side, side, 0.0, 0.030, kp=150.0, kv=10.0)
            spec.add_exclude(bodyname1="grip_left_body", bodyname2="grip_right_body")
        else:
            if not has_tcp:
                leaf.add_site(name="tcp_site", pos=[0.0, 0.0, ee_z], size=[0.008, 0.008, 0.008])
            if not has_wcam:
                wc = leaf.add_camera(name="wrist_cam", pos=[0.03, 0.0, ee_z], fovy=60.0)
                wc.alt.type, wc.alt.xyaxes = mujoco.mjtOrientation.mjORIENTATION_XYAXES, [0.0, -1.0, 0.0, 0.3, 0.0, 0.95]
    if not any("top" in c.name.lower() for c in spec.cameras if c.name):
        tc = spec.worldbody.add_camera(name="top_cam", pos=[0.22, 0.0, 0.55], fovy=58.0)
        tc.alt.type, tc.alt.xyaxes = mujoco.mjtOrientation.mjORIENTATION_XYAXES, [0.0, -1.0, 0.0, 1.0, 0.0, 0.0]
    if "table" not in {g.name for g in spec.geoms}:
        spec.worldbody.add_light(pos=[0.4, -0.4, 1.2], dir=[-0.3, 0.3, -1.0])
        tg = spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.5, 0.5, 0.02], pos=[0.2, 0.0, -0.02], rgba=[0.86, 0.80, 0.70, 1.0])
        tg.condim, tg.friction, tg.contype, tg.conaffinity = 6, [1.0, 0.03, 0.005], 3, 3
        for b in spec.bodies:
            if b.parent and b.parent.name == "world" and b.name and not any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in b.joints):
                spec.add_exclude(bodyname1="world", bodyname2=b.name)
    if not any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in spec.joints):
        for cname, pos, rgba in (("cube_red", [0.22, -0.04, 0.018], [0.9, 0.15, 0.15, 1.0]), ("cube_blue", [0.22, 0.04, 0.018], [0.15, 0.30, 0.90, 1.0])):
            cb = spec.worldbody.add_body(name=cname, pos=pos)
            cb.add_freejoint(name=f"{cname}_jnt")
            cg = cb.add_geom(name=f"{cname}_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.018, 0.018, 0.018], mass=0.03, rgba=rgba)
            cg.condim, cg.friction = 6, [1.8, 0.04, 0.005]
        bb = spec.worldbody.add_body(name="bin", pos=[0.22, 0.13, 0.0])
        bb.add_freejoint(name="bin_jnt")
        for sz, gp in (([0.055, 0.055, 0.002], [0.0, 0.0, 0.002]), ([0.002, 0.055, 0.016], [0.053, 0.0, 0.016]), ([0.002, 0.055, 0.016], [-0.053, 0.0, 0.016]), ([0.055, 0.002, 0.016], [0.0, 0.053, 0.016]), ([0.055, 0.002, 0.016], [0.0, -0.053, 0.016])):
            bg = bb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=sz, pos=gp, mass=0.02, rgba=[0.16, 0.65, 0.28, 1.0])
            bg.condim, bg.friction = 6, [1.8, 0.04, 0.005]
    return spec


def _load_custom_mjcf_or_urdf(p: Path) -> mujoco.MjModel:
    if p.suffix.lower() == ".urdf":
        txt = p.read_text(encoding="utf-8", errors="ignore")
        meshes = re.findall(r'<mesh\b[^>]*filename=["\']([^"\']+)["\']', txt)
        missing_mesh = any(fn.startswith("package://") or not (Path(fn).exists() or (p.parent / fn).exists()) for fn in meshes)
        spec = None
        if not missing_mesh:
            try:
                if "<mujoco" in txt:
                    spec = mujoco.MjSpec.from_file(str(p))
                else:
                    mdir = quoteattr(str(p.parent))
                    spec = mujoco.MjSpec.from_string(re.sub(r"(<robot\b[^>]*>)", lambda m_re: f"{m_re.group(1)}<mujoco><compiler discardvisual='false' meshdir={mdir}/></mujoco>", txt, count=1))
            except Exception:
                spec = None
        if spec is None:
            spec = mujoco.MjSpec.from_string(_urdf_to_mjcf(p))
    else:
        spec = mujoco.MjSpec.from_file(str(p))
    return _rig_custom_spec(spec).compile()


def load_robot_spec(
    target: str | Path,
    tcp_site: str | None = None,
    wrist_cam: str | None = None,
    top_cam: str | None = None,
    width: int | None = None,
    height: int | None = None,
) -> dict[str, Any]:
    """Load robot dict for SO-101, Seeed reBot B601, MJCF (.xml), URDF (.urdf), or OpenUSD (.usd/.usda/.usdc)."""
    t_str, low = str(target), str(target).lower()
    dim_kw = {"width": int(width), "height": int(height)} if (width and height) else {}
    for kind, spec in ROBOT_SPECS.items():
        if low in spec["aliases"]:
            env: Any = SO101BenchEnv("so101_pick_place", **dim_kw) if kind == "so101" else RebotArena(**dim_kw)
            return {"kind": kind, "env": env, "model": env.model, "tcp_site": spec["tcp_site"], "wrist_cam": spec["wrist_cam"], "top_cam": spec["top_cam"], "arm_joints": list(spec["arm_joints"])}
    p = Path(t_str)
    m = mujoco.MjModel.from_xml_string(_usda_to_mjcf(p)) if p.suffix.lower() in (".usd", ".usda", ".usdc") else _load_custom_mjcf_or_urdf(p)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    jnts = [m.joint(i).name for i in range(m.njnt) if int(m.jnt_type[i]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)) and m.joint(i).name and "grip" not in m.joint(i).name.lower() and "finger" not in m.joint(i).name.lower()]
    sites, cams = [m.site(i).name for i in range(m.nsite) if m.site(i).name], [m.camera(i).name for i in range(m.ncam) if m.camera(i).name]
    pref_site = next((s for s in ("tcp_site", "grasp_site", "gripperframe") if s in sites), sites[-1] if sites else "")
    return {"kind": f"custom:{p.suffix.lstrip('.') or 'mjcf'}", "path": str(p), "model": m, "data": d, "arm_joints": jnts, "tcp_site": tcp_site or pref_site, "wrist_cam": wrist_cam or next((c for c in cams if "wrist" in c.lower()), cams[-1] if cams else ""), "top_cam": top_cam or next((c for c in cams if "top" in c.lower()), cams[0] if cams else "")}


def from_robot(target: str | Path = "so101", tcp_site: str | None = None, wrist_cam: str | None = None, top_cam: str | None = None) -> Harness:
    """Return a runnable `Harness` for SO-101, Seeed reBot B601, or any `.usd`/`.urdf`/`.xml` file."""
    return Harness.from_robot(target, tcp_site=tcp_site, wrist_cam=wrist_cam, top_cam=top_cam)


def calibrate_top_camera(
    points_3d: Any, pixels_uv: Any, width: int, height: int,
    fovy: float | None = 58.0, wrist_fovy: float = 60.0, save_path: str | Path | None = None,
    use_ransac: bool = False,
) -> dict[str, Any]:
    """Solve real-world 6-DoF top camera pose (`top_pos`, `top_quat`) from >=4 3D-2D correspondences (auto-fits `fovy` if None)."""
    pts3 = np.asarray(points_3d, dtype=np.float64).reshape(-1, 3)
    pts2 = np.asarray(pixels_uv, dtype=np.float64).reshape(-1, 2)
    if len(pts3) < 4 or len(pts3) != len(pts2):
        raise ValueError("calibrate_top_camera requires >= 4 matched 3D-2D points")

    def _solve_for_fov(fov_deg: float) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, int]:
        fy = (height / 2.0) / np.tan(np.deg2rad(float(fov_deg)) / 2.0)
        K = np.array([[fy, 0.0, width / 2.0], [0.0, fy, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        p3, p2 = pts3, pts2
        inliers_n = len(p3)
        if use_ransac and len(p3) >= 5:
            ok_r, _, _, inl = cv2.solvePnPRansac(p3, p2, K, None, reprojectionError=8.0, confidence=0.99, flags=cv2.SOLVEPNP_EPNP)
            if ok_r and inl is not None and len(inl) >= 4:
                idx = inl.reshape(-1)
                p3, p2, inliers_n = p3[idx], p2[idx], int(len(idx))
        ok, rvec, tvec = cv2.solvePnP(p3, p2, K, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            ok, rvec, tvec = cv2.solvePnP(p3, p2, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            raise RuntimeError("cv2.solvePnP failed to converge on calibration points")
        rvec, tvec = cv2.solvePnPRefineLM(p3, p2, K, None, rvec, tvec)
        proj, _ = cv2.projectPoints(p3, rvec, tvec, K, None)
        rmse = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - p2) ** 2, axis=1))))
        return rmse, rvec, tvec, K, inliers_n

    if fovy is None:
        fov_cands = [float(f) for f in range(42, 82, 2)] if float(np.ptp(pts3[:, 2])) > 0.02 else [58.0]
        best = None
        for f_try in fov_cands:
            try:
                res_f = _solve_for_fov(f_try)
                if best is None or res_f[0] < best[0]:
                    best = (*res_f, f_try)
            except Exception:
                continue
        if best is None:
            raise RuntimeError("cv2.solvePnP failed to converge across FOV sweep")
        rmse, rvec, tvec, _, inliers_n, use_fov = best
    else:
        use_fov = float(fovy)
        rmse, rvec, tvec, _, inliers_n = _solve_for_fov(use_fov)

    R_cv, _ = cv2.Rodrigues(rvec)
    R_cam_to_world = R_cv.T @ np.diag([1.0, -1.0, -1.0])
    top_pos = (-R_cv.T @ tvec).reshape(3)
    q_mj = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q_mj, R_cam_to_world.reshape(9))
    calib = {
        "width": int(width), "height": int(height),
        "top_pos": [round(float(v), 5) for v in top_pos],
        "top_quat": [round(float(v), 6) for v in q_mj],
        "top_fovy": float(use_fov), "wrist_fovy": float(wrist_fovy),
        "reproj_rmse_px": round(rmse, 3), "inliers": inliers_n,
    }
    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(calib, indent=2) + "\n")
    return calib


def detect_gripper_motion_uv(rgb_a: np.ndarray, rgb_b: np.ndarray) -> tuple[float, float] | None:
    """Locate moving gripper jaw centroid (u, v) between two stationary-arm frames with jaw open vs. closed."""
    if rgb_a.shape[:2] != rgb_b.shape[:2] or rgb_a.ndim < 2:
        return None
    g_a = cv2.cvtColor(rgb_a, cv2.COLOR_RGB2GRAY) if rgb_a.ndim == 3 else rgb_a
    g_b = cv2.cvtColor(rgb_b, cv2.COLOR_RGB2GRAY) if rgb_b.ndim == 3 else rgb_b
    diff = cv2.GaussianBlur(cv2.absdiff(g_a, g_b), (3, 3), 0)
    if float(diff.max()) < 16.0:
        return None
    thresh = max(16, int(np.percentile(diff, 99.1)))
    _, mask = cv2.threshold(diff, thresh, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    h, w = diff.shape[:2]
    best = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(best))
    if area < 12.0 or area > 0.06 * h * w:
        return None
    mom = cv2.moments(best)
    if mom["m00"] <= 1e-6:
        return None
    return float(mom["m10"] / mom["m00"]), float(mom["m01"] / mom["m00"])


def auto_calibrate_from_frames(
    fk_points_3d: Any, frame_pairs: list[tuple[np.ndarray, np.ndarray]],
    fovy: float | None = None, wrist_fovy: float = 60.0, save_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Zero-click camera calibration from gripper FK points + open/closed frame pairs (no tags or clicks)."""
    pts3_list: list[list[float]] = []
    pts2_list: list[list[float]] = []
    img_wh: tuple[int, int] | None = None
    for fk3, (fa, fb) in zip(fk_points_3d, frame_pairs):
        uv = detect_gripper_motion_uv(fa, fb)
        if uv is not None:
            pts3_list.append([float(v) for v in fk3])
            pts2_list.append([uv[0], uv[1]])
            img_wh = (int(fa.shape[1]), int(fa.shape[0]))
    if len(pts3_list) < 4 or img_wh is None:
        return None
    pts3_arr = np.asarray(pts3_list, dtype=np.float64)
    if float(np.max(np.ptp(pts3_arr, axis=0))) < 0.03:
        return None
    try:
        cal = calibrate_top_camera(pts3_arr, np.asarray(pts2_list, dtype=np.float64), img_wh[0], img_wh[1], fovy=fovy, wrist_fovy=wrist_fovy, save_path=save_path, use_ransac=True)
    except Exception:
        return None
    if float(cal.get("reproj_rmse_px", 99.0)) > 8.0:
        return None
    return cal


def explain_failure(
    instruction: str, ok: bool, details: str = "", obbs: list[dict[str, Any]] | None = None,
    spine_res: dict[str, Any] | None = None,
) -> str:
    """Translate simulator/controller failures into plain-English user feedback."""
    if ok:
        return "Done."
    det_low = (details or "").lower()
    receipt_txt = " ".join(str(x) for x in ((spine_res or {}).get("logs") or []))
    low = (instruction or "").lower()
    if "noop_instruction" in det_low:
        return "No robot action requested — type a physical task like 'put the red cube into the green bin'."
    if "external_tug" in det_low or "external_tug" in receipt_txt:
        return "Paused and yielded because something pushed the arm."
    if "collision:bin_wall" in det_low or "collision:bin_wall" in receipt_txt:
        return "Stopped before moving because the bin wall blocks the gripper from this angle."
    if any(k in det_low or k in receipt_txt for k in ("collision:", "z_floor", "keepout")):
        return "Stopped before moving because that path would hit the table or a nearby object."
    mentioned = [c for c in ("red", "blue", "yellow", "green", "orange", "purple", "bin") if c in low]
    seen = {str(o.get("color") or "").lower() for o in (obbs or [])} | ({ "bin" } if any(str(o.get("kind") or "") == "bin" for o in (obbs or [])) else set())
    if obbs is not None and not obbs:
        return "Camera didn't spot any objects on the desk — check that the workspace is lit and unobstructed."
    for col in mentioned:
        if col not in seen and obbs:
            return f"Couldn't see the {col} object in the camera view — make sure it's inside the frame."
    for col in mentioned:
        for o in (obbs or []):
            oc = "bin" if str(o.get("kind") or "") == "bin" else str(o.get("color") or "").lower()
            if oc == col and isinstance(o.get("xyz"), list) and len(o["xyz"]) >= 2:
                ox, oy = float(o["xyz"][0]), float(o["xyz"][1])
                r = float(np.hypot(ox, oy))
                if r > 0.345:
                    cm = max(1, int(round((r - 0.34) * 100.0)))
                    return f"The {col} object is ~{cm} cm outside the arm's reach — slide it slightly closer to the base."
                if ox < 0.09:
                    return f"The {col} object is too close to the robot base — slide it forward into the workspace."
    if any(k in det_low or k in receipt_txt for k in ("place_missed_target", "dropped_in_transit", "dropped_mid_motion", "stack_xy_err")):
        return "Picked the object, but it slipped off the target spot on release — try running again."
    gh = (spine_res or {}).get("grasp_history") or []
    if "held=false" in det_low or "held=false" in receipt_txt.lower() or (gh and not any(bool(g.get("held")) for g in gh)):
        return "Gripper closed without getting a solid hold — try nudging the object slightly away from edges or neighbors."
    return f"Couldn't finish that move cleanly ({details or 'unknown error'})."


def load_camera_calibration(path: str | Path) -> dict[str, Any]:
    raw = json.loads(Path(path).read_text())
    out = {**raw, "top_pos": np.asarray(raw["top_pos"], dtype=np.float64), "top_quat": np.asarray(raw["top_quat"], dtype=np.float64)}
    if "wrist_cam_pos" in raw and "wrist_cam_quat" in raw:
        out["wrist_cam_pos"] = np.asarray(raw["wrist_cam_pos"], dtype=np.float64)
        out["wrist_cam_quat"] = np.asarray(raw["wrist_cam_quat"], dtype=np.float64)
    return out


def from_lerobot(robot: Any, use_degrees: bool = True, **kw: Any) -> LeRobotAdapter:
    return LeRobotAdapter(robot, use_degrees=use_degrees, **kw)


class _LeRobotEnvBridge:
    """MuJoCo-compatible env bridge forwarding Spine 50Hz commands to a LeRobot Robot."""

    def __init__(self, adapter: LeRobotAdapter) -> None:
        self.adapter, sim = adapter, adapter._sim_env
        self.model, self.data, self.cam_pos0, self.cam_quat0, self.dispatched = sim.model, sim.data, sim.cam_pos0, sim.cam_quat0, 0
        self._last_act_ts = 0.0

    def step_ctrl(self, q_rad: np.ndarray) -> None:
        q_arr = np.asarray(q_rad, dtype=np.float64)[: len(self.adapter._jnt_keys)]
        if self.adapter.dry_run:
            self.data.qpos[self.adapter._spine.qadr[: len(q_arr)]] = q_arr
            self.data.ctrl[self.adapter._spine.act_ids[: len(q_arr)]] = q_arr
            mujoco.mj_forward(self.model, self.data)
            self.dispatched += 1
            return
        vals = np.rad2deg(q_arr) if self.adapter.use_degrees else q_arr
        self.adapter.send_action({k: round(float(v), 4) for k, v in zip(self.adapter._jnt_keys, vals)})
        self.dispatched += 1
        self._last_act_ts = time.perf_counter()
        self.adapter._sync_joints_only(self.adapter.observe_joints())

    def observe(self) -> dict[str, Any]:
        if not self.adapter.dry_run and not hasattr(self.adapter.robot, "get_joint_positions") and self._last_act_ts > 0.0:
            since = time.perf_counter() - self._last_act_ts
            if 0.0 < since < self.adapter.uvc_settle_s:
                time.sleep(self.adapter.uvc_settle_s - since)
        q_rad, top, wrist = self.adapter._sync_from_obs(self.adapter.observe())
        return {"top_rgb": top, "wrist_rgb": wrist, "q_rad": q_rad}

    def has_peek_rgb(self) -> bool:
        return bool(hasattr(self.adapter.robot, "peek_rgb") and callable(self.adapter.robot.peek_rgb))

    def peek_rgb(self) -> dict[str, Any]:
        if self.has_peek_rgb():
            raw = self.adapter.robot.peek_rgb()
            return {"top_rgb": raw.get("top_rgb", raw.get("top")), "wrist_rgb": raw.get("wrist_rgb", raw.get("wrist"))}
        return {}


class LeRobotAdapter:
    """Closed-loop LeRobot adapter: observe() -> Eyes -> Brain -> Spine IK + gripper -> send_action()."""

    def __init__(
        self, robot: Any, use_degrees: bool = True,
        cameras: dict[str, Any] | None = None, calib_path: str | Path | None = None,
        embodiment: Any | None = None,
        workspace_bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
        max_speed_mps: float | None = None, z_floor_m: float = 0.005,
        keepout_boxes: list[tuple[list[float], list[float]]] | None = None,
        dry_run: bool = False, allow_replan: bool | None = None, uvc_settle_s: float = 0.0,
    ) -> None:
        self.robot, self.use_degrees, self.dry_run, self.allow_replan = robot, use_degrees, dry_run, allow_replan
        self.uvc_settle_s, self.workspace_bounds = float(uvc_settle_s), workspace_bounds
        auto_cal_p = default_cache_path("cam_auto_calib")
        self._custom_cams = (
            load_camera_calibration(calib_path) if (calib_path and Path(calib_path).exists())
            else (cameras if cameras is not None else (load_camera_calibration(auto_cal_p) if auto_cal_p.exists() else None))
        )
        self._auto_cal_pts3: list[np.ndarray] = []
        self._auto_cal_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        self._sim_env = SO101BenchEnv("so101_pick_place", width=320, height=240)
        for cn in ("cube_red", "cube_blue", "cube_yellow", "bin"):
            self._sim_env._hide_body(cn, free=True)
        mujoco.mj_forward(self._sim_env.model, self._sim_env.data)
        w_off = (
            (np.asarray(self._custom_cams["wrist_cam_pos"], dtype=np.float64), np.asarray(self._custom_cams["wrist_cam_quat"], dtype=np.float64))
            if isinstance(self._custom_cams, dict) and "wrist_cam_pos" in self._custom_cams and "wrist_cam_quat" in self._custom_cams
            else None
        )
        self._spine = Spine(self._sim_env, **({"cfg": embodiment} if embodiment is not None else {}), z_floor_m=z_floor_m, max_speed_mps=max_speed_mps, keepout_boxes=keepout_boxes, wrist_cam_offset=w_off)
        self._bridge = _LeRobotEnvBridge(self)
        self._spine.env = self._bridge
        jnames = list(self._spine.cfg.arm_joints) + [self._spine.cfg.gripper_joint]
        self._jnt_keys, self._cam_shape = [f"{j}.pos" for j in jnames], (240, 320, 3)

    def register_skill(self, name: str, policy: Any) -> None:
        self._spine.register_skill(name, policy)

    def auto_calibrate_step(self, fk_xyz: Any, rgb_open: np.ndarray, rgb_closed: np.ndarray) -> dict[str, Any] | None:
        """Feed one stationary jaw open/closed pair to silently auto-calibrate camera extrinsics + FOV."""
        self._auto_cal_pts3.append(np.asarray(fk_xyz, dtype=np.float64)[:3])
        self._auto_cal_pairs.append((rgb_open, rgb_closed))
        self._auto_cal_pts3 = self._auto_cal_pts3[-12:]
        self._auto_cal_pairs = self._auto_cal_pairs[-12:]
        cal = auto_calibrate_from_frames(self._auto_cal_pts3, self._auto_cal_pairs, fovy=None, save_path=default_cache_path("cam_auto_calib"))
        if cal is not None:
            self._custom_cams = load_camera_calibration(default_cache_path("cam_auto_calib"))
        return cal

    def auto_calibrate_hardware(self, log_fn: Any = None, settle_s: float = 0.08) -> dict[str, Any] | None:
        """One-time 6-pose mid-air jaw-wiggle self-calibration for uncalibrated real webcams."""
        if hasattr(self.robot, "get_observation"):
            obs0 = self.observe()
            self._jnt_keys = self._resolve_jnt_keys(obs0)
            self._sync_joints_only(obs0)
        jaw_gid = mujoco.mj_name2id(self._sim_env.model, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_box3")
        poses = (
            ([0.16, -0.10, 0.07], 0.0),
            ([0.26, -0.10, 0.08], 0.0),
            ([0.26, 0.10, 0.07], 0.0),
            ([0.16, 0.10, 0.06], 0.0),
            ([0.21, -0.04, 0.15], 0.2),
            ([0.23, 0.05, 0.14], -0.2),
        )
        fk_pts: list[np.ndarray] = []
        pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for xyz, yaw in poses:
            self._spine.move_tcp(np.array(xyz, dtype=np.float64), yaw, jaw_val=self._spine.cfg.jaw_max, speed=0.12)
            if settle_s > 0 and not self.dry_run:
                time.sleep(settle_s)
            obs_open = self._spine.env.observe()
            rgb_open = obs_open.get("top_rgb") if isinstance(obs_open, dict) else None
            p_open = (self._sim_env.data.geom_xpos[jaw_gid] if jaw_gid >= 0 else self._sim_env.data.site_xpos[self._spine.site_id]).copy()

            q_arm = self._sim_env.data.qpos[self._spine.qadr[: self._spine.n_arm]].copy()
            self._spine.move_to_joints(q_arm, self._spine.cfg.jaw_min, speed=0.14)
            if settle_s > 0 and not self.dry_run:
                time.sleep(settle_s)
            obs_closed = self._spine.env.observe()
            rgb_closed = obs_closed.get("top_rgb") if isinstance(obs_closed, dict) else None
            p_closed = (self._sim_env.data.geom_xpos[jaw_gid] if jaw_gid >= 0 else self._sim_env.data.site_xpos[self._spine.site_id]).copy()

            if isinstance(rgb_open, np.ndarray) and isinstance(rgb_closed, np.ndarray):
                fk_pts.append(0.5 * (p_open + p_closed))
                pairs.append((rgb_open, rgb_closed))
        self._spine.move_to_joints(np.deg2rad(HOME_DEG[: self._spine.n_arm]), self._spine.cfg.jaw_max, speed=0.14)
        cal_path = default_cache_path("cam_auto_calib")
        cal = auto_calibrate_from_frames(fk_pts, pairs, fovy=None, save_path=cal_path)
        if cal is not None:
            self._custom_cams = load_camera_calibration(cal_path)
            if callable(log_fn):
                log_fn(f"Camera aligned automatically (RMSE {cal['reproj_rmse_px']} px, FOV {int(cal['top_fovy'])} deg)")
        elif callable(log_fn):
            log_fn("Couldn't see the gripper in enough poses — using default overhead view (ensure whole arm is visible).")
        return cal

    def close(self) -> None:
        if getattr(self, "_sim_env", None) is not None:
            self._sim_env.close()
        self._sim_env = self._spine = None  # type: ignore[assignment]
        _trim_ram()

    def observe(self) -> dict[str, Any]:
        return self.robot.get_observation()

    def observe_joints(self) -> dict[str, Any]:
        return self.robot.get_joint_positions() if hasattr(self.robot, "get_joint_positions") and callable(self.robot.get_joint_positions) else self.robot.get_observation()

    def send_action(self, action: dict[str, float]) -> Any:
        return self.robot.send_action(action)

    def _resolve_jnt_keys(self, obs: dict[str, Any]) -> list[str]:
        jnames = [*self._spine.cfg.arm_joints, self._spine.cfg.gripper_joint]
        has_pos, has_bare = any(isinstance(k, str) and k.endswith(".pos") for k in obs), any(j in obs for j in jnames)
        return [f"{j}.pos" if f"{j}.pos" in obs else (j if (j in obs or (has_bare and not has_pos)) else f"{j}.pos") for j in jnames]

    def _sync_joints_only(self, obs: dict[str, Any]) -> np.ndarray:
        q_cur = self._sim_env.data.qpos[self._spine.qadr].copy()
        q_rad = np.asarray([(float(np.deg2rad(float(obs[k]))) if self.use_degrees else float(obs[k])) if k in obs and isinstance(obs[k], (int, float, np.floating)) else float(q_cur[i]) for i, k in enumerate(self._jnt_keys)], dtype=np.float64)
        self._sim_env.data.qpos[self._spine.qadr], self._sim_env.data.ctrl[self._spine.act_ids] = q_rad, q_rad
        mujoco.mj_forward(self._sim_env.model, self._sim_env.data)
        return q_rad

    def _sync_from_obs(self, obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q_rad = self._sync_joints_only(obs)
        top = next((obs[k] for k in ("top_rgb", "top", "observation.images.top") if k in obs and isinstance(obs[k], np.ndarray)), None)
        wrist = next((obs[k] for k in ("wrist_rgb", "wrist", "observation.images.wrist") if k in obs and isinstance(obs[k], np.ndarray)), None)
        if top is None:
            top = np.zeros(self._cam_shape, dtype=np.uint8)
        else:
            self._cam_shape = tuple(top.shape)
        return q_rad, top, (np.zeros_like(top) if wrist is None else wrist)

    def run(self, instruction: str = "pick_place", brain: Brain | None = None) -> RunResult:
        t0, self._bridge.dispatched = time.perf_counter(), 0
        obs = self.observe()
        self._jnt_keys = self._resolve_jnt_keys(obs)
        _, top, wrist = self._sync_from_obs(obs)
        base_cams = self._custom_cams if self._custom_cams is not None else self._sim_env.nominal_cameras()
        cams = {**base_cams, "width": int(top.shape[1]), "height": int(top.shape[0])}
        br = brain or Brain(priors_path=default_cache_path("lerobot_priors"))
        ws_xy = ((self.workspace_bounds[0][0], self.workspace_bounds[1][0]), (self.workspace_bounds[0][1], self.workspace_bounds[1][1])) if self.workspace_bounds else ((0.08, 0.36), (-0.22, 0.22))
        eyes = Eyes(cams, priors=br.priors["active"], workspace_bounds=ws_xy)
        obbs = eyes.extract_top_obbs(top) if bool(np.any(top > 0)) else []
        jpg, oj = eyes.build_turn0_packet(top, wrist, obbs, use_webp=_want_webp())
        low = instruction.lower()
        task_key = instruction if instruction in TASKS else ("so101_stack_cubes" if ("stack" in low or "on top of" in low or "onto" in low) else "so101_sort_two" if "sort" in low else "so101_push_sweep" if ("sweep" in low or "push" in low) else "so101_pick_place")
        dag, _, tok = br.compile_dag(instruction, jpg, oj, oracle_fn=(lambda t, o, p: mock_neon_plan(t, o, p)), workspace_bounds=self.workspace_bounds)
        eyes.resolve_step_boxes(dag, obbs, top_rgb=top)
        vlm_calls, extra, replan_cb = _vlm_calls(br), [0, 0], None
        if vlm_calls == 0 and not dag.get("steps") and not dag.get("code") and not is_noop_instruction(instruction):
            dag = mock_neon_plan(instruction if instruction not in TASKS else task_key, oj, br.priors["active"])
        replan_on = (os.environ.get("REFLEX_VLM_MODE") != "mock" and vlm_calls > 0) if self.allow_replan is None else bool(self.allow_replan)
        if replan_on:
            def _replan(obs_now: dict[str, Any], _misses: int) -> dict[str, Any]:
                t_now, w_now = obs_now["top_rgb"], obs_now["wrist_rgb"]
                o_now = eyes.extract_top_obbs(t_now) if bool(np.any(t_now > 0)) else []
                j_now, oj_now = eyes.build_turn0_packet(t_now, w_now, o_now, use_webp=_want_webp())
                rq = f"{instruction} | retry reason={obs_now.get('escalate_reason', 'miss')} receipts={json.dumps(obs_now.get('receipts', []))}"
                d2, _, tok2 = br.compile_dag(rq, j_now, oj_now, oracle_fn=(lambda t, o, p: mock_neon_plan(t, o, p)), workspace_bounds=self.workspace_bounds)
                extra[0] += _vlm_calls(br)
                extra[1] += tok2
                return eyes.resolve_step_boxes(d2, o_now, top_rgb=t_now)
            replan_cb = _replan
        res = self._spine.execute_dag(dag, eyes=(eyes if (obbs or dag.get("code") or any("box_2d" in s for s in dag["steps"])) else None), priors=br.priors["active"], replan_fn=replan_cb) if (dag.get("steps") or dag.get("code")) else {"misses": 0, "grasp_history": [], "ep_cam_delta": [0.0, 0.0]}
        dispatched = self._bridge.dispatched
        if hasattr(self.robot, "check_success") and callable(self.robot.check_success):
            ok = bool(self.robot.check_success())
            br.update_priors_sync(ok, res, obbs)
            details = f"actions_dispatched={dispatched} verified={ok}"
        else:
            gh = res.get("grasp_history", [])
            hw_held = any(bool(g.get("held")) for g in gh)
            if hw_held and not self.dry_run:
                br.update_priors_sync(True, res, obbs)
            ok = bool(hw_held) if gh else bool(self.dry_run and dispatched > 0)
            details = f"{'actions_dispatched_hw_held' if hw_held else 'actions_dispatched_unverified_hw'} steps={dispatched} dry_run={self.dry_run}"
        if ok and (vlm_calls + extra[0]) > 0:
            br.record_verified_plan(instruction, dag)
        human_msg = explain_failure(instruction, ok, details, obbs=obbs, spine_res=res)
        return RunResult(ok, round(time.perf_counter() - t0, 3), vlm_calls + extra[0], tok + extra[1], "lerobot", instruction, [round(float(v) * 1000.0, 2) for v in br.priors["active"]["cam_xy_residual_m"]], details, human_msg)


def _run_custom_mujoco(spec: dict[str, Any], instruction: str, brain: Brain | None = None, frame_cb: Any = None, skills: dict[str, Any] | None = None) -> RunResult:
    """Execute closed-loop Eyes + Brain + pure-MuJoCo DLS IK on custom MJCF/URDF/USD."""
    t0, m = time.perf_counter(), spec["model"]
    d = spec.get("data") or mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)
    arm_jnts, tcp_site = list(spec.get("arm_joints") or []), spec.get("tcp_site") or ""
    if not arm_jnts or not tcp_site:
        return RunResult(False, round(time.perf_counter() - t0, 4), 0, 0, spec["kind"], instruction, [0.0, 0.0], f"joints={len(arm_jnts)} missing_tcp_or_joints")
    free_bids = [int(m.jnt_bodyid[j]) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    if not free_bids:
        return RunResult(False, round(time.perf_counter() - t0, 4), 0, 0, spec["kind"], instruction, [0.0, 0.0], f"joints={len(arm_jnts)} no_movable_target")
    top_cam = spec.get("top_cam") or ""
    if not top_cam or mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, top_cam) < 0:
        return RunResult(False, round(time.perf_counter() - t0, 4), 0, 0, spec["kind"], instruction, [0.0, 0.0], "missing_top_cam")
    w_cam = spec.get("wrist_cam") or ""
    ren = mujoco.Renderer(m, 240, 320)
    try:
        ren.update_scene(d, camera=top_cam)
        top_rgb = ren.render().copy()
        if w_cam and mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, w_cam) >= 0:
            ren.update_scene(d, camera=w_cam)
            wrist_rgb = ren.render().copy()
        else:
            wrist_rgb = np.zeros_like(top_rgb)
    finally:
        ren.close()
    t_pos, t_rot, t_quat, t_fovy = _nominal_cam_pose(m, top_cam)
    br = brain or Brain(priors_path=default_cache_path("custom_mujoco_priors"))
    ws_custom = ((0.06, -0.30, 0.005), (0.45, 0.30, 0.30))
    eyes = Eyes({"width": 320, "height": 240, "top_pos": t_pos, "top_rot": t_rot, "top_quat": t_quat, "top_fovy": t_fovy, "wrist_fovy": 60.0}, priors=br.priors["active"], workspace_bounds=((0.06, 0.45), (-0.30, 0.30)))
    obbs = eyes.extract_top_obbs(top_rgb)
    jpg, oj = eyes.build_turn0_packet(top_rgb, wrist_rgb, obbs, use_webp=_want_webp())
    dag, _, tok = br.compile_dag(instruction, jpg, oj, oracle_fn=mock_neon_plan, workspace_bounds=ws_custom)
    eyes.resolve_step_boxes(dag, obbs, top_rgb=top_rgb)
    calls = _vlm_calls(br)
    if is_noop_instruction(instruction):
        return RunResult(False, round(time.perf_counter() - t0, 4), calls, tok, spec["kind"], instruction, [0.0, 0.0], f"joints={len(arm_jnts)} noop_instruction")
    has_code = bool(dag.get("code"))
    steps = [s for s in dag.get("steps", []) if s.get("op") in ("pick", "place", "move", "pose", "push", "sweep", "inspect")]
    if not has_code and not steps and not obbs:
        return RunResult(False, round(time.perf_counter() - t0, 4), calls, tok, spec["kind"], instruction, [0.0, 0.0], "target_not_detected_from_rgb")
    if not has_code and not steps and calls == 0:
        steps = [{"op": "pick", "target": obbs[0]["color"], "xyz": obbs[0]["xyz"]}]
    if not has_code and not steps:
        return RunResult(False, round(time.perf_counter() - t0, 4), calls, tok, spec["kind"], instruction, [0.0, 0.0], "empty_vlm_plan")
    grip_jnts = [m.joint(i).name for i in range(m.njnt) if m.joint(i).name and ("grip" in m.joint(i).name.lower() or "finger" in m.joint(i).name.lower())]
    sid = m.site(tcp_site).id
    arm_act_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in arm_jnts]
    grip_act_ids = [aid for n in grip_jnts if (aid := mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)) >= 0]
    if grip_act_ids:
        g_lo, g_hi = float(m.actuator_ctrlrange[grip_act_ids[0], 0]), float(m.actuator_ctrlrange[grip_act_ids[0], 1])
        g_jid = m.joint(grip_jnts[0]).id
        closes_inward = float(np.dot(m.body_pos[int(m.jnt_bodyid[g_jid])], m.jnt_axis[g_jid])) < -1e-5
        grip_open, grip_close = (float(np.clip(0.002, g_lo, g_hi)), (float(np.clip(0.024, g_lo, g_hi)) if g_hi > 0.005 else g_hi)) if closes_inward else (g_hi, g_lo)
    else:
        grip_open, grip_close = 0.0, 0.0

    def solve_ik(xyz: np.ndarray) -> np.ndarray:
        q_cur = np.array([d.qpos[m.joint(n).qposadr[0]] for n in arm_jnts], dtype=np.float64)
        seed = ([float(np.arctan2(xyz[1], max(xyz[0], 0.05))), 0.35, 1.2, 1.4] + [0.0] * max(0, len(arm_jnts) - 4)) if float(np.linalg.norm(q_cur)) < 0.1 else q_cur
        return solve_ik_generic(m, d, tcp_site, arm_jnts, xyz, tgt_rot=None, seed_q=seed)

    stride = [0]

    def step_to(q_arm: np.ndarray, grip_val: float, n_steps: int = 60) -> None:
        c0, c1 = d.ctrl.copy(), d.ctrl.copy()
        for aid, val in zip(arm_act_ids, q_arm):
            if aid >= 0:
                c1[aid] = val
        for gid in grip_act_ids:
            c1[gid] = grip_val
        for i in range(1, n_steps + 1):
            s = 0.5 - 0.5 * np.cos(np.pi * i / n_steps)
            d.ctrl[:] = (1.0 - s) * c0 + s * c1
            mujoco.mj_step(m, d, nstep=5)
            stride[0] += 1
            if callable(frame_cb) and stride[0] % 15 == 0:
                frame_cb(m, d, top_cam, w_cam)
        for _ in range(40):
            d.ctrl[:] = c1
            mujoco.mj_step(m, d, nstep=5)
            stride[0] += 1
            if callable(frame_cb) and stride[0] % 15 == 0:
                frame_cb(m, d, top_cam, w_cam)

    if callable(frame_cb):
        frame_cb(m, d, top_cam, w_cam)

    if has_code:
        def _obs_custom() -> dict[str, Any]:
            r_obs = mujoco.Renderer(m, 240, 320)
            try:
                r_obs.update_scene(d, camera=top_cam)
                return {"top_rgb": r_obs.render().copy()}
            finally:
                r_obs.close()

        def step_once(q_arm: np.ndarray, grip_val: float) -> None:
            c1 = d.ctrl.copy()
            for aid, val in zip(arm_act_ids, q_arm):
                if aid >= 0:
                    c1[aid] = val
            for gid in grip_act_ids:
                c1[gid] = grip_val
            d.ctrl[:] = c1
            mujoco.mj_step(m, d, nstep=5)
            stride[0] += 1
            if callable(frame_cb) and stride[0] % 15 == 0:
                frame_cb(m, d, top_cam, w_cam)

        grip_qa_c = int(m.joint(grip_jnts[0]).qposadr[0]) if grip_jnts else None
        ub_c = UniversalRoboBackend(m, d, tcp_site, arm_jnts, lambda tgt, _y=0.0: solve_ik(tgt), lambda qa, gv: step_to(qa, gv, n_steps=50), _obs_custom, grip_qadr=grip_qa_c, grip_open=grip_open, grip_close=grip_close, step_once_fn=step_once, skills=skills)
        ok_c, msg_c, _ = ub_c.run_policy_code(str(dag["code"]), eyes, ws_custom)
        if callable(frame_cb):
            frame_cb(m, d, top_cam, w_cam)
        return RunResult(ok_c, round(time.perf_counter() - t0, 4), calls, tok, spec["kind"], instruction, [0.0, 0.0], f"joints={len(arm_jnts)} {msg_c}")

    cur_grip, p0_map, tracked_bids = grip_open, {}, []
    for idx, st in enumerate(steps):
        op = st.get("op", "")
        xyz = np.array(st.get("xyz") or (obbs[0]["xyz"] if obbs else [0.22, 0.0, 0.04]), dtype=np.float64)
        tx, ty, tz = float(xyz[0]), float(xyz[1]), float(xyz[2])
        if op == "pick":
            if "box_2d" not in st and st.get("target") and st.get("target") != "bin":
                if (match := next((o for o in obbs if o["color"] == st.get("target")), None)) is not None:
                    tx, ty, tz = float(match["xyz"][0]), float(match["xyz"][1]), float(match["xyz"][2])
            tbid = min(free_bids, key=lambda bid: float(np.linalg.norm(d.xpos[bid][:2] - np.array([tx, ty]))))
            if tbid not in p0_map:
                p0_map[tbid] = d.xpos[tbid].copy()
                tracked_bids.append(tbid)
            step_to(solve_ik(np.array([tx, ty, tz + 0.09])), grip_open, n_steps=65)
            q_grasp = solve_ik(np.array([tx, ty, max(0.018, tz)]))
            step_to(q_grasp, grip_open, n_steps=65)
            step_to(q_grasp, grip_close, n_steps=45)
            cur_grip = grip_close
            step_to(solve_ik(np.array([tx, ty, tz + 0.10])), grip_close, n_steps=65)
            next_op = steps[idx + 1].get("op") if idx + 1 < len(steps) else ""
            if next_op not in ("place", "move"):
                step_to(solve_ik(np.array([tx - 0.04, ty + 0.08, tz + 0.09])), grip_close, n_steps=65)
        elif op == "place":
            pz = max(0.042, tz)
            step_to(solve_ik(np.array([tx, ty, pz + 0.10])), grip_close, n_steps=65)
            q_pl = solve_ik(np.array([tx, ty, pz]))
            step_to(q_pl, grip_close, n_steps=55)
            step_to(q_pl, grip_open, n_steps=45)
            cur_grip = grip_open
            step_to(solve_ik(np.array([tx, ty, pz + 0.10])), grip_open, n_steps=50)
        elif op in ("move", "pose"):
            step_to(solve_ik(np.array([tx, ty, tz])), cur_grip, n_steps=60)
        elif op in ("push", "sweep"):
            gxyz = np.array(st.get("goal_xyz") or [tx + 0.08, ty, tz], dtype=np.float64)
            gx, gy, gz = float(gxyz[0]), float(gxyz[1]), float(gxyz[2])
            tbid = min(free_bids, key=lambda bid: float(np.linalg.norm(d.xpos[bid][:2] - np.array([tx, ty]))))
            if tbid not in p0_map:
                p0_map[tbid] = d.xpos[tbid].copy()
                tracked_bids.append(tbid)
            d_push = np.array([gx - tx, gy - ty], dtype=np.float64)
            n_dp = float(np.linalg.norm(d_push))
            u = d_push / n_dp if n_dp > 1e-4 else np.array([1.0, 0.0])
            step_to(solve_ik(np.array([tx - 0.04 * u[0], ty - 0.04 * u[1], tz + 0.08])), grip_close, n_steps=50)
            step_to(solve_ik(np.array([tx - 0.04 * u[0], ty - 0.04 * u[1], max(0.020, tz)])), grip_close, n_steps=50)
            step_to(solve_ik(np.array([gx, gy, max(0.020, gz)])), grip_close, n_steps=65)
            step_to(solve_ik(np.array([gx, gy, max(0.020, gz) + 0.08])), grip_open, n_steps=45)
            cur_grip = grip_open
        elif op == "inspect":
            step_to(solve_ik(np.array([tx, ty, max(0.08, tz)])), cur_grip, n_steps=50)

    if callable(frame_cb):
        frame_cb(m, d, top_cam, w_cam)

    if tracked_bids:
        last_op = str(steps[-1].get("op") or "")
        last_xyz = np.asarray(steps[-1].get("goal_xyz") or steps[-1].get("xyz") or [0.22, 0.0, 0.04], dtype=np.float64)
        moved_dz = max(float(d.xpos[bid][2] - p0_map[bid][2]) for bid in tracked_bids)
        moved_dxy = max(float(np.linalg.norm(d.xpos[bid][:2] - p0_map[bid][:2])) for bid in tracked_bids)
        on_table = all(float(d.xpos[bid][2]) > 0.004 for bid in tracked_bids)
        if last_op == "place":
            bin_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "bin")
            goal_xy = d.xpos[bin_bid][:2] if (steps[-1].get("target") == "bin" and bin_bid >= 0) else last_xyz[:2]
            ok = bool(on_table and any(float(np.linalg.norm(d.xpos[bid][:2] - goal_xy)) < 0.095 for bid in tracked_bids))
        elif last_op == "move" and cur_grip == grip_close:
            ok = bool(moved_dz > 0.035)
        elif last_op in ("push", "sweep"):
            ok = bool(on_table and moved_dxy > 0.025 and any(float(np.linalg.norm(d.xpos[bid][:2] - last_xyz[:2])) < 0.085 for bid in tracked_bids))
        else:
            ok = bool(moved_dz > 0.025)
    else:
        moved_dz, moved_dxy = 0.0, 0.0
        last_xyz = np.asarray(steps[-1].get("xyz") or [0.22, 0.0, 0.08], dtype=np.float64)
        if steps[-1].get("op") == "inspect":
            last_xyz[2] = max(0.08, float(last_xyz[2]))
        ok = bool(float(np.linalg.norm(d.site_xpos[sid] - last_xyz)) < 0.035)
    det_c = f"joints={len(arm_jnts)} src=eyes_top_cam dz={moved_dz:.3f} dxy={moved_dxy:.3f}"
    return RunResult(ok, round(time.perf_counter() - t0, 4), calls, tok, spec["kind"], instruction, [0.0, 0.0], det_c, explain_failure(instruction, ok, det_c))


class Harness:
    """Unified jetRUA Python interface across SO-101, Seeed reBot B601, LeRobot, URDF & OpenUSD."""

    def __init__(self, backend: Any, name: str = "so101", allow_replan: bool | None = None) -> None:
        self.backend, self.name, self.allow_replan = backend, name, allow_replan
        self.brain = Brain(priors_path=default_cache_path(f"{name.replace(':', '_')}_priors"))
        self.skills: dict[str, Any] = {}

    def register_skill(self, name: str, policy: Any) -> None:
        self.skills[str(name)] = policy
        if isinstance(self.backend, LeRobotAdapter):
            self.backend.register_skill(name, policy)

    @classmethod
    def from_robot(cls, target: str | Path = "so101", allow_replan: bool | None = None, **kw: Any) -> Harness:
        info = load_robot_spec(target, **kw)
        return cls(info, name=info["kind"], allow_replan=allow_replan)

    @classmethod
    def from_lerobot(cls, robot: Any, use_degrees: bool = True, **kw: Any) -> Harness:
        return cls(from_lerobot(robot, use_degrees=use_degrees, **kw), name="lerobot", allow_replan=kw.get("allow_replan"))

    def close(self) -> None:
        if isinstance(self.backend, dict) and (env := self.backend.get("env")) is not None and hasattr(env, "close"):
            env.close()
            self.backend.clear()
        elif hasattr(self.backend, "close"):
            self.backend.close()
        elif hasattr(self.backend, "env") and hasattr(self.backend.env, "close"):
            self.backend.env.close()
        self.backend = None
        _trim_ram()

    def run(self, instruction: str = "pick_place", seed: int = 0, frame_cb: Any = None, step_cb: Any = None) -> RunResult:
        if isinstance(self.backend, LeRobotAdapter):
            return self.backend.run(instruction, brain=self.brain)
        t0 = time.perf_counter()
        env = self.backend["env"] if isinstance(self.backend, dict) and "env" in self.backend else None
        low = instruction.lower()
        if isinstance(env, RebotArena):
            obs = env.reset(seed=seed)
            if callable(frame_cb):
                frame_cb(env.model, env.data, "top_cam", "wrist_cam")
            t_pos, t_rot, t_quat, t_fovy = _nominal_cam_pose(env.model, "top_cam")
            eyes = Eyes({"width": env.width, "height": env.height, "top_pos": t_pos, "top_rot": t_rot, "top_quat": t_quat, "top_fovy": t_fovy, "wrist_fovy": 60.0}, workspace_bounds=((0.10, 0.55), (-0.30, 0.30)))
            obbs = eyes.extract_top_obbs(obs["top_cam"])
            jpg, oj = eyes.build_turn0_packet(obs["top_cam"], obs["wrist_cam"], obbs)
            dag, _, tok = self.brain.compile_dag(instruction, jpg, oj, oracle_fn=mock_neon_plan, workspace_bounds=((0.10, -0.30, 0.005), (0.55, 0.30, 0.30)))
            eyes.resolve_step_boxes(dag, obbs)
            if is_noop_instruction(instruction):
                return RunResult(False, round(time.perf_counter() - t0, 3), _vlm_calls(self.brain), tok, "rebot", env.task, [0.0, 0.0], "noop_instruction", explain_failure(instruction, False, "noop_instruction", obbs=obbs))
            explicit = tuple(c for c in ("red", "blue") if c in low)
            from_dag = tuple(dict.fromkeys(str(s.get("target")) for s in dag.get("steps", []) if s.get("op") == "pick" and s.get("target") in ("red", "blue")))
            targets = explicit if 0 < len(explicit) < 2 else (from_dag if (from_dag and _vlm_calls(self.brain) > 0) else ("red", "blue"))
            orig_step = env.step_ctrl

            def _rebot_step(ctrl: np.ndarray) -> None:
                orig_step(ctrl)
                if callable(step_cb):
                    step_cb(env, ctrl)

            ok, sim_s, details = env.run_closed_loop(seed=seed, do_reset=False, step_fn=(_rebot_step if callable(step_cb) else None), targets=targets, dag=dag, skills=self.skills)
            if callable(frame_cb):
                frame_cb(env.model, env.data, "top_cam", "wrist_cam")
            if ok and _vlm_calls(self.brain) > 0:
                self.brain.record_verified_plan(instruction, dag)
            return RunResult(ok, round(time.perf_counter() - t0, 3), _vlm_calls(self.brain), tok, "rebot", env.task, [0.0, 0.0], f"{details} sim_s={sim_s}", explain_failure(instruction, ok, details, obbs=obbs))
        if isinstance(env, SO101BenchEnv):
            task = instruction if instruction in TASKS else ("so101_stack_cubes" if ("stack" in low or "on top of" in low or "onto" in low) else "so101_sort_two" if "sort" in low else "so101_push_sweep" if ("sweep" in low or "push" in low) else "so101_pick_place")
            env.task = task
            obs = env.reset(seed=seed)
            if callable(frame_cb):
                frame_cb(env.model, env.data, "top_cam", "wrist_cam")
            eyes = Eyes(env.nominal_cameras(), priors=self.brain.priors["active"])
            obbs = eyes.extract_top_obbs(obs["top_rgb"])
            jpg, oj = eyes.build_turn0_packet(obs["top_rgb"], obs["wrist_rgb"], obbs, use_webp=_want_webp())
            dag, _, tok = self.brain.compile_dag(instruction, jpg, oj, oracle_fn=mock_neon_plan)
            eyes.resolve_step_boxes(dag, obbs, top_rgb=obs["top_rgb"])
            vlm_calls, extra, replan_cb = _vlm_calls(self.brain), [0, 0], None
            if vlm_calls == 0 and not dag.get("steps") and not dag.get("code") and not is_noop_instruction(instruction):
                dag = mock_neon_plan(instruction, oj, self.brain.priors["active"])
            replan_on = (os.environ.get("REFLEX_VLM_MODE") != "mock" and vlm_calls > 0) if self.allow_replan is None else bool(self.allow_replan)
            if replan_on:
                def _replan(obs_now: dict[str, Any], _misses: int) -> dict[str, Any]:
                    o_now = eyes.extract_top_obbs(obs_now["top_rgb"])
                    j_now, oj_now = eyes.build_turn0_packet(obs_now["top_rgb"], obs_now["wrist_rgb"], o_now, use_webp=_want_webp())
                    rq = f"{instruction} | retry reason={obs_now.get('escalate_reason', 'miss')} receipts={json.dumps(obs_now.get('receipts', []))}"
                    d2, _, tok2 = self.brain.compile_dag(rq, j_now, oj_now, oracle_fn=mock_neon_plan)
                    extra[0] += _vlm_calls(self.brain)
                    extra[1] += tok2
                    return eyes.resolve_step_boxes(d2, o_now, top_rgb=obs_now["top_rgb"])
                replan_cb = _replan
            orig_step = env.step_ctrl
            if callable(step_cb):
                def _wrapped_step(q_rad: np.ndarray) -> None:
                    orig_step(q_rad)
                    step_cb(env, q_rad)
                env.step_ctrl = _wrapped_step  # type: ignore[method-assign]
            try:
                sp_s = Spine(env)
                sp_s.skills.update(self.skills)
                res = sp_s.execute_dag(dag, eyes=eyes, priors=self.brain.priors["active"], replan_fn=replan_cb)
                ok, msg = env.check_success()
                is_motion_only = not ok and instruction not in TASKS and not any(w in low for w in ("pick", "place", "put", "stack", "sort", "sweep", "push", "pull", "grasp", "bin", "tray")) and bool(dag.get("code") or (dag.get("steps") and all(s.get("op") in ("move", "pose", "inspect") for s in dag["steps"])))
                if is_motion_only:
                    ok = bool(not res.get("escalated") and sp_s.last_receipt.get("ok", True))
                    msg = f"pose_exec ok={ok} tcp={sp_s.last_receipt.get('tcp_xyz')}"
                self.brain.update_priors_sync(ok, res, obbs)
                if ok and (vlm_calls + extra[0]) > 0:
                    self.brain.record_verified_plan(instruction, dag)
            finally:
                env.step_ctrl = orig_step  # type: ignore[method-assign]
            if callable(frame_cb):
                frame_cb(env.model, env.data, "top_cam", "wrist_cam")
            sim_s = round(env.ctrl_steps * 0.02, 2)
            det_s = f"{msg} sim_s={sim_s}"
            human_msg = explain_failure(instruction, ok, det_s, obbs=obbs, spine_res=res)
            return RunResult(ok, round(time.perf_counter() - t0, 3), vlm_calls + extra[0], tok + extra[1], "so101", task, [round(v * 1000, 2) for v in self.brain.priors["active"]["cam_xy_residual_m"]], det_s, human_msg)
        return _run_custom_mujoco(self.backend, instruction, brain=self.brain, frame_cb=frame_cb, skills=self.skills)

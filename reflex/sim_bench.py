"""4-task Domain-Randomized SO-101 LeRobot MuJoCo suite & wall-clock/VRAM profiler."""
from __future__ import annotations

import os, subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import mujoco, numpy as np, psutil

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets" / "so101"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
TASKS = ("so101_pick_place", "so101_stack_cubes", "so101_sort_two", "so101_push_sweep")
HOME_DEG = np.array([0.0, -98.0, 95.0, -75.0, 0.0, 45.0], dtype=np.float64)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    out = np.zeros(4, dtype=np.float64)
    mujoco.mju_mulQuat(out, q1, q2)
    return out


def _euler_to_quat(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(r/2), np.sin(r/2), np.cos(p/2), np.sin(p/2), np.cos(y/2), np.sin(y/2)
    return np.array([cr*cp*cy + sr*sp*sy, sr*cp*cy - cr*sp*sy, cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy], dtype=np.float64)


def query_memory_mb() -> tuple[float, float]:
    rss = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    vram = 0.0
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                      stderr=subprocess.DEVNULL, text=True, timeout=1.0).strip().splitlines()
        if out:
            vram = float(out[0])
    except Exception:
        pass
    return round(rss, 1), round(vram, 1)


@dataclass
class EpisodeMetrics:
    task: str; seed: int; success: bool; sim_motion_s: float = 0.0; cv_wall_s: float = 0.0
    vlm_wall_s: float = 0.0; compute_wall_s: float = 0.0; real_equiv_wall_s: float = 0.0
    peak_ram_mb: float = 0.0; vram_mb: float = 0.0; tokens_used: int = 0; reason: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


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
            self._set_free_pose("cube_red", np.array([rng.uniform(0.18, 0.27), rng.uniform(-0.12, 0.00)]), float(rng.uniform(-np.pi/4, np.pi/4)))
        elif self.task == "so101_stack_cubes":
            b_xy = np.array([0.295 if adversarial else rng.uniform(0.19, 0.27), rng.uniform(0.02, 0.11)])
            for _ in range(50):
                r_xy = np.array([rng.uniform(0.18, 0.27), rng.uniform(-0.12, -0.02)])
                if np.linalg.norm(r_xy - b_xy) > 0.08:
                    break
            self._set_free_pose("cube_blue", b_xy, float(rng.uniform(-np.pi/4, np.pi/4)))
            self._set_free_pose("cube_red", r_xy, float(rng.uniform(-np.pi/4, np.pi/4)))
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
                yaw = np.pi/4 if adversarial else float(rng.uniform(-np.pi/4, np.pi/4))
                self._set_free_pose("cube_red", r_xy, yaw); self._set_free_pose("cube_blue", b_xy, yaw)
            else:
                for _ in range(50):
                    b_xy = np.array([rng.uniform(0.19, 0.27), rng.uniform(-0.05, 0.05)])
                    if np.linalg.norm(b_xy - r_xy) > 0.065:
                        break
                self._set_free_pose("cube_red", r_xy, float(rng.uniform(-np.pi/4, np.pi/4)))
                self._set_free_pose("cube_blue", b_xy, float(rng.uniform(-np.pi/4, np.pi/4)))
        elif self.task == "so101_push_sweep":
            z_xy = np.array([rng.uniform(0.21, 0.26), rng.uniform(0.09, 0.13)])
            m.body_pos[m.body("zone_sweep").id] = np.array([z_xy[0], z_xy[1], 0.0005])
            y_xy = np.array([z_xy[0] + rng.uniform(-0.025, 0.025), rng.uniform(-0.06, 0.00)])
            self._set_free_pose("cube_yellow", y_xy, float(rng.uniform(-np.pi/4, np.pi/4)))
        mujoco.mj_forward(m, d); mujoco.mj_step(m, d, nstep=10)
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
        self.renderer.update_scene(self.data, camera="top_cam"); top_rgb = self.renderer.render().copy()
        self.renderer.update_scene(self.data, camera="wrist_cam"); wrist_rgb = self.renderer.render().copy()
        return {"top_rgb": top_rgb, "wrist_rgb": wrist_rgb, "q_rad": self.data.qpos[self.qadr].copy()}

    def check_success(self) -> tuple[bool, str]:
        tcp = self.data.site_xpos[self.grip_site_id]
        if self.task == "so101_pick_place":
            c, b = self.body_pos("cube_red"), self.body_pos("bin")
            ok = abs(c[0]-b[0]) < 0.045 and abs(c[1]-b[1]) < 0.045 and c[2] < 0.055 and np.linalg.norm(tcp-c) > 0.035
            return bool(ok), f"cube_to_bin_xy={np.linalg.norm(c[:2]-b[:2]):.3f} z={c[2]:.3f}"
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

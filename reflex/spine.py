"""Dual-MjData CPU twin (d_real + 12ms d_sandbox) + 4D IK + 50Hz primitives."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import time, mujoco, numpy as np

from reflex.sim_bench import HOME_DEG


@dataclass(frozen=True)
class EmbodimentConfig:
    name: str; arm_joints: tuple[str, ...]; gripper_joint: str; tcp_site: str; wrist_cam: str
    approach_axis: int; approach_sign: float; jaw_axis: int; jaw_min: float; jaw_max: float
    stall_delta: float; is_linear_jaw: bool = False; open_jaw_offset_m: float = 0.0


SO101_CFG = EmbodimentConfig(
    "so101", ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"),
    "gripper", "gripperframe", "wrist_cam", 0, 1.0, 2, 6.0, 58.0, 2.5, False, 0.014,
)


class Spine:
    """50Hz trajectory & continuous-stall execution spine with 12ms d_sandbox preflight."""

    def __init__(self, env: Any, cfg: EmbodimentConfig = SO101_CFG) -> None:
        self.env, self.cfg, self.m, self.d_real = env, cfg, env.model, env.data
        self.d_sandbox = mujoco.MjData(self.m)
        all_j = list(cfg.arm_joints) + [cfg.gripper_joint]
        act_names = list(cfg.arm_joints) + ["gripper"]
        self.qadr = np.array([self.m.joint(n).qposadr[0] for n in all_j], dtype=int)
        self.vadr = np.array([self.m.joint(n).dofadr[0] for n in all_j], dtype=int)
        self.act_ids = np.array([self.m.actuator(n).id for n in act_names], dtype=int)
        self.n_arm = len(cfg.arm_joints)
        self.arm_lo = self.m.actuator_ctrlrange[self.act_ids[: self.n_arm], 0].copy()
        self.arm_hi = self.m.actuator_ctrlrange[self.act_ids[: self.n_arm], 1].copy()
        self.jaw_lo, self.jaw_hi = float(self.m.actuator_ctrlrange[self.act_ids[-1], 0]), float(self.m.actuator_ctrlrange[self.act_ids[-1], 1])
        self.site_id, self.wrist_cam_id = self.m.site(cfg.tcp_site).id, self.m.camera(cfg.wrist_cam).id
        self._sandbox_free_qadr = [int(self.m.jnt_qposadr[j]) for j in range(self.m.njnt) if self.m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        self.q_empty_closed = self._calibrate_empty_jaw()
        self.cruise_speed = 0.15
        self.grasp_history: list[dict[str, Any]] = []

    def _sync_sandbox(self, q_all: np.ndarray | None = None) -> None:
        mujoco.mj_resetData(self.m, self.d_sandbox)
        for qa in self._sandbox_free_qadr:
            self.d_sandbox.qpos[qa : qa + 3] = np.array([-5.0, -5.0, 0.5])
        q = self.d_real.qpos[self.qadr] if q_all is None else q_all
        self.d_sandbox.qpos[self.qadr], self.d_sandbox.ctrl[self.act_ids] = q, q
        mujoco.mj_forward(self.m, self.d_sandbox)

    def _calibrate_empty_jaw(self) -> float:
        if self.cfg.is_linear_jaw:
            return 0.0
        self._sync_sandbox(np.zeros(len(self.qadr)))
        self.d_sandbox.ctrl[self.act_ids[-1]] = self.jaw_lo
        for _ in range(80):
            mujoco.mj_step(self.m, self.d_sandbox)
        return float(self.d_sandbox.qpos[self.qadr[-1]])

    def jaw_to_ctrl(self, jaw_val: float) -> float:
        if self.cfg.is_linear_jaw:
            return float(np.clip(jaw_val, self.jaw_lo, self.jaw_hi))
        span = np.deg2rad(self.cfg.jaw_max - self.cfg.jaw_min)
        frac = np.clip((jaw_val - self.cfg.jaw_min) / (self.cfg.jaw_max - self.cfg.jaw_min), 0.0, 1.0)
        return float(np.clip(self.q_empty_closed + frac * span, self.jaw_lo, self.jaw_hi))

    def jaw_value(self) -> float:
        q_g = float(self.d_real.qpos[self.qadr[-1]])
        return q_g if self.cfg.is_linear_jaw else float(self.cfg.jaw_min + np.rad2deg(q_g - self.q_empty_closed))

    def fk_tcp(self, q_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._sync_sandbox(q_rad)
        return self.d_sandbox.site_xpos[self.site_id].copy(), self.d_sandbox.site_xmat[self.site_id].reshape(3, 3).copy()

    def fk_wrist_cam(self, q_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        saved_pos, saved_quat = self.m.cam_pos[self.wrist_cam_id].copy(), self.m.cam_quat[self.wrist_cam_id].copy()
        self.m.cam_pos[self.wrist_cam_id] = self.env.cam_pos0[self.wrist_cam_id]
        self.m.cam_quat[self.wrist_cam_id] = self.env.cam_quat0[self.wrist_cam_id]
        self._sync_sandbox(q_rad)
        pos, rot = self.d_sandbox.cam_xpos[self.wrist_cam_id].copy(), self.d_sandbox.cam_xmat[self.wrist_cam_id].reshape(3, 3).copy()
        self.m.cam_pos[self.wrist_cam_id], self.m.cam_quat[self.wrist_cam_id] = saved_pos, saved_quat
        return pos, rot

    def solve_ik(self, target_xyz: np.ndarray, yaw: float = 0.0, pitch: float | None = None,
                 q_seed: np.ndarray | None = None, wrap_mod90: bool = True) -> tuple[np.ndarray, float]:
        """Damped-least-squares IK with altitude-adaptive pitch for 5-DoF SO-101 / 6-DoF YAM."""
        target_xyz = np.asarray(target_xyz, dtype=np.float64)
        base_seed = self.d_real.qpos[self.qadr[: self.n_arm]].copy() if q_seed is None else q_seed.copy()
        if pitch is None:
            t_hi = float(np.clip((target_xyz[2] - 0.05) / 0.11, 0.0, 1.0))
            pitch = float(np.deg2rad(-82.0 + 32.0 * t_hi))
        r_xy = max(float(np.hypot(target_xyz[0], target_xyz[1])), 1e-4)
        u_r = np.array([target_xyz[0] / r_xy, target_xyz[1] / r_xy, 0.0])
        d_app = np.cos(pitch) * u_r + np.array([0.0, 0.0, np.sin(pitch)])
        d_app /= np.linalg.norm(d_app)
        y0 = ((yaw + np.pi / 4) % (np.pi / 2)) - np.pi / 4
        y_cand = [y0, y0 + np.pi / 2] if wrap_mod90 else [yaw]
        pan_a = float(np.arctan2(target_xyz[1], target_xyz[0])) if self.cfg.is_linear_jaw else -float(np.arctan2(target_xyz[1], target_xyz[0]))
        seeds = [base_seed, np.array([pan_a, -0.5, 0.5, 1.2, 0.0, 0.0][: self.n_arm]),
                 np.array([pan_a, 0.9, 1.0, -0.4, 0.0, 0.0][: self.n_arm]) if self.cfg.is_linear_jaw else np.array([pan_a, 0.2, 0.2, 1.1, 0.0][: self.n_arm])]
        best_q, best_err = base_seed.copy(), 1e9
        jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        _c3 = lambda a, b: np.array([a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]])
        self._sync_sandbox(np.append(base_seed, self.jaw_lo))
        for y_tgt in y_cand:
            z_tgt = np.array([np.cos(y_tgt), np.sin(y_tgt), 0.0])
            for sd in seeds:
                q = np.clip(sd.copy(), self.arm_lo, self.arm_hi)
                for _ in range(52):
                    self.d_sandbox.qpos[self.qadr] = np.append(q, self.jaw_lo); mujoco.mj_kinematics(self.m, self.d_sandbox); mujoco.mj_comPos(self.m, self.d_sandbox)
                    pos, rot = self.d_sandbox.site_xpos[self.site_id], self.d_sandbox.site_xmat[self.site_id].reshape(3, 3)
                    e_pos = target_xyz - pos
                    cur_app = self.cfg.approach_sign * rot[:, self.cfg.approach_axis]
                    e_tilt = _c3(cur_app, d_app)
                    e_yaw = float(np.dot(_c3(rot[:, self.cfg.jaw_axis], z_tgt), d_app)) * d_app
                    if np.linalg.norm(e_pos) < 0.0012 and np.linalg.norm(e_tilt) < 0.03:
                        break
                    mujoco.mj_jacSite(self.m, self.d_sandbox, jacp, jacr, self.site_id)
                    J = np.vstack([jacp[:, self.vadr[: self.n_arm]], 0.12 * jacr[:, self.vadr[: self.n_arm]]])
                    dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), np.concatenate([e_pos, 0.10 * e_tilt + 0.12 * e_yaw]))
                    q = np.clip(q + np.clip(dq, -0.25, 0.25), self.arm_lo, self.arm_hi)
                self.d_sandbox.qpos[self.qadr] = np.append(q, self.jaw_lo); mujoco.mj_kinematics(self.m, self.d_sandbox)
                pos_err = float(np.linalg.norm(target_xyz - self.d_sandbox.site_xpos[self.site_id]))
                if pos_err < best_err:
                    best_err, best_q = pos_err, q.copy()
                if best_err < 0.0015:
                    return best_q, best_err
        return best_q, best_err

    def _preflight_12ms(self, q_target: np.ndarray, jaw_ctrl: float) -> bool:
        self._sync_sandbox(np.append(q_target, jaw_ctrl))
        return float(self.d_sandbox.site_xpos[self.site_id, 2]) >= 0.005

    def dryrun_waypoints(self, q_waypoints: list[np.ndarray], substeps: int = 8) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.d_sandbox.qpos[:], self.d_sandbox.qvel[:], self.d_sandbox.ctrl[:] = self.d_real.qpos[:], getattr(self.d_real, "qvel", 0.0), self.d_real.ctrl[:]
        init_xy = {qa: self.d_sandbox.qpos[qa : qa + 2].copy() for qa in self._sandbox_free_qadr if abs(self.d_sandbox.qpos[qa]) < 1.0 and abs(self.d_sandbox.qpos[qa + 1]) < 1.0}
        for q_wp in q_waypoints:
            q_arr = np.asarray(q_wp, dtype=np.float64)
            self.d_sandbox.ctrl[self.act_ids[: min(len(q_arr), len(self.act_ids))]] = q_arr[: len(self.act_ids)]
            mujoco.mj_step(self.m, self.d_sandbox, nstep=substeps)
        finite = bool(np.all(np.isfinite(self.d_sandbox.qpos)))
        max_disturb_m = max((float(np.linalg.norm(self.d_sandbox.qpos[qa : qa + 2] - xy0)) for qa, xy0 in init_xy.items()), default=0.0) if finite else 9.99
        wall_ms = (time.perf_counter() - t0) * 1000.0
        self._sync_sandbox()
        return {"ok": finite, "safe": finite and max_disturb_m < 0.05, "wall_ms": round(wall_ms, 2), "max_disturb_m": round(max_disturb_m, 4)}

    def move_to_joints(self, q_arm: np.ndarray, jaw_val: float, speed: float | None = None) -> None:
        spd = self.cruise_speed if speed is None else speed
        q0, jaw_ctrl = self.d_real.qpos[self.qadr[: self.n_arm]].copy(), self.jaw_to_ctrl(jaw_val)
        if not self._preflight_12ms(q_arm, jaw_ctrl):
            return
        p0, _ = self.fk_tcp(self.d_real.qpos[self.qadr])
        p1, _ = self.fk_tcp(np.append(q_arm, jaw_ctrl))
        steps = max(8, int(max(float(np.linalg.norm(p1 - p0)) / max(spd, 0.05), float(np.max(np.abs(q_arm - q0))) / 2.2) / 0.02))
        for i in range(1, steps + 1):
            s = 0.5 - 0.5 * np.cos(np.pi * i / steps)
            self.env.step_ctrl(np.append(q0 + s * (q_arm - q0), jaw_ctrl))
        for _ in range(4):
            self.env.step_ctrl(np.append(q_arm, jaw_ctrl))

    def move_tcp(self, xyz: np.ndarray, yaw: float = 0.0, jaw_val: float | None = None, speed: float | None = None) -> float:
        jw = self.jaw_value() if jaw_val is None else jaw_val
        q_arm, err = self.solve_ik(xyz, yaw)
        self.move_to_joints(q_arm, jw, speed=speed)
        return err

    def grasp_until_stall(self) -> tuple[bool, float]:
        q_arm, cmd, hist = self.d_real.qpos[self.qadr[: self.n_arm]].copy(), self.jaw_value(), []
        step_delta = -0.0025 if self.cfg.is_linear_jaw else -2.0
        for _ in range(36):
            cmd = max(self.cfg.jaw_min, cmd + step_delta)
            self.env.step_ctrl(np.append(q_arm, self.jaw_to_ctrl(cmd)))
            cur = self.jaw_value(); hist.append(cur)
            if len(hist) >= 6 and abs(hist[-1] - hist[-5]) < (0.0004 if self.cfg.is_linear_jaw else 0.35):
                if cmd <= self.cfg.jaw_min + (0.002 if self.cfg.is_linear_jaw else 2.5) or cur > self.cfg.jaw_min + self.cfg.stall_delta:
                    break
        for _ in range(4):
            self.env.step_ctrl(np.append(q_arm, self.jaw_to_ctrl(self.cfg.jaw_min)))
        stalled = self.jaw_value()
        return stalled > (self.cfg.jaw_min + self.cfg.stall_delta), stalled

    def pick(self, xyz: np.ndarray, yaw: float = 0.0, eyes: Any = None, target_hint: str | None = None,
             parallax: bool = True, parallax_mode: str = "two_stop") -> tuple[bool, np.ndarray]:
        xyz = np.asarray(xyz, dtype=np.float64).copy()
        raw_xy = xyz[:2].copy()
        self.move_tcp(np.array([xyz[0], xyz[1], max(xyz[2] + 0.10, 0.135)]), yaw, jaw_val=self.cfg.jaw_max)
        if eyes is not None and parallax:
            xyz = eyes.refine_hover_xyz_parallax(self, target_hint, xyz, mode=parallax_mode)
            self.move_tcp(np.array([xyz[0], xyz[1], max(xyz[2] + 0.065, 0.09)]), yaw, jaw_val=self.cfg.jaw_max)
        z_grasp = float(np.clip(xyz[2], 0.016, 0.09))
        def _descend_grasp(p_xyz: np.ndarray, y_use: float, dz_hi: float) -> tuple[bool, float]:
            q_pre, _ = self.solve_ik(p_xyz, y_use)
            _, r_pre = self.fk_tcp(np.append(q_pre, self.jaw_lo))
            g_xy = p_xyz[:2] - self.cfg.open_jaw_offset_m * r_pre[:2, self.cfg.jaw_axis]
            g_xy[0] = max(0.150, float(g_xy[0]))
            if dz_hi == 0.065:
                q_hi, _ = self.solve_ik(np.array([g_xy[0], g_xy[1], z_grasp + 0.065]), y_use, q_seed=q_pre)
                q_gr, _ = self.solve_ik(np.array([g_xy[0], g_xy[1], z_grasp]), y_use, q_seed=q_pre)
                dr = self.dryrun_waypoints([q_hi, q_gr], substeps=6)
                if not dr["safe"]:
                    dz_hi = 0.090; self.grasp_history.append({"dryrun_unsafe": True, **dr})
            for dz, sp in ((dz_hi, None), (0.030, 0.11), (0.0, 0.08)):
                self.move_tcp(np.array([g_xy[0], g_xy[1], z_grasp + dz]), y_use, jaw_val=self.cfg.jaw_max, speed=sp)
            _, stalled = self.grasp_until_stall()
            self.move_tcp(np.array([g_xy[0], g_xy[1], z_grasp + 0.10]), y_use, jaw_val=self.cfg.jaw_min, speed=0.14)
            return self.jaw_value() > (self.cfg.jaw_min + self.cfg.stall_delta), stalled

        held, stalled = _descend_grasp(np.array([xyz[0], xyz[1], z_grasp]), 0.0 if xyz[0] < 0.165 else yaw, 0.065)
        if not held and eyes is not None:
            self.move_tcp(np.array([max(0.15, xyz[0]), float(np.clip(xyz[1] + 0.035, -0.14, 0.14)), 0.120]), 0.0, jaw_val=self.cfg.jaw_max)
            fix_xyz = eyes.locate_in_wrist(self, target_hint, approx_z=z_grasp + 0.010)
            if fix_xyz is None:
                self.move_tcp(np.array([0.19, 0.05, 0.110]), 0.0, jaw_val=self.cfg.jaw_max)
                fix_xyz = eyes.locate_in_wrist(self, target_hint, approx_z=z_grasp + 0.010)
            if fix_xyz is not None:
                xyz = np.array([fix_xyz[0], fix_xyz[1], z_grasp])
            held, stalled = _descend_grasp(xyz, 0.0 if xyz[0] < 0.165 else yaw, 0.060)

        fk_pos, _ = self.fk_tcp(self.d_real.qpos[self.qadr])
        self.grasp_history.append({"held": bool(held), "stalled": float(stalled), "raw_xy": raw_xy.tolist(), "fk_xy": [float(xyz[0]), float(xyz[1])], "tcp_z": float(fk_pos[2])})
        return bool(held), xyz

    def place(self, xyz: np.ndarray, yaw: float = 0.0, eyes: Any = None, stack_align: bool = False, target_hint: str | None = None) -> None:
        xyz = np.asarray(xyz, dtype=np.float64).copy()
        self.move_tcp(np.array([xyz[0], xyz[1], max(xyz[2] + 0.085, 0.12)]), yaw, jaw_val=self.cfg.jaw_min)
        if stack_align and eyes is not None:
            self.move_tcp(np.array([max(0.14, xyz[0] - 0.025), float(np.clip(xyz[1] + 0.040, -0.14, 0.15)), 0.135]), 0.0, jaw_val=self.cfg.jaw_min)
            base_xyz = eyes.locate_in_wrist(self, target_hint or "blue", approx_z=0.024)
            if base_xyz is not None and np.linalg.norm(base_xyz[:2] - xyz[:2]) < 0.065:
                xyz[0], xyz[1] = base_xyz[0], base_xyz[1]
        z_drop = float(np.clip(xyz[2] + (0.012 if stack_align else 0.0), 0.022, 0.10))
        for z_wp in (0.105, 0.080, z_drop):
            if z_wp >= z_drop:
                self.move_tcp(np.array([xyz[0], xyz[1], z_wp]), yaw, jaw_val=self.cfg.jaw_min, speed=0.07)
        q_arm, j_start = self.d_real.qpos[self.qadr[: self.n_arm]].copy(), self.jaw_value()
        j_rel = min(self.cfg.jaw_max, j_start + (0.015 if self.cfg.is_linear_jaw else 14.0))
        for t in range(1, 15):
            self.env.step_ctrl(np.append(q_arm, self.jaw_to_ctrl(j_start + (j_rel - j_start) * min(t / 10, 1.0))))
        self.move_tcp(np.array([xyz[0], xyz[1], 0.115]), yaw, jaw_val=self.cfg.jaw_max)

    def sweep(self, start_xyz: np.ndarray, goal_xyz: np.ndarray, eyes: Any = None, target_hint: str | None = None) -> None:
        raw_xy = np.asarray(start_xyz[:2], dtype=np.float64)
        s_xy, g_xy = raw_xy.copy(), np.asarray(goal_xyz[:2], dtype=np.float64)
        if eyes is not None:
            pts = ((s_xy[0], float(np.clip(s_xy[1] + 0.045, -0.14, 0.14)), 0.115),
                   (0.22, 0.03, 0.110), (0.24, -0.02, 0.110))
            for fx, fy, fz in pts:
                self.move_tcp(np.array([fx, fy, fz]), 0.0, jaw_val=self.cfg.jaw_min)
                fix = eyes.locate_in_wrist(self, target_hint or "yellow", approx_z=0.024)
                if fix is not None:
                    s_xy = fix[:2]
                    self.grasp_history.append({"held": True, "stalled": 0.0, "raw_xy": raw_xy.tolist(), "fk_xy": s_xy.tolist(), "tcp_z": 0.019})
                    break
        u = (g_xy - s_xy) / max(float(np.linalg.norm(g_xy - s_xy)), 1e-4)
        yaw = float(np.arctan2(u[1], u[0]) + np.pi / 2)
        q_sw, _ = self.solve_ik(np.array([s_xy[0], s_xy[1], 0.020]), yaw)
        _, r_sw = self.fk_tcp(np.append(q_sw, self.jaw_lo))
        closed_off = 0.016 * r_sw[:2, self.cfg.jaw_axis]
        p0, p1 = s_xy - 0.050 * u + closed_off, g_xy + 0.032 * u + closed_off
        self.move_tcp(np.array([p0[0], p0[1], 0.085]), yaw, jaw_val=self.cfg.jaw_min)
        self.move_tcp(np.array([p0[0], p0[1], 0.019]), yaw, jaw_val=self.cfg.jaw_min, speed=0.09)
        n_wp = max(5, int(np.linalg.norm(p1 - p0) / 0.014))
        for k in range(1, n_wp + 1):
            pt = p0 + (p1 - p0) * (k / n_wp)
            self.move_tcp(np.array([pt[0], pt[1], 0.019]), yaw, jaw_val=self.cfg.jaw_min, speed=0.07)
        self.move_tcp(np.array([p1[0], p1[1], 0.09]), yaw, jaw_val=self.cfg.jaw_min)
        if eyes is not None and not getattr(self, "_in_sweep_retry", False):
            self.move_to_joints(np.deg2rad(HOME_DEG[: self.n_arm]), self.cfg.jaw_min)
            obbs = eyes.extract_top_obbs(self.env.observe()["top_rgb"])
            yc = next((o for o in obbs if o["color"] == (target_hint or "yellow") and o["kind"] == "cube"), None)
            zg = next((o for o in obbs if o["color"] == "green"), None)
            if yc is not None and zg is not None and float(np.linalg.norm(np.array(yc["xyz"][:2]) - np.array(zg["xyz"][:2]))) > 0.070:
                self._in_sweep_retry = True
                try:
                    self.sweep(np.array(yc["xyz"]), np.array(zg["xyz"]), eyes=eyes, target_hint=target_hint)
                finally:
                    self._in_sweep_retry = False

    def singulate(self, xyz: np.ndarray, dir_xy: np.ndarray, eyes: Any = None, target_hint: str | None = None) -> None:
        p0 = np.asarray(xyz[:2], dtype=np.float64)
        if eyes is not None:
            for fx, fy, fz in ((p0[0], float(np.clip(p0[1] + 0.05, -0.14, 0.14)), 0.145), (0.19, 0.06, 0.110), (0.24, 0.02, 0.110)):
                self.move_tcp(np.array([fx, fy, fz]), 0.0, jaw_val=self.cfg.jaw_min)
                fix = eyes.locate_in_wrist(self, target_hint or "red", approx_z=0.024)
                if fix is not None:
                    p0 = fix[:2]; break
        u = np.asarray(dir_xy[:2], dtype=np.float64)
        u = u / max(float(np.linalg.norm(u)), 1e-4)
        perp = np.array([-u[1], u[0]])
        if abs(p0[1]) > 0.035 and p0[1] * perp[1] > 0:
            perp = -perp
        yaw = float(np.arctan2(perp[1], perp[0]) + np.pi / 2)
        q_sg, _ = self.solve_ik(np.array([p0[0], p0[1], 0.020]), yaw)
        _, r_sg = self.fk_tcp(np.append(q_sg, self.jaw_lo))
        closed_off = 0.016 * r_sg[:2, self.cfg.jaw_axis] if not self.cfg.is_linear_jaw else np.zeros(2)
        p_start, p_end = p0 + 0.012 * u - 0.034 * perp + closed_off, p0 + 0.020 * u + 0.036 * perp + closed_off
        self.move_tcp(np.array([p_start[0], p_start[1], 0.085]), yaw, jaw_val=self.cfg.jaw_min)
        self.move_tcp(np.array([p_start[0], p_start[1], 0.019]), yaw, jaw_val=self.cfg.jaw_min, speed=0.09)
        self.move_tcp(np.array([p_end[0], p_end[1], 0.019]), yaw, jaw_val=self.cfg.jaw_min, speed=0.08)
        self.move_tcp(np.array([p_end[0], p_end[1], 0.09]), yaw, jaw_val=self.cfg.jaw_min)
        self.move_to_joints(np.deg2rad(HOME_DEG[: self.n_arm]), self.cfg.jaw_max * 0.8)

    def execute_dag(self, dag: dict[str, Any], eyes: Any = None, priors: dict[str, Any] | None = None) -> dict[str, Any]:
        p = priors or {}
        self.cruise_speed, p_mode = float(p.get("cruise_speed_mps", 0.15)), str(p.get("parallax_mode", "two_stop"))
        self.grasp_history.clear()
        ep_cam_delta, misses = np.zeros(2), 0
        for st in dag.get("steps", []):
            op, raw_xyz = st.get("op"), np.asarray(st.get("xyz", [0.22, 0.0, 0.018]), dtype=np.float64)
            xyz = raw_xyz.copy()
            if not st.get("world_frame", False) and not (op == "pick" and st.get("parallax", True)):
                xyz[:2] += ep_cam_delta
            yaw, tgt = float(st.get("yaw", 0.0)), st.get("target")
            if op == "pick":
                held, ref_xyz = self.pick(xyz, yaw, eyes=eyes, target_hint=tgt, parallax=bool(st.get("parallax", True)), parallax_mode=p_mode)
                if held:
                    ep_cam_delta = ref_xyz[:2] - raw_xyz[:2]
                else:
                    misses += 1
            elif op == "place":
                self.place(xyz, yaw, eyes=eyes, stack_align=bool(st.get("stack_align", False)), target_hint=st.get("align_target", "blue"))
            elif op == "sweep":
                goal = np.asarray(st.get("goal_xyz", [0.24, 0.12, 0.018]), dtype=np.float64).copy()
                goal[:2] += ep_cam_delta
                self.sweep(xyz, goal, eyes=eyes, target_hint=tgt)
            elif op == "singulate":
                self.singulate(xyz, np.asarray(st.get("dir_xy", [0.0, 1.0]), dtype=np.float64), eyes=eyes, target_hint=tgt)
                if eyes is not None and st.get("refresh", True):
                    eyes.refresh_step_targets(self, dag)
        return {"misses": misses, "grasp_history": list(self.grasp_history), "ep_cam_delta": ep_cam_delta.tolist()}

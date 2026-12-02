"""Dual-MjData CPU twin (d_real + d_sandbox preflight) + damped-least-squares IK + 50Hz primitives."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import time, mujoco, numpy as np
from mujoco import rollout as mj_rollout

from jetrua.eyes import CUBE_COLORS

HOME_DEG = np.array([0.0, -98.0, 95.0, -75.0, 0.0, 45.0], dtype=np.float64)


def solve_ik_generic(
    model: mujoco.MjModel, data: mujoco.MjData, site_name: str,
    arm_joints: list[str] | tuple[str, ...], tgt_xyz: np.ndarray | list[float],
    tgt_rot: np.ndarray | None = None, seed_q: list[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Dependency-free N-DoF damped-least-squares Jacobian IK using MuJoCo + NumPy."""
    d = mujoco.MjData(model)
    d.qpos[:] = data.qpos[:]
    sid = model.site(site_name).id
    jids = [model.joint(n).id for n in arm_joints]
    qadr = np.array([model.jnt_qposadr[j] for j in jids], dtype=int)
    vadr = np.array([model.jnt_dofadr[j] for j in jids], dtype=int)
    lo = np.array([model.jnt_range[j, 0] + 1e-4 if model.jnt_limited[j] else -3.14 for j in jids], dtype=np.float64)
    hi = np.array([model.jnt_range[j, 1] - 1e-4 if model.jnt_limited[j] else 3.14 for j in jids], dtype=np.float64)
    tgt = np.asarray(tgt_xyz, dtype=np.float64)
    if seed_q is not None:
        d.qpos[qadr] = np.clip(np.asarray(seed_q, dtype=np.float64)[: len(jids)], lo, hi)
    q_ref = d.qpos[qadr].copy()
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for _ in range(55):
        mujoco.mj_kinematics(model, d)
        mujoco.mj_comPos(model, d)
        ep = tgt - d.site_xpos[sid]
        cur_r = d.site_xmat[sid].reshape(3, 3)
        er = (
            0.5 * (np.cross(cur_r[:, 0], tgt_rot[:, 0]) + np.cross(cur_r[:, 1], tgt_rot[:, 1]) + np.cross(cur_r[:, 2], tgt_rot[:, 2]))
            if tgt_rot is not None else np.zeros(3)
        )
        if float(np.linalg.norm(ep)) < 8e-4 and (tgt_rot is None or float(np.linalg.norm(er)) < 0.015):
            break
        mujoco.mj_jacSite(model, d, jacp, jacr, sid)
        if tgt_rot is not None:
            J = np.vstack([jacp[:, vadr], 0.35 * jacr[:, vadr]])
            err = np.concatenate([ep, 0.35 * er])
        else:
            J, err = jacp[:, vadr], ep
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(len(err)), err) - 1e-3 * (d.qpos[qadr] - q_ref)
        d.qpos[qadr] = np.clip(d.qpos[qadr] + np.clip(dq, -0.25, 0.25), lo, hi)
    return d.qpos[qadr].copy()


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

    def __init__(
        self, env: Any, cfg: EmbodimentConfig = SO101_CFG,
        z_floor_m: float = 0.005, max_speed_mps: float | None = None,
        keepout_boxes: list[tuple[list[float], list[float]]] | None = None,
        wrist_cam_offset: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        self.env, self.cfg, self.m, self.d_real = env, cfg, env.model, env.data
        self.z_floor_m, self.max_speed_mps, self.keepout_boxes = float(z_floor_m), max_speed_mps, list(keepout_boxes or [])
        self._dynamic_keepouts: list[tuple[list[float], list[float], str]] = []
        self.wrist_cam_offset = wrist_cam_offset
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
        self._arm_bids = {int(self.m.jnt_bodyid[self.m.joint(n).id]) for n in all_j}
        self._jaw_bid = int(self.m.jnt_bodyid[self.m.joint(cfg.gripper_joint).id])
        self._bin_bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "bin")
        self._bin_qadr = (
            int(self.m.jnt_qposadr[self.m.body_jntadr[self._bin_bid]])
            if (self._bin_bid >= 0 and self.m.body_jntnum[self._bin_bid] > 0 and self.m.jnt_type[self.m.body_jntadr[self._bin_bid]] == mujoco.mjtJoint.mjJNT_FREE)
            else None
        )
        self._rgb_bin_pose: tuple[float, float, float] | None = None
        self._rgb_cube_poses: list[tuple[float, float]] = []
        self._obstacles_armed = False
        self._jaw_closed_cmd = False
        self._thin_rim_latched = False
        self._sandbox_free_qadr = [int(self.m.jnt_qposadr[j]) for j in range(self.m.njnt) if self.m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        self.q_empty_closed = self._calibrate_empty_jaw()
        self.rollout_backend = "mujoco-rollout"
        self._rollout_datas = [mujoco.MjData(self.m) for _ in range(4)]
        self.last_rollout_ms = 0.0
        self.joint_sag_rad = np.zeros(self.n_arm, dtype=np.float64)
        self._z_offset_m = 0.0
        self._last_cmd_arm = self.d_real.qpos[self.qadr[: self.n_arm]].copy()
        self.cruise_speed = 0.15
        self.grasp_history: list[dict[str, Any]] = []
        self.last_receipt: dict[str, Any] = {}
        self.skills: dict[str, Any] = {}

    def apply_priors(self, priors: dict[str, Any] | None) -> None:
        """Apply learned per-arm sag and tabletop Z-slop offsets from cache."""
        p = priors or {}
        self.cruise_speed = float(p.get("cruise_speed_mps", self.cruise_speed))
        raw_sag = p.get("joint_sag_rad")
        self.joint_sag_rad = (
            np.clip(np.asarray(raw_sag, dtype=np.float64), -0.04, 0.04)
            if (isinstance(raw_sag, list) and len(raw_sag) == self.n_arm)
            else np.zeros(self.n_arm, dtype=np.float64)
        )
        self._z_offset_m = float(np.clip(p.get("z_offset_m", 0.0), -0.008, 0.010))

    def register_skill(self, name: str, policy: Any) -> None:
        """Register a pluggable 50 Hz callable or LeRobot (.select_action) visuomotor skill."""
        self.skills[str(name)] = policy

    def _sync_sandbox(self, q_all: np.ndarray | None = None) -> None:
        mujoco.mj_resetData(self.m, self.d_sandbox)
        for idx, qa in enumerate(self._sandbox_free_qadr):
            self.d_sandbox.qpos[qa : qa + 3] = np.array([-5.0 - 0.5 * idx, -5.0, 0.5])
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

    def current_tcp_xyz(self) -> np.ndarray:
        return self.fk_tcp(self.d_real.qpos[self.qadr])[0]

    def is_holding(self, thin_rim: bool = False) -> bool:
        if not self._jaw_closed_cmd:
            return False
        req = (0.0004 if self.cfg.is_linear_jaw else 0.08) if (thin_rim or self._thin_rim_latched) else self.cfg.stall_delta
        return bool(self.jaw_value() > self.cfg.jaw_min + req)

    def open_jaw_to(self, deg: float | None = None) -> dict[str, Any]:
        self._jaw_closed_cmd = False
        self._thin_rim_latched = False
        q_arm = self.d_real.qpos[self.qadr[: self.n_arm]].copy()
        return self.move_to_joints(q_arm, self.cfg.jaw_max if deg is None else float(deg))

    def fk_tcp(self, q_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._sync_sandbox(q_rad)
        return self.d_sandbox.site_xpos[self.site_id].copy(), self.d_sandbox.site_xmat[self.site_id].reshape(3, 3).copy()

    def fk_wrist_cam(self, q_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        saved_pos, saved_quat = self.m.cam_pos[self.wrist_cam_id].copy(), self.m.cam_quat[self.wrist_cam_id].copy()
        if self.wrist_cam_offset is not None:
            self.m.cam_pos[self.wrist_cam_id], self.m.cam_quat[self.wrist_cam_id] = self.wrist_cam_offset[0], self.wrist_cam_offset[1]
        else:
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
        y_180 = ((yaw + np.pi / 2) % np.pi) - np.pi / 2
        y_cand = [y0, y0 + np.pi / 2] if wrap_mod90 else [y_180, y_180 + (np.pi if y_180 < 0 else -np.pi)]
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

    def set_obstacle_obbs(self, obbs: list[dict[str, Any]] | None, active_target: str | None = None) -> None:
        """Register RGB-observed obstacle poses and container walls without reading simulator ground truth."""
        self._obstacles_armed = True
        self._dynamic_keepouts.clear()
        self._rgb_bin_pose = None
        self._rgb_cube_poses.clear()
        if not obbs:
            return
        act_low = str(active_target or "").lower()
        for o in obbs:
            if o.get("kind") in ("cube", "object") and str(o.get("color") or "").lower() != act_low:
                xyz = o.get("xyz")
                if isinstance(xyz, (list, tuple)) and len(xyz) >= 2:
                    self._rgb_cube_poses.append((float(xyz[0]), float(xyz[1])))
        if act_low in ("bin", "tray", "green_tray", "green_bin"):
            return
        for o in obbs:
            if o.get("kind") == "bin":
                self._rgb_bin_pose = (float(o["xyz"][0]), float(o["xyz"][1]), float(o.get("yaw", 0.0)))
                corners = o.get("corners_xy")
                if isinstance(corners, list) and len(corners) == 4:
                    for k in range(4):
                        c0, c1 = corners[k], corners[(k + 1) % 4]
                        lo = [min(float(c0[0]), float(c1[0])) - 0.008, min(float(c0[1]), float(c1[1])) - 0.008, 0.0]
                        hi = [max(float(c0[0]), float(c1[0])) + 0.008, max(float(c0[1]), float(c1[1])) + 0.008, 0.035]
                        self._dynamic_keepouts.append((lo, hi, "bin_wall"))
                else:
                    bx, by = float(o["xyz"][0]), float(o["xyz"][1])
                    hx, hy = [max(0.04, float(d) * 0.5) for d in (o.get("dims_m") or [0.11, 0.11])]
                    for lo, hi in (
                        ([bx + hx - 0.010, by - hy - 0.006, 0.0], [bx + hx + 0.008, by + hy + 0.006, 0.035]),
                        ([bx - hx - 0.008, by - hy - 0.006, 0.0], [bx - hx + 0.010, by + hy + 0.006, 0.035]),
                        ([bx - hx - 0.006, by + hy - 0.010, 0.0], [bx + hx + 0.006, by + hy + 0.008, 0.035]),
                        ([bx - hx - 0.006, by - hy - 0.008, 0.0], [bx + hx + 0.006, by - hy + 0.010, 0.035]),
                    ):
                        self._dynamic_keepouts.append((lo, hi, "bin_wall"))

    def _preflight_detail(self, q_target: np.ndarray, jaw_ctrl: float) -> tuple[bool, str]:
        """Check TCP floor, volumetric jaw keepouts, AND real MuJoCo contacts (`d_sandbox.ncon`) without ground-truth leaks."""
        q_arr = np.asarray(q_target, dtype=np.float64)
        if q_arr.shape != (self.n_arm,) or not np.all(np.isfinite(q_arr)) or not np.isfinite(float(jaw_ctrl)):
            return False, "non_finite"
        self._sync_sandbox(np.append(q_arr, float(jaw_ctrl)))
        p = self.d_sandbox.site_xpos[self.site_id].copy()
        if float(p[2]) < self.z_floor_m:
            return False, "z_floor"
        for lo, hi in self.keepout_boxes:
            if lo[0] <= p[0] <= hi[0] and lo[1] <= p[1] <= hi[1] and lo[2] <= p[2] <= hi[2]:
                return False, "keepout"
        if self._dynamic_keepouts:
            rot = self.d_sandbox.site_xmat[self.site_id].reshape(3, 3)
            j_ax = rot[:, self.cfg.jaw_axis]
            open_frac = float(np.clip((jaw_ctrl - self.jaw_lo) / max(self.jaw_hi - self.jaw_lo, 1e-6), 0.0, 1.0))
            h_span = (0.012 + 0.026 * open_frac) if not self.cfg.is_linear_jaw else (0.010 + float(max(0.0, jaw_ctrl)))
            sample_pts = (p, p + h_span * j_ax, p - h_span * j_ax, p + 0.5 * h_span * j_ax, p - 0.5 * h_span * j_ax)
            for sp in sample_pts:
                for lo, hi, tag in self._dynamic_keepouts:
                    if lo[0] <= sp[0] <= hi[0] and lo[1] <= sp[1] <= hi[1] and lo[2] <= sp[2] <= hi[2]:
                        return False, f"collision:{tag}"
        saved_bin = None
        if self._rgb_bin_pose is not None and self._bin_qadr is not None:
            bx, by, byaw = self._rgb_bin_pose
            saved_bin = self.d_sandbox.qpos[self._bin_qadr : self._bin_qadr + 7].copy()
            self.d_sandbox.qpos[self._bin_qadr : self._bin_qadr + 7] = np.array([bx, by, 0.0, np.cos(0.5 * byaw), 0.0, 0.0, np.sin(0.5 * byaw)])
            mujoco.mj_kinematics(self.m, self.d_sandbox)
        mujoco.mj_collision(self.m, self.d_sandbox)
        if saved_bin is not None and self._bin_qadr is not None:
            self.d_sandbox.qpos[self._bin_qadr : self._bin_qadr + 7] = saved_bin
            mujoco.mj_kinematics(self.m, self.d_sandbox)
        for ci in range(int(self.d_sandbox.ncon)):
            con = self.d_sandbox.contact[ci]
            b1, b2 = int(self.m.geom_bodyid[con.geom1]), int(self.m.geom_bodyid[con.geom2])
            if b1 not in self._arm_bids and b2 not in self._arm_bids:
                continue
            if self._bin_bid >= 0 and self._bin_bid in (b1, b2) and float(con.dist) < -0.0015:
                return False, "collision:bin_wall"
            if float(con.dist) < -0.004:
                n1, n2 = (self.m.geom(con.geom1).name or ""), (self.m.geom(con.geom2).name or "")
                if "table" in (n1, n2):
                    return False, f"collision:{n1 or b1}<->{n2 or b2}"
                p1, p2 = int(self.m.body_parentid[b1]), int(self.m.body_parentid[b2])
                adj = b1 == b2 or p1 == b2 or p2 == b1 or (p1 == p2 and self._jaw_bid in (b1, b2))
                if not adj:
                    return False, f"collision:{n1 or b1}<->{n2 or b2}"
        return True, "ok"

    def _preflight_trajectory(self, q0: np.ndarray, q_arm: np.ndarray, jaw_ctrl: float) -> tuple[bool, str]:
        """Verify intermediate cosine trajectory waypoints (not just endpoint) against floor, keepouts & contacts."""
        for frac in (0.25, 0.5, 0.75, 1.0):
            s = 0.5 - 0.5 * np.cos(np.pi * frac)
            ok, reason = self._preflight_detail(q0 + s * (q_arm - q0), jaw_ctrl)
            if not ok:
                return False, reason
        return True, "ok"

    def _preflight_12ms(self, q_target: np.ndarray, jaw_ctrl: float) -> bool:
        return self._preflight_detail(q_target, jaw_ctrl)[0]

    def dryrun_waypoints(self, q_waypoints: list[np.ndarray], substeps: int = 8) -> dict[str, Any]:
        """Roll out candidate joint waypoints in `d_sandbox` against RGB-observed obstacles only (zero ground-truth leak)."""
        t0 = time.perf_counter()
        mujoco.mj_resetData(self.m, self.d_sandbox)
        self.d_sandbox.qvel[:] = 0.0
        for idx, qa in enumerate(self._sandbox_free_qadr):
            self.d_sandbox.qpos[qa : qa + 3] = np.array([-5.0 - 0.5 * idx, -5.0, 0.5])
            self.d_sandbox.qpos[qa + 3 : qa + 7] = np.array([1.0, 0.0, 0.0, 0.0])
        self.d_sandbox.qpos[self.qadr] = self.d_real.qpos[self.qadr]
        self.d_sandbox.ctrl[self.act_ids] = self.d_real.ctrl[self.act_ids]
        obs_qadrs: list[int] = []
        if self._rgb_bin_pose is not None and self._bin_qadr is not None:
            bx, by, byaw = self._rgb_bin_pose
            self.d_sandbox.qpos[self._bin_qadr : self._bin_qadr + 7] = np.array([bx, by, 0.0, np.cos(0.5 * byaw), 0.0, 0.0, np.sin(0.5 * byaw)])
            obs_qadrs.append(self._bin_qadr)
        cube_qadrs = [qa for qa in self._sandbox_free_qadr if qa != self._bin_qadr]
        for qa, (cx, cy) in zip(cube_qadrs, self._rgb_cube_poses):
            self.d_sandbox.qpos[qa : qa + 7] = np.array([cx, cy, 0.0175, 1.0, 0.0, 0.0, 0.0])
            obs_qadrs.append(qa)
        mujoco.mj_forward(self.m, self.d_sandbox)
        init_xy = {qa: self.d_sandbox.qpos[qa : qa + 2].copy() for qa in obs_qadrs}
        for q_wp in q_waypoints:
            q_arr = np.asarray(q_wp, dtype=np.float64)
            self.d_sandbox.ctrl[self.act_ids[: min(len(q_arr), len(self.act_ids))]] = q_arr[: len(self.act_ids)]
            mujoco.mj_step(self.m, self.d_sandbox, nstep=substeps)
        finite = bool(np.all(np.isfinite(self.d_sandbox.qpos)))
        max_disturb_m = max((float(np.linalg.norm(self.d_sandbox.qpos[qa : qa + 2] - xy0)) for qa, xy0 in init_xy.items()), default=0.0) if finite else 9.99
        wall_ms = (time.perf_counter() - t0) * 1000.0
        self._sync_sandbox()
        return {"ok": finite, "safe": finite and max_disturb_m < 0.05, "wall_ms": round(wall_ms, 2), "max_disturb_m": round(max_disturb_m, 4)}

    def move_to_joints(
        self, q_arm: np.ndarray, jaw_val: float, speed: float | None = None,
        check_hold: bool = False, allow_yield: bool = True, pursuit_fn: Any = None,
    ) -> dict[str, Any]:
        spd = self.cruise_speed if speed is None else speed
        if self.max_speed_mps is not None:
            spd = min(spd, self.max_speed_mps)
        q0, jaw_ctrl = self.d_real.qpos[self.qadr[: self.n_arm]].copy(), self.jaw_to_ctrl(jaw_val)
        q_goal = np.clip(q_arm + 0.65 * self.joint_sag_rad, self.arm_lo, self.arm_hi) if np.any(np.abs(self.joint_sag_rad) > 1e-4) else q_arm
        ok, reason = self._preflight_trajectory(q0, q_goal, jaw_ctrl)
        if not ok:
            tcp = self.fk_tcp(self.d_real.qpos[self.qadr])[0]
            self.last_receipt = {"ok": False, "collision": reason, "dropped": False, "slip_arrested": False, "jaw_deg": round(self.jaw_value(), 2), "tcp_xyz": [round(float(v), 4) for v in tcp]}
            return self.last_receipt
        if jaw_val <= self.cfg.jaw_min + (0.0015 if self.cfg.is_linear_jaw else 1.5):
            self._jaw_closed_cmd = True
        elif jaw_val > self.cfg.jaw_min + (0.004 if self.cfg.is_linear_jaw else 4.0):
            self._jaw_closed_cmd = False
            self._thin_rim_latched = False
        p0, p1 = self.fk_tcp(self.d_real.qpos[self.qadr])[0], self.fk_tcp(np.append(q_goal, jaw_ctrl))[0]
        steps = max(8, int(max(float(np.linalg.norm(p1 - p0)) / max(spd, 0.05), float(np.max(np.abs(q_goal - q0))) / (2.2 * max(spd / 0.15, 1.0))) / 0.02))
        was_holding = bool(check_hold and self.is_holding())
        j_init = self.jaw_value()
        req = (0.0004 if self.cfg.is_linear_jaw else 0.08) if self._thin_rim_latched else self.cfg.stall_delta
        drop_lim = self.cfg.jaw_min + (0.00025 if self.cfg.is_linear_jaw else 0.45)
        drop_delta = (0.0003 if self.cfg.is_linear_jaw else 0.06) if self._thin_rim_latched else (0.0008 if self.cfg.is_linear_jaw else 1.2)
        slip_delta = 0.0018 if self.cfg.is_linear_jaw else 1.8
        q_hist: list[np.ndarray] = []
        tug_streak, drop_streak, retargets, slip_arrested = 0, 0, 0, False
        i = 1
        while i <= steps:
            if pursuit_fn is not None and retargets < 4 and i >= 3 and i % 4 == 0 and i < steps:
                q_new = pursuit_fn()
                if q_new is not None:
                    q_cand = np.clip(q_new + 0.65 * self.joint_sag_rad, self.arm_lo, self.arm_hi) if np.any(np.abs(self.joint_sag_rad) > 1e-4) else q_new
                    if self._preflight_detail(q_cand, jaw_ctrl)[0]:
                        q0 = self.d_real.qpos[self.qadr[: self.n_arm]].copy()
                        q_goal = q_cand
                        steps = max(10, steps - i + 5)
                        retargets += 1
                        i = 1
                        continue
            q_cmd_i = q0 + (0.5 - 0.5 * np.cos(np.pi * i / steps)) * (q_goal - q0)
            self.env.step_ctrl(np.append(q_cmd_i, jaw_ctrl))
            q_act = self.d_real.qpos[self.qadr[: self.n_arm]].copy()
            q_hist.append(q_act)
            if was_holding and i >= 2:
                j_cur = self.jaw_value()
                if j_cur <= drop_lim and (j_init - j_cur) >= drop_delta:
                    drop_streak += 1
                    if drop_streak >= 2:
                        self._jaw_closed_cmd = False
                        self._thin_rim_latched = False
                        tcp = self.fk_tcp(self.d_real.qpos[self.qadr])[0]
                        self.last_receipt = {"ok": False, "collision": "dropped_mid_motion", "dropped": True, "slip_arrested": slip_arrested, "jaw_deg": round(j_cur, 2), "tcp_xyz": [round(float(v), 4) for v in tcp]}
                        return self.last_receipt
                else:
                    drop_streak = 0
                    if (not self._thin_rim_latched) and (j_init - j_cur) > slip_delta:
                        jaw_ctrl = float(np.clip(self.q_empty_closed - (0.0012 if self.cfg.is_linear_jaw else 0.03), self.jaw_lo, self.jaw_hi))
                        slip_arrested = True
            if allow_yield and len(q_hist) >= 6:
                lag = float(np.max(np.abs(q_cmd_i - q_act)))
                vel5 = float(np.max(np.abs(q_act - q_hist[-6])))
                if lag > 0.45 and vel5 < 0.005:
                    tug_streak += 1
                    if tug_streak >= 3:
                        self.env.step_ctrl(np.append(q_act, jaw_ctrl))
                        self._last_cmd_arm = q_act.copy()
                        tcp = self.fk_tcp(self.d_real.qpos[self.qadr])[0]
                        self.last_receipt = {"ok": False, "collision": "external_tug", "dropped": False, "slip_arrested": slip_arrested, "jaw_deg": round(self.jaw_value(), 2), "tcp_xyz": [round(float(v), 4) for v in tcp]}
                        return self.last_receipt
                else:
                    tug_streak = 0
            i += 1
        for _ in range(4):
            self.env.step_ctrl(np.append(q_goal, jaw_ctrl))
        self._last_cmd_arm = np.asarray(q_goal, dtype=np.float64).copy()
        tcp = self.fk_tcp(self.d_real.qpos[self.qadr])[0]
        self.last_receipt = {"ok": True, "collision": None, "dropped": False, "slip_arrested": slip_arrested, "jaw_deg": round(self.jaw_value(), 2), "tcp_xyz": [round(float(v), 4) for v in tcp]}
        return self.last_receipt

    def move_pose(
        self, xyz: list[float] | np.ndarray, yaw: float = 0.0, pitch_deg: float | None = None,
        jaw: float | None = None, speed: float | None = None, wrap_mod90: bool = False,
    ) -> dict[str, Any]:
        """Move TCP to 6-DoF pose and return structured IK, collision, jaw & contact receipt."""
        if not self._obstacles_armed and hasattr(self.env, "observe") and hasattr(self.env, "nominal_cameras"):
            obs0 = self.env.observe()
            if isinstance(obs0, dict) and obs0.get("top_rgb") is not None:
                from jetrua.eyes import Eyes
                self.set_obstacle_obbs(Eyes(self.env.nominal_cameras()).extract_top_obbs(obs0["top_rgb"]))
        pitch = None if pitch_deg is None else float(np.deg2rad(float(pitch_deg)))
        q_arm, err = self.solve_ik(np.asarray(xyz, dtype=np.float64), float(yaw), pitch=pitch, wrap_mod90=wrap_mod90)
        jaw_cmd = (self.cfg.jaw_min if self._jaw_closed_cmd else self.jaw_value()) if jaw is None else float(jaw)
        rec = self.move_to_joints(q_arm, jaw_cmd, speed=speed)
        self.last_receipt = {
            "ok": bool(rec["ok"] and err <= 0.010), "ik_err_mm": round(float(err) * 1000.0, 2),
            "collision": rec["collision"], "dropped": bool(rec.get("dropped", False)),
            "slip_arrested": bool(rec.get("slip_arrested", False)), "jaw_deg": rec["jaw_deg"],
            "held": self.is_holding(), "tcp_xyz": rec["tcp_xyz"],
        }
        return self.last_receipt

    def move_tcp(
        self, xyz: np.ndarray, yaw: float = 0.0, jaw_val: float | None = None, speed: float | None = None,
        wrap_mod90: bool = True, pitch: float | None = None, check_hold: bool = False, pursuit_fn: Any = None,
    ) -> float:
        q_arm, err = self.solve_ik(xyz, yaw, pitch=pitch, wrap_mod90=wrap_mod90)
        jaw_cmd = (self.cfg.jaw_min if self._jaw_closed_cmd else self.jaw_value()) if jaw_val is None else jaw_val
        self.move_to_joints(q_arm, jaw_cmd, speed=speed, check_hold=check_hold, pursuit_fn=pursuit_fn)
        return err

    def grasp_until_stall(self, thin_rim: bool = False) -> tuple[bool, float]:
        self._jaw_closed_cmd = True
        self._thin_rim_latched = bool(thin_rim)
        stall_req = (0.0004 if self.cfg.is_linear_jaw else 0.08) if thin_rim else self.cfg.stall_delta
        q_arm, cmd, hist = self.d_real.qpos[self.qadr[: self.n_arm]].copy(), self.jaw_value(), []
        step_delta = -0.0025 if self.cfg.is_linear_jaw else -2.0
        for _ in range(36):
            cmd = max(self.cfg.jaw_min, cmd + step_delta)
            self.env.step_ctrl(np.append(q_arm, self.jaw_to_ctrl(cmd)))
            cur = self.jaw_value(); hist.append(cur)
            if len(hist) >= 6 and abs(hist[-1] - hist[-5]) < (0.0004 if self.cfg.is_linear_jaw else 0.35) and (cmd <= self.cfg.jaw_min + (0.002 if self.cfg.is_linear_jaw else 2.5) or cur > self.cfg.jaw_min + stall_req):
                break
        for _ in range(4):
            self.env.step_ctrl(np.append(q_arm, self.jaw_to_ctrl(self.cfg.jaw_min)))
        stalled = self.jaw_value()
        return stalled > (self.cfg.jaw_min + stall_req), stalled

    def _wrist_scan(self, pts: tuple[tuple[float, float, float], ...], eyes: Any, hint: str, jaw: float | None = None, approx_z: float = 0.024) -> np.ndarray | None:
        jv = self.cfg.jaw_min if jaw is None else jaw
        for fx, fy, fz in pts:
            self.move_tcp(np.array([fx, fy, fz]), 0.0, jaw_val=jv)
            if (fix := eyes.locate_in_wrist(self, hint, approx_z=approx_z)) is not None:
                return fix
        return None

    def _select_clean_grasp(
        self, g_xy: np.ndarray, z_grasp: float, y_use: float, pitch: float | None, wrap: bool,
    ) -> tuple[np.ndarray, float, float, dict[str, Any] | None]:
        """Screen nominal grasp and, if tight/unsafe, silently test 9 XY/yaw micro-variations in d_sandbox."""
        jaw_open = self.jaw_to_ctrl(self.cfg.jaw_max)

        def _eval(cx: float, cy: float, cyaw: float) -> tuple[bool, float, dict[str, Any]]:
            q_hi, _ = self.solve_ik(np.array([cx, cy, z_grasp + 0.065]), cyaw, pitch=pitch, wrap_mod90=wrap)
            q_lo, err = self.solve_ik(np.array([cx, cy, z_grasp]), cyaw, pitch=pitch, q_seed=q_hi, wrap_mod90=wrap)
            ok_pf, _ = self._preflight_detail(q_lo, jaw_open)
            dr = self.dryrun_waypoints([np.append(q_hi, jaw_open), np.append(q_lo, jaw_open)], substeps=6)
            return ok_pf, float(err), dr

        ok0, err0, dr0 = _eval(float(g_xy[0]), float(g_xy[1]), y_use)
        if ok0 and dr0["safe"] and err0 < 0.006 and dr0["max_disturb_m"] < 0.004:
            return g_xy, y_use, 0.065, None
        offsets = (
            (0.0, 0.0, 0.0), (0.012, 0.0, 0.0), (-0.012, 0.0, 0.0),
            (0.0, 0.012, 0.0), (0.0, -0.012, 0.0), (0.0, 0.0, 0.26),
            (0.0, 0.0, -0.26), (0.010, 0.010, 0.26), (0.0, 0.0, 1.5708 if wrap else -0.26),
        )
        best_score: tuple[int, float] | None = None
        best_res: tuple[np.ndarray, float] | None = None
        for dx, dy, dyaw in offsets:
            cx = float(np.clip(g_xy[0] + dx, 0.115, 0.34))
            cy = float(np.clip(g_xy[1] + dy, -0.20, 0.20))
            cyaw = float(y_use + dyaw)
            ok_c, err_c, dr_c = _eval(cx, cy, cyaw)
            if not ok_c or err_c >= 0.012:
                continue
            sc = (1 if dr_c["safe"] else 0, -float(dr_c["max_disturb_m"]) * 10.0 - err_c)
            if best_score is None or sc > best_score:
                best_score = sc
                best_res = (np.array([cx, cy], dtype=np.float64), cyaw)
        if best_res is not None and best_score is not None and best_score[0] == 1:
            return best_res[0], best_res[1], 0.065, None
        if best_res is not None and (not ok0 or err0 >= 0.012):
            return best_res[0], best_res[1], (0.065 if ok0 and dr0["safe"] else 0.090), dr0
        return g_xy, y_use, (0.065 if dr0["safe"] else 0.090), (None if dr0["safe"] else dr0)

    def pick(self, xyz: np.ndarray, yaw: float = 0.0, eyes: Any = None, target_hint: str | None = None,
             parallax: bool = True, parallax_mode: str = "two_stop", max_jump: float | None = None,
             pitch: float | None = None, wrap_mod90: bool = True, pursuit: bool = False) -> tuple[bool, np.ndarray]:
        xyz = np.asarray(xyz, dtype=np.float64).copy(); raw_xy = xyz[:2].copy()
        self.move_tcp(np.array([max(0.115, xyz[0]), xyz[1], max(xyz[2] + 0.10, 0.135)]), yaw, jaw_val=self.cfg.jaw_max, pitch=pitch, wrap_mod90=wrap_mod90)
        if eyes is not None and parallax:
            cand = eyes.refine_hover_xyz_parallax(self, target_hint, xyz, mode=parallax_mode)
            if max_jump is None or float(np.linalg.norm(cand[:2] - xyz[:2])) < max_jump: xyz = cand
            self.move_tcp(np.array([max(0.115, xyz[0]), xyz[1], max(xyz[2] + 0.065, 0.09)]), yaw, jaw_val=self.cfg.jaw_max, pitch=pitch, wrap_mod90=wrap_mod90)
        z_grasp = float(np.clip(xyz[2] + self._z_offset_m, max(self.z_floor_m + 0.003, 0.012), 0.12))
        thin_rim = str(target_hint or "") in ("bin", "tray", "green_tray")
        jaw_off_m = 0.0 if thin_rim else self.cfg.open_jaw_offset_m
        stall_req = (0.0004 if self.cfg.is_linear_jaw else 0.08) if thin_rim else self.cfg.stall_delta
        use_pursuit = bool(pursuit and eyes is not None and target_hint in CUBE_COLORS)

        def _peek_top() -> np.ndarray | None:
            raw = self.env.peek_rgb() if (hasattr(self.env, "peek_rgb") and hasattr(self.env, "has_peek_rgb") and self.env.has_peek_rgb()) else self.env.observe()
            return raw.get("top_rgb") if isinstance(raw, dict) else None

        def _descend_grasp(p_xyz: np.ndarray, dz_hi: float) -> tuple[bool, float, np.ndarray, np.ndarray]:
            z_tgt = float(np.clip(p_xyz[2], max(self.z_floor_m + 0.003, 0.012), 0.12))
            y_use = (np.pi / 2 if (p_xyz[0] < 0.165 and abs(yaw) > 0.6) else (0.0 if p_xyz[0] < 0.165 else yaw)) if wrap_mod90 else yaw
            wrap = wrap_mod90 and (p_xyz[0] >= 0.165 or y_use == 0.0)
            q_pre, _ = self.solve_ik(p_xyz, y_use, pitch=pitch, wrap_mod90=wrap)
            g_xy = p_xyz[:2] - jaw_off_m * self.fk_tcp(np.append(q_pre, self.jaw_lo))[1][:2, self.cfg.jaw_axis]
            g_xy[0] = max(0.115, float(g_xy[0]))
            if dz_hi == 0.065:
                g_xy, y_use, dz_hi, dr_unsafe = self._select_clean_grasp(g_xy, z_tgt, y_use, pitch, wrap)
                if dr_unsafe is not None:
                    self.grasp_history.append({"dryrun_unsafe": True, **dr_unsafe})
            xy_ref = [eyes.fast_target_xy(_peek_top(), target_hint) if use_pursuit else None]
            cur_dz = [dz_hi]

            def _pursue() -> np.ndarray | None:
                if xy_ref[0] is None:
                    return None
                xy_now = eyes.fast_target_xy(_peek_top(), target_hint)
                if xy_now is None:
                    return None
                delta = xy_now - xy_ref[0]
                if not (0.010 <= float(np.linalg.norm(delta)) <= 0.14):
                    return None
                xy_ref[0] = xy_now.copy()
                p_xyz[:2] += delta
                g_xy[:] = np.clip(g_xy + delta, [0.115, -0.20], [0.34, 0.20])
                q_p, e_p = self.solve_ik(np.array([g_xy[0], g_xy[1], z_tgt + cur_dz[0]]), y_use, pitch=pitch, q_seed=q_pre, wrap_mod90=wrap)
                return q_p if e_p < 0.015 else None

            for dz, sp in ((dz_hi, None), (0.030, 0.11), (0.0, 0.08)):
                cur_dz[0] = dz
                self.move_tcp(np.array([g_xy[0], g_xy[1], z_tgt + dz]), y_use, jaw_val=self.cfg.jaw_max, speed=sp, wrap_mod90=wrap, pitch=pitch, pursuit_fn=(_pursue if use_pursuit else None))
            raw_sag = self._last_cmd_arm - self.d_real.qpos[self.qadr[: self.n_arm]]
            sag_vec = np.sign(raw_sag) * np.maximum(0.0, np.abs(raw_sag) - 0.025)
            _, stalled = self.grasp_until_stall(thin_rim=thin_rim)
            fk_g_pos, fk_g_rot = self.fk_tcp(self.d_real.qpos[self.qadr])
            fk_obj_xy = fk_g_pos[:2] + jaw_off_m * fk_g_rot[:2, self.cfg.jaw_axis]
            if self.jaw_value() > (self.cfg.jaw_min + stall_req):
                self.move_tcp(np.array([g_xy[0], g_xy[1], z_tgt + 0.10]), y_use, jaw_val=self.cfg.jaw_min, speed=0.14, wrap_mod90=wrap, pitch=pitch, check_hold=True)
                return self.jaw_value() > (self.cfg.jaw_min + stall_req), stalled, sag_vec, fk_obj_xy
            # Missed grasp: open jaw in place and hover just 5.5 cm directly above target for fast in-place retry
            self.move_tcp(np.array([g_xy[0], g_xy[1], z_tgt + 0.055]), y_use, jaw_val=self.cfg.jaw_max, speed=0.14, wrap_mod90=wrap, pitch=pitch)
            return False, stalled, sag_vec, fk_obj_xy
        triangulated = bool(eyes is not None and parallax and parallax_mode == "two_stop")
        z_healed_delta: float | None = None
        held, stalled, sag_vec, fk_obj_xy = _descend_grasp(np.array([xyz[0], xyz[1], z_grasp]), 0.065)
        if not held and eyes is not None:
            local_pts = (
                (max(0.115, float(xyz[0])), float(np.clip(xyz[1], -0.16, 0.16)), max(z_grasp + 0.065, 0.095)),
                (max(0.115, float(xyz[0])), float(np.clip(xyz[1] + 0.032, -0.14, 0.14)), max(z_grasp + 0.085, 0.115)),
            )
            fix_xyz = self._wrist_scan(local_pts, eyes, target_hint, self.cfg.jaw_max, max(0.030, z_grasp + 0.015))
            if fix_xyz is not None and (max_jump is None or float(np.linalg.norm(fix_xyz[:2] - xyz[:2])) < max_jump):
                xyz = np.array([fix_xyz[0], fix_xyz[1], z_grasp])
            else:
                z_try = max(self.z_floor_m + 0.003, z_grasp - 0.005)
                if z_try < z_grasp - 1e-4 and self._preflight_detail(self.solve_ik(np.array([xyz[0], xyz[1], z_try]), yaw, pitch=pitch, wrap_mod90=wrap_mod90)[0], self.jaw_to_ctrl(self.cfg.jaw_max))[0]:
                    z_grasp = z_try
            held, stalled, sag_vec, fk_obj_xy = _descend_grasp(np.array([xyz[0], xyz[1], z_grasp]), 0.055)
            if held and abs(z_grasp - float(xyz[2])) > 1e-4:
                z_healed_delta = round(z_grasp - float(xyz[2]), 5)
        elif not held:
            z_try = max(self.z_floor_m + 0.003, z_grasp - 0.005)
            if z_try < z_grasp - 1e-4 and self._preflight_detail(self.solve_ik(np.array([xyz[0], xyz[1], z_try]), yaw, pitch=pitch, wrap_mod90=wrap_mod90)[0], self.jaw_to_ctrl(self.cfg.jaw_max))[0]:
                held, stalled, sag_vec, fk_obj_xy = _descend_grasp(np.array([xyz[0], xyz[1], z_try]), 0.055)
                if held:
                    z_healed_delta = round(z_try - float(xyz[2]), 5)
        # Earnest local multi-angle/offset exploration for unseen or asymmetric objects if still unheld
        if not held:
            is_known_cube = str(target_hint or "") in CUBE_COLORS
            probe_trials = ((0.014, 0.0, yaw + 0.78), (-0.014, 0.0, yaw - 0.78)) if not is_known_cube else ()
            for dx, dy, y_try in probe_trials:
                cand_xyz = np.array([float(np.clip(xyz[0] + dx, 0.12, 0.33)), float(np.clip(xyz[1] + dy, -0.18, 0.18)), z_grasp])
                yaw = y_try
                held, stalled, sag_vec, fk_obj_xy = _descend_grasp(cand_xyz, 0.055)
                if held:
                    xyz = cand_xyz
                    break
        fk_pos, _ = self.fk_tcp(self.d_real.qpos[self.qadr])
        gh_rec: dict[str, Any] = {
            "held": bool(held), "stalled": float(stalled), "triangulated": triangulated,
            "raw_xy": raw_xy.tolist(),
            "fk_xy": [round(float(fk_obj_xy[0]), 5), round(float(fk_obj_xy[1]), 5)],
            "triang_xy": [round(float(xyz[0]), 5), round(float(xyz[1]), 5)],
            "tcp_z": float(fk_pos[2]),
            "joint_sag_rad": [round(float(v), 5) for v in sag_vec],
        }
        if z_healed_delta is not None:
            gh_rec["z_healed_delta"] = z_healed_delta
        self.grasp_history.append(gh_rec)
        return bool(held), xyz

    def place(self, xyz: np.ndarray, yaw: float = 0.0, eyes: Any = None, stack_align: bool = False,
              target_hint: str | None = None, pitch: float | None = None, wrap_mod90: bool = True) -> None:
        xyz = np.asarray(xyz, dtype=np.float64).copy()
        self.move_tcp(np.array([xyz[0], xyz[1], max(xyz[2] + 0.085, 0.12)]), yaw, jaw_val=self.cfg.jaw_min, pitch=pitch, wrap_mod90=wrap_mod90, check_hold=True)
        if self.last_receipt.get("dropped"):
            self.last_receipt = {**self.last_receipt, "ok": False, "placed": False, "collision": "dropped_in_transit"}
            return
        if stack_align and eyes is not None:
            self.move_tcp(np.array([max(0.14, xyz[0]), float(np.clip(xyz[1] + 0.050, -0.14, 0.15)), 0.145]), 0.0, jaw_val=self.cfg.jaw_min, check_hold=True)
            if self.last_receipt.get("dropped"):
                self.last_receipt = {**self.last_receipt, "ok": False, "placed": False, "collision": "dropped_in_transit"}
                return
            if (b := eyes.locate_in_wrist(self, target_hint or "blue", approx_z=0.024)) is not None and np.linalg.norm(b[:2] - xyz[:2]) < 0.065:
                xyz[0], xyz[1] = b[0], b[1]
        z_drop = float(np.clip(xyz[2] + (0.012 if stack_align else 0.0), 0.022, 0.10))
        for z_wp in (0.105, 0.080, z_drop):
            if z_wp >= z_drop:
                self.move_tcp(np.array([xyz[0], xyz[1], z_wp]), yaw, jaw_val=self.cfg.jaw_min, speed=0.07, pitch=pitch, wrap_mod90=wrap_mod90, check_hold=True)
                if self.last_receipt.get("dropped"):
                    self.last_receipt = {**self.last_receipt, "ok": False, "placed": False, "collision": "dropped_in_transit"}
                    return
        q_arm, j_start = self.d_real.qpos[self.qadr[: self.n_arm]].copy(), self.jaw_value()
        j_rel = min(self.cfg.jaw_max, j_start + (0.015 if self.cfg.is_linear_jaw else 14.0))
        for t in range(1, 15):
            self.env.step_ctrl(np.append(q_arm, self.jaw_to_ctrl(j_start + (j_rel - j_start) * min(t / 10, 1.0))))
        self.move_tcp(np.array([xyz[0], xyz[1], 0.115]), yaw, jaw_val=self.cfg.jaw_max, pitch=pitch, wrap_mod90=wrap_mod90)

    def track_target(self, target_hint: str, eyes: Any, steps: int = 36, z_hover: float = 0.085) -> dict[str, Any]:
        """50 Hz visual servoing over `eyes.fast_target_xy` + `d_sandbox` contact guard."""
        if eyes is None:
            return {"ok": False, "collision": "no_eyes", "tcp_xyz": self.current_tcp_xyz().round(4).tolist()}
        jaw_ctrl = self.jaw_to_ctrl(self.cfg.jaw_max)
        q_cur = self.d_real.qpos[self.qadr[: self.n_arm]].copy()
        steps_run, blocked = 0, None
        for _ in range(max(1, min(int(steps), 120))):
            obs = self.env.peek_rgb() if (hasattr(self.env, "peek_rgb") and hasattr(self.env, "has_peek_rgb") and self.env.has_peek_rgb()) else self.env.observe()
            xy = eyes.fast_target_xy(obs.get("top_rgb") if isinstance(obs, dict) else None, target_hint)
            if xy is not None:
                tgt = np.array([float(np.clip(xy[0], 0.115, 0.34)), float(np.clip(xy[1], -0.20, 0.20)), float(np.clip(z_hover, 0.020, 0.18))])
                q_ik, err = self._fast_ik(tgt, 0.0, q_init=q_cur)
                if err < 0.025:
                    q_next = q_cur + np.clip(q_ik - q_cur, -0.09, 0.09)
                    ok_pf, reason = self._preflight_detail(q_next, jaw_ctrl)
                    if not ok_pf:
                        blocked = reason
                        break
                    q_cur = q_next
            self.env.step_ctrl(np.append(q_cur, jaw_ctrl))
            steps_run += 1
        tcp = self.fk_tcp(self.d_real.qpos[self.qadr])[0]
        self.last_receipt = {"ok": blocked is None, "collision": blocked, "steps": steps_run, "jaw_deg": round(self.jaw_value(), 2), "tcp_xyz": [round(float(v), 4) for v in tcp]}
        return self.last_receipt

    def run_skill(self, name: str, max_steps: int = 150) -> dict[str, Any]:
        """Execute a registered 50 Hz visuomotor callable or LeRobot (.select_action) policy under d_sandbox guard."""
        policy = self.skills.get(str(name))
        if policy is None:
            raise ValueError(f"unknown_skill:{name}")
        steps_run, blocked = 0, None
        q_cmd = self.d_real.qpos[self.qadr[: self.n_arm]].copy()
        j_ctrl = self.jaw_to_ctrl(self.jaw_value())
        for _ in range(max(1, min(int(max_steps), 300))):
            obs = self.env.peek_rgb() if (hasattr(self.env, "peek_rgb") and hasattr(self.env, "has_peek_rgb") and self.env.has_peek_rgb()) else self.env.observe()
            obs_dict = dict(obs) if isinstance(obs, dict) else {}
            obs_dict["qpos_rad"] = self.d_real.qpos[self.qadr[: self.n_arm]].copy()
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
                    j_ctrl = self.jaw_to_ctrl(jv)
                q_tgt, _ = self.solve_ik(tgt_xyz, yaw_v, q_seed=q_cmd, wrap_mod90=False)
            else:
                arr = np.asarray(act, dtype=np.float64).ravel()
                n_chk = self.n_arm + (1 if len(arr) > self.n_arm else 0)
                if len(arr) < self.n_arm or not np.all(np.isfinite(arr[:n_chk])):
                    blocked = "invalid_action"
                    break
                q_tgt = np.clip(arr[: self.n_arm], self.arm_lo, self.arm_hi)
                if len(arr) > self.n_arm:
                    j_ctrl = float(np.clip(arr[self.n_arm], self.jaw_lo, self.jaw_hi))
            ok_tgt, reason_tgt = self._preflight_detail(q_tgt, j_ctrl)
            if not ok_tgt:
                blocked = reason_tgt
                break
            q_next = np.clip(q_cmd + np.clip(q_tgt - q_cmd, -0.15, 0.15), self.arm_lo, self.arm_hi)
            ok_pf, reason = self._preflight_detail(q_next, j_ctrl)
            if not ok_pf:
                blocked = reason
                break
            self.env.step_ctrl(np.append(q_next, j_ctrl))
            q_cmd = q_next
            steps_run += 1
        for _ in range(4):
            self.env.step_ctrl(np.append(q_cmd, j_ctrl))
        tcp = self.fk_tcp(self.d_real.qpos[self.qadr])[0]
        self.last_receipt = {"ok": blocked is None, "collision": blocked, "steps": steps_run, "jaw_deg": round(self.jaw_value(), 2), "tcp_xyz": [round(float(v), 4) for v in tcp]}
        return self.last_receipt

    def _closed_off(self, xy: np.ndarray, yaw: float) -> np.ndarray:
        q_sw, _ = self.solve_ik(np.array([xy[0], xy[1], 0.020]), yaw)
        return 0.016 * self.fk_tcp(np.append(q_sw, self.jaw_lo))[1][:2, self.cfg.jaw_axis]

    def sweep(self, start_xyz: np.ndarray, goal_xyz: np.ndarray, eyes: Any = None, target_hint: str | None = None, shift_goal: bool = True) -> None:
        raw_xy = np.asarray(start_xyz[:2], dtype=np.float64); s_xy, g_xy = raw_xy.copy(), np.asarray(goal_xyz[:2], dtype=np.float64)
        if eyes is not None and (fix := self._wrist_scan(((s_xy[0], float(np.clip(s_xy[1] + 0.045, -0.14, 0.14)), 0.115), (0.22, 0.03, 0.110), (0.24, -0.02, 0.110)), eyes, target_hint or "yellow")) is not None:
            s_xy = fix[:2]
            if shift_goal and float(np.linalg.norm(s_xy - raw_xy)) < 0.085: g_xy = g_xy + (s_xy - raw_xy)
            self.grasp_history.append({"held": True, "stalled": 0.0, "raw_xy": raw_xy.tolist(), "fk_xy": s_xy.tolist(), "tcp_z": 0.019})
        u = (g_xy - s_xy) / max(float(np.linalg.norm(g_xy - s_xy)), 1e-4)
        yaw = float(np.arctan2(u[1], u[0]) + np.pi / 2); off = self._closed_off(s_xy, yaw)
        p0, p1 = s_xy - 0.050 * u + off, g_xy + 0.012 * u + off
        self.move_tcp(np.array([p0[0], p0[1], 0.085]), yaw, jaw_val=self.cfg.jaw_min)
        self.move_tcp(np.array([p0[0], p0[1], 0.019]), yaw, jaw_val=self.cfg.jaw_min, speed=0.09)
        n_wp = max(5, int(np.linalg.norm(p1 - p0) / 0.014))
        for k in range(1, n_wp + 1):
            self.move_tcp(np.array([*(p0 + (p1 - p0) * (k / n_wp)), 0.019]), yaw, jaw_val=self.cfg.jaw_min, speed=0.07)
        self.move_tcp(np.array([p1[0], p1[1], 0.09]), yaw, jaw_val=self.cfg.jaw_min)

    def _fast_ik(self, target_xyz: np.ndarray, yaw: float, q_init: np.ndarray | None = None) -> tuple[np.ndarray, float]:
        """Single-seed 16-iter warm Jacobian IK (~0.15ms) for parallel rollout candidate generation."""
        pan_a = float(np.arctan2(target_xyz[1], target_xyz[0])) if self.cfg.is_linear_jaw else -float(np.arctan2(target_xyz[1], target_xyz[0]))
        q = np.clip((np.array([pan_a, -0.45, 0.5, 1.15, 0.0, 0.0][: self.n_arm]) if q_init is None else q_init.copy()), self.arm_lo, self.arm_hi)
        r_xy = max(float(np.hypot(target_xyz[0], target_xyz[1])), 1e-4)
        pitch = float(np.deg2rad(-82.0))
        d_app = np.cos(pitch) * np.array([target_xyz[0] / r_xy, target_xyz[1] / r_xy, 0.0]) + np.array([0.0, 0.0, np.sin(pitch)])
        d_app /= np.linalg.norm(d_app)
        y_tgt = ((yaw + np.pi / 4.0) % (np.pi / 2.0)) - np.pi / 4.0
        z_tgt = np.array([np.cos(y_tgt), np.sin(y_tgt), 0.0])
        jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        _c3 = lambda a, b: np.array([a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]])
        for _ in range(16):
            self.d_sandbox.qpos[self.qadr] = np.append(q, self.jaw_lo)
            mujoco.mj_kinematics(self.m, self.d_sandbox); mujoco.mj_comPos(self.m, self.d_sandbox)
            pos, rot = self.d_sandbox.site_xpos[self.site_id], self.d_sandbox.site_xmat[self.site_id].reshape(3, 3)
            e_pos = target_xyz - pos
            if float(np.linalg.norm(e_pos)) < 0.002:
                return q, float(np.linalg.norm(e_pos))
            e_tilt = _c3(self.cfg.approach_sign * rot[:, self.cfg.approach_axis], d_app)
            e_yaw = float(np.dot(_c3(rot[:, self.cfg.jaw_axis], z_tgt), d_app)) * d_app
            mujoco.mj_jacSite(self.m, self.d_sandbox, jacp, jacr, self.site_id)
            J = np.vstack([jacp[:, self.vadr[: self.n_arm]], 0.12 * jacr[:, self.vadr[: self.n_arm]]])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), np.concatenate([e_pos, 0.10 * e_tilt + 0.12 * e_yaw]))
            q = np.clip(q + np.clip(dq, -0.30, 0.30), self.arm_lo, self.arm_hi)
        self.d_sandbox.qpos[self.qadr] = np.append(q, self.jaw_lo); mujoco.mj_kinematics(self.m, self.d_sandbox)
        return q, float(np.linalg.norm(target_xyz - self.d_sandbox.site_xpos[self.site_id]))

    def plan_singulate_rollout(
        self, p0: np.ndarray, dir_xy: np.ndarray, peer_xy: np.ndarray | None = None, n_steps: int = 56,
    ) -> tuple[np.ndarray, np.ndarray, float, dict[str, Any]]:
        """Parallel 16-angle push screening via CPU `mujoco.rollout` using ONLY RGB OBB poses."""
        t0 = time.perf_counter()
        u = np.asarray(dir_xy[:2], dtype=np.float64)
        u = u / max(float(np.linalg.norm(u)), 1e-4)
        p_a = np.asarray(p0[:2], dtype=np.float64)
        p_b = (p_a - 0.042 * u) if peer_xy is None else np.asarray(peer_xy[:2], dtype=np.float64)
        mid = 0.5 * (p_a + p_b)
        perp = np.array([-u[1], u[0]])
        if abs(p_a[1]) > 0.035 and p_a[1] * perp[1] > 0:
            perp = -perp

        # Generate 16 candidate push geometries: seam wedges + outward nudges of cube A away from cube B
        raw_dirs = [
            (mid + 0.008 * u, perp, 0.034, 0.038),
            (mid + 0.008 * u, -perp, 0.034, 0.038),
            (p_a, u, 0.038, 0.032),
            (p_b, -u, 0.038, 0.032),
        ]
        for deg in (-35.0, 35.0, -65.0, 65.0):
            rad = np.deg2rad(deg)
            c, s = float(np.cos(rad)), float(np.sin(rad))
            r_p = np.array([c * perp[0] - s * perp[1], s * perp[0] + c * perp[1]])
            r_u = np.array([c * u[0] - s * u[1], s * u[0] + c * u[1]])
            raw_dirs.append((mid + 0.006 * u, r_p, 0.034, 0.038))
            raw_dirs.append((p_a, r_u, 0.036, 0.030))

        cands: list[tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]] = []
        jaw_closed = self.jaw_to_ctrl(self.cfg.jaw_min)
        self._sync_sandbox()
        for anchor, d_vec, back_m, fwd_m in raw_dirs:
            yaw = float(np.arctan2(d_vec[1], d_vec[0]) + np.pi / 2.0)
            ps = anchor - back_m * d_vec
            pe = anchor + fwd_m * d_vec
            if not (0.125 <= ps[0] <= 0.325 and abs(ps[1]) <= 0.165 and 0.125 <= pe[0] <= 0.325 and abs(pe[1]) <= 0.165):
                continue
            qs, es = self._fast_ik(np.array([ps[0], ps[1], 0.020]), yaw)
            off = 0.016 * self.d_sandbox.site_xmat[self.site_id].reshape(3, 3)[:2, self.cfg.jaw_axis] if not self.cfg.is_linear_jaw else np.zeros(2)
            ps, pe = ps + off, pe + off
            qs, es = self._fast_ik(np.array([ps[0], ps[1], 0.019]), yaw, q_init=qs)
            qe, ee = self._fast_ik(np.array([pe[0], pe[1], 0.019]), yaw, q_init=qs)
            if es < 0.012 and ee < 0.012:
                cands.append((ps, pe, yaw, qs, qe))

        cube_qadrs = [qa for qa in self._sandbox_free_qadr if qa != self._bin_qadr]
        if not cands or len(cube_qadrs) < 2:
            yaw0 = float(np.arctan2(perp[1], perp[0]) + np.pi / 2.0)
            off0 = self._closed_off(p_a, yaw0) if not self.cfg.is_linear_jaw else np.zeros(2)
            return p_a + 0.012 * u - 0.034 * perp + off0, p_a + 0.020 * u + 0.036 * perp + off0, yaw0, {"backend": "heuristic", "candidates": 0, "wall_ms": 0.0}

        nb = len(cands)
        st_sz = mujoco.mj_stateSize(self.m, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        state0 = np.zeros((nb, st_sz), dtype=np.float64)
        ctrl_batch = np.zeros((nb, n_steps, self.m.nu), dtype=np.float64)
        qa0, qa1 = cube_qadrs[0], cube_qadrs[1]

        mujoco.mj_resetData(self.m, self.d_sandbox)
        for idx_f, qa in enumerate(self._sandbox_free_qadr):
            self.d_sandbox.qpos[qa : qa + 3] = np.array([-5.0 - 0.6 * idx_f, -5.0, -0.5])
            self.d_sandbox.qpos[qa + 3 : qa + 7] = np.array([1.0, 0.0, 0.0, 0.0])
        self.d_sandbox.qpos[qa0 : qa0 + 3] = np.array([p_a[0], p_a[1], 0.0175])
        self.d_sandbox.qpos[qa1 : qa1 + 3] = np.array([p_b[0], p_b[1], 0.0175])
        base_ctrl = self.d_sandbox.ctrl.copy()

        s_ramp = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, n_steps))
        for b_i, (_, _, _, qs, qe) in enumerate(cands):
            self.d_sandbox.qpos[self.qadr] = np.append(qs, jaw_closed)
            self.d_sandbox.qvel[:] = 0.0
            mujoco.mj_getState(self.m, self.d_sandbox, state0[b_i], mujoco.mjtState.mjSTATE_FULLPHYSICS)
            ctrl_batch[b_i] = base_ctrl
            q_interp = qs[None, :] + s_ramp[:, None] * (qe - qs)[None, :]
            ctrl_batch[b_i, :, self.act_ids[: self.n_arm]] = q_interp.T if ctrl_batch[b_i, :, self.act_ids[: self.n_arm]].shape[0] == self.n_arm else q_interp
            ctrl_batch[b_i, :, self.act_ids[-1]] = jaw_closed

        s_out, _ = mj_rollout.rollout(self.m, self._rollout_datas, state0, ctrl_batch)
        qpos_end = s_out[:, -1, 1 : 1 + self.m.nq]
        xy_a, z_a = qpos_end[:, qa0 : qa0 + 2], qpos_end[:, qa0 + 2]
        xy_b, z_b = qpos_end[:, qa1 : qa1 + 2], qpos_end[:, qa1 + 2]
        sep = np.linalg.norm(xy_a - xy_b, axis=1)
        in_ws = (
            (xy_a[:, 0] >= 0.145) & (xy_a[:, 0] <= 0.305) & (np.abs(xy_a[:, 1]) <= 0.140) & (z_a > 0.008) & (z_a < 0.045)
            & (xy_b[:, 0] >= 0.145) & (xy_b[:, 0] <= 0.305) & (np.abs(xy_b[:, 1]) <= 0.140) & (z_b > 0.008) & (z_b < 0.045)
        )
        center_dist = np.linalg.norm(xy_a - np.array([0.215, 0.0]), axis=1) + np.linalg.norm(xy_b - np.array([0.215, 0.0]), axis=1)
        scores = 3.0 * np.minimum(sep, 0.105) - 0.35 * center_dist - np.where(in_ws, 0.0, 5.0)
        best_i = int(np.argmax(scores))
        self._sync_sandbox()
        self.last_rollout_ms = (time.perf_counter() - t0) * 1000.0
        ps_b, pe_b, yaw_b, _, _ = cands[best_i]
        meta = {"backend": self.rollout_backend, "candidates": nb, "wall_ms": round(self.last_rollout_ms, 2), "pred_sep_m": round(float(sep[best_i]), 4)}
        return ps_b, pe_b, yaw_b, meta

    def singulate(self, xyz: np.ndarray, dir_xy: np.ndarray, eyes: Any = None, target_hint: str | None = None, peer_xy: np.ndarray | None = None) -> dict[str, Any]:
        p0 = np.asarray(xyz[:2], dtype=np.float64)
        raw_p0 = p0.copy()
        if eyes is not None and (fix := self._wrist_scan(((p0[0], float(np.clip(p0[1] + 0.05, -0.14, 0.14)), 0.145), (0.19, 0.06, 0.110), (0.24, 0.02, 0.110)), eyes, target_hint or "red")) is not None:
            p0 = fix[:2]
            if peer_xy is not None:
                peer_xy = np.asarray(peer_xy[:2], dtype=np.float64) + (p0 - raw_p0)
        p_s, p_e, yaw, meta = self.plan_singulate_rollout(p0, dir_xy, peer_xy=peer_xy)
        self.move_tcp(np.array([p_s[0], p_s[1], 0.085]), yaw, jaw_val=self.cfg.jaw_min)
        self.move_tcp(np.array([p_s[0], p_s[1], 0.019]), yaw, jaw_val=self.cfg.jaw_min, speed=0.09)
        self.move_tcp(np.array([p_e[0], p_e[1], 0.019]), yaw, jaw_val=self.cfg.jaw_min, speed=0.08)
        self.move_tcp(np.array([p_e[0], p_e[1], 0.09]), yaw, jaw_val=self.cfg.jaw_min)
        self.move_to_joints(np.deg2rad(HOME_DEG[: self.n_arm]), self.cfg.jaw_max * 0.8)
        return meta

    def _verify_recover(self, goals: list[tuple[str, dict[str, Any], bool]], sweeps: list[str], eyes: Any, ep_cam_delta: np.ndarray, p_mode: str) -> int:
        self.move_to_joints(np.deg2rad(HOME_DEG[: self.n_arm]), self.cfg.jaw_max, speed=0.45)
        obbs = eyes.extract_top_obbs(self.env.observe()["top_rgb"])
        unrecovered = 0
        for idx_g, (color, st, pheld) in enumerate(goals):
            if (c := max((o for o in obbs if o["color"] == color and o["kind"] in ("cube", "object")), key=lambda o: o["area"], default=None)) is None:
                continue
            c_xyz, stack, ptgt = np.array(c["xyz"], dtype=np.float64), bool(st.get("stack_align", False)), str(st.get("target") or "")
            align_col = str(st.get("align_target") or (ptgt if ptgt in CUBE_COLORS else "blue"))
            g = (next((o for o in obbs if o["color"] == align_col and o["kind"] == "cube"), None) if stack else
                 next((o for o in obbs if o["kind"] == "bin"), None) if ptgt == "bin" else
                 next((o for o in obbs if o["color"] == ptgt.removeprefix("zone_") and o["kind"] == "zone"), None) if ptgt else None)
            if stack and g is None:
                continue
            thresh = 0.032 if stack else (0.050 if g is not None else 0.055)
            est_xy = c_xyz[:2] if g is not None else (c_xyz[:2] + ep_cam_delta)
            if pheld and float(np.linalg.norm(est_xy - np.array(g["xyz"][:2] if g is not None else st["xyz"][:2]))) <= thresh:
                continue
            pick_xyz = c_xyz.copy()
            if c_xyz[0] < 0.135 or np.any(np.abs(ep_cam_delta) > 0.005):
                pick_xyz[:2] += ep_cam_delta
            held, ref = self.pick(pick_xyz, float(c["yaw"]), eyes=eyes, target_hint=color, parallax=True, parallax_mode=p_mode, max_jump=0.085)
            if not held:
                unrecovered += 1
                continue
            d = ref[:2] - c_xyz[:2]
            pxyz = np.array([g["xyz"][0] + d[0], g["xyz"][1] + d[1], max(float(st["xyz"][2]), 0.052 if stack else 0.0)]) if g is not None else np.array(st["xyz"], dtype=np.float64)
            if g is None and not st.get("world_frame", False):
                pxyz[:2] += d
            self.place(pxyz, float(g["yaw"] if stack else st.get("yaw", 0.0)), eyes=eyes, stack_align=stack, target_hint=align_col)
            if idx_g + 1 < len(goals):
                self.move_to_joints(np.deg2rad(HOME_DEG[: self.n_arm]), self.cfg.jaw_max, speed=0.45)
                obbs = eyes.extract_top_obbs(self.env.observe()["top_rgb"])
        for color in sweeps:
            yc = next((o for o in obbs if o["color"] == color and o["xyz"][0] >= 0.13), None)
            zg = next((o for o in obbs if o["color"] == "green"), None)
            if yc is not None and zg is not None and float(np.linalg.norm(np.array(yc["xyz"][:2]) - np.array(zg["xyz"][:2]))) > 0.058:
                self.sweep(np.array(yc["xyz"]), np.array(zg["xyz"]), eyes=eyes, target_hint=color, shift_goal=True); return unrecovered
        return unrecovered

    def push(self, start_xyz: np.ndarray, goal_xyz: np.ndarray, yaw: float = 0.0) -> None:
        s, g = np.asarray(start_xyz, dtype=np.float64), np.asarray(goal_xyz, dtype=np.float64)
        u = g[:2] - s[:2]; u = u / max(float(np.linalg.norm(u)), 1e-4)
        p0, p1 = s[:2] - 0.04 * u, g[:2]
        z_push = float(np.clip(s[2], max(self.z_floor_m + 0.012, 0.019), 0.12))
        self.move_tcp(np.array([p0[0], p0[1], z_push + 0.065]), yaw, jaw_val=self.cfg.jaw_min)
        self.move_tcp(np.array([p0[0], p0[1], z_push]), yaw, jaw_val=self.cfg.jaw_min, speed=0.09)
        for k in range(1, max(4, int(np.linalg.norm(p1 - p0) / 0.015)) + 1):
            xy = p0 + (p1 - p0) * (k / max(4, int(np.linalg.norm(p1 - p0) / 0.015)))
            self.move_tcp(np.array([xy[0], xy[1], z_push]), yaw, jaw_val=self.cfg.jaw_min, speed=0.07)
        self.move_tcp(np.array([p1[0], p1[1], z_push + 0.07]), yaw, jaw_val=self.cfg.jaw_min)

    def pull(self, start_xyz: np.ndarray, goal_xyz: np.ndarray, yaw: float = 0.0, pitch: float | None = None) -> bool:
        s, g = np.asarray(start_xyz, dtype=np.float64), np.asarray(goal_xyz, dtype=np.float64)
        z_pull = float(np.clip(s[2], max(self.z_floor_m + 0.012, 0.019), 0.12))
        self.move_tcp(np.array([s[0], s[1], z_pull + 0.065]), yaw, jaw_val=self.cfg.jaw_max, pitch=pitch, wrap_mod90=False)
        self.move_tcp(np.array([s[0], s[1], z_pull]), yaw, jaw_val=self.cfg.jaw_max, speed=0.08, pitch=pitch, wrap_mod90=False)
        held, _ = self.grasp_until_stall()
        n_wp = max(4, int(np.linalg.norm(g[:2] - s[:2]) / 0.015))
        for k in range(1, n_wp + 1):
            xy = s[:2] + (g[:2] - s[:2]) * (k / n_wp)
            self.move_tcp(np.array([xy[0], xy[1], z_pull]), yaw, jaw_val=self.cfg.jaw_min, speed=0.07, pitch=pitch, wrap_mod90=False)
        self.move_tcp(np.array([g[0], g[1], z_pull + 0.07]), yaw, jaw_val=self.cfg.jaw_max, pitch=pitch, wrap_mod90=False)
        return held

    def execute_dag(self, dag: dict[str, Any], eyes: Any = None, priors: dict[str, Any] | None = None, replan_fn: Any = None) -> dict[str, Any]:
        p = priors or {}
        self.apply_priors(p)
        p_mode = str(p.get("parallax_mode", "two_stop"))
        self.grasp_history.clear(); ep_cam_delta, misses, goals, sweeps, last_pick = np.zeros(2), 0, [], [], (None, True)
        carrying, carry_yaw, carry_w90 = False, 0.0, True
        obs_obbs = eyes.extract_top_obbs(self.env.observe()["top_rgb"]) if eyes is not None else []
        self.set_obstacle_obbs(obs_obbs, active_target=None)
        if dag.get("code"):
            from jetrua.dsl import execute_policy_code
            res = execute_policy_code(str(dag["code"]), self, eyes=eyes, priors=p, init_obbs=obs_obbs)
            self.set_obstacle_obbs(None)
            self._obstacles_armed = False
            if (res.get("escalated") or res.get("misses", 0) > 0) and callable(replan_fn):
                obs_now = dict(self.env.observe())
                obs_now["receipts"], obs_now["escalate_reason"] = res.get("logs", []), res.get("escalate_reason", "")
                new_dag = replan_fn(obs_now, max(1, int(res.get("misses", 1))))
                if isinstance(new_dag, dict) and (new_dag.get("steps") or new_dag.get("code")):
                    return self.execute_dag(new_dag, eyes=eyes, priors=priors, replan_fn=None)
            return res
        for st in dag.get("steps", []):
            op, raw_xyz = st.get("op"), np.asarray(st.get("xyz", [0.22, 0.0, 0.018]), dtype=np.float64); xyz = raw_xyz.copy()
            if not st.get("world_frame", False) and not (op == "pick" and st.get("parallax", True)): xyz[:2] += ep_cam_delta
            keep_carry_yaw = carrying and (not carry_w90) and op in ("move", "place") and float(st.get("yaw", 0.0)) == 0.0 and st.get("pitch_deg") is None
            yaw = carry_yaw if keep_carry_yaw else (float(st["yaw"]) if "yaw" in st else (carry_yaw if carrying else 0.0))
            tgt = st.get("target")
            self.set_obstacle_obbs(obs_obbs, active_target=(str(tgt) if op == "pick" else None))
            pitch = None if st.get("pitch_deg") is None else float(np.deg2rad(float(st["pitch_deg"])))
            is_zone = str(tgt or "").startswith("zone_")
            wrap90 = False if (keep_carry_yaw or is_zone) else bool(st.get("wrap_mod90", pitch is None and (op == "place" or str(tgt or "") in (*CUBE_COLORS, ""))))
            if op == "pick":
                m_jump = st.get("max_jump", 0.035 if "box_2d" in st else (None if str(tgt or "") in CUBE_COLORS else 0.055))
                held, ref_xyz = self.pick(xyz, yaw, eyes=eyes, target_hint=tgt, parallax=bool(st.get("parallax", True)), parallax_mode=p_mode, max_jump=m_jump, pitch=pitch, wrap_mod90=wrap90)
                last_pick, carrying, carry_yaw, carry_w90 = (tgt, held), bool(held), yaw, wrap90
                if held and float(np.linalg.norm(ref_xyz[:2] - raw_xyz[:2])) < 0.085: ep_cam_delta = ref_xyz[:2] - raw_xyz[:2]
                elif not held: misses += 1
            elif op == "place":
                ptgt, pheld = last_pick; last_pick, carrying = (None, True), False
                align_col = str(st.get("align_target") or (tgt if tgt in CUBE_COLORS else "blue"))
                if pheld:
                    self.place(xyz, yaw, eyes=eyes, stack_align=bool(st.get("stack_align", False)), target_hint=align_col, pitch=pitch, wrap_mod90=wrap90)
                    if self.last_receipt.get("dropped"):
                        pheld = False
                        misses += 1
                if ptgt and (not pheld or st.get("stack_align") or str(tgt or "") in ("bin", "zone_red", "zone_blue")):
                    goals.append((ptgt, st, pheld))
            elif op == "sweep":
                goal = np.asarray(st.get("goal_xyz", [0.24, 0.12, 0.018]), dtype=np.float64).copy(); goal[:2] += ep_cam_delta
                self.sweep(xyz, goal, eyes=eyes, target_hint=tgt, shift_goal=bool(np.allclose(ep_cam_delta, 0.0))); sweeps.append(tgt or "yellow")
            elif op == "singulate":
                peer_obb = next((o for o in obs_obbs if o.get("kind") == "cube" and o.get("color") != tgt), None)
                peer_xy = np.asarray(peer_obb["xyz"][:2], dtype=np.float64) if peer_obb is not None else None
                self.singulate(xyz, np.asarray(st.get("dir_xy") or [0.0, 1.0], dtype=np.float64), eyes=eyes, target_hint=tgt, peer_xy=peer_xy)
                if eyes is not None and st.get("refresh", True):
                    eyes.refresh_step_targets(self, dag)
                    obs_obbs = eyes.extract_top_obbs(self.env.observe()["top_rgb"])
            elif op == "push":
                goal = np.asarray(st.get("goal_xyz") or [xyz[0] + float((st.get("dir_xy") or [0.06, 0.0])[0]), xyz[1] + float((st.get("dir_xy") or [0.06, 0.0])[1]), xyz[2]], dtype=np.float64)
                self.push(xyz, goal, yaw=yaw)
            elif op == "pull":
                goal = np.asarray(st.get("goal_xyz") or [xyz[0] + float((st.get("dir_xy") or [-0.06, 0.0])[0]), xyz[1] + float((st.get("dir_xy") or [-0.06, 0.0])[1]), xyz[2]], dtype=np.float64)
                if not self.pull(xyz, goal, yaw=yaw, pitch=pitch): misses += 1
            elif op == "move":
                jv = st.get("jaw_val", self.cfg.jaw_min if carrying else None)
                self.move_tcp(xyz, yaw, jaw_val=jv, pitch=pitch, wrap_mod90=wrap90)
            elif op == "pose":
                self.move_pose(xyz, yaw=yaw, pitch_deg=st.get("pitch_deg"), jaw=st.get("jaw_val"), speed=st.get("speed"), wrap_mod90=bool(st.get("wrap_mod90", False)))
            elif op == "inspect":
                self.move_tcp(np.array([xyz[0], xyz[1], max(xyz[2] + 0.08, 0.13)]), yaw, jaw_val=self.cfg.jaw_max, pitch=pitch, wrap_mod90=False)
        is_bench_task = str(dag.get("task") or "") in ("so101_pick_place", "so101_stack_cubes", "so101_sort_two", "so101_push_sweep")
        if eyes is not None and (is_bench_task or any(str(s.get("target") or "") == "bin" and s.get("op") == "place" for s in dag.get("steps", []))) and (goals or sweeps):
            misses += self._verify_recover(goals, sweeps, eyes, ep_cam_delta, p_mode)
        self.set_obstacle_obbs(None)
        self._obstacles_armed = False
        if misses > 0 and callable(replan_fn):
            new_dag = replan_fn(self.env.observe(), misses)
            if isinstance(new_dag, dict) and (new_dag.get("steps") or new_dag.get("code")):
                return self.execute_dag(new_dag, eyes=eyes, priors=priors, replan_fn=None)
        return {"misses": misses, "grasp_history": list(self.grasp_history), "ep_cam_delta": ep_cam_delta.tolist()}

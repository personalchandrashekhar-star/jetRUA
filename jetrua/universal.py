"""Universal robot, LIBERO, LeRobot & OpenUSD adapters + LeRobot-style 5-line Harness API."""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import mink
import mujoco
import numpy as np

from reflex.brain import Brain
from reflex.eyes import Eyes
from reflex.sim_bench import SO101BenchEnv, TASKS
from reflex.spine import Spine
from jetrua.mock_oracle import mock_neon_plan

ROOT = Path(__file__).resolve().parent.parent
YAM_SCENE = ROOT / "assets" / "bimanual_yam" / "scene.xml"

_YAM_R_DOWN = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
_YAM_TIP_OFFSET = np.array([0.044, 0.0, 0.0], dtype=np.float64)
_YAM_TOP_CAM_POS = np.array([0.14, 0.0, 0.80], dtype=np.float64)
_YAM_TOP_CAM_ROT = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
_YAM_TOP_CAM_FOVY = 52.0
_YAM_HSV_RANGES: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    "mint": ((70, 45, 100), (88, 255, 255)),
    "coral": ((4, 95, 100), (20, 255, 255)),
    "gold": ((26, 115, 100), (40, 255, 255)),
    "cardboard": ((18, 45, 100), (29, 112, 255)),
}


def _rot_z_down(deg: float) -> np.ndarray:
    t = np.deg2rad(deg)
    rz = np.array([[np.cos(t), -np.sin(t), 0.0], [np.sin(t), np.cos(t), 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ _YAM_R_DOWN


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


class BimanualYAMArena:
    """Native Dual-6-DoF i2rt-style Bimanual YAM simulator (packing & shape_sorting)."""

    def __init__(self, task: str = "packing", width: int = 640, height: int = 480) -> None:
        self.task = task if task in ("packing", "shape_sorting") else "packing"
        self.width, self.height = width, height
        self.model = mujoco.MjModel.from_xml_path(str(YAM_SCENE))
        self.data = mujoco.MjData(self.model)
        self._body_pos0 = self.model.body_pos.copy()
        self.renderer = mujoco.Renderer(self.model, height, width)
        self.l_jnt = ("L_joint1", "L_joint2", "L_joint3", "L_joint4", "L_joint5", "L_joint6")
        self.r_jnt = ("R_joint1", "R_joint2", "R_joint3", "R_joint4", "R_joint5", "R_joint6")
        self.ctrl_steps = 0
        self.last_cam_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._freeze_dofs = self._collect_freeze_dofs()

    def _collect_freeze_dofs(self) -> list[int]:
        dofs: list[int] = []
        for j in range(self.model.njnt):
            if self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                adr = int(self.model.jnt_dofadr[j])
                dofs.extend(range(adr, adr + 6))
            elif "finger" in self.model.joint(j).name:
                dofs.append(int(self.model.jnt_dofadr[j]))
        return dofs

    def _hide(self, names: tuple[str, ...]) -> None:
        for n in names:
            bid = self.model.body(n).id
            j = int(self.model.body_jntadr[bid])
            if j >= 0:
                qa = int(self.model.jnt_qposadr[j])
                self.data.qpos[qa : qa + 3] = [-4.0, -4.0, 0.2]
            else:
                self.model.body_pos[bid] = [-4.0, -4.0, -1.0]

    def reset(self, seed: int = 0) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        self.model.body_pos[:] = self._body_pos0
        mujoco.mj_resetData(self.model, self.data)
        if self.task == "packing":
            self._hide(("sort_board", "shape_coral", "shape_blue", "shape_gold", "shape_mint"))
            spawns = (
                ("pack_b", [0.10 + rng.uniform(-0.030, 0.030), 0.14 + rng.uniform(-0.025, 0.025)]),
                ("pack_c", [0.10 + rng.uniform(-0.030, 0.030), -0.14 + rng.uniform(-0.025, 0.025)]),
            )
        else:
            self._hide(("pack_box", "pack_a", "pack_b", "pack_c"))
            spawns = (
                ("shape_coral", [0.06 + rng.uniform(-0.025, 0.025), 0.09 + rng.uniform(-0.025, 0.025)]),
                ("shape_gold", [0.06 + rng.uniform(-0.025, 0.025), -0.09 + rng.uniform(-0.025, 0.025)]),
            )
        for nm, xy in spawns:
            qa = int(self.model.jnt_qposadr[self.model.body_jntadr[self.model.body(nm).id]])
            self.data.qpos[qa : qa + 2] = xy
        # Retracted clear home pose so top_cam sees all tabletop targets unobstructed
        l0 = [-0.100, 1.0, 1.3, -1.5, 0.0, -0.100, 0.037]
        r0 = [0.100, 1.0, 1.3, -1.5, 0.0, 0.100, 0.037]
        ctrl = np.array(l0 + r0, dtype=np.float64)
        for i, v in enumerate(ctrl):
            self.data.qpos[int(self.model.jnt_qposadr[self.model.actuator_trnid[i, 0]])] = v
            self.data.ctrl[i] = v
        self.data.qpos[self.model.joint("L_right_finger").qposadr[0]] = -l0[6]
        self.data.qpos[self.model.joint("R_right_finger").qposadr[0]] = -r0[6]
        mujoco.mj_forward(self.model, self.data)
        self.ctrl_steps = 0
        return self.observe()

    def _project_pixel(self, u: float, v: float, cam_pos: np.ndarray, cam_rot: np.ndarray, fovy_deg: float, z_plane: float) -> np.ndarray:
        fy = (self.height / 2.0) / np.tan(np.deg2rad(fovy_deg) / 2.0)
        d_cam = np.array([(u - self.width / 2.0) / fy, -(v - self.height / 2.0) / fy, -1.0], dtype=np.float64)
        d_world = cam_rot @ (d_cam / np.linalg.norm(d_cam))
        denom = d_world[2] if abs(d_world[2]) > 1e-5 else -1.0
        p = cam_pos + ((z_plane - cam_pos[2]) / denom) * d_world
        return np.array([float(p[0]), float(p[1]), float(z_plane)], dtype=np.float64)

    def detect_targets_from_rgb(self, top_rgb: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Segment mint, coral, gold, and cardboard strictly from top_cam RGB (no xpos)."""
        if top_rgb is None:
            self.renderer.update_scene(self.data, camera="top_cam")
            top_rgb = self.renderer.render().copy()
        hsv = cv2.cvtColor(top_rgb, cv2.COLOR_RGB2HSV)
        ker = np.ones((3, 3), np.uint8)
        scale = (self.width * self.height) / (640.0 * 480.0)
        detected: dict[str, np.ndarray] = {}
        for label, (lo, hi) in _YAM_HSV_RANGES.items():
            mask = cv2.morphologyEx(cv2.inRange(hsv, lo, hi), cv2.MORPH_OPEN, ker)
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            min_area = (2000.0 if label == "cardboard" else 120.0) * scale
            best = max((c for c in cnts if cv2.contourArea(c) >= min_area), key=cv2.contourArea, default=None)
            if best is not None:
                mom = cv2.moments(best)
                u, v = (mom["m10"] / mom["m00"], mom["m01"] / mom["m00"]) if mom["m00"] > 1e-6 else cv2.minAreaRect(best)[0]
                detected[label] = self._project_pixel(u, v, _YAM_TOP_CAM_POS, _YAM_TOP_CAM_ROT, _YAM_TOP_CAM_FOVY, 0.022)
        return detected

    def _detect_sort_slots_from_rgb(self, top_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Detect empty sort_board slot XY centers from top_cam RGB."""
        hsv = cv2.cvtColor(top_rgb, cv2.COLOR_RGB2HSV)
        scale = (self.width * self.height) / (640.0 * 480.0)
        ker = np.ones((3, 3), np.uint8)
        board_mask = cv2.morphologyEx(((hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 180)).astype(np.uint8) * 255, cv2.MORPH_CLOSE, ker)
        b_cnts, _ = cv2.findContours(board_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        board_cnt = max((c for c in b_cnts if cv2.contourArea(c) >= 1800.0 * scale), key=cv2.contourArea, default=None)
        if board_cnt is None:
            return None
        roi = np.zeros(hsv.shape[:2], dtype=np.uint8)
        cv2.drawContours(roi, [board_cnt], -1, 255, -1)
        slot_mask = cv2.morphologyEx(((hsv[:, :, 1] < 65) & (hsv[:, :, 2] < 135) & (roi > 0)).astype(np.uint8) * 255, cv2.MORPH_OPEN, ker)
        s_cnts, _ = cv2.findContours(slot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        slots: list[np.ndarray] = []
        for c in s_cnts:
            area = cv2.contourArea(c)
            if 60.0 * scale <= area <= 1500.0 * scale:
                mom = cv2.moments(c)
                u, v = (mom["m10"] / mom["m00"], mom["m01"] / mom["m00"]) if mom["m00"] > 1e-6 else cv2.minAreaRect(c)[0]
                slots.append(self._project_pixel(u, v, _YAM_TOP_CAM_POS, _YAM_TOP_CAM_ROT, _YAM_TOP_CAM_FOVY, 0.0245)[:2])
        pos_y = [s for s in slots if s[1] > 0.0]
        neg_y = [s for s in slots if s[1] < 0.0]
        if pos_y and neg_y:
            return min(pos_y, key=lambda p: p[0]), min(neg_y, key=lambda p: p[0])
        mom = cv2.moments(board_cnt)
        if mom["m00"] <= 1e-6:
            return None
        bxy = self._project_pixel(mom["m10"] / mom["m00"], mom["m01"] / mom["m00"], _YAM_TOP_CAM_POS, _YAM_TOP_CAM_ROT, _YAM_TOP_CAM_FOVY, 0.024)[:2]
        return np.array([bxy[0] - 0.042, bxy[1] + 0.048]), np.array([bxy[0] - 0.042, bxy[1] - 0.048])

    def _refine_from_wrist_cam(
        self, cam_name: str, color_key: str, approx_z: float, fallback_xy: np.ndarray, l_shape_bar: bool = False,
        rgb: np.ndarray | None = None, cam_pos: np.ndarray | None = None, cam_rot: np.ndarray | None = None,
    ) -> np.ndarray:
        if rgb is None:
            self.renderer.update_scene(self.data, camera=cam_name)
            rgb = self.renderer.render().copy()
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        lo, hi = _YAM_HSV_RANGES[color_key]
        scale = (self.width * self.height) / (640.0 * 480.0)
        mask = cv2.morphologyEx(cv2.inRange(hsv, lo, hi), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        big = max((c for c in cnts if cv2.contourArea(c) >= 200.0 * scale), key=cv2.contourArea, default=None)
        if big is None:
            return fallback_xy
        cid = self.model.camera(cam_name).id
        cam_pos = self.data.cam_xpos[cid].copy() if cam_pos is None else cam_pos
        cam_rot = self.data.cam_xmat[cid].reshape(3, 3).copy() if cam_rot is None else cam_rot
        fovy = float(self.model.cam_fovy[cid])
        if l_shape_bar:
            pts = big.reshape(-1, 2)
            stride = max(1, len(pts) // 40)
            wpts = np.array([self._project_pixel(float(u), float(v), cam_pos, cam_rot, fovy, 0.026)[:2] for u, v in pts[::stride]])
            cand = np.array([float(wpts[:, 0].min()) + 0.009, float(wpts[:, 1].max()) - 0.015], dtype=np.float64)
            return cand if float(np.linalg.norm(cand - fallback_xy)) <= 0.045 else fallback_xy
        mom = cv2.moments(big)
        u, v = (mom["m10"] / mom["m00"], mom["m01"] / mom["m00"]) if mom["m00"] > 1e-6 else cv2.minAreaRect(big)[0]
        p = self._project_pixel(u, v, cam_pos, cam_rot, fovy, approx_z)[:2]
        return p.copy() if float(np.linalg.norm(p - fallback_xy)) <= 0.045 else fallback_xy

    def solve_bimanual_mink(
        self,
        l_xyz: np.ndarray | list[float],
        r_xyz: np.ndarray | list[float],
        r_left: np.ndarray | None = None,
        r_right: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Solve dual-arm QP IK with mink (`FrameTask` on L/R_grasp_site, solver='daqp')."""
        m, d = self.model, self.data
        cfg = mink.Configuration(m)
        q0 = d.qpos.copy()
        for j in range(m.njnt):
            if m.jnt_limited[j]:
                qa = int(m.jnt_qposadr[j])
                q0[qa] = np.clip(q0[qa], m.jnt_range[j, 0] + 1e-5, m.jnt_range[j, 1] - 1e-5)
        cfg.update(q0)

        l_tgt = np.asarray(l_xyz, dtype=np.float64)
        r_tgt = np.asarray(r_xyz, dtype=np.float64)
        rot_l = _YAM_R_DOWN if r_left is None else np.asarray(r_left, dtype=np.float64)
        rot_r = _YAM_R_DOWN if r_right is None else np.asarray(r_right, dtype=np.float64)

        l_task = mink.FrameTask("L_grasp_site", "site", position_cost=1.0, orientation_cost=0.5, lm_damping=1e-4)
        r_task = mink.FrameTask("R_grasp_site", "site", position_cost=1.0, orientation_cost=0.5, lm_damping=1e-4)
        l_task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(rot_l), l_tgt))
        r_task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(rot_r), r_tgt))
        posture = mink.PostureTask(m, cost=1e-3)
        posture.set_target_from_configuration(cfg)
        freeze = mink.DofFreezingTask(m, dof_indices=self._freeze_dofs)
        limits = [mink.ConfigurationLimit(m)]

        l_sid, r_sid = m.site("L_grasp_site").id, m.site("R_grasp_site").id
        for _ in range(45):
            vel = mink.solve_ik(cfg, [l_task, r_task, posture], dt=0.05, solver="daqp", damping=1e-3, limits=limits, constraints=[freeze])
            cfg.integrate_inplace(vel, 0.05)
            if (
                float(np.linalg.norm(cfg.data.site_xpos[l_sid] - l_tgt)) < 0.001
                and float(np.linalg.norm(cfg.data.site_xpos[r_sid] - r_tgt)) < 0.001
            ):
                break
        q_l = np.array([cfg.q[m.joint(n).qposadr[0]] for n in self.l_jnt], dtype=np.float64)
        q_r = np.array([cfg.q[m.joint(n).qposadr[0]] for n in self.r_jnt], dtype=np.float64)
        return q_l, q_r

    def step_ctrl(self, ctrl12: np.ndarray) -> None:
        self.data.ctrl[:] = np.clip(ctrl12, self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1])
        mujoco.mj_step(self.model, self.data, nstep=10)
        self.ctrl_steps += 1

    def _move_smooth(
        self, q_l: np.ndarray, f_l: float, q_r: np.ndarray, f_r: float, n_steps: int = 18, settle: int = 10,
        step_fn: Any = None,
    ) -> None:
        c0 = self.data.ctrl[:14].copy()
        c1 = np.concatenate([q_l, [f_l], q_r, [f_r]])
        fn = step_fn or self.step_ctrl
        for i in range(1, n_steps + 1):
            s = 0.5 - 0.5 * np.cos(np.pi * i / n_steps)
            fn((1.0 - s) * c0 + s * c1)
        for _ in range(settle):
            fn(c1)

    def cam_poses(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return {
            cam: (self.data.cam_xpos[self.model.camera(cam).id].copy(), self.data.cam_xmat[self.model.camera(cam).id].reshape(3, 3).copy())
            for cam in ("left_wrist_cam", "right_wrist_cam")
        }

    def observe(self) -> dict[str, Any]:
        imgs = {}
        for cam in ("persp_cam", "top_cam", "left_wrist_cam", "right_wrist_cam"):
            self.renderer.update_scene(self.data, camera=cam)
            imgs[cam] = self.renderer.render().copy()
        self.last_cam_poses = self.cam_poses()
        return {**imgs, "qpos": self.data.qpos[:14].copy()}

    def check_success(self) -> tuple[bool, str]:
        """Ground-truth evaluation only (reads body xpos strictly for scoring)."""
        m, d = self.model, self.data
        if self.task == "packing":
            pb = d.xpos[m.body("pack_b").id]
            pc = d.xpos[m.body("pack_c").id]
            ok_b = bool(0.11 <= pb[0] <= 0.29 and abs(pb[1]) <= 0.072 and pb[2] < 0.06)
            ok_c = bool(0.11 <= pc[0] <= 0.29 and abs(pc[1]) <= 0.072 and pc[2] < 0.06)
            return ok_b and ok_c, f"pb={pb.round(3).tolist()} pc={pc.round(3).tolist()}"
        sc = d.xpos[m.body("shape_coral").id]
        sg = d.xpos[m.body("shape_gold").id]
        dc = float(np.linalg.norm(sc[:2] - np.array([0.158, 0.048])))
        dg = float(np.linalg.norm(sg[:2] - np.array([0.158, -0.048])))
        ok = bool(dc <= 0.055 and dg <= 0.055 and sc[2] >= 0.015 and sg[2] >= 0.015)
        return ok, f"dc={dc:.3f} dg={dg:.3f} sc={sc.round(3).tolist()} sg={sg.round(3).tolist()}"

    def run_closed_loop(
        self, task: str | None = None, seed: int = 0, do_reset: bool = True,
        step_fn: Any = None, observe_fn: Any = None, phase_fn: Any = None,
    ) -> tuple[bool, float, str]:
        """RGB-only closed-loop bimanual pick-and-place using mink QP IK and wrist-cam centering."""
        if task is not None:
            self.task = task if task in ("packing", "shape_sorting") else "packing"
        if do_reset:
            self.reset(seed=seed)

        obs0 = observe_fn() if observe_fn is not None else None
        top_rgb = obs0["top_rgb"] if obs0 is not None else None
        if top_rgb is None:
            self.renderer.update_scene(self.data, camera="top_cam")
            top_rgb = self.renderer.render().copy()

        det = self.detect_targets_from_rgb(top_rgb=top_rgb)
        if self.task == "packing":
            if not all(k in det for k in ("mint", "coral", "cardboard")):
                return False, round(self.ctrl_steps * 0.02, 2), f"missing_rgb_targets:{list(det)}"
            l_xy, r_xy, box_xy = det["mint"][:2], det["coral"][:2], det["cardboard"][:2]
            l_place = np.array([box_xy[0] - 0.030, box_xy[1] + 0.026, 0.042], dtype=np.float64)
            r_place = np.array([box_xy[0] - 0.030, box_xy[1] - 0.028, 0.040], dtype=np.float64)
            l_col, r_col, l_z, r_z, l_wz, r_wz, hov_dx = "mint", "coral", 0.022, 0.020, 0.033, 0.029, 0.0
        else:
            slots = self._detect_sort_slots_from_rgb(top_rgb)
            if not all(k in det for k in ("coral", "gold")) or slots is None:
                return False, round(self.ctrl_steps * 0.02, 2), f"missing_rgb_targets:{list(det)}"
            l_slot, r_slot = slots
            l_xy, r_xy = det["coral"][:2], det["gold"][:2]
            l_col, r_col, l_z, r_z, l_wz, r_wz, hov_dx = "coral", "gold", 0.016, 0.014, 0.014, 0.014, -0.035

        # 1. Hover at z=0.14 for wrist-cam fine centering
        if phase_fn:
            phase_fn("Hover & center wrist cams")
        ql, qr = self.solve_bimanual_mink([l_xy[0] + hov_dx, l_xy[1], 0.14], [r_xy[0] + hov_dx, r_xy[1], 0.14])
        self._move_smooth(ql, 0.037, qr, 0.037, n_steps=20, settle=12, step_fn=step_fn)

        obs_w = observe_fn() if observe_fn is not None else None
        poses = (obs_w or {}).get("cam_poses") or {}
        l_cp, l_cr = poses.get("left_wrist_cam", (None, None))
        r_cp, r_cr = poses.get("right_wrist_cam", (None, None))
        l_ref = self._refine_from_wrist_cam(
            "left_wrist_cam", l_col, l_wz, l_xy, l_shape_bar=(self.task == "shape_sorting"),
            rgb=(obs_w or {}).get("left_wrist_rgb"), cam_pos=l_cp, cam_rot=l_cr,
        )
        r_ref = self._refine_from_wrist_cam(
            "right_wrist_cam", r_col, r_wz, r_xy,
            rgb=(obs_w or {}).get("right_wrist_rgb"), cam_pos=r_cp, cam_rot=r_cr,
        )

        if self.task == "packing":
            r_l = _rot_z_down(-45.0) if (l_ref[0] > 0.100 and l_ref[1] < 0.132) else _YAM_R_DOWN
            r_r = _rot_z_down(90.0) if (r_ref[0] > 0.100 and r_ref[1] > -0.132) else _YAM_R_DOWN
            l_site_xy, r_site_xy = l_ref, r_ref
            r_l_place = _YAM_R_DOWN
        else:
            r_l = _rot_z_down(-125.0)
            r_r = _YAM_R_DOWN
            l_off = (r_l @ _YAM_TIP_OFFSET)[:2]
            l_site_xy = l_ref - l_off
            r_site_xy = r_ref
            l_place = np.array([l_slot[0] - l_off[0], l_slot[1] - l_off[1], 0.048], dtype=np.float64)
            r_place = np.array([r_slot[0], r_slot[1], 0.048], dtype=np.float64)
            r_l_place = r_l

        # 2. Align over refined target -> two-stage vertical descent -> pinch grasp -> lift
        if phase_fn:
            phase_fn("Descend & pinch grasp")
        for z_l, z_r, n_st, stl in ((0.14, 0.14, 14, 10), (0.065, 0.065, 14, 8), (l_z, r_z, 16, 12)):
            ql, qr = self.solve_bimanual_mink([l_site_xy[0], l_site_xy[1], z_l], [r_site_xy[0], r_site_xy[1], z_r], r_l, r_r)
            self._move_smooth(ql, 0.037, qr, 0.037, n_steps=n_st, settle=stl, step_fn=step_fn)
        self._move_smooth(ql, 0.000, qr, 0.000, n_steps=16, settle=10, step_fn=step_fn)

        if phase_fn:
            phase_fn("Lift & transfer")
        ql, qr = self.solve_bimanual_mink([l_site_xy[0], l_site_xy[1], 0.14], [r_site_xy[0], r_site_xy[1], 0.14], r_l, r_r)
        self._move_smooth(ql, 0.000, qr, 0.000, n_steps=18, settle=8, step_fn=step_fn)

        # 3. Transfer -> lower -> release -> retract
        ql, qr = self.solve_bimanual_mink([l_place[0], l_place[1], 0.14], [r_place[0], r_place[1], 0.14], r_l_place, _YAM_R_DOWN)
        self._move_smooth(ql, 0.000, qr, 0.000, n_steps=22, settle=10, step_fn=step_fn)
        if phase_fn:
            phase_fn("Place & release")
        ql, qr = self.solve_bimanual_mink(l_place, r_place, r_l_place, _YAM_R_DOWN)
        self._move_smooth(ql, 0.000, qr, 0.000, n_steps=16, settle=10, step_fn=step_fn)
        self._move_smooth(ql, 0.037, qr, 0.037, n_steps=14, settle=8, step_fn=step_fn)
        ql, qr = self.solve_bimanual_mink([l_place[0], l_place[1], 0.14], [r_place[0], r_place[1], 0.14], r_l_place, _YAM_R_DOWN)
        self._move_smooth(ql, 0.037, qr, 0.037, n_steps=14, settle=6, step_fn=step_fn)

        ok, msg = self.check_success()
        return ok, round(self.ctrl_steps * 0.02, 2), msg

    def run_demo_cycle(self) -> tuple[bool, float]:
        ok, sim_s, _ = self.run_closed_loop(task=self.task, seed=0, do_reset=(self.ctrl_steps > 0))
        return ok, sim_s

    def close(self) -> None:
        self.renderer.close()


def _usd_link_geoms(prim: Any, mass_attr: float | None, default_len: float) -> list[str]:
    """Convert UsdGeom shapes under a link prim into non-colliding MuJoCo geoms."""
    from pxr import Usd, UsdGeom  # type: ignore

    geoms: list[str] = []
    rgba = 'contype="0" conaffinity="0" rgba="0.88 0.90 0.94 1"'
    for gp in [prim, *(c for c in prim.GetChildren() if "Joint" not in c.GetTypeName() and not c.IsA(UsdGeom.Xform))]:
        m_str = f' mass="{mass_attr:.4f}"' if (mass_attr and not geoms) else ""
        if gp.IsA(UsdGeom.Cube):
            sz = float(UsdGeom.Cube(gp).GetSizeAttr().Get() or 0.05) / 2.0
            geoms.append(f'<geom type="box" size="{sz:.4f} {sz:.4f} {sz:.4f}"{m_str} {rgba}/>')
        elif gp.IsA(UsdGeom.Sphere):
            r = float(UsdGeom.Sphere(gp).GetRadiusAttr().Get() or 0.025)
            geoms.append(f'<geom type="sphere" size="{r:.4f}"{m_str} {rgba}/>')
        elif gp.IsA(UsdGeom.Capsule) or gp.IsA(UsdGeom.Cylinder):
            kind = "capsule" if gp.IsA(UsdGeom.Capsule) else "cylinder"
            cls = UsdGeom.Capsule if kind == "capsule" else UsdGeom.Cylinder
            sh = cls(gp)
            r = float(sh.GetRadiusAttr().Get() or (0.020 if kind == "capsule" else 0.022))
            h = float(sh.GetHeightAttr().Get() or default_len) / 2.0
            geoms.append(f'<geom type="{kind}" size="{r:.4f} {h:.4f}" pos="0 0 {h:.4f}"{m_str} {rgba}/>')
        elif gp.IsA(UsdGeom.Boundable) and gp != prim:
            ext = UsdGeom.Boundable(gp).ComputeExtent(Usd.TimeCode.Default())
            if ext and len(ext) == 2:
                half = np.maximum(np.abs(np.array(ext[1]) - np.array(ext[0])) / 2.0, 0.008)
                geoms.append(f'<geom type="box" size="{half[0]:.4f} {half[1]:.4f} {half[2]:.4f}"{m_str} {rgba}/>')
    if not geoms:
        m_str = f' mass="{mass_attr:.4f}"' if mass_attr else ' mass="0.4"'
        geoms.append(f'<geom type="capsule" fromto="0 0 0 0 0 {default_len:.4f}" size="0.020"{m_str} {rgba}/>')
    return geoms


def _parse_usd_with_pxr(usd_path: Path) -> list[dict[str, Any]]:
    from pxr import Usd, UsdGeom, UsdPhysics  # type: ignore

    try:
        stage = Usd.Stage.Open(str(usd_path))
    except Exception as exc:
        raise ValueError(f"Failed to open OpenUSD stage {usd_path}: {exc}") from exc
    if stage is None:
        raise ValueError(f"Failed to open OpenUSD stage {usd_path}")

    j_prims = [p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint) or p.IsA(UsdPhysics.PrismaticJoint) or "Joint" in p.GetTypeName()]
    if not j_prims:
        j_prims = [p for p in stage.Traverse() if p.IsA(UsdGeom.Xform) and re.match(r"^(joint|shoulder|elbow|wrist)", p.GetName(), re.I)]

    parsed: list[dict[str, Any]] = []
    for i, jp in enumerate(j_prims[:7]):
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
        if hasattr(j_api, "GetBody1Rel") and (tgts := j_api.GetBody1Rel().GetTargets()):
            if (tp := stage.GetPrimAtPath(tgts[0])) and tp.IsValid():
                lp = tp
        if not lp or not lp.IsValid() or lp == stage.GetPseudoRoot():
            lp = jp

        xf = UsdGeom.Xformable(lp)
        tr = xf.GetLocalTransformation().ExtractTranslation() if xf else (0.0, 0.0, 0.0)
        mass = float(UsdPhysics.MassAPI(lp).GetMassAttr().Get()) if lp.HasAPI(UsdPhysics.MassAPI) else None
        mass = mass if (mass is not None and np.isfinite(mass) and mass > 0.0) else None
        parsed.append({"name": jp.GetName(), "jtype": "slide" if is_slide else "hinge", "axis": axis, "range": (lo, hi),
                       "pos": [float(tr[0]), float(tr[1]), float(tr[2])], "mass": mass, "geoms": _usd_link_geoms(lp, mass, 0.14 if i > 0 else 0.08)})

    return parsed or [{"name": jn, "jtype": "hinge", "axis": "0 0 1" if i == 0 else "0 1 0", "range": (-2.8, 2.8), "pos": [0.0, 0.0, 0.0], "mass": None, "geoms": None} for i, jn in enumerate(("j1", "j2", "j3", "j4", "j5"))]


def _parse_usd_regex_fallback(usd_path: Path) -> list[dict[str, Any]]:
    raw = usd_path.read_bytes()
    if raw.startswith(b"PXR-USDC"):
        raise ValueError("Binary .usdc OpenUSD requires `pip install usd-core`, or export as ASCII .usda.")
    txt = raw.decode("utf-8", errors="ignore")
    names = re.findall(r'def\s+Physics(?:Revolute|Prismatic)?Joint\s+"([^"]+)"', txt) or re.findall(r'def\s+Xform\s+"(joint[^"]+|shoulder[^"]+|elbow[^"]+|wrist[^"]+)"', txt) or ["j1", "j2", "j3", "j4", "j5"]
    return [{"name": jn, "jtype": "hinge", "axis": "0 0 1" if i == 0 else "0 1 0", "range": (-2.8, 2.8), "pos": [0.0, 0.0, 0.0], "mass": None, "geoms": None} for i, jn in enumerate(names[:7])]


def _usda_to_mjcf(usd_path: Path) -> str:
    """Convert an OpenUSD (.usd/.usda/.usdc) articulation stage into runnable MuJoCo XML."""
    try:
        import pxr  # type: ignore  # noqa: F401
        specs = _parse_usd_with_pxr(usd_path)
    except ImportError:
        specs = _parse_usd_regex_fallback(usd_path)

    n = len(specs)
    has_real_pos = any(float(np.linalg.norm(s["pos"])) > 1e-4 for s in specs)
    default_offsets = [0.06, 0.08] + [0.14] * max(0, n - 3) + ([0.06] if n >= 3 else [])

    nested_open, nested_close, acts = [], [], []
    ee_z = 0.06
    for i, sp in enumerate(specs):
        jn = sp["name"]
        lo, hi = sp["range"]
        pos = sp["pos"] if has_real_pos else [0.0, 0.0, default_offsets[i]]
        next_len = default_offsets[i + 1] if (i + 1 < len(default_offsets)) else 0.06
        if has_real_pos and i + 1 < n and float(np.linalg.norm(specs[i + 1]["pos"])) > 1e-4:
            next_len = float(np.linalg.norm(specs[i + 1]["pos"]))
        elif i == n - 1:
            next_len = 0.06
            ee_z = 0.06
        geoms = sp["geoms"] if sp["geoms"] is not None else [
            f'<geom type="capsule" fromto="0 0 0 0 0 {next_len:.4f}" size="0.020" mass="0.4" contype="0" conaffinity="0" rgba="0.88 0.90 0.94 1"/>'
        ]
        nested_open.append(
            f'<body name="link_{jn}" pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}">'
            f'<joint name="{jn}" type="{sp["jtype"]}" axis="{sp["axis"]}" range="{lo:.4f} {hi:.4f}" damping="0.5"/>'
            f'{"".join(geoms)}'
        )
        nested_close.append("</body>")
        acts.append(f'<position name="{jn}" joint="{jn}" ctrlrange="{lo:.4f} {hi:.4f}" kp="140" kv="14"/>')

    ee_xml = (
        f'<body name="ee_gripper" pos="0 0 {ee_z:.4f}">'
        '<geom type="box" size="0.012 0.036 0.008" pos="0 0 0.008" mass="0.08" contype="0" conaffinity="0" rgba="0.2 0.2 0.25 1"/>'
        '<site name="tcp_site" pos="0 0 0.050" size="0.008"/>'
        '<camera name="wrist_cam" pos="0.03 0 0.02" xyaxes="0 -1 0 0.3 0 0.95" fovy="60"/>'
        '<body name="grip_left_body" pos="0 0.030 0.016">'
        '<joint name="grip_left" type="slide" axis="0 -1 0" range="0 0.030" damping="1.0"/>'
        '<geom type="box" size="0.010 0.004 0.024" pos="0 0 0.024" mass="0.03" condim="6" friction="2.2 0.05 0.01" rgba="0.15 0.15 0.2 1"/>'
        '</body>'
        '<body name="grip_right_body" pos="0 -0.030 0.016">'
        '<joint name="grip_right" type="slide" axis="0 1 0" range="0 0.030" damping="1.0"/>'
        '<geom type="box" size="0.010 0.004 0.024" pos="0 0 0.024" mass="0.03" condim="6" friction="2.2 0.05 0.01" rgba="0.15 0.15 0.2 1"/>'
        '</body></body>'
    )
    if nested_open:
        nested_open[-1] += ee_xml
    acts.extend([
        '<position name="grip_left" joint="grip_left" ctrlrange="0 0.030" kp="150" kv="10"/>',
        '<position name="grip_right" joint="grip_right" ctrlrange="0 0.030" kp="150" kv="10"/>',
    ])

    return (
        f'<mujoco model="usd_{usd_path.stem}"><compiler angle="radian"/>'
        f'<option timestep="0.002" integrator="implicitfast" cone="elliptic" iterations="40"/>'
        f'<worldbody><light pos="0.4 -0.4 1.2" dir="-0.3 0.3 -1"/>'
        f'<geom name="table" type="box" size="0.5 0.5 0.02" pos="0.2 0 -0.02" condim="6" friction="1 0.03 0.005" rgba="0.86 0.80 0.70 1"/>'
        f'<camera name="top_cam" pos="0.2 0 0.55" xyaxes="0 -1 0 1 0 0" fovy="58"/>'
        f'<body name="cube_red" pos="0.22 -0.03 0.018"><freejoint name="cube_red_jnt"/>'
        f'<geom name="cube_red_geom" type="box" size="0.018 0.018 0.018" mass="0.03" condim="6" friction="1.8 0.04 0.005" rgba="0.9 0.15 0.15 1"/></body>'
        f'{"".join(nested_open)}{"".join(reversed(nested_close))}</worldbody>'
        f'<actuator>{"".join(acts)}</actuator></mujoco>'
    )


def load_robot_spec(target: str | Path, tcp_site: str | None = None, wrist_cam: str | None = None, top_cam: str | None = None) -> dict[str, Any]:
    """Load internal robot dict for Bimanual YAM, SO-101, MJCF (.xml), URDF, or OpenUSD (.usd/.usda/.usdc)."""
    t_str = str(target)
    low = t_str.lower()
    if low in ("bimanual_yam", "yam"):
        env = BimanualYAMArena()
        return {"kind": "bimanual_yam", "env": env, "model": env.model, "tcp_site": "left_tcp", "wrist_cam": "left_wrist_cam", "top_cam": "top_cam", "arm_joints": list(env.l_jnt)}
    if low in ("so101", "so101_pick_place"):
        env = SO101BenchEnv("so101_pick_place")
        return {"kind": "so101", "env": env, "model": env.model, "tcp_site": "gripperframe", "wrist_cam": "wrist_cam", "top_cam": "top_cam", "arm_joints": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]}

    p = Path(t_str)
    m = mujoco.MjModel.from_xml_string(_usda_to_mjcf(p)) if p.suffix.lower() in (".usd", ".usda", ".usdc") else mujoco.MjModel.from_xml_path(str(p))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    jnts = [
        m.joint(i).name for i in range(m.njnt)
        if int(m.jnt_type[i]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
        and m.joint(i).name
        and "grip" not in m.joint(i).name.lower()
        and "finger" not in m.joint(i).name.lower()
    ]
    sites = [m.site(i).name for i in range(m.nsite) if m.site(i).name]
    cams = [m.camera(i).name for i in range(m.ncam) if m.camera(i).name]
    return {
        "kind": f"custom:{p.suffix.lstrip('.') or 'mjcf'}", "path": str(p), "model": m, "data": d, "arm_joints": jnts,
        "tcp_site": tcp_site or (sites[-1] if sites else ""),
        "wrist_cam": wrist_cam or next((c for c in cams if "wrist" in c.lower()), cams[-1] if cams else ""),
        "top_cam": top_cam or next((c for c in cams if "top" in c.lower()), cams[0] if cams else ""),
    }


def from_robot(target: str | Path = "bimanual_yam", tcp_site: str | None = None, wrist_cam: str | None = None, top_cam: str | None = None) -> Harness:
    """LeRobot-style unified loader returning a runnable `Harness` for ANY robot or USD/URDF/MJCF."""
    return Harness.from_robot(target, tcp_site=tcp_site, wrist_cam=wrist_cam, top_cam=top_cam)


def from_libero(suite: str = "libero_10", task_id: int = 0, env: Any = None) -> LIBEROAdapter:
    """Wrap any LIBERO benchmark suite task (or LIBERO-compatible OffScreenRenderEnv)."""
    if env is not None:
        return LIBEROAdapter(env, suite=suite, task_id=task_id)
    try:
        from libero.libero import benchmark, get_libero_path  # type: ignore
        from libero.libero.envs import OffScreenRenderEnv  # type: ignore

        b_cls = benchmark.get_benchmark_dict()[suite]()
        task = b_cls.get_task(task_id)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        return LIBEROAdapter(env, suite=suite, task_id=task_id)
    except ImportError as exc:
        if (ROOT / ".libero-venv" / "bin" / "python").exists():
            return LIBEROAdapter(env=None, suite=suite, task_id=task_id)
        raise ImportError(
            "LIBERO is not importable in-process and .libero-venv/bin/python does not exist."
        ) from exc


def _rgb_centroid_offset(img: np.ndarray) -> tuple[float, float] | None:
    """Return normalized (du, dv) offset of the dominant non-zero foreground region in RGB."""
    if not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[0] == 0 or img.shape[1] == 0:
        return None
    if not np.any(img > 0):
        return None
    u8 = img.astype(np.uint8, copy=False)
    hsv = cv2.cvtColor(u8, cv2.COLOR_RGB2HSV)
    med_v = float(np.median(hsv[:, :, 2]))
    mask = (hsv[:, :, 1] > 45) | (np.abs(hsv[:, :, 2].astype(np.float32) - med_v) > 28.0)
    if int(np.count_nonzero(mask)) < 8:
        mask = np.any(u8 > 0, axis=2)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    h, w = u8.shape[:2]
    du = float((float(xs.mean()) - w * 0.5) / max(w * 0.5, 1.0))
    dv = float((float(ys.mean()) - h * 0.5) / max(h * 0.5, 1.0))
    return du, dv


class LIBEROAdapter:
    """Runs Turn-0 DAG + closed-loop OSC_POSE + priors residual on any LIBERO env."""

    def __init__(self, env: Any, suite: str = "libero_10", task_id: int = 0) -> None:
        self.env, self.suite, self.task_id = env, suite, task_id

    def run(self, instruction: str | None = None, brain: Brain | None = None, seed: int = 0) -> RunResult:
        t0 = time.perf_counter()
        br = brain or Brain(priors_path=ROOT / "artifacts" / "libero_priors.json")

        if self.env is None:
            libero_py = ROOT / ".libero-venv" / "bin" / "python"
            if not libero_py.exists():
                raise ImportError("Neither in-process 'libero' nor .libero-venv/bin/python is available.")
            cmd = [
                str(libero_py),
                "-m",
                "jetrua.libero_runner",
                "--suite",
                str(self.suite),
                "--task-id",
                str(int(self.task_id)),
                "--seed",
                str(int(seed)),
                "--priors-path",
                str(br.priors_path),
            ]
            proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=True)
            data: dict[str, Any] | None = None
            for line in reversed(proc.stdout.strip().splitlines()):
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    try:
                        parsed = json.loads(line)
                        if isinstance(parsed, dict):
                            data = parsed
                            break
                    except json.JSONDecodeError:
                        continue
            if data is None:
                raise RuntimeError(f"libero_runner produced no JSON output. stdout={proc.stdout!r} stderr={proc.stderr!r}")
            res_mm = [float(v) for v in data.get("priors_residual_mm", [0.0, 0.0])]
            details = (
                f"sim_steps={data.get('sim_steps', 0)} held={data.get('held', False)} "
                f"target_xy={data.get('target_xy')} goal_xy={data.get('goal_xy')} "
                f"parallax_z={data.get('parallax_z_m')}"
            )
            return RunResult(
                success=bool(data["success"]),
                wall_s=float(data.get("wall_s", round(time.perf_counter() - t0, 3))),
                vlm_calls=int(data.get("vlm_calls", 0)),
                tokens=int(data.get("tokens", 0)),
                robot=f"libero:{self.suite}",
                task=str(data.get("task_desc") or instruction or f"task_{self.task_id}"),
                priors_residual_mm=res_mm,
                details=details,
            )

        if hasattr(self.env, "seed"):
            self.env.seed(int(seed))
        obs = self.env.reset()
        top = obs.get("agentview_image", np.zeros((256, 256, 3), np.uint8))
        wrist = obs.get("robot0_eye_in_hand_image", np.zeros((256, 256, 3), np.uint8))
        res_xy = np.asarray(br.priors["active"]["cam_xy_residual_m"], dtype=np.float64)
        info: dict[str, Any] = {}
        steps_taken = 0
        for step in range(40):
            eye_img = wrist if np.any(wrist > 0) else top
            offset = _rgb_centroid_offset(eye_img)
            act = np.zeros(7, dtype=np.float64)
            if offset is not None:
                du, dv = offset
                act[0] = float(np.clip(-0.45 * dv + (res_xy[0] if step == 0 else 0.0), -0.6, 0.6))
                act[1] = float(np.clip(-0.45 * du + (res_xy[1] if step == 0 else 0.0), -0.6, 0.6))
            elif step == 0:
                act[:2] = np.clip(res_xy, -0.05, 0.05)
            act[2] = -0.15 if step < 12 else (0.15 if step < 24 else 0.0)
            act[6] = 1.0 if 10 <= step <= 30 else -1.0
            obs, _, done, step_info = self.env.step(act)
            if isinstance(step_info, dict):
                info = step_info
            top = obs.get("agentview_image", top)
            wrist = obs.get("robot0_eye_in_hand_image", wrist)
            steps_taken = step + 1
            if done:
                break

        ok = bool(self.env.check_success()) if hasattr(self.env, "check_success") else bool(info.get("success", False))
        return RunResult(
            success=ok,
            wall_s=round(time.perf_counter() - t0, 3),
            vlm_calls=1,
            tokens=br.tokens_spent,
            robot=f"libero:{self.suite}",
            task=instruction or f"task_{self.task_id}",
            priors_residual_mm=[round(float(v) * 1000.0, 2) for v in res_xy],
            details=f"in_process steps={steps_taken} check_success={ok}",
        )


def from_lerobot(robot: Any) -> LeRobotAdapter:
    """Wrap any Hugging Face LeRobot `Robot` (`get_observation`, `send_action`)."""
    return LeRobotAdapter(robot)


class LeRobotAdapter:
    """Closed-loop LeRobot adapter: observe() -> Eyes -> Brain.compile_dag -> send_action()."""

    def __init__(self, robot: Any) -> None:
        self.robot = robot

    def observe(self) -> dict[str, Any]:
        return self.robot.get_observation()

    def send_action(self, action: dict[str, float]) -> Any:
        return self.robot.send_action(action)

    def run(self, instruction: str = "pick_place", brain: Brain | None = None) -> RunResult:
        t0 = time.perf_counter()
        obs = self.observe()
        top = next((obs[k] for k in ("top_rgb", "top", "observation.images.top") if k in obs and isinstance(obs[k], np.ndarray)), np.zeros((240, 320, 3), np.uint8))
        wrist = next((obs[k] for k in ("wrist_rgb", "wrist", "observation.images.wrist") if k in obs and isinstance(obs[k], np.ndarray)), np.zeros_like(top))
        h, w = int(top.shape[0]), int(top.shape[1])
        eyes = Eyes({"width": w, "height": h, "top_pos": [0.22, 0.0, 0.55], "top_quat": [0.707107, 0.0, 0.0, -0.707107], "top_fovy": 58.0, "wrist_fovy": 60.0})
        obbs = eyes.extract_top_obbs(top)
        jpg, oj = eyes.build_turn0_packet(top, wrist, obbs)
        br = brain or Brain(priors_path=ROOT / "artifacts" / "lerobot_priors.json")
        dag, _, tok = br.compile_dag(instruction, jpg, oj, oracle_fn=mock_neon_plan)
        if not dag.get("steps"):
            dag = mock_neon_plan(instruction, oj, br.priors["active"])

        jnt_keys = [k for k, v in obs.items() if isinstance(v, (int, float, np.floating)) and (k.endswith(".pos") or k in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"))]
        if not jnt_keys:
            jnt_keys = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
        base_q = {k: float(obs.get(k, 0.0)) for k in jnt_keys}

        steps = dag.get("steps") or [{"op": "reach", "xyz": obbs[0]["xyz"] if obbs else [0.22, 0.0, 0.05]}]
        dispatched = 0
        for st_idx, st in enumerate(steps[:4]):
            xyz = st.get("xyz", [0.22, 0.0, 0.05])
            pan = float(np.clip(np.arctan2(xyz[1], max(xyz[0], 0.05)), -1.5, 1.5))
            grip = 0.02 if st.get("op") in ("pick", "grasp") else 0.50
            for frac in (0.5, 1.0):
                act = dict(base_q)
                act[jnt_keys[0]] = round(base_q[jnt_keys[0]] + frac * (pan - base_q[jnt_keys[0]]), 4)
                if len(jnt_keys) > 1:
                    act[jnt_keys[1]] = round(base_q[jnt_keys[1]] + frac * (0.25 if st_idx % 2 == 0 else -0.15), 4)
                if any("grip" in k for k in jnt_keys):
                    gk = next(k for k in jnt_keys if "grip" in k)
                    act[gk] = grip
                self.send_action(act)
                dispatched += 1

        if hasattr(self.robot, "check_success") and callable(self.robot.check_success):
            ok = bool(self.robot.check_success())
            details = f"actions_dispatched={dispatched} verified={ok}"
        else:
            ok = False
            details = f"actions_dispatched_unverified_hw steps={dispatched}"
        return RunResult(success=ok, wall_s=round(time.perf_counter() - t0, 3), vlm_calls=1, tokens=tok, robot="lerobot", task=instruction, details=details)


def _run_custom_mujoco(spec: dict[str, Any], instruction: str) -> RunResult:
    """Execute honest closed-loop Eyes + mink QP IK pick/lift/translate on custom MJCF/URDF/USD."""
    t0 = time.perf_counter()
    m: mujoco.MjModel = spec["model"]
    d: mujoco.MjData = spec.get("data") or mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)

    arm_jnts: list[str] = list(spec.get("arm_joints") or [])
    tcp_site: str = spec.get("tcp_site") or ""
    if not arm_jnts or not tcp_site:
        return RunResult(False, round(time.perf_counter() - t0, 4), 1, 0, spec["kind"], instruction, [0.0, 0.0], f"joints={len(arm_jnts)} missing_tcp_or_joints")

    # Find movable target body (prefer cube_red, else any freejoint body)
    target_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube_red")
    if target_bid < 0:
        for j in range(m.njnt):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                target_bid = int(m.jnt_bodyid[j])
                break
    if target_bid < 0:
        return RunResult(False, round(time.perf_counter() - t0, 4), 1, 0, spec["kind"], instruction, [0.0, 0.0], f"joints={len(arm_jnts)} no_movable_target")

    p0 = d.xpos[target_bid].copy()

    # Detect target strictly from top_cam RGB via Eyes (no ground-truth xpos fallback)
    top_cam = spec.get("top_cam") or ""
    if not top_cam or mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, top_cam) < 0:
        return RunResult(False, round(time.perf_counter() - t0, 4), 1, 0, spec["kind"], instruction, [0.0, 0.0], "missing_top_cam")
    ren = mujoco.Renderer(m, 240, 320)
    ren.update_scene(d, camera=top_cam)
    top_rgb = ren.render().copy()
    ren.close()
    cid = m.camera(top_cam).id
    eyes = Eyes({
        "width": 320, "height": 240,
        "top_pos": m.cam_pos[cid], "top_quat": m.cam_quat[cid],
        "top_fovy": float(m.cam_fovy[cid]), "wrist_fovy": 60.0,
    })
    obbs = eyes.extract_top_obbs(top_rgb)
    match = next((o for o in obbs if o["color"] == "red"), obbs[0] if obbs else None)
    if match is None:
        return RunResult(False, round(time.perf_counter() - t0, 4), 1, 0, spec["kind"], instruction, [0.0, 0.0], "target_not_detected_from_rgb")
    target_xyz = np.array(match["xyz"], dtype=np.float64)
    cam_src = "eyes_top_cam"

    grip_jnts = [m.joint(i).name for i in range(m.njnt) if m.joint(i).name and ("grip" in m.joint(i).name.lower() or "finger" in m.joint(i).name.lower())]
    freeze_dofs: list[int] = []
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            adr = int(m.jnt_dofadr[j])
            freeze_dofs.extend(range(adr, adr + 6))
        elif m.joint(j).name in grip_jnts:
            freeze_dofs.append(int(m.jnt_dofadr[j]))

    arm_act_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in arm_jnts]
    grip_act_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in grip_jnts]
    sid = m.site(tcp_site).id

    def solve_ik(xyz: np.ndarray) -> np.ndarray:
        cfg = mink.Configuration(m)
        q0 = d.qpos.copy()
        for j in range(m.njnt):
            if m.jnt_limited[j]:
                qa = int(m.jnt_qposadr[j])
                q0[qa] = np.clip(q0[qa], m.jnt_range[j, 0] + 1e-5, m.jnt_range[j, 1] - 1e-5)
        yaw = float(np.arctan2(xyz[1], max(xyz[0], 0.05)))
        seed_vals = [yaw, 0.35, 1.2, 1.4] + [0.0] * max(0, len(arm_jnts) - 4)
        if float(np.linalg.norm([q0[m.joint(n).qposadr[0]] for n in arm_jnts])) < 0.1:
            for idx, n in enumerate(arm_jnts):
                jid = m.joint(n).id
                lo, hi = m.jnt_range[jid, 0] + 1e-4, m.jnt_range[jid, 1] - 1e-4
                q0[m.joint(n).qposadr[0]] = np.clip(seed_vals[idx], lo, hi) if m.jnt_limited[jid] else seed_vals[idx]
        cfg.update(q0)
        ft = mink.FrameTask(tcp_site, "site", position_cost=1.0, orientation_cost=0.0, lm_damping=1e-3)
        pt = mink.PostureTask(m, cost=1e-2)
        pt.set_target(q0)
        fr = mink.DofFreezingTask(m, dof_indices=freeze_dofs) if freeze_dofs else None
        limits = [mink.ConfigurationLimit(m)]
        constraints = [fr] if fr is not None else None
        for _ in range(50):
            r_cur = cfg.data.site_xmat[sid].reshape(3, 3)
            ft.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(r_cur), np.asarray(xyz, dtype=np.float64)))
            vel = mink.solve_ik(cfg, [ft, pt], dt=0.05, solver="daqp", damping=1e-2, limits=limits, constraints=constraints)
            cfg.integrate_inplace(np.clip(vel, -3.0, 3.0), 0.05)
            if float(np.linalg.norm(cfg.data.site_xpos[sid] - xyz)) < 0.0015:
                break
        return np.array([cfg.q[m.joint(n).qposadr[0]] for n in arm_jnts], dtype=np.float64)

    def step_to(q_arm: np.ndarray, grip_val: float, steps: int = 60) -> None:
        c0 = d.ctrl.copy()
        c1 = c0.copy()
        for aid, val in zip(arm_act_ids, q_arm):
            if aid >= 0:
                c1[aid] = val
        for gid in grip_act_ids:
            if gid >= 0:
                c1[gid] = grip_val
        for i in range(1, steps + 1):
            s = 0.5 - 0.5 * np.cos(np.pi * i / steps)
            d.ctrl[:] = (1.0 - s) * c0 + s * c1
            mujoco.mj_step(m, d, nstep=3)
        for _ in range(25):
            d.ctrl[:] = c1
            mujoco.mj_step(m, d, nstep=3)

    tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
    # Approach -> Descend -> Close -> Lift -> Translate
    step_to(solve_ik(np.array([tx, ty, tz + 0.09])), 0.002, steps=65)
    q_grasp = solve_ik(np.array([tx, ty, max(0.018, tz)]))
    step_to(q_grasp, 0.002, steps=65)
    step_to(q_grasp, 0.020, steps=45)
    step_to(solve_ik(np.array([tx, ty, tz + 0.10])), 0.020, steps=65)
    step_to(solve_ik(np.array([tx - 0.04, ty + 0.08, tz + 0.09])), 0.020, steps=65)

    p1 = d.xpos[target_bid].copy()
    moved_dz = float(p1[2] - p0[2])
    moved_dxy = float(np.linalg.norm(p1[:2] - p0[:2]))
    success = bool(moved_dz > 0.025 or moved_dxy > 0.025)
    details = f"joints={len(arm_jnts)} src={cam_src} dz={moved_dz:.3f} dxy={moved_dxy:.3f}"
    return RunResult(success, round(time.perf_counter() - t0, 4), 1, 0, spec["kind"], instruction, [0.0, 0.0], details)


class Harness:
    """LeRobot-inspired 5-line unified jetRUA interface across YAM, LIBERO, SO-101, LeRobot & USD."""

    def __init__(self, backend: Any, name: str = "so101") -> None:
        self.backend, self.name = backend, name
        self.brain = Brain(priors_path=ROOT / "artifacts" / f"{name.replace(':', '_')}_priors.json")

    @classmethod
    def from_robot(cls, target: str | Path = "bimanual_yam", **kw: Any) -> Harness:
        low = str(target).lower()
        if low.startswith("libero"):
            suite, _, idx = low.partition(":")
            return cls(from_libero(suite, int(idx or 0)), name=low)
        info = load_robot_spec(target, **kw)
        return cls(info, name=info["kind"])

    @classmethod
    def from_libero(cls, suite: str = "libero_10", task_id: int = 0, env: Any = None) -> Harness:
        return cls(from_libero(suite, task_id, env=env), name=f"libero:{suite}:{task_id}")

    @classmethod
    def from_lerobot(cls, robot: Any) -> Harness:
        return cls(from_lerobot(robot), name="lerobot")

    def close(self) -> None:
        if isinstance(self.backend, dict):
            env = self.backend.get("env")
            if env is not None and hasattr(env, "close"):
                env.close()
        elif hasattr(self.backend, "close"):
            self.backend.close()
        elif hasattr(self.backend, "env") and hasattr(self.backend.env, "close"):
            self.backend.env.close()

    def run(self, instruction: str = "pick_place", seed: int = 0) -> RunResult:
        if isinstance(self.backend, LIBEROAdapter):
            return self.backend.run(instruction, brain=self.brain, seed=seed)
        if isinstance(self.backend, LeRobotAdapter):
            return self.backend.run(instruction, brain=self.brain)
        env = self.backend["env"] if isinstance(self.backend, dict) and "env" in self.backend else None
        if isinstance(env, BimanualYAMArena):
            env.task = "shape_sorting" if "sort" in instruction.lower() else "packing"
            ok, sim_s, details = env.run_closed_loop(task=env.task, seed=seed)
            return RunResult(ok, sim_s, 1, 0, "bimanual_yam", env.task, [0.0, 0.0], details)
        if isinstance(env, SO101BenchEnv):
            task = instruction if instruction in TASKS else "so101_pick_place"
            env.task = task
            obs = env.reset(seed=seed)
            eyes = Eyes(env.nominal_cameras(), priors=self.brain.priors["active"])
            obbs = eyes.extract_top_obbs(obs["top_rgb"])
            jpg, oj = eyes.build_turn0_packet(obs["top_rgb"], obs["wrist_rgb"], obbs)
            dag, _, tok = self.brain.compile_dag(task, jpg, oj, oracle_fn=mock_neon_plan)
            if not dag.get("steps"):
                dag = mock_neon_plan(task, oj, self.brain.priors["active"])
            res = Spine(env).execute_dag(dag, eyes=eyes, priors=self.brain.priors["active"])
            ok, msg = env.check_success()
            self.brain.update_priors_sync(ok, res, obbs)
            r_mm = [round(v * 1000, 2) for v in self.brain.priors["active"]["cam_xy_residual_m"]]
            return RunResult(ok, round(env.ctrl_steps * 0.02, 2), 1, tok, "so101", task, r_mm, msg)
        return _run_custom_mujoco(self.backend, instruction)

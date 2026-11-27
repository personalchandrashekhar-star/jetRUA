"""Real LIBERO visual closed-loop runner (RGB-only pinhole + 2-height eye-in-hand parallax + OSC_POSE)."""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _configure_libero_env() -> None:
    cfg_dir = ROOT / ".libero-venv" / "libero_config"
    if "LIBERO_CONFIG_PATH" not in os.environ and (cfg_dir / "config.yaml").exists():
        os.environ["LIBERO_CONFIG_PATH"] = str(cfg_dir)
    if sys.platform == "darwin":
        os.environ.setdefault("MUJOCO_GL", "cgl")


_configure_libero_env()

from libero.libero import benchmark, get_libero_path  # type: ignore  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # type: ignore  # noqa: E402
from robosuite.utils import camera_utils as CU  # type: ignore  # noqa: E402


def _default_priors() -> dict[str, Any]:
    return {
        "version": 1,
        "active": {"cam_xy_residual_m": [0.0, 0.0], "cruise_speed_mps": 0.14, "parallax_mode": "two_stop",
                   "episodes_calibrated": 0, "residual_std_m": 1.0, "residual_history": []},
        "last_good_snapshot": {},
        "canary": {"promoted": False, "rollback_count": 0, "last_event": "init"},
    }


def _load_priors(path: Path) -> dict[str, Any]:
    if path.exists():
        try:
            data = json.loads(path.read_text())
            if "active" in data:
                return data
        except Exception:
            pass
    return _default_priors()


def _save_priors(path: Path, priors: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(priors, indent=2) + "\n")
    tmp.replace(path)


def _pixel_to_world_at_z(sim: Any, cam_name: str, u: float, v: float, z_plane: float, h: int = 256, w: int = 256) -> np.ndarray:
    K = CU.get_camera_intrinsic_matrix(sim, cam_name, h, w)
    ext = CU.get_camera_extrinsic_matrix(sim, cam_name)
    d_world = ext[:3, :3] @ (np.linalg.inv(K) @ np.array([float(u), float(v), 1.0], dtype=np.float64))
    denom = float(d_world[2]) if abs(float(d_world[2])) > 1e-6 else -1.0
    return ext[:3, 3] + ((float(z_plane) - float(ext[2, 3])) / denom) * d_world


def _world_to_pixel(sim: Any, cam_name: str, xyz: np.ndarray, h: int = 256, w: int = 256) -> tuple[float, float]:
    w2c = CU.get_camera_transform_matrix(sim, cam_name, h, w)
    rc = CU.project_points_from_world_to_camera(np.asarray(xyz, dtype=np.float64)[None], w2c, h, w)[0]
    return float(rc[1]), float(rc[0])


def _wrist_ray(sim: Any, u: float, v: float, h: int = 256, w: int = 256) -> tuple[np.ndarray, np.ndarray]:
    K = CU.get_camera_intrinsic_matrix(sim, "robot0_eye_in_hand", h, w)
    ext = CU.get_camera_extrinsic_matrix(sim, "robot0_eye_in_hand")
    return ext[:3, 3].copy(), ext[:3, :3] @ (np.linalg.inv(K) @ np.array([float(u), float(v), 1.0], dtype=np.float64))


def extract_agentview_candidates(img_cv: np.ndarray, sim: Any, table_z: float, residual_xy: np.ndarray) -> list[dict[str, Any]]:
    """Extract foreground object & container candidates from agentview_image[::-1] (zero body_xpos)."""
    h_im, w_im = img_cv.shape[:2]
    hsv = cv2.cvtColor(img_cv, cv2.COLOR_RGB2HSV)
    row_v = np.median(hsv[:, :, 2], axis=1, keepdims=True).astype(np.float32)
    chroma_diff = np.linalg.norm(img_cv.astype(np.float32) - np.median(img_cv, axis=1, keepdims=True), axis=2)
    white_seam = (hsv[:, :, 1] < 32) & (hsv[:, :, 2].astype(np.float32) > row_v)
    fg = (((chroma_diff > 34.0) & (~white_seam)) | ((row_v - hsv[:, :, 2].astype(np.float32)) > 32.0) | (hsv[:, :, 1] > 48)).astype(np.uint8) * 255
    fg[:28, :] = 0; fg[:86, 80:176] = 0; fg[226:, :] = 0
    fg = cv2.morphologyEx(cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)), cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8))

    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cands: list[dict[str, Any]] = []
    for c in sorted(cnts, key=cv2.contourArea, reverse=True):
        area = float(cv2.contourArea(c))
        x, y, bw, bh = cv2.boundingRect(c)
        if area < 45.0 or (y < 78 and 80 <= x + bw * 0.5 <= 176):
            continue
        m = np.zeros((h_im, w_im), dtype=np.uint8)
        cv2.drawContours(m, [c], -1, 255, -1)
        px = hsv[m > 0]
        H, S, V = px[:, 0], px[:, 1], px[:, 2]
        rf = float(np.mean(((H <= 8) | (H >= 165)) & (S >= 75)))
        of = float(np.mean((H >= 9) & (H <= 24) & (S >= 75)))
        gf = float(np.mean((H >= 38) & (H <= 88) & (S >= 55)))
        bf = float(np.mean((H >= 92) & (H <= 135) & (S >= 45)))
        brf = float(np.mean((H >= 6) & (H <= 22) & (S >= 55) & (V < 120)))
        wf, df, mv, ms = float(np.mean((S < 40) & (V > 165))), float(np.mean(V < 85)), float(V.mean()), float(S.mean())
        is_basket = area >= 500.0 and bw >= 38 and (rf + of + gf + bf) < 0.14 and mv >= 90.0
        u_ctr, v_proj = (x + bw * (0.46 if is_basket else 0.5)), (y + bh * (0.77 if is_basket else 0.58))
        raw_xyz = _pixel_to_world_at_z(sim, "agentview", u_ctr, v_proj, table_z + (0.035 if is_basket else 0.024), h=h_im, w=w_im)
        cal_xy = raw_xyz[:2] if is_basket else (raw_xyz[:2] + residual_xy)
        cands.append({
            "id": len(cands) + 1, "box": [int(x), int(y), int(bw), int(bh)], "uv": [round(float(u_ctr), 1), round(float(v_proj), 1)],
            "area": round(area, 1), "raw_xy": [round(float(raw_xyz[0]), 4), round(float(raw_xyz[1]), 4)],
            "xy": [round(float(cal_xy[0]), 4), round(float(cal_xy[1]), 4)], "is_basket": is_basket,
            "r": round(rf, 3), "o": round(of, 3), "g": round(gf, 3), "b": round(bf, 3), "br": round(brf, 3),
            "w": round(wf, 3), "d": round(df, 3), "mv": round(mv, 1), "ms": round(ms, 1),
        })
    return cands


def _score_candidate_for_label(c: dict[str, Any], label: str) -> float:
    if c["is_basket"]:
        return -1e6
    low = label.lower()
    r, o, g, b, br, d, mv, ms, area = c["r"], c["o"], c["g"], c["b"], c["br"], c["d"], c["mv"], c["ms"], c["area"]
    rules = {
        "alphabet soup": 4.0 * b - 3.0 * r - 3.0 * g - 2.0 * o + (0.6 if area >= 180 else -1.5) + (0.5 if mv < 78 else -0.5),
        "tomato sauce": 2.5 * min(r, 0.35) + 2.5 * min(g, 0.35) + 2.0 * min(b, 0.30) + (0.6 if area >= 260 else -1.0),
        "cream cheese": 4.0 * b - 3.0 * r - 3.0 * g - 3.0 * o + (1.0 if area < 250 else -1.5) + (0.8 if mv >= 80 else -0.6),
        "salad dressing": 5.0 * g - 3.0 * r - 3.0 * o - 2.0 * b + (0.5 if area >= 180 else -0.5),
        "milk": 4.0 * r - 3.0 * o - 3.0 * g + (0.8 if mv >= 85 else -0.6) + (0.5 if area >= 240 else -0.5),
        "bbq sauce": 3.5 * br + 2.5 * o + (ms / 150.0) - 2.0 * b - (0.6 if r > 0.25 else 0.0),
        "ketchup": 3.5 * o + 1.5 * br - 4.0 * r - 2.0 * b + (1.2 if 95.0 <= ms <= 165.0 else -1.5) + (1.0 if br < 0.76 else -2.0) + (0.5 if area >= 180.0 else -1.0),
        "orange juice": 3.8 * o - 3.0 * r - 2.5 * br + (1.0 if mv >= 82 else -0.8) + (0.6 if area >= 240 else -0.5),
        "chocolate pudding": 3.0 * r + 2.5 * o + 2.0 * br - 2.0 * b + (1.0 if mv < 72 else -1.0) - (0.8 if ms > 155 else 0.0),
        "butter": 2.5 * o + 2.0 * br + (1.5 if area < 185 else -2.0) + (0.6 if mv >= 72 else -0.5),
        "black bowl": 3.0 * d - 2.0 * (r + o + g + b) + (0.6 if area >= 150 else -0.5),
    }
    return next((val for key, val in rules.items() if key in low), (r + o + g + b) + 0.002 * area)


def _try_vlm_select(agent_cv: np.ndarray, wrist_cv: np.ndarray, cands: list[dict[str, Any]], instruction: str) -> tuple[int | None, int | None, int, int]:
    if os.environ.get("REFLEX_VLM_MODE", "") == "mock" or not cands:
        return None, None, 0, 0
    try:
        from jetrua.llm import active_config, call_configured_llm

        cfg = active_config()
        if cfg.get("provider") == "ultra" or not cfg.get("configured"):
            return None, None, 0, 0
        vis = agent_cv.copy()
        for c in cands:
            x, y, bw, bh = c["box"]
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), (255, 220, 0), 1)
            cv2.putText(vis, str(c["id"]), (max(2, x), max(12, y - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1)
        stitched = np.hstack([cv2.resize(vis, (384, 384)), cv2.resize(wrist_cv, (384, 384))])
        ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(stitched, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 78])
        if not ok:
            return None, None, 0, 0
        compact = [{"id": c["id"], "box": c["box"], "area": c["area"]} for c in cands]
        res = call_configured_llm(
            'Reply ONLY minified JSON {"target_id":int,"goal_id":int} selecting the pick object and placement container.',
            f"instruction={instruction} candidates={json.dumps(compact, separators=(',', ':'))}",
            jpg.tobytes(),
        )
        if res is None:
            return None, None, 0, 0
        m = re.search(r"\{.*\}", res[0], re.S)
        parsed = json.loads(m.group(0)) if m else {}
        return parsed.get("target_id"), parsed.get("goal_id"), 1, int(res[1])
    except Exception:
        return None, None, 0, 0


def select_target_and_goal(
    agent_cv: np.ndarray, wrist_cv: np.ndarray, sim: Any, instruction: str, table_z: float, residual_xy: np.ndarray
) -> tuple[dict[str, Any], dict[str, Any], int, int]:
    cands = extract_agentview_candidates(agent_cv, sim, table_z, residual_xy)
    if not cands:
        raise RuntimeError("No visual foreground candidates detected in agentview_image")
    tid_vlm, gid_vlm, vlm_calls, tokens = _try_vlm_select(agent_cv, wrist_cv, cands, instruction)
    by_id = {c["id"]: c for c in cands}

    goal = by_id.get(gid_vlm)
    if goal is None:
        baskets = [c for c in cands if c["is_basket"]]
        plates = [c for c in cands if c["w"] > 0.25 or c["r"] > 0.15] if "plate" in instruction.lower() else []
        goal = max(baskets or plates or cands, key=lambda c: c["area"])
    target = by_id.get(tid_vlm) if (tid_vlm in by_id and tid_vlm != goal["id"]) else None
    if target is None:
        target = max([c for c in cands if c["id"] != goal["id"]] or cands, key=lambda c: _score_candidate_for_label(c, instruction))
    return target, goal, vlm_calls, tokens


def _find_wrist_target_uv(wrist_cv: np.ndarray, sim: Any, expected_xy: np.ndarray, z_hint: float) -> tuple[float, float] | None:
    h_im, w_im = wrist_cv.shape[:2]
    hsv = cv2.cvtColor(wrist_cv, cv2.COLOR_RGB2HSV)
    row_v = np.median(hsv[:, :, 2], axis=1, keepdims=True).astype(np.float32)
    white_seam = (hsv[:, :, 1] < 30) & (hsv[:, :, 2].astype(np.float32) > row_v)
    fg = (((row_v - hsv[:, :, 2].astype(np.float32)) > 28.0) & (~white_seam) | (hsv[:, :, 1] > 48)).astype(np.uint8) * 255
    fg[195:, :] = 0
    cnts, _ = cv2.findContours(cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    exp_u, exp_v = _world_to_pixel(sim, "robot0_eye_in_hand", np.array([expected_xy[0], expected_xy[1], z_hint]), h_im, w_im)
    best, best_score = None, 1e9
    for c in cnts:
        area = float(cv2.contourArea(c))
        if 40.0 <= area <= 18000.0:
            (wu, wv), _, _ = cv2.minAreaRect(c)
            if (score := float(np.hypot(wu - exp_u, wv - exp_v)) - 0.015 * min(area, 2500.0)) < best_score:
                best, best_score = (float(wu), float(wv)), score
    return best


def _move_eef(env: Any, obs: dict[str, Any], target_xyz: np.ndarray, grip: float, max_steps: int = 65, tol: float = 0.010) -> tuple[dict[str, Any], int]:
    steps = 0
    for _ in range(max_steps):
        err = target_xyz - obs["robot0_eef_pos"]
        if float(np.linalg.norm(err)) < tol:
            break
        dxyz = np.clip(err / 0.035, -1.0, 1.0)
        obs, _, _, _ = env.step(np.array([dxyz[0], dxyz[1], dxyz[2], 0.0, 0.0, 0.0, grip], dtype=np.float64))
        steps += 1
    return obs, steps


def _refine_with_parallax(env: Any, obs: dict[str, Any], est_xy: np.ndarray, table_z: float) -> tuple[dict[str, Any], np.ndarray, float, int]:
    """2-height eye-in-hand centering + parallax triangulation of (x, y, z_top)."""
    total_steps = 0
    obs, s = _move_eef(env, obs, np.array([est_xy[0] - 0.025, est_xy[1], table_z + 0.24]), -1.0, max_steps=60)
    total_steps += s
    uv1 = _find_wrist_target_uv(obs["robot0_eye_in_hand_image"][::-1], env.sim, est_xy, table_z + 0.035)
    ray1 = _wrist_ray(env.sim, *uv1) if uv1 is not None else None
    mid_xy = _pixel_to_world_at_z(env.sim, "robot0_eye_in_hand", uv1[0], uv1[1], table_z + 0.04)[:2] if uv1 is not None else est_xy

    obs, s = _move_eef(env, obs, np.array([mid_xy[0] + 0.020, mid_xy[1], table_z + 0.17]), -1.0, max_steps=45)
    total_steps += s
    uv2 = _find_wrist_target_uv(obs["robot0_eye_in_hand_image"][::-1], env.sim, mid_xy, table_z + 0.035)
    ray2 = _wrist_ray(env.sim, *uv2) if uv2 is not None else None

    refined_xy, best_z = (mid_xy if ray1 is not None else est_xy), table_z + 0.045
    if ray1 is not None and ray2 is not None:
        (o1, d1), (o2, d2) = ray1, ray2
        best_gap = 1e9
        for z_c in np.linspace(table_z + 0.015, table_z + 0.125, 23):
            p1 = o1 + ((z_c - o1[2]) / (d1[2] if abs(d1[2]) > 1e-6 else -1.0)) * d1
            p2 = o2 + ((z_c - o2[2]) / (d2[2] if abs(d2[2]) > 1e-6 else -1.0)) * d2
            if (gap := float(np.linalg.norm(p1[:2] - p2[:2]))) < best_gap:
                best_gap, best_z = gap, float(z_c)
        if best_gap < 0.025:
            refined_xy = (o2 + ((best_z - o2[2]) / (d2[2] if abs(d2[2]) > 1e-6 else -1.0)) * d2)[:2]
        else:
            refined_xy, best_z = _pixel_to_world_at_z(env.sim, "robot0_eye_in_hand", uv2[0], uv2[1], table_z + 0.04)[:2], table_z + 0.045
    elif ray2 is not None:
        refined_xy = _pixel_to_world_at_z(env.sim, "robot0_eye_in_hand", uv2[0], uv2[1], table_z + 0.04)[:2]

    obs, s = _move_eef(env, obs, np.array([refined_xy[0], refined_xy[1], table_z + 0.14]), -1.0, max_steps=35, tol=0.008)
    total_steps += s
    if (uv3 := _find_wrist_target_uv(obs["robot0_eye_in_hand_image"][::-1], env.sim, refined_xy, table_z + 0.035)) is not None:
        p3 = _pixel_to_world_at_z(env.sim, "robot0_eye_in_hand", uv3[0], uv3[1], min(best_z, table_z + 0.06))
        if float(np.linalg.norm(p3[:2] - refined_xy)) < 0.045:
            refined_xy = p3[:2]
    return obs, refined_xy, float(best_z), total_steps


def _update_priors(priors_path: Path, priors: dict[str, Any], raw_xy: np.ndarray, fk_xy: np.ndarray) -> list[float]:
    act = priors["active"]
    delta = fk_xy - raw_xy
    if float(np.linalg.norm(delta)) < 0.035:
        cur = np.asarray(act.get("cam_xy_residual_m", [0.0, 0.0]), dtype=np.float64)
        hist = (list(act.get("residual_history", [])) + [(0.5 * cur + 0.5 * delta).tolist()])[-8:]
        mean_res = np.clip(np.mean(np.asarray(hist, dtype=np.float64), axis=0), -0.018, 0.018)
        act["cam_xy_residual_m"] = [round(float(v), 5) for v in mean_res]
        act["residual_history"] = [[round(float(x), 5) for x in h] for h in hist]
        act["episodes_calibrated"] = int(act.get("episodes_calibrated", 0)) + 1
        act["residual_std_m"] = round(float(np.mean(np.std(np.asarray(hist), axis=0))), 5)
        if not priors.get("last_good_snapshot"):
            priors["last_good_snapshot"] = copy.deepcopy(act)
        _save_priors(priors_path, priors)
    return [round(float(v) * 1000.0, 2) for v in act.get("cam_xy_residual_m", [0.0, 0.0])]


def _hold_grip(env: Any, grip: float, steps: int) -> tuple[dict[str, Any], int]:
    obs: dict[str, Any] = {}
    for _ in range(steps):
        obs, _, _, _ = env.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, grip], dtype=np.float64))
    return obs, steps


def run_libero_episode(
    suite: str = "libero_object", task_id: int = 0, seed: int = 0, priors_path: str | Path | None = None,
    record_mp4: str | None = None, record_gif: str | None = None, record_shot: str | None = None,
) -> dict[str, Any]:
    """Run one visual closed-loop LIBERO episode and evaluate env.check_success()."""
    t0 = time.perf_counter()
    p_path = Path(priors_path) if priors_path else (ROOT / ".libero-venv" / "libero_priors.json")
    priors = _load_priors(p_path)
    res_xy = np.asarray(priors["active"].get("cam_xy_residual_m", [0.0, 0.0]), dtype=np.float64)

    b_map = benchmark.get_benchmark_dict()
    if suite.lower() not in b_map:
        raise ValueError(f"Unknown LIBERO suite '{suite}'. Available: {sorted(b_map.keys())}")
    task = b_map[suite.lower()]().get_task(int(task_id))
    bddl_path = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    raw_env = OffScreenRenderEnv(bddl_file_name=bddl_path, camera_heights=256, camera_widths=256)

    rec = None
    if record_mp4 or record_gif or record_shot:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from scripts.render_libero_demo import LiberoRecorder

        rec = LiberoRecorder(suite, task.language, 1.0 / float(getattr(raw_env, "control_freq", 20) or 20))
    env: Any = rec.wrap(raw_env) if rec else raw_env
    sim_steps = 0
    try:
        env.seed(int(seed))
        obs = env.reset()
        if rec:
            rec.capture(obs, force=True)
        ws_off, tbl_off = getattr(env.env, "workspace_offset", None), getattr(env.env, "table_offset", None)
        table_z = float(tbl_off[2]) if tbl_off is not None else (float(ws_off[2]) + 0.035 if ws_off is not None else 0.0)

        target_cand, goal_cand, vlm_calls, tokens = select_target_and_goal(
            obs["agentview_image"][::-1].copy(), obs["robot0_eye_in_hand_image"][::-1].copy(),
            env.sim, task.language, table_z, res_xy,
        )
        raw_xy, est_xy, goal_xy = np.asarray(target_cand["raw_xy"]), np.asarray(target_cand["xy"]), np.asarray(goal_cand["xy"])

        if rec: rec.set_phase("2-height parallax")
        obs, refined_xy, parallax_z, s_par = _refine_with_parallax(env, obs, est_xy, table_z)
        sim_steps += s_par

        if rec: rec.set_phase("Descend & grasp")
        z_grasp = float(np.clip(parallax_z - 0.008, table_z + 0.022, table_z + 0.055))
        obs, s = _move_eef(env, obs, np.array([refined_xy[0], refined_xy[1], z_grasp]), -1.0, max_steps=45, tol=0.008)
        sim_steps += s; fk_xy = obs["robot0_eef_pos"][:2].copy()
        obs, s = _hold_grip(env, 1.0, 18); sim_steps += s

        if rec: rec.set_phase("Lift & verify grip")
        obs, s = _move_eef(env, obs, np.array([refined_xy[0], refined_xy[1], table_z + 0.28]), 1.0, max_steps=50)
        sim_steps += s
        gq = obs["robot0_gripper_qpos"]
        held = 0.005 < (float(gq[0] - gq[1]) if len(gq) >= 2 else 0.0) < 0.076

        if not held:
            if rec: rec.set_phase("Visual re-grasp")
            obs, s = _move_eef(env, obs, np.array([refined_xy[0], refined_xy[1], table_z + 0.16]), -1.0, max_steps=35); sim_steps += s
            if (uv_r := _find_wrist_target_uv(obs["robot0_eye_in_hand_image"][::-1], env.sim, refined_xy, table_z + 0.03)) is not None:
                refined_xy = _pixel_to_world_at_z(env.sim, "robot0_eye_in_hand", uv_r[0], uv_r[1], table_z + 0.03)[:2]
            obs, s = _move_eef(env, obs, np.array([refined_xy[0], refined_xy[1], table_z + 0.022]), -1.0, max_steps=40, tol=0.008); sim_steps += s
            fk_xy = obs["robot0_eef_pos"][:2].copy()
            obs, s = _hold_grip(env, 1.0, 18); sim_steps += s
            obs, s = _move_eef(env, obs, np.array([refined_xy[0], refined_xy[1], table_z + 0.28]), 1.0, max_steps=50); sim_steps += s
            gq = obs["robot0_gripper_qpos"]
            held = 0.005 < (float(gq[0] - gq[1]) if len(gq) >= 2 else 0.0) < 0.076

        if rec: rec.set_phase("Transfer to goal")
        obs, s = _move_eef(env, obs, np.array([goal_xy[0], goal_xy[1], table_z + 0.28]), 1.0, max_steps=75); sim_steps += s
        if rec: rec.set_phase("Place & release")
        place_z = table_z + (0.165 if goal_cand.get("is_basket") else 0.09)
        obs, s = _move_eef(env, obs, np.array([goal_xy[0], goal_xy[1], place_z]), 1.0, max_steps=40); sim_steps += s
        obs, s = _hold_grip(env, -1.0, 16); sim_steps += s
        obs, s = _move_eef(env, obs, np.array([goal_xy[0], goal_xy[1], table_z + 0.28]), -1.0, max_steps=25); sim_steps += s
        obs, s = _hold_grip(env, -1.0, 8); sim_steps += s

        success = bool(env.check_success())
        if rec:
            rec.finish(obs, success, record_mp4, record_gif, record_shot, suite, task_id, seed)
        res_mm = _update_priors(p_path, priors, raw_xy, fk_xy) if held else [round(float(v) * 1000.0, 2) for v in res_xy]
        return {
            "suite": suite, "task_id": int(task_id), "seed": int(seed), "task_name": task.name, "task_desc": task.language,
            "success": success, "held": held, "wall_s": round(time.perf_counter() - t0, 3), "sim_steps": int(sim_steps),
            "vlm_calls": int(vlm_calls), "tokens": int(tokens),
            "target_xy": [round(float(refined_xy[0]), 4), round(float(refined_xy[1]), 4)],
            "goal_xy": [round(float(goal_xy[0]), 4), round(float(goal_xy[1]), 4)],
            "parallax_z_m": round(float(parallax_z), 4), "priors_residual_mm": res_mm,
        }
    finally:
        raw_env.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run a real visual closed-loop LIBERO episode.")
    ap.add_argument("--suite", default="libero_object")
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--priors-path", default=str(ROOT / ".libero-venv" / "libero_priors.json"))
    ap.add_argument("--record-mp4", default=None)
    ap.add_argument("--record-gif", default=None)
    ap.add_argument("--record-shot", default=None)
    args = ap.parse_args(argv)
    print(json.dumps(run_libero_episode(
        suite=args.suite, task_id=args.task_id, seed=args.seed, priors_path=args.priors_path,
        record_mp4=args.record_mp4, record_gif=args.record_gif, record_shot=args.record_shot,
    )))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

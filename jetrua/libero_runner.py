"""Real LIBERO visual closed-loop runner (RGB-only pinhole + 2-height eye-in-hand parallax + OSC_POSE)."""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _configure_libero_env() -> None:
    """Set non-interactive LIBERO config path and macOS CGL backend before importing libero."""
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
        "active": {
            "cam_xy_residual_m": [0.0, 0.0],
            "cruise_speed_mps": 0.14,
            "parallax_mode": "two_stop",
            "episodes_calibrated": 0,
            "residual_std_m": 1.0,
            "residual_history": [],
        },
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


def _pixel_to_world_at_z(
    sim: Any, cam_name: str, u: float, v: float, z_plane: float, h: int = 256, w: int = 256
) -> np.ndarray:
    """Project OpenCV pixel (u=col, v=row) through pinhole intrinsics/extrinsics onto world Z plane."""
    K = CU.get_camera_intrinsic_matrix(sim, cam_name, h, w)
    ext = CU.get_camera_extrinsic_matrix(sim, cam_name)
    d_cam = np.linalg.inv(K) @ np.array([float(u), float(v), 1.0], dtype=np.float64)
    cam_pos = ext[:3, 3]
    d_world = ext[:3, :3] @ d_cam
    denom = float(d_world[2]) if abs(float(d_world[2])) > 1e-6 else -1.0
    t = (float(z_plane) - float(cam_pos[2])) / denom
    return cam_pos + t * d_world


def _world_to_pixel(sim: Any, cam_name: str, xyz: np.ndarray, h: int = 256, w: int = 256) -> tuple[float, float]:
    w2c = CU.get_camera_transform_matrix(sim, cam_name, h, w)
    rc = CU.project_points_from_world_to_camera(np.asarray(xyz, dtype=np.float64)[None], w2c, h, w)[0]
    return float(rc[1]), float(rc[0])


def _wrist_ray(sim: Any, u: float, v: float, h: int = 256, w: int = 256) -> tuple[np.ndarray, np.ndarray]:
    K = CU.get_camera_intrinsic_matrix(sim, "robot0_eye_in_hand", h, w)
    ext = CU.get_camera_extrinsic_matrix(sim, "robot0_eye_in_hand")
    d_world = ext[:3, :3] @ (np.linalg.inv(K) @ np.array([float(u), float(v), 1.0], dtype=np.float64))
    return ext[:3, 3].copy(), d_world


def extract_agentview_candidates(
    img_cv: np.ndarray, sim: Any, table_z: float, residual_xy: np.ndarray
) -> list[dict[str, Any]]:
    """Extract foreground object & container candidates from agentview_image[::-1] (zero body_xpos)."""
    h_im, w_im = img_cv.shape[:2]
    hsv = cv2.cvtColor(img_cv, cv2.COLOR_RGB2HSV)
    row_v = np.median(hsv[:, :, 2], axis=1, keepdims=True).astype(np.float32)
    row_rgb = np.median(img_cv, axis=1, keepdims=True).astype(np.float32)
    chroma_diff = np.linalg.norm(img_cv.astype(np.float32) - row_rgb, axis=2)

    # Exclude bright thin wood plank seams while capturing saturated or dark foreground objects
    white_seam = (hsv[:, :, 1] < 32) & (hsv[:, :, 2].astype(np.float32) > row_v)
    darker = (row_v - hsv[:, :, 2].astype(np.float32)) > 32.0
    saturated = hsv[:, :, 1] > 48
    fg = (((chroma_diff > 34.0) & (~white_seam)) | darker | saturated).astype(np.uint8) * 255

    # Mask out horizon wall & robot base/arm at top of agentview
    fg[:28, :] = 0
    fg[:86, 80:176] = 0
    fg[226:, :] = 0

    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8))

    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cands: list[dict[str, Any]] = []
    cid = 1
    for c in sorted(cnts, key=cv2.contourArea, reverse=True):
        area = float(cv2.contourArea(c))
        if area < 45.0:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if y < 78 and 80 <= x + bw * 0.5 <= 176:
            continue
        m = np.zeros((h_im, w_im), dtype=np.uint8)
        cv2.drawContours(m, [c], -1, 255, -1)
        px = hsv[m > 0]
        H, S, V = px[:, 0], px[:, 1], px[:, 2]
        red_f = float(np.mean(((H <= 8) | (H >= 165)) & (S >= 75)))
        ora_f = float(np.mean((H >= 9) & (H <= 24) & (S >= 75)))
        grn_f = float(np.mean((H >= 38) & (H <= 88) & (S >= 55)))
        blu_f = float(np.mean((H >= 92) & (H <= 135) & (S >= 45)))
        brn_f = float(np.mean((H >= 6) & (H <= 22) & (S >= 55) & (V < 120)))
        wht_f = float(np.mean((S < 40) & (V > 165)))
        drk_f = float(np.mean(V < 85))
        mv = float(V.mean())
        ms = float(S.mean())

        is_basket = area >= 500.0 and bw >= 38 and (red_f + ora_f + grn_f + blu_f) < 0.14 and mv >= 90.0
        u_ctr = (x + bw * 0.46) if is_basket else (x + bw * 0.5)
        v_proj = (y + bh * 0.77) if is_basket else (y + bh * 0.58)
        z_proj = table_z + (0.035 if is_basket else 0.024)
        raw_xyz = _pixel_to_world_at_z(sim, "agentview", u_ctr, v_proj, z_proj, h=h_im, w=w_im)
        cal_xy = raw_xyz[:2] if is_basket else (raw_xyz[:2] + residual_xy)
        cands.append({
            "id": cid,
            "box": [int(x), int(y), int(bw), int(bh)],
            "uv": [round(float(u_ctr), 1), round(float(v_proj), 1)],
            "area": round(area, 1),
            "raw_xy": [round(float(raw_xyz[0]), 4), round(float(raw_xyz[1]), 4)],
            "xy": [round(float(cal_xy[0]), 4), round(float(cal_xy[1]), 4)],
            "is_basket": is_basket,
            "r": round(red_f, 3),
            "o": round(ora_f, 3),
            "g": round(grn_f, 3),
            "b": round(blu_f, 3),
            "br": round(brn_f, 3),
            "w": round(wht_f, 3),
            "d": round(drk_f, 3),
            "mv": round(mv, 1),
            "ms": round(ms, 1),
        })
        cid += 1
    return cands


def _score_candidate_for_label(c: dict[str, Any], label: str) -> float:
    """Score an OpenCV foreground candidate against natural-language target object appearance."""
    low = label.lower()
    if c["is_basket"]:
        return -1e6
    r, o, g, b, br, w, d = c["r"], c["o"], c["g"], c["b"], c["br"], c["w"], c["d"]
    mv, ms, area = c["mv"], c["ms"], c["area"]
    bh = c["box"][3]

    if "alphabet soup" in low:
        return 4.0 * b - 3.0 * r - 3.0 * g - 2.0 * o + (0.6 if area >= 180 else -1.5) + (0.5 if mv < 78 else -0.5)
    if "tomato sauce" in low:
        return 2.5 * min(r, 0.35) + 2.5 * min(g, 0.35) + 2.0 * min(b, 0.30) + (0.6 if area >= 260 else -1.0)
    if "cream cheese" in low:
        return 4.0 * b - 3.0 * r - 3.0 * g - 3.0 * o + (1.0 if area < 250 else -1.5) + (0.8 if mv >= 80 else -0.6)
    if "salad dressing" in low:
        return 5.0 * g - 3.0 * r - 3.0 * o - 2.0 * b + (0.5 if area >= 180 else -0.5)
    if "milk" in low:
        return 4.0 * r - 3.0 * o - 3.0 * g + (0.8 if mv >= 85 else -0.6) + (0.5 if area >= 240 else -0.5)
    if "bbq sauce" in low:
        return 3.5 * br + 2.5 * o + (ms / 150.0) - 2.0 * b - (0.6 if r > 0.25 else 0.0)
    if "ketchup" in low:
        return (
            3.5 * o
            + 1.5 * br
            - 4.0 * r
            - 2.0 * b
            + (1.2 if 95.0 <= ms <= 165.0 else -1.5)
            + (1.0 if br < 0.76 else -2.0)
            + (0.5 if area >= 180.0 else -1.0)
        )
    if "orange juice" in low:
        return 3.8 * o - 3.0 * r - 2.5 * br + (1.0 if mv >= 82 else -0.8) + (0.6 if area >= 240 else -0.5)
    if "chocolate pudding" in low:
        return 3.0 * r + 2.5 * o + 2.0 * br - 2.0 * b + (1.0 if mv < 72 else -1.0) - (0.8 if ms > 155 else 0.0)
    if "butter" in low:
        return 2.5 * o + 2.0 * br + (1.5 if area < 185 else -2.0) + (0.6 if mv >= 72 else -0.5)
    if "black bowl" in low:
        return 3.0 * d - 2.0 * (r + o + g + b) + (0.6 if area >= 150 else -0.5)
    return (r + o + g + b) + 0.002 * area


def _try_vlm_select(
    agent_cv: np.ndarray, wrist_cv: np.ndarray, cands: list[dict[str, Any]], instruction: str
) -> tuple[int | None, int | None, int, int]:
    """Optional Turn-0 VLM SoM selection if multimodal REST key is configured (never blocks offline)."""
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
        sys_p = 'Reply ONLY minified JSON {"target_id":int,"goal_id":int} selecting the pick object and placement container.'
        usr_p = f"instruction={instruction} candidates={json.dumps(compact, separators=(',', ':'))}"
        res = call_configured_llm(sys_p, usr_p, jpg.tobytes())
        if res is None:
            return None, None, 0, 0
        raw_txt, tok, _ = res
        m = re.search(r"\{.*\}", raw_txt, re.S)
        parsed = json.loads(m.group(0)) if m else {}
        return parsed.get("target_id"), parsed.get("goal_id"), 1, int(tok)
    except Exception:
        return None, None, 0, 0


def select_target_and_goal(
    agent_cv: np.ndarray,
    wrist_cv: np.ndarray,
    sim: Any,
    instruction: str,
    table_z: float,
    residual_xy: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any], int, int]:
    """Choose target object and destination container from RGB observations."""
    cands = extract_agentview_candidates(agent_cv, sim, table_z, residual_xy)
    if not cands:
        raise RuntimeError("No visual foreground candidates detected in agentview_image")

    tid_vlm, gid_vlm, vlm_calls, tokens = _try_vlm_select(agent_cv, wrist_cv, cands, instruction)
    by_id = {c["id"]: c for c in cands}

    goal = by_id.get(gid_vlm) if gid_vlm in by_id else None
    if goal is None:
        baskets = [c for c in cands if c["is_basket"]]
        if baskets:
            goal = max(baskets, key=lambda c: c["area"])
        elif "plate" in instruction.lower():
            plates = [c for c in cands if c["w"] > 0.25 or c["r"] > 0.15]
            goal = max(plates or cands, key=lambda c: c["area"])
        else:
            goal = max(cands, key=lambda c: c["area"])

    target = by_id.get(tid_vlm) if (tid_vlm in by_id and tid_vlm != goal["id"]) else None
    if target is None:
        pool = [c for c in cands if c["id"] != goal["id"]] or cands
        target = max(pool, key=lambda c: _score_candidate_for_label(c, instruction))

    return target, goal, vlm_calls, tokens


def _find_wrist_target_uv(
    wrist_cv: np.ndarray, sim: Any, expected_xy: np.ndarray, z_hint: float
) -> tuple[float, float] | None:
    """Detect target centroid in robot0_eye_in_hand_image[::-1] near expected world XY projection."""
    h_im, w_im = wrist_cv.shape[:2]
    hsv = cv2.cvtColor(wrist_cv, cv2.COLOR_RGB2HSV)
    row_v = np.median(hsv[:, :, 2], axis=1, keepdims=True).astype(np.float32)
    white_seam = (hsv[:, :, 1] < 30) & (hsv[:, :, 2].astype(np.float32) > row_v)
    fg = (((row_v - hsv[:, :, 2].astype(np.float32)) > 28.0) & (~white_seam) | (hsv[:, :, 1] > 48)).astype(np.uint8) * 255
    fg[195:, :] = 0  # mask gripper fingers at bottom of wrist view
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    exp_u, exp_v = _world_to_pixel(sim, "robot0_eye_in_hand", np.array([expected_xy[0], expected_xy[1], z_hint]), h_im, w_im)
    best, best_score = None, 1e9
    for c in cnts:
        area = float(cv2.contourArea(c))
        if area < 40.0 or area > 18000.0:
            continue
        (wu, wv), _, _ = cv2.minAreaRect(c)
        score = float(np.hypot(wu - exp_u, wv - exp_v)) - 0.015 * min(area, 2500.0)
        if score < best_score:
            best_score = score
            best = (float(wu), float(wv))
    return best


def _move_eef(
    env: Any,
    obs: dict[str, Any],
    target_xyz: np.ndarray,
    grip: float,
    max_steps: int = 65,
    tol: float = 0.010,
) -> tuple[dict[str, Any], int]:
    steps = 0
    for _ in range(max_steps):
        err = target_xyz - obs["robot0_eef_pos"]
        if float(np.linalg.norm(err)) < tol:
            break
        dxyz = np.clip(err / 0.035, -1.0, 1.0)
        act = np.array([dxyz[0], dxyz[1], dxyz[2], 0.0, 0.0, 0.0, grip], dtype=np.float64)
        obs, _, _, _ = env.step(act)
        steps += 1
    return obs, steps


def _refine_with_parallax(
    env: Any, obs: dict[str, Any], est_xy: np.ndarray, table_z: float
) -> tuple[dict[str, Any], np.ndarray, float, int]:
    """2-height eye-in-hand centering + parallax triangulation of (x, y, z_top)."""
    total_steps = 0
    obs, s = _move_eef(env, obs, np.array([est_xy[0] - 0.025, est_xy[1], table_z + 0.24]), -1.0, max_steps=60)
    total_steps += s

    uv1 = _find_wrist_target_uv(obs["robot0_eye_in_hand_image"][::-1], env.sim, est_xy, table_z + 0.035)
    ray1 = _wrist_ray(env.sim, *uv1) if uv1 is not None else None
    mid_xy = (
        _pixel_to_world_at_z(env.sim, "robot0_eye_in_hand", uv1[0], uv1[1], table_z + 0.04)[:2]
        if uv1 is not None
        else est_xy
    )

    obs, s = _move_eef(env, obs, np.array([mid_xy[0] + 0.020, mid_xy[1], table_z + 0.17]), -1.0, max_steps=45)
    total_steps += s

    uv2 = _find_wrist_target_uv(obs["robot0_eye_in_hand_image"][::-1], env.sim, mid_xy, table_z + 0.035)
    ray2 = _wrist_ray(env.sim, *uv2) if uv2 is not None else None

    if ray1 is not None and ray2 is not None:
        o1, d1 = ray1
        o2, d2 = ray2
        best_z, best_gap = table_z + 0.045, 1e9
        for z_cand in np.linspace(table_z + 0.015, table_z + 0.125, 23):
            p1 = o1 + ((z_cand - o1[2]) / (d1[2] if abs(d1[2]) > 1e-6 else -1.0)) * d1
            p2 = o2 + ((z_cand - o2[2]) / (d2[2] if abs(d2[2]) > 1e-6 else -1.0)) * d2
            gap = float(np.linalg.norm(p1[:2] - p2[:2]))
            if gap < best_gap:
                best_gap, best_z = gap, float(z_cand)
        if best_gap < 0.025:
            p_fin = o2 + ((best_z - o2[2]) / (d2[2] if abs(d2[2]) > 1e-6 else -1.0)) * d2
            refined_xy = p_fin[:2]
        else:
            refined_xy = _pixel_to_world_at_z(env.sim, "robot0_eye_in_hand", uv2[0], uv2[1], table_z + 0.04)[:2]
            best_z = table_z + 0.045
    elif ray2 is not None:
        refined_xy = _pixel_to_world_at_z(env.sim, "robot0_eye_in_hand", uv2[0], uv2[1], table_z + 0.04)[:2]
        best_z = table_z + 0.045
    elif ray1 is not None:
        refined_xy = mid_xy
        best_z = table_z + 0.045
    else:
        refined_xy = est_xy
        best_z = table_z + 0.045

    # Final vertical centering pass at z=0.14 before descending
    obs, s = _move_eef(env, obs, np.array([refined_xy[0], refined_xy[1], table_z + 0.14]), -1.0, max_steps=35, tol=0.008)
    total_steps += s
    uv3 = _find_wrist_target_uv(obs["robot0_eye_in_hand_image"][::-1], env.sim, refined_xy, table_z + 0.035)
    if uv3 is not None:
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


def _hud_font(size: int, bold: bool = False) -> Any:
    from PIL import ImageFont

    for p in (
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/HelveticaNeue.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size, index=(1 if bold and p.endswith(".ttc") else 0))
            except Exception:
                return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _compose_libero_frame(
    agent_cv: np.ndarray,
    wrist_cv: np.ndarray,
    *,
    suite: str,
    task_txt: str,
    phase_txt: str,
    sim_steps: int,
    dt_s: float,
    mj_ver: str,
) -> np.ndarray:
    """Compose a 960x540 MuJoCo Simulate telemetry HUD frame from LIBERO RGB cameras."""
    from PIL import Image, ImageDraw

    W, H, SB = 960, 540, 184
    canvas = Image.new("RGBA", (W, H), (22, 26, 34, 255))
    vp = Image.fromarray(agent_cv).resize((W - SB, H), Image.Resampling.LANCZOS).convert("RGBA")
    canvas.paste(vp, (SB, 0))

    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    f_h, f_b, f_s, f_xs = _hud_font(13, True), _hud_font(12, True), _hud_font(12, False), _hud_font(11, False)

    # Left MuJoCo Simulate telemetry panel
    d.line([(SB - 1, 0), (SB - 1, H)], fill=(45, 53, 68, 255), width=1)
    d.rectangle([0, 0, SB - 2, 34], fill=(28, 33, 43, 255))
    d.text((10, 9), f"MuJoCo {mj_ver} · LIBERO", fill=(241, 245, 249, 255), font=f_h)
    d.rounded_rectangle([12, 44, SB - 12, 68], radius=6, fill=(22, 101, 52, 210))
    d.text((22, 49), "State: Run (1.00x)", fill=(220, 252, 231, 255), font=f_b)

    y = 84
    rows = [
        ("Suite", suite),
        ("Time", f"{sim_steps * dt_s:05.2f}s"),
        ("Step", f"{sim_steps}"),
        ("Controller", "OSC_POSE"),
    ]
    d.text((12, y), "SIMULATION", fill=(100, 116, 139, 255), font=f_xs)
    y += 16
    d.line([(12, y), (SB - 12, y)], fill=(42, 49, 64, 255), width=1)
    y += 8
    for k, v in rows:
        d.text((12, y), k, fill=(148, 163, 184, 255), font=f_s)
        vw = d.textlength(v, font=f_s)
        d.text((SB - 12 - vw, y), v, fill=(241, 245, 249, 255), font=f_s)
        y += 22
    y += 12

    d.text((12, y), "ACTIVE PHASE", fill=(100, 116, 139, 255), font=f_xs)
    y += 16
    d.line([(12, y), (SB - 12, y)], fill=(42, 49, 64, 255), width=1)
    y += 10
    words, lines, cur = phase_txt.split(), [], ""
    for w in words:
        if len(cur + " " + w) <= 22:
            cur = (cur + " " + w).strip()
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    for ln in lines[:3]:
        d.text((12, y), ln, fill=(96, 165, 250, 255), font=f_b)
        y += 18

    # Top-right wrist camera inset (robot0_eye_in_hand)
    pw, img_h, hdr_h = 164, 164, 18
    x0, y0, ph = W - pw - 12, 12, img_h + hdr_h
    d.rounded_rectangle([x0 - 1, y0 - 1, x0 + pw + 1, y0 + ph + 1], radius=6, fill=(15, 20, 28, 235), outline=(51, 65, 85, 255))
    pip_im = Image.fromarray(wrist_cv).resize((pw, img_h), Image.Resampling.LANCZOS).convert("RGBA")
    ov.paste(pip_im, (x0, y0 + hdr_h))
    d.rectangle([x0, y0, x0 + pw, y0 + hdr_h], fill=(22, 27, 36, 235))
    d.text((x0 + 7, y0 + 2), "robot0_eye_in_hand", fill=(226, 232, 240, 255), font=f_xs)

    # Bottom task prompt bar
    d.rounded_rectangle([SB + 12, H - 38, W - 12, H - 10], radius=8, fill=(15, 20, 28, 215))
    d.text((SB + 22, H - 31), f"Task: {task_txt}", fill=(241, 245, 249, 255), font=f_s)
    r_lbl = "jetRUA · LIBERO"
    rw = d.textlength(r_lbl, font=f_xs)
    d.text((W - 22 - rw, H - 30), r_lbl, fill=(148, 163, 184, 255), font=f_xs)

    return np.asarray(Image.alpha_composite(canvas, ov).convert("RGB"))


def _find_ffmpeg() -> str:
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise FileNotFoundError("ffmpeg binary not found on PATH and imageio_ffmpeg unavailable.") from exc


def _export_recording(
    frames: list[np.ndarray],
    *,
    fps: int,
    mp4_path: Path | None,
    gif_path: Path | None,
    shot_path: Path | None,
) -> None:
    if not frames:
        return
    if shot_path is not None:
        from PIL import Image

        shot_path.parent.mkdir(parents=True, exist_ok=True)
        mid = frames[min(len(frames) - 1, int(len(frames) * 0.60))]
        Image.fromarray(mid).save(shot_path)

    if mp4_path is None and gif_path is None:
        return

    ff = _find_ffmpeg()
    H, W = frames[0].shape[:2]
    tmp_mp4: tempfile.NamedTemporaryFile | None = None
    target_mp4 = mp4_path
    if target_mp4 is None:
        tmp_mp4 = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        tmp_mp4.close()
        target_mp4 = Path(tmp_mp4.name)

    try:
        target_mp4.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(
            [
                ff, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{W}x{H}",
                "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", str(target_mp4),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        assert proc.stdin is not None
        for fr in frames:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        rc = proc.wait(timeout=120)
        if rc != 0:
            raise RuntimeError(f"ffmpeg MP4 encoding failed with exit code {rc}")

        if gif_path is not None:
            gif_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(suffix=".png") as pal:
                subprocess.run(
                    [ff, "-y", "-i", str(target_mp4), "-vf", "fps=18,scale=800:-1:flags=lanczos,palettegen=stats_mode=diff", pal.name],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=True,
                )
                subprocess.run(
                    [
                        ff, "-y", "-i", str(target_mp4), "-i", pal.name,
                        "-lavfi", "fps=18,scale=800:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=sierra2_4a",
                        str(gif_path),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=True,
                )
    finally:
        if tmp_mp4 is not None:
            Path(tmp_mp4.name).unlink(missing_ok=True)


class _RecordingEnvProxy:
    """Transparent env wrapper invoking a per-step HUD frame hook without altering control flow."""

    def __init__(self, inner: Any, on_step: Any) -> None:
        self._inner = inner
        self._on_step = on_step

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def step(self, action: Any) -> Any:
        res = self._inner.step(action)
        self._on_step(res[0])
        return res


def run_libero_episode(
    suite: str = "libero_object",
    task_id: int = 0,
    seed: int = 0,
    priors_path: str | Path | None = None,
    record_mp4: str | None = None,
    record_gif: str | None = None,
    record_shot: str | None = None,
) -> dict[str, Any]:
    """Run one visual closed-loop LIBERO episode and evaluate env.check_success()."""
    t0 = time.perf_counter()
    p_path = Path(priors_path) if priors_path else (ROOT / ".libero-venv" / "libero_priors.json")
    priors = _load_priors(p_path)
    res_xy = np.asarray(priors["active"].get("cam_xy_residual_m", [0.0, 0.0]), dtype=np.float64)

    b_map = benchmark.get_benchmark_dict()
    if suite.lower() not in b_map:
        raise ValueError(f"Unknown LIBERO suite '{suite}'. Available: {sorted(b_map.keys())}")
    bench = b_map[suite.lower()]()
    task = bench.get_task(int(task_id))
    bddl_path = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)

    raw_env = OffScreenRenderEnv(bddl_file_name=bddl_path, camera_heights=256, camera_widths=256)
    record_any = bool(record_mp4 or record_gif or record_shot)
    frames: list[np.ndarray] = []
    phase_state = {"txt": "Turn-0 visual select", "steps": 0}
    try:
        import mujoco  # type: ignore

        mj_ver = str(mujoco.__version__)
    except Exception:
        mj_ver = "3.2.7"
    dt_s = 1.0 / float(getattr(raw_env, "control_freq", 20) or 20)

    def _capture(cur_obs: dict[str, Any], force: bool = False) -> None:
        if not record_any:
            return
        if not force and (phase_state["steps"] % 2 != 0):
            return
        frames.append(
            _compose_libero_frame(
                cur_obs["agentview_image"][::-1].copy(),
                cur_obs["robot0_eye_in_hand_image"][::-1].copy(),
                suite=suite,
                task_txt=task.language,
                phase_txt=phase_state["txt"],
                sim_steps=phase_state["steps"],
                dt_s=dt_s,
                mj_ver=mj_ver,
            )
        )

    def _on_step(cur_obs: dict[str, Any]) -> None:
        phase_state["steps"] += 1
        _capture(cur_obs)

    env: Any = _RecordingEnvProxy(raw_env, _on_step) if record_any else raw_env
    sim_steps = 0
    try:
        env.seed(int(seed))
        obs = env.reset()
        _capture(obs, force=True)
        ws_off = getattr(env.env, "workspace_offset", None)
        tbl_off = getattr(env.env, "table_offset", None)
        table_z = float(tbl_off[2]) if tbl_off is not None else (float(ws_off[2]) + 0.035 if ws_off is not None else 0.0)

        agent_cv = obs["agentview_image"][::-1].copy()
        wrist_cv = obs["robot0_eye_in_hand_image"][::-1].copy()
        target_cand, goal_cand, vlm_calls, tokens = select_target_and_goal(
            agent_cv, wrist_cv, env.sim, task.language, table_z, res_xy
        )
        raw_xy = np.asarray(target_cand["raw_xy"], dtype=np.float64)
        est_xy = np.asarray(target_cand["xy"], dtype=np.float64)
        goal_xy = np.asarray(goal_cand["xy"], dtype=np.float64)

        phase_state["txt"] = "2-height parallax"
        obs, refined_xy, parallax_z, s_par = _refine_with_parallax(env, obs, est_xy, table_z)
        sim_steps += s_par

        phase_state["txt"] = "Descend & grasp"
        z_grasp = float(np.clip(parallax_z - 0.008, table_z + 0.022, table_z + 0.055))
        obs, s = _move_eef(env, obs, np.array([refined_xy[0], refined_xy[1], z_grasp]), -1.0, max_steps=45, tol=0.008)
        sim_steps += s
        fk_xy = obs["robot0_eef_pos"][:2].copy()

        for _ in range(18):
            obs, _, _, _ = env.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]))
            sim_steps += 1

        phase_state["txt"] = "Lift & verify grip"
        obs, s = _move_eef(env, obs, np.array([refined_xy[0], refined_xy[1], table_z + 0.28]), 1.0, max_steps=50)
        sim_steps += s

        gq = obs["robot0_gripper_qpos"]
        span = float(gq[0] - gq[1]) if len(gq) >= 2 else 0.0
        held = 0.005 < span < 0.076

        # Single visual re-grasp retry if fingers closed empty
        if not held:
            phase_state["txt"] = "Visual re-grasp"
            obs, s = _move_eef(env, obs, np.array([refined_xy[0], refined_xy[1], table_z + 0.16]), -1.0, max_steps=35)
            sim_steps += s
            uv_retry = _find_wrist_target_uv(obs["robot0_eye_in_hand_image"][::-1], env.sim, refined_xy, table_z + 0.03)
            if uv_retry is not None:
                refined_xy = _pixel_to_world_at_z(env.sim, "robot0_eye_in_hand", uv_retry[0], uv_retry[1], table_z + 0.03)[:2]
            obs, s = _move_eef(env, obs, np.array([refined_xy[0], refined_xy[1], table_z + 0.022]), -1.0, max_steps=40, tol=0.008)
            sim_steps += s
            fk_xy = obs["robot0_eef_pos"][:2].copy()
            for _ in range(18):
                obs, _, _, _ = env.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]))
                sim_steps += 1
            obs, s = _move_eef(env, obs, np.array([refined_xy[0], refined_xy[1], table_z + 0.28]), 1.0, max_steps=50)
            sim_steps += s
            gq = obs["robot0_gripper_qpos"]
            span = float(gq[0] - gq[1]) if len(gq) >= 2 else 0.0
            held = 0.005 < span < 0.076

        # Transfer over destination container & release
        phase_state["txt"] = "Transfer to goal"
        obs, s = _move_eef(env, obs, np.array([goal_xy[0], goal_xy[1], table_z + 0.28]), 1.0, max_steps=75)
        sim_steps += s
        phase_state["txt"] = "Place & release"
        place_z = table_z + (0.165 if goal_cand.get("is_basket") else 0.09)
        obs, s = _move_eef(env, obs, np.array([goal_xy[0], goal_xy[1], place_z]), 1.0, max_steps=40)
        sim_steps += s
        for _ in range(16):
            obs, _, _, _ = env.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]))
            sim_steps += 1
        obs, s = _move_eef(env, obs, np.array([goal_xy[0], goal_xy[1], table_z + 0.28]), -1.0, max_steps=25)
        sim_steps += s
        for _ in range(8):
            obs, _, _, _ = env.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]))
            sim_steps += 1

        success = bool(env.check_success())
        if record_any:
            phase_state["txt"] = "Task verified · done" if success else "Episode finished"
            for _ in range(14):
                _capture(obs, force=True)
            _export_recording(
                frames,
                fps=20,
                mp4_path=Path(record_mp4) if record_mp4 else None,
                gif_path=Path(record_gif) if record_gif else None,
                shot_path=Path(record_shot) if record_shot else None,
            )
            assert success, f"LIBERO episode failed for {suite}:{task_id} seed={seed}"

        res_mm = (
            _update_priors(p_path, priors, raw_xy, fk_xy)
            if held
            else [round(float(v) * 1000.0, 2) for v in res_xy]
        )
        return {
            "suite": suite,
            "task_id": int(task_id),
            "seed": int(seed),
            "task_name": task.name,
            "task_desc": task.language,
            "success": success,
            "held": held,
            "wall_s": round(time.perf_counter() - t0, 3),
            "sim_steps": int(sim_steps),
            "vlm_calls": int(vlm_calls),
            "tokens": int(tokens),
            "target_xy": [round(float(refined_xy[0]), 4), round(float(refined_xy[1]), 4)],
            "goal_xy": [round(float(goal_xy[0]), 4), round(float(goal_xy[1]), 4)],
            "parallax_z_m": round(float(parallax_z), 4),
            "priors_residual_mm": res_mm,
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
    out = run_libero_episode(
        suite=args.suite,
        task_id=args.task_id,
        seed=args.seed,
        priors_path=args.priors_path,
        record_mp4=args.record_mp4,
        record_gif=args.record_gif,
        record_shot=args.record_shot,
    )
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

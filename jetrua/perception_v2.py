"""Depth-free open-vocab pointing, epipolar 2-view triangulation, and base-frame AxisGuide overlay."""
from __future__ import annotations

from typing import Any
import cv2
import numpy as np


def _as_rot_mat(cam_rot: Any) -> np.ndarray:
    arr = np.asarray(cam_rot, dtype=np.float64)
    if arr.shape == (3, 3):
        return arr
    if arr.shape == (4,):
        w, x, y, z = arr / max(float(np.linalg.norm(arr)), 1e-9)
        return np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ], dtype=np.float64)
    raise ValueError(f"Expected 3x3 rotation matrix or 4-element quaternion, got {arr.shape}")


def _fy_from_fovy(h: int, fovy_deg: float) -> float:
    return (h / 2.0) / float(np.tan(np.deg2rad(float(fovy_deg)) / 2.0))


def _ray_from_pixel(
    u: float, v: float, w: int, h: int, cam_pos: Any, cam_rot: Any, fy_px: float
) -> tuple[np.ndarray, np.ndarray]:
    rot = _as_rot_mat(cam_rot)
    d_cam = np.array([(float(u) - w / 2.0) / float(fy_px), -(float(v) - h / 2.0) / float(fy_px), -1.0], dtype=np.float64)
    return np.asarray(cam_pos, dtype=np.float64), rot @ (d_cam / np.linalg.norm(d_cam))


def _project_point(
    pt_xyz: Any, w: int, h: int, cam_pos: Any, cam_rot: Any, fy_px: float
) -> tuple[float, float] | None:
    rot = _as_rot_mat(cam_rot)
    p_cam = rot.T @ (np.asarray(pt_xyz, dtype=np.float64) - np.asarray(cam_pos, dtype=np.float64))
    depth = -float(p_cam[2])
    if depth <= 1e-6:
        return None
    u = w / 2.0 + float(fy_px) * (float(p_cam[0]) / depth)
    v = h / 2.0 - float(fy_px) * (float(p_cam[1]) / depth)
    return float(u), float(v)


def draw_axis_guide(
    rgb: np.ndarray,
    cam_pos: Any,
    cam_rot: Any,
    fovy_deg: float,
    origin: tuple[float, float, float] = (0.18, 0.0, 0.002),
    length: float = 0.05,
) -> np.ndarray:
    """Project calibrated robot base +X (red), +Y (green), +Z (blue) axis arrows onto Turn-0 RGB."""
    out = np.ascontiguousarray(rgb.copy())
    h, w = out.shape[:2]
    fy = _fy_from_fovy(h, fovy_deg)
    orig = np.asarray(origin, dtype=np.float64)
    p0 = _project_point(orig, w, h, cam_pos, cam_rot, fy)
    if p0 is None:
        return out
    u0, v0 = int(round(p0[0])), int(round(p0[1]))
    axes = (
        (np.array([length, 0.0, 0.0]), (235, 50, 50), "X"),
        (np.array([0.0, length, 0.0]), (40, 210, 70), "Y"),
        (np.array([0.0, 0.0, length]), (55, 130, 255), "Z"),
    )
    for vec, col, lbl in axes:
        pe = _project_point(orig + vec, w, h, cam_pos, cam_rot, fy)
        if pe is None:
            continue
        ue, ve = int(round(pe[0])), int(round(pe[1]))
        cv2.arrowedLine(out, (u0, v0), (ue, ve), col, 2, line_type=cv2.LINE_AA, tipLength=0.28)
        if lbl in ("X", "Y") or float(np.hypot(ue - u0, ve - v0)) >= 6.0:
            tx = int(np.clip(ue + 4, 4, max(4, w - 18)))
            ty = int(np.clip(ve - 4, 16, max(16, h - 6)))
            cv2.putText(out, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (15, 15, 15), 3, cv2.LINE_AA)
            cv2.putText(out, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1, cv2.LINE_AA)
    return out


def project_points_2d(
    points_2d: list[Any],
    w: int,
    h: int,
    top_pos: Any,
    top_rot: Any,
    top_fy: float,
    priors_xy: tuple[float, float] = (0.0, 0.0),
    z_plane: float = 0.0175,
    scale: float | None = None,
) -> list[dict[str, Any]]:
    """Project normalized [0..100] (Molmo) or [0..1000] 2D open-vocab (u, v) points to world XY."""
    parsed: list[tuple[float, float, dict[str, Any]]] = []
    for item in points_2d:
        if isinstance(item, dict):
            pt = item.get("point") or item.get("uv") or item.get("xy")
            u_v = (float(pt[0]), float(pt[1])) if pt is not None and len(pt) >= 2 else (
                float(item.get("u", item.get("x", 0.0))),
                float(item.get("v", item.get("y", 0.0))),
            )
            parsed.append((u_v[0], u_v[1], item))
        elif len(item) >= 2:
            parsed.append((float(item[0]), float(item[1]), {}))
    if not parsed:
        return []
    max_coord = max(max(abs(u), abs(v)) for u, v, _ in parsed)
    denom = float(scale) if scale is not None else (100.0 if max_coord <= 100.0 else 1000.0)
    res_xy = np.asarray(priors_xy, dtype=np.float64)
    out: list[dict[str, Any]] = []
    for idx, (u_norm, v_norm, meta) in enumerate(parsed, 1):
        d_item = float(meta.get("scale", denom))
        u_px, v_px = (u_norm / d_item) * w, (v_norm / d_item) * h
        orig, d = _ray_from_pixel(u_px, v_px, w, h, top_pos, top_rot, top_fy)
        t = (float(z_plane) - float(orig[2])) / (float(d[2]) if abs(float(d[2])) > 1e-6 else -1.0)
        xy = (orig + t * d)[:2] + res_xy
        lbl = str(meta.get("label") or meta.get("color") or "object").strip() or "object"
        kind = str(meta.get("kind") or ("bin" if "bin" in lbl.lower() else ("zone" if "zone" in lbl.lower() else ("cube" if "cube" in lbl.lower() else "object"))))
        out.append({
            "id": str(meta.get("id", idx)),
            "color": str(meta.get("color") or lbl),
            "kind": kind,
            "uv": [round(float(u_px), 1), round(float(v_px), 1)],
            "xyz": [round(float(xy[0]), 4), round(float(xy[1]), 4), round(float(z_plane), 4)],
            "yaw": float(meta.get("yaw", 0.0)),
        })
    return out


def epipolar_wrist_segment(
    u_top: float,
    v_top: float,
    w: int,
    h: int,
    top_pos: Any,
    top_rot: Any,
    top_fy: float,
    wrist_pos: Any,
    wrist_rot: Any,
    wrist_fy: float,
    z_range: tuple[float, float] = (0.005, 0.14),
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Project view-1 ray across z_range into wrist_cam pixel segment ((u0,v0), (u1,v1))."""
    orig, d = _ray_from_pixel(u_top, v_top, w, h, top_pos, top_rot, top_fy)
    dz = float(d[2]) if abs(float(d[2])) > 1e-6 else -1.0
    pts = [orig + ((float(z) - float(orig[2])) / dz) * d for z in z_range]
    uvs = [_project_point(p, w, h, wrist_pos, wrist_rot, wrist_fy) for p in pts]
    if uvs[0] is None or uvs[1] is None:
        raise ValueError("Epipolar z_range endpoint lies behind wrist camera")
    return uvs[0], uvs[1]


def triangulate_two_views(
    uv1: tuple[float, float],
    pos1: Any,
    rot1: Any,
    fy1: float,
    uv2: tuple[float, float],
    pos2: Any,
    rot2: Any,
    fy2: float,
    w: int,
    h: int,
) -> dict[str, Any]:
    """Least-squares 2-ray midpoint triangulation and reprojection error without depth sensors."""
    o1, d1 = _ray_from_pixel(uv1[0], uv1[1], w, h, pos1, rot1, fy1)
    o2, d2 = _ray_from_pixel(uv2[0], uv2[1], w, h, pos2, rot2, fy2)
    w0 = o1 - o2
    b = float(np.dot(d1, d2))
    d = float(np.dot(d1, w0))
    e = float(np.dot(d2, w0))
    denom = 1.0 - b * b
    if denom > 1e-9:
        t1, t2 = (b * e - d) / denom, (e - b * d) / denom
    else:
        t1, t2 = 0.0, e
    q1, q2 = o1 + t1 * d1, o2 + t2 * d2
    xyz = 0.5 * (q1 + q2)
    ray_gap_m = float(np.linalg.norm(q1 - q2))
    p1 = _project_point(xyz, w, h, pos1, rot1, fy1)
    p2 = _project_point(xyz, w, h, pos2, rot2, fy2)
    err1 = float(np.hypot(p1[0] - uv1[0], p1[1] - uv1[1])) if p1 is not None else 1e6
    err2 = float(np.hypot(p2[0] - uv2[0], p2[1] - uv2[1])) if p2 is not None else 1e6
    return {
        "xyz": [round(float(v), 6) for v in xyz],
        "ray_gap_m": round(ray_gap_m, 6),
        "reproj_err_px": round(0.5 * (err1 + err2), 4),
        "reproj_errs_px": [round(err1, 4), round(err2, 4)],
    }

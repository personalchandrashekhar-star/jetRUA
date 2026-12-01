"""RGB-only dual-camera perception (CLAHE/HSV OBBs + 2-Height Parallax Z + SoM)."""
from __future__ import annotations

import json, time
from typing import Any
import cv2, numpy as np

CUBE_COLORS: tuple[str, ...] = ("red", "orange", "yellow", "blue", "purple")


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / max(float(np.linalg.norm(q)), 1e-9)
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


class Eyes:
    """Zero-depth dual-camera perception with 2-height wrist parallax & SoM stitching."""

    def __init__(
        self,
        nominal_cams: dict[str, Any],
        priors: dict[str, Any] | None = None,
        workspace_bounds: tuple[tuple[float, float], tuple[float, float]] = ((0.08, 0.36), (-0.22, 0.22)),
    ) -> None:
        self.w, self.h = int(nominal_cams["width"]), int(nominal_cams["height"])
        self.top_pos = np.asarray(nominal_cams["top_pos"], dtype=np.float64)
        self.top_rot = (
            np.asarray(nominal_cams["top_rot"], dtype=np.float64).reshape(3, 3)
            if "top_rot" in nominal_cams and nominal_cams["top_rot"] is not None
            else _quat_to_mat(np.asarray(nominal_cams["top_quat"], dtype=np.float64))
        )
        self.top_fy = (self.h / 2.0) / np.tan(np.deg2rad(float(nominal_cams["top_fovy"])) / 2.0)
        self.wrist_fy = (self.h / 2.0) / np.tan(np.deg2rad(float(nominal_cams["wrist_fovy"])) / 2.0)
        self.priors, self.last_cv_wall_s = priors or {}, 0.0
        self.ws_x, self.ws_y = workspace_bounds

    def _ray_from_pixel(self, u: float, v: float, cam_pos: np.ndarray, cam_rot: np.ndarray, fy: float) -> tuple[np.ndarray, np.ndarray]:
        d_cam = np.array([(u - self.w / 2.0) / fy, -(v - self.h / 2.0) / fy, -1.0], dtype=np.float64)
        return cam_pos, cam_rot @ (d_cam / np.linalg.norm(d_cam))

    def top_pixel_to_xy(self, u: float, v: float, z_plane: float = 0.0175) -> np.ndarray:
        orig, d = self._ray_from_pixel(u, v, self.top_pos, self.top_rot, self.top_fy)
        xy = (orig + ((z_plane - orig[2]) / (d[2] if abs(d[2]) > 1e-5 else -1.0)) * d)[:2]
        return xy + np.asarray(self.priors.get("cam_xy_residual_m", [0.0, 0.0]), dtype=np.float64)

    def _color_masks(self, rgb: np.ndarray) -> dict[str, np.ndarray]:
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(lab[:, :, 0])
        hsv = cv2.cvtColor(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), cv2.COLOR_RGB2HSV)
        r_m = cv2.inRange(hsv, (0, 55, 45), (10, 255, 255)) | cv2.inRange(hsv, (166, 55, 45), (180, 255, 255))
        o_m = cv2.inRange(hsv, (11, 85, 55), (21, 255, 255))
        b_m = cv2.inRange(hsv, (96, 80, 45), (132, 255, 255)) | cv2.inRange(hsv, (85, 24, 190), (132, 90, 255))
        p_m = cv2.inRange(hsv, (132, 55, 45), (165, 255, 255))
        y_m = cv2.inRange(hsv, (22, 62, 65), (39, 255, 255))
        g_m = cv2.inRange(hsv, (42, 60, 40), (88, 255, 255))
        k = np.ones((3, 3), np.uint8)
        return {c: cv2.morphologyEx(m, cv2.MORPH_OPEN, k) for c, m in (("red", r_m), ("orange", o_m), ("blue", b_m), ("purple", p_m), ("yellow", y_m), ("green", g_m))}

    def _mk_obb(self, oid: str, col: str, knd: str, rect: Any, area: float, xy: np.ndarray, c_mask: np.ndarray | None = None) -> dict[str, Any]:
        box = cv2.boxPoints(rect)
        p0, p1, p2 = self.top_pixel_to_xy(box[0][0], box[0][1]), self.top_pixel_to_xy(box[1][0], box[1][1]), self.top_pixel_to_xy(box[2][0], box[2][1])
        e0, e1 = p1 - p0, p2 - p1
        l0, l1 = float(np.linalg.norm(e0)), float(np.linalg.norm(e1))
        short_v = e0 if l0 <= l1 else e1
        aspect = max(l0, l1) / max(min(l0, l1), 1e-4)
        u_g, v_g = float(rect[0][0]), float(rect[0][1])
        # Medial-axis grasp point for concave shapes (L-blocks, handles, rings) whose bbox center lies in empty air
        if c_mask is not None and knd == "object":
            dist = cv2.distanceTransform(c_mask, cv2.DIST_L2, 5)
            rmax = float(dist.max())
            ci_y, ci_x = int(np.clip(round(v_g), 0, c_mask.shape[0] - 1)), int(np.clip(round(u_g), 0, c_mask.shape[1] - 1))
            if rmax > 2.0 and float(dist[ci_y, ci_x]) < 0.55 * rmax:
                vy, ux = np.unravel_index(int(np.argmax(dist)), dist.shape)
                u_g, v_g = float(ux), float(vy)
                xy = self.top_pixel_to_xy(u_g, v_g, z_plane=0.0175)
                rad = int(max(6, round(2.2 * rmax)))
                y0, y1 = max(0, int(vy) - rad), min(c_mask.shape[0], int(vy) + rad + 1)
                x0, x1 = max(0, int(ux) - rad), min(c_mask.shape[1], int(ux) + rad + 1)
                ys, xs = np.where(c_mask[y0:y1, x0:x1] > 0)
                if len(xs) >= 12:
                    pts_w = np.array([self.top_pixel_to_xy(float(x0 + x), float(y0 + y)) for x, y in zip(xs[::2], ys[::2])])
                    if len(pts_w) >= 6:
                        cov = np.cov(pts_w.T)
                        eigvals, eigvecs = np.linalg.eigh(cov)
                        short_v = eigvecs[:, 0]  # minor eigenvector = narrowest local pinch axis
                        aspect = max(aspect, float(np.sqrt(max(eigvals[1], 1e-9) / max(eigvals[0], 1e-9))))
        yaw = float(np.arctan2(short_v[1], short_v[0]))
        w90 = bool(aspect <= 1.32 and knd == "cube")
        if w90:
            yaw = float(((yaw + np.pi / 4.0) % (np.pi / 2.0)) - np.pi / 4.0)
        out: dict[str, Any] = {
            "id": oid, "color": col, "kind": knd, "uv": [round(u_g, 1), round(v_g, 1)], "area": int(area),
            "xyz": [round(float(xy[0]), 4), round(float(xy[1]), 4), 0.0175],
            "yaw": round(yaw, 3), "dims_m": [round(max(l0, l1), 4), round(min(l0, l1), 4)],
            "wrap_mod90": w90,
        }
        if knd == "bin":
            # Compute all 4 wall rim-pinch poses (jaw pinches thin wall perpendicular to rim, never hollow center!)
            corners = [self.top_pixel_to_xy(box[k][0], box[k][1], z_plane=0.020) for k in range(4)]
            out["corners_xy"] = [[round(float(c[0]), 4), round(float(c[1]), 4)] for c in corners]
            rims = []
            for k in range(4):
                mid = 0.5 * (corners[k] + corners[(k + 1) % 4])
                inward = xy - mid
                in_norm = float(np.linalg.norm(inward))
                if in_norm < 1e-4:
                    continue
                u_in = inward / in_norm
                p_rim = mid + 0.002 * u_in
                rims.append((float(np.hypot(mid[0] - 0.16, mid[1])), [round(float(p_rim[0]), 4), round(float(p_rim[1]), 4), 0.020], round(float(np.arctan2(u_in[1], u_in[0])), 3)))
            if rims:
                rims.sort(key=lambda r: r[0])
                out["rim_xyz"], out["rim_yaw"] = rims[0][1], rims[0][2]
                out["rims"] = [{"xyz": r[1], "yaw": r[2]} for r in rims]
        return out

    def extract_top_obbs(self, top_rgb: np.ndarray) -> list[dict[str, Any]]:
        t0 = time.perf_counter()
        s_area = max(0.5, (top_rgb.shape[0] * top_rgb.shape[1]) / (240.0 * 320.0))
        a_min, a_cube = 180.0 * s_area, 1850.0 * s_area
        masks, hsv_raw = self._color_masks(top_rgb), cv2.cvtColor(top_rgb, cv2.COLOR_RGB2HSV)
        accepted_mask = np.zeros(top_rgb.shape[:2], dtype=np.uint8)
        obbs, idx = [], 1
        for color, mask in masks.items():
            for cnt in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                area = float(cv2.contourArea(cnt))
                if area < a_min:
                    continue
                rect = cv2.minAreaRect(cnt); xy = self.top_pixel_to_xy(*rect[0], z_plane=0.0175)
                if not (self.ws_x[0] <= xy[0] <= self.ws_x[1] and self.ws_y[0] <= xy[1] <= self.ws_y[1]):
                    continue
                c_mask = np.zeros(mask.shape, dtype=np.uint8); cv2.drawContours(c_mask, [cnt], -1, 255, -1)
                cv2.drawContours(accepted_mask, [cnt], -1, 255, -1)
                p80_sat = float(np.percentile(hsv_raw[:, :, 1][c_mask > 0], 80))
                box_tmp = cv2.boxPoints(rect)
                w_d0 = float(np.linalg.norm(self.top_pixel_to_xy(*box_tmp[1]) - self.top_pixel_to_xy(*box_tmp[0])))
                w_d1 = float(np.linalg.norm(self.top_pixel_to_xy(*box_tmp[2]) - self.top_pixel_to_xy(*box_tmp[1])))
                max_dim_m = max(w_d0, w_d1)
                if color in CUBE_COLORS and (area >= a_cube or max_dim_m > 0.062):
                    hi_sub = cv2.morphologyEx(c_mask & (hsv_raw[:, :, 1] >= 175).astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                    for sc in cv2.findContours(hi_sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                        sa = float(cv2.contourArea(sc))
                        if a_min <= sa < a_cube:
                            srect = cv2.minAreaRect(sc)
                            sb = cv2.boxPoints(srect)
                            sd = max(float(np.linalg.norm(self.top_pixel_to_xy(*sb[1]) - self.top_pixel_to_xy(*sb[0]))), float(np.linalg.norm(self.top_pixel_to_xy(*sb[2]) - self.top_pixel_to_xy(*sb[1]))))
                            if sd <= 0.062:
                                obbs.append(self._mk_obb(str(idx), color, "cube", srect, sa, self.top_pixel_to_xy(*srect[0], z_plane=0.0175))); idx += 1
                is_cube = area < a_cube and max_dim_m <= 0.062 and p80_sat > 95.0
                kind = "cube" if is_cube else ("bin" if color == "green" else ("zone" if (area >= 950.0 * s_area or max_dim_m > 0.062) else "object"))
                if kind == "zone":
                    xy = self.top_pixel_to_xy(*rect[0], z_plane=0.0005)
                obbs.append(self._mk_obb(str(idx), "object" if kind == "object" else color, kind, rect, area, xy, c_mask=c_mask)); idx += 1
        obbs.extend(self._foreground_obbs(top_rgb, accepted_mask, start_id=idx))
        cubes = [o for o in obbs if o["kind"] == "cube"]
        for i, a in enumerate(cubes):
            for b in cubes[i + 1 :]:
                d = float(np.linalg.norm(np.array(a["xyz"][:2]) - np.array(b["xyz"][:2])))
                if d < 0.054:
                    a["touching_with"], b["touching_with"] = b["id"], a["id"]
                    a["min_gap_m"] = b["min_gap_m"] = round(max(0.0, d - 0.035), 4)
        self.last_cv_wall_s += time.perf_counter() - t0
        return obbs

    def _foreground_obbs(self, top_rgb: np.ndarray, seen_masks: dict[str, np.ndarray] | np.ndarray | None = None, start_id: int = 1) -> list[dict[str, Any]]:
        lab = cv2.cvtColor(top_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        bg = np.median(np.concatenate([lab[:20:2, ::4].reshape(-1, 3), lab[-20::2, ::4].reshape(-1, 3), lab[::4, :20:2].reshape(-1, 3), lab[::4, -20::2].reshape(-1, 3)]), axis=0)
        covered = (np.bitwise_or.reduce(list(seen_masks.values())) if seen_masks else np.zeros(lab.shape[:2], np.uint8)) if isinstance(seen_masks, dict) else (np.zeros(lab.shape[:2], np.uint8) if seen_masks is None else np.asarray(seen_masks, np.uint8))
        cov_dil = cv2.dilate(covered, np.ones((5, 5), np.uint8))
        fg = cv2.morphologyEx(((np.sum((lab - bg) ** 2, axis=2) > 576.0) & (covered == 0)).astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        s_area = max(0.5, (top_rgb.shape[0] * top_rgb.shape[1]) / (240.0 * 320.0))
        out = []
        for cnt in cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            area = float(cv2.contourArea(cnt)); rect = cv2.minAreaRect(cnt); xy = self.top_pixel_to_xy(*rect[0], z_plane=0.0175)
            if not (110.0 * s_area <= area <= 6000.0 * s_area and (self.ws_x[0] + 0.04) <= xy[0] <= self.ws_x[1] and self.ws_y[0] <= xy[1] <= self.ws_y[1]):
                continue
            if xy[0] < 0.135 and abs(xy[1]) < 0.09:
                continue  # Exclude arm mount / home wrist shadow footprint
            cm = np.zeros(fg.shape, np.uint8); cv2.drawContours(cm, [cnt], -1, 255, -1)
            if np.count_nonzero(cm & cov_dil) <= 0.02 * max(np.count_nonzero(cm), 1):
                out.append(self._mk_obb("0", "object", "object", rect, area, xy, c_mask=cm))
        out.sort(key=lambda o: o["area"], reverse=True)
        for offset, o in enumerate(out):
            o["id"] = str(start_id + offset)
        return out

    def project_boxes_2d(self, boxes_2d: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for i, b in enumerate(boxes_2d, 1):
            box = b.get("box_2d") or b.get("bbox") or b.get("box")
            if not box or len(box) != 4:
                continue
            ymin, xmin, ymax, xmax = [float(v) for v in box]
            u, v = (xmin + xmax) * 0.5 * self.w / 1000.0, (ymin + ymax) * 0.5 * self.h / 1000.0
            xy = self.top_pixel_to_xy(u, v, z_plane=0.0175); lbl = str(b.get("label") or b.get("color") or "object").strip() or "object"
            kind = str(b.get("kind") or ("bin" if "bin" in lbl.lower() else ("zone" if "zone" in lbl.lower() else ("cube" if "cube" in lbl.lower() else "object"))))
            out.append({"id": str(i), "color": str(b.get("color") or lbl), "kind": kind, "uv": [round(u, 1), round(v, 1)], "xyz": [round(float(xy[0]), 4), round(float(xy[1]), 4), 0.0175], "yaw": 0.0})
        return out

    def segment_box_2d_grabcut(self, top_rgb: np.ndarray, box_2d: list[float] | tuple[float, ...], z_plane: float = 0.0175) -> dict[str, Any] | None:
        """Zero-weight 128x128 ROI `cv2.grabCut` silhouette + medial-axis grasp point + minor-axis yaw (~12ms, 0MB VRAM)."""
        t0 = time.perf_counter()
        ih, iw = top_rgb.shape[:2]
        ymin, xmin, ymax, xmax = [float(v) for v in box_2d]
        x0_b, x1_b = int(np.clip(xmin * iw / 1000.0, 0, iw - 2)), int(np.clip(xmax * iw / 1000.0, 2, iw))
        y0_b, y1_b = int(np.clip(ymin * ih / 1000.0, 0, ih - 2)), int(np.clip(ymax * ih / 1000.0, 2, ih))
        bw, bh = max(4, x1_b - x0_b), max(4, y1_b - y0_b)
        pad_x, pad_y = max(10, int(0.35 * bw)), max(10, int(0.35 * bh))
        rx0, ry0 = max(0, x0_b - pad_x), max(0, y0_b - pad_y)
        rx1, ry1 = min(iw, x1_b + pad_x), min(ih, y1_b + pad_y)
        crop = top_rgb[ry0:ry1, rx0:rx1]
        ch, cw = crop.shape[:2]
        if ch < 12 or cw < 12:
            return None
        scale = min(1.0, 128.0 / float(max(ch, cw)))
        sw, sh = max(12, int(round(cw * scale))), max(12, int(round(ch * scale)))
        small = cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else crop
        gx = int(np.clip(round((x0_b - rx0) * scale), 1, sw - 4))
        gy = int(np.clip(round((y0_b - ry0) * scale), 1, sh - 4))
        gw = int(np.clip(round(bw * scale), 3, sw - gx - 1))
        gh = int(np.clip(round(bh * scale), 3, sh - gy - 1))
        mask = np.zeros((sh, sw), dtype=np.uint8)
        bgd, fgd = np.zeros((1, 65), dtype=np.float64), np.zeros((1, 65), dtype=np.float64)
        try:
            cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), mask, (gx, gy, gw, gh), bgd, fgd, 2, cv2.GC_INIT_WITH_RECT)
            fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        except Exception:
            return None
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cnts = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not cnts:
            return None
        best = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(best) < 16.0:
            return None
        cm = np.zeros_like(fg)
        cv2.drawContours(cm, [best], -1, 255, -1)
        (cu, cv_p), (rw, rh), _ = cv2.minAreaRect(best)
        dist = cv2.distanceTransform(cm, cv2.DIST_L2, 5)
        rmax = float(dist.max())
        ci_y, ci_x = int(np.clip(round(cv_p), 0, sh - 1)), int(np.clip(round(cu), 0, sw - 1))
        if rmax > 1.8 and float(dist[ci_y, ci_x]) < 0.55 * rmax:
            vy, ux = np.unravel_index(int(np.argmax(dist)), dist.shape)
            cu, cv_p = float(ux), float(vy)
        u_full = float(rx0) + cu / scale
        v_full = float(ry0) + cv_p / scale
        xy = self.top_pixel_to_xy(u_full, v_full, z_plane=z_plane)
        ys, xs = np.where(cm > 0)
        stride = max(1, len(xs) // 60)
        pts_w = np.array([self.top_pixel_to_xy(float(rx0) + float(x) / scale, float(ry0) + float(y) / scale, z_plane=z_plane) for x, y in zip(xs[::stride], ys[::stride])])
        if len(pts_w) >= 6:
            eigvals, eigvecs = np.linalg.eigh(np.cov(pts_w.T))
            short_v = eigvecs[:, 0]
            aspect = float(np.sqrt(max(eigvals[1], 1e-9) / max(eigvals[0], 1e-9)))
        else:
            short_v, aspect = np.array([1.0, 0.0]), max(rw, rh) / max(min(rw, rh), 1e-4)
        yaw = float(np.arctan2(short_v[1], short_v[0]))
        w90 = bool(aspect <= 1.28)
        if w90:
            yaw = float(((yaw + np.pi / 4.0) % (np.pi / 2.0)) - np.pi / 4.0)
        self.last_cv_wall_s += time.perf_counter() - t0
        return {
            "xyz": [round(float(np.clip(xy[0], self.ws_x[0], self.ws_x[1])), 4), round(float(np.clip(xy[1], self.ws_y[0], self.ws_y[1])), 4), round(float(z_plane), 4)],
            "yaw": round(yaw, 3),
            "wrap_mod90": w90,
            "uv": [round(u_full, 1), round(v_full, 1)],
        }

    def resolve_step_boxes(self, dag: dict[str, Any], obbs: list[dict[str, Any]] | None = None, top_rgb: np.ndarray | None = None) -> dict[str, Any]:
        """Project Turn-0 VLM 2D boxes ([ymin,xmin,ymax,xmax] in 0..1000) with optional GrabCut silhouette refinement."""
        obb_by_c = {str(o.get("color")): o for o in (obbs or []) if o.get("kind") in ("cube", "object")}
        bin_obb = next((o for o in (obbs or []) if o.get("kind") == "bin"), None)
        for st in dag.get("steps", []):
            z_plane = float(st.get("height_m", st.get("z_m", st.get("xyz", [0.22, 0.0, 0.0175])[2] if isinstance(st.get("xyz"), list) and len(st["xyz"]) == 3 else 0.0175)))
            z_plane = float(np.clip(z_plane, 0.010, 0.14))
            tgt = str(st.get("target") or "")
            for b_key, xyz_key in (("box_2d", "xyz"), ("goal_box_2d", "goal_xyz")):
                box = st.get(b_key)
                if not (isinstance(box, (list, tuple)) and len(box) == 4):
                    continue
                # Preserve exact OBB ray coordinates if step already matched a known non-bin OBB (Run 1 fix)
                if b_key == "box_2d" and tgt in obb_by_c and isinstance(st.get("xyz"), list) and len(st["xyz"]) == 3:
                    if float(np.linalg.norm(np.asarray(st["xyz"][:2]) - np.asarray(obb_by_c[tgt]["xyz"][:2]))) < 0.025:
                        continue
                if b_key == "box_2d" and top_rgb is not None and tgt != "bin":
                    gc_hit = self.segment_box_2d_grabcut(top_rgb, box, z_plane=z_plane)
                    if gc_hit is not None:
                        st[xyz_key] = gc_hit["xyz"]
                        if "yaw" not in st or float(st.get("yaw", 0.0)) == 0.0:
                            st["yaw"] = gc_hit["yaw"]
                        if "wrap_mod90" not in st:
                            st["wrap_mod90"] = gc_hit["wrap_mod90"]
                        continue
                ymin, xmin, ymax, xmax = [float(v) for v in box]
                u, v = (xmin + xmax) * 0.5 * self.w / 1000.0, (ymin + ymax) * 0.5 * self.h / 1000.0
                xy = self.top_pixel_to_xy(u, v, z_plane=z_plane)
                st[xyz_key] = [round(float(np.clip(xy[0], self.ws_x[0], self.ws_x[1])), 4),
                               round(float(np.clip(xy[1], self.ws_y[0], self.ws_y[1])), 4), round(z_plane, 4)]
            # Always align jaw pinch perpendicular to the tray wall when picking `bin` (even if VLM emitted box_2d + yaw=0)
            if st.get("op") == "pick" and tgt == "bin":
                if bin_obb is not None:
                    cand_rims = bin_obb.get("rims") or ([{"xyz": bin_obb["rim_xyz"], "yaw": bin_obb["rim_yaw"]}] if "rim_xyz" in bin_obb else [])
                    if cand_rims:
                        p_xy = np.asarray(st["xyz"][:2], dtype=np.float64)
                        best_r = min(cand_rims, key=lambda r: float(np.linalg.norm(np.asarray(r["xyz"][:2]) - p_xy)))
                        st["xyz"], st["yaw"] = list(best_r["xyz"]), float(best_r["yaw"])
                st["wrap_mod90"] = False
                st["parallax"] = False
        return dag

    def _find_wrist_foreground_centroid(self, wrist_rgb: np.ndarray) -> tuple[float, float, float] | None:
        """Color-agnostic foreground centroid in wrist camera for arbitrary real-world objects."""
        lab = cv2.cvtColor(wrist_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        h, w = lab.shape[:2]
        hsv_masks = self._color_masks(wrist_rgb)
        colored = np.bitwise_or.reduce(list(hsv_masks.values())) if hsv_masks else np.zeros((h, w), np.uint8)
        col_dil = cv2.dilate(colored, np.ones((9, 9), np.uint8))
        # Estimate desk LAB background from the upper-left interior away from right/bottom gripper jaws.
        patch = lab[6 : int(0.72 * h) : 3, 6 : int(0.62 * w) : 3]
        p_col = col_dil[6 : int(0.72 * h) : 3, 6 : int(0.62 * w) : 3]
        valid = patch[p_col == 0]
        hi_v = valid[valid[:, 0] >= np.percentile(valid[:, 0], 45)] if len(valid) >= 20 else patch.reshape(-1, 3)
        bg = np.median(hi_v, axis=0)
        fg = cv2.morphologyEx(
            ((np.sum((lab - bg) ** 2, axis=2) > 484.0) & (col_dil == 0)).astype(np.uint8) * 255,
            cv2.MORPH_OPEN,
            np.ones((3, 3), np.uint8),
        )
        s_area = max(0.5, (h * w) / (240.0 * 320.0))
        best, best_tall = None, None
        for c in cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            area = float(cv2.contourArea(c))
            bx, by, bw, bh = cv2.boundingRect(c)
            if area < 120 * s_area or area > 32000 * s_area or bx <= 4 or by <= 4 or bx + bw >= w - 4:
                continue
            cm = np.zeros(fg.shape, np.uint8)
            cv2.drawContours(cm, [c], -1, 255, -1)
            if by + bh >= h - 6:
                # Tall upright objects clip the bottom border while their visible top cap sits centered away from jaws.
                if bx > int(0.14 * w) and bx + bw < int(0.68 * w) and bh > int(0.30 * h):
                    cap_h = max(12, min(bh, int(round(0.95 * bw))))
                    cm[by + cap_h :, :] = 0
                    ys, xs = np.where(cm > 0)
                    if len(xs) >= 20:
                        u, v = float(np.mean(xs)), float(np.mean(ys))
                        score = area - 2.5 * np.hypot(u - w * 0.5, v - h * 0.52)
                        if best_tall is None or score > best_tall[0]:
                            best_tall = (score, u, v, area)
                continue
            (u, v), _, _ = cv2.minAreaRect(c)
            dist = cv2.distanceTransform(cm, cv2.DIST_L2, 5)
            rmax = float(dist.max())
            ci_y, ci_x = int(np.clip(round(v), 0, fg.shape[0] - 1)), int(np.clip(round(u), 0, fg.shape[1] - 1))
            if rmax > 2.0 and float(dist[ci_y, ci_x]) < 0.55 * rmax:
                vy, ux = np.unravel_index(int(np.argmax(dist)), dist.shape)
                u, v = float(ux), float(vy)
            score = area - 2.5 * np.hypot(u - w * 0.5, v - h * 0.52)
            if best is None or score > best[0]:
                best = (score, float(u), float(v), area)
        pick = best or best_tall
        return None if pick is None else (pick[1], pick[2], pick[3])

    def _find_wrist_centroid(self, wrist_rgb: np.ndarray, color: str | None) -> tuple[float, float, float] | None:
        t0 = time.perf_counter()
        masks, hsv_raw = self._color_masks(wrist_rgb), cv2.cvtColor(wrist_rgb, cv2.COLOR_RGB2HSV)
        if isinstance(color, str) and color.lower() in ("bin", "tray", "green_tray", "green_bin"):
            color = "green"
        known_color = bool(color and color in masks)
        if color and not known_color:
            pick_fg = self._find_wrist_foreground_centroid(wrist_rgb)
            self.last_cv_wall_s += time.perf_counter() - t0
            return pick_fg
        keys = [color] if known_color else list(CUBE_COLORS)
        s_area = max(0.5, (wrist_rgb.shape[0] * wrist_rgb.shape[1]) / (240.0 * 320.0))
        best, fallback, ker = None, None, np.ones((3, 3), np.uint8)
        hi_sat = (hsv_raw[:, :, 1] >= 165).astype(np.uint8) * 255
        for k in keys:
            allow_border = (k == "green")
            max_a = (95000 if allow_border else 42000) * s_area
            for pass_idx, m_use in enumerate((cv2.morphologyEx(masks[k] & hi_sat, cv2.MORPH_OPEN, ker), masks[k])):
                for c in cv2.findContours(m_use, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                    area = float(cv2.contourArea(c))
                    bx, by, bw, bh = cv2.boundingRect(c)
                    if area < 220 * s_area or area > max_a:
                        continue
                    if not allow_border and (bx <= 5 or by <= 5 or bx + bw >= self.w - 5 or by + bh >= self.h - 5):
                        continue
                    c_mask = np.zeros(m_use.shape, dtype=np.uint8)
                    cv2.drawContours(c_mask, [c], -1, 255, -1)
                    msat = float(np.percentile(hsv_raw[:, :, 1][c_mask > 0], 80))
                    if msat < (75.0 if allow_border else 105.0):
                        continue
                    (u, v), _, _ = cv2.minAreaRect(c)
                    score = area - 2.0 * np.hypot(u - self.w * 0.5, v - self.h * 0.52)
                    if pass_idx == 0 and msat >= 165.0 and (best is None or score > best[0]):
                        best = (score, float(u), float(v), area)
                    elif pass_idx == 1 and msat >= (75.0 if allow_border else 110.0) and area < (85000 if allow_border else 16000) * s_area and (fallback is None or score > fallback[0]):
                        fallback = (score, float(u), float(v), area)
        pick = best or fallback
        if pick is None and not known_color:
            pick_fg = self._find_wrist_foreground_centroid(wrist_rgb)
            self.last_cv_wall_s += time.perf_counter() - t0
            return pick_fg
        self.last_cv_wall_s += time.perf_counter() - t0
        return None if pick is None else (pick[1], pick[2], pick[3])

    def _wrist_ray_at(self, spine: Any, color: str | None) -> tuple[np.ndarray, np.ndarray] | None:
        obs = spine.env.observe()
        c = self._find_wrist_centroid(obs["wrist_rgb"], color)
        if c is None:
            return None
        p_cam, r_cam = spine.fk_wrist_cam(obs["q_rad"])
        return self._ray_from_pixel(c[0], c[1], p_cam, r_cam, self.wrist_fy)

    def _clamp_xy_bounds(self) -> tuple[float, float, float, float]:
        x0, x1 = float(self.ws_x[0]), float(self.ws_x[1])
        y0, y1 = float(self.ws_y[0]), float(self.ws_y[1])
        x_lo, x_hi = (x0 + 0.035, x1 - 0.03) if (x1 - x0) > 0.08 else (x0, x1)
        y_lo, y_hi = (y0 + 0.04, y1 - 0.04) if (y1 - y0) > 0.10 else (y0, y1)
        return x_lo, x_hi, y_lo, y_hi

    def locate_in_wrist(self, spine: Any, color: str | None, approx_z: float = 0.0175) -> np.ndarray | None:
        ray = self._wrist_ray_at(spine, color)
        if ray is None:
            return None
        orig, d = ray
        p = orig + ((approx_z - orig[2]) / (d[2] if abs(d[2]) > 1e-5 else -1.0)) * d
        x_lo, x_hi, y_lo, y_hi = self._clamp_xy_bounds()
        return np.array([float(np.clip(p[0], x_lo, x_hi)), float(np.clip(p[1], y_lo, y_hi)), approx_z])

    def refine_hover_xyz_parallax(self, spine: Any, color: str | None, nominal_xyz: np.ndarray, mode: str = "two_stop") -> np.ndarray:
        """2-height wrist-cam bounded-Z parallax solving (X,Y,Z) despite top_cam bump."""
        nx, ny, nz = float(nominal_xyz[0]), float(nominal_xyz[1]), float(nominal_xyz[2])
        if mode == "single_flyby":
            # Intersect wrist ray at the object's visible top surface (center z + half-height ~0.017m) to avoid parallax bias
            p = self.locate_in_wrist(spine, color, approx_z=max(0.034, nz + 0.017))
            return nominal_xyz if p is None else np.array([p[0], p[1], nz])

        x_lo, x_hi, y_lo, y_hi = self._clamp_xy_bounds()
        spine.move_tcp(np.array([nx, float(np.clip(ny + 0.050, y_lo + 0.04, y_hi - 0.04)), 0.145]), 0.0, jaw_val=spine.cfg.jaw_max)
        [spine.env.step_ctrl(spine.d_real.ctrl[spine.act_ids]) for _ in range(2)]
        ray1 = self._wrist_ray_at(spine, color)
        if ray1 is None:
            # Color-gated search can sweep desk centers safely (strictly color-masked); color-blind fg stays <=2.5cm!
            nudges = (
                ((0.19, 0.06, 0.110), (0.24, 0.02, 0.110), (0.19, -0.02, 0.110))
                if color in CUBE_COLORS
                else (
                    (float(np.clip(nx - 0.02, x_lo + 0.015, x_hi - 0.02)), float(np.clip(ny + 0.025, y_lo + 0.02, y_hi - 0.02)), 0.125),
                    (float(np.clip(nx + 0.02, x_lo + 0.015, x_hi - 0.02)), float(np.clip(ny - 0.025, y_lo + 0.02, y_hi - 0.02)), 0.125),
                )
            )
            for fx, fy, fz in nudges:
                spine.move_tcp(np.array([fx, fy, fz]), 0.0, jaw_val=spine.cfg.jaw_max)
                ray1 = self._wrist_ray_at(spine, color)
                if ray1 is not None:
                    break
        if ray1 is not None:
            o1, d1 = ray1
            p_mid = o1 + ((nz + 0.007 - o1[2]) / (d1[2] if abs(d1[2]) > 1e-5 else -1.0)) * d1
            vx, vy = float(np.clip(p_mid[0], x_lo + 0.01, x_hi - 0.01)), float(np.clip(p_mid[1], y_lo + 0.03, y_hi - 0.03))
        else:
            vx, vy = nx, ny
        spine.move_tcp(np.array([max(x_lo + 0.01, vx - 0.008), float(np.clip(vy + 0.038, y_lo + 0.04, y_hi - 0.04)), 0.118]), 0.0, jaw_val=spine.cfg.jaw_max)
        [spine.env.step_ctrl(spine.d_real.ctrl[spine.act_ids]) for _ in range(2)]
        ray2 = self._wrist_ray_at(spine, color)
        if ray1 is None and ray2 is None:
            return nominal_xyz
        if ray2 is None or ray1 is None:
            orig, d = ray1 or ray2
            p = orig + ((nz + 0.007 - orig[2]) / (d[2] if abs(d[2]) > 1e-5 else -1.0)) * d
            return np.array([float(np.clip(p[0], x_lo, x_hi)), float(np.clip(p[1], y_lo, y_hi)), nz])
        o1, d1 = ray1; o2, d2 = ray2
        is_std_cube = bool(color in CUBE_COLORS and nz <= 0.025)
        z_lo, z_hi = (0.018, 0.036) if is_std_cube else ((0.016, 0.105) if nz <= 0.025 else (max(0.015, nz - 0.020), min(0.140, nz + 0.040)))
        n_grid = 10 if is_std_cube else 18
        best_z, best_gap = nz + 0.007, 1e9
        for z_cand in np.linspace(z_lo, z_hi, n_grid):
            p1 = o1 + ((z_cand - o1[2]) / (d1[2] if abs(d1[2]) > 1e-5 else -1.0)) * d1
            p2 = o2 + ((z_cand - o2[2]) / (d2[2] if abs(d2[2]) > 1e-5 else -1.0)) * d2
            gap = float(np.linalg.norm(p1[:2] - p2[:2]))
            if gap < best_gap:
                best_gap, best_z = gap, float(z_cand)
        if best_gap > (0.012 if is_std_cube else 0.018):
            p1 = o1 + ((nz + 0.007 - o1[2]) / (d1[2] if abs(d1[2]) > 1e-5 else -1.0)) * d1
            return np.array([float(np.clip(p1[0], x_lo, x_hi)), float(np.clip(p1[1], y_lo, y_hi)), nz])
        p_final = o2 + ((best_z - o2[2]) / (d2[2] if abs(d2[2]) > 1e-5 else -1.0)) * d2
        z_out = float(np.clip(best_z - 0.008, 0.0165, 0.021)) if is_std_cube else float(np.clip(best_z - 0.016, 0.017, 0.088))
        return np.array([float(np.clip(p_final[0], x_lo, x_hi)), float(np.clip(p_final[1], y_lo, y_hi)), z_out])

    def refresh_step_targets(self, spine: Any, dag: dict[str, Any]) -> None:
        obbs = self.extract_top_obbs(spine.env.observe()["top_rgb"])
        for st in dag.get("steps", []):
            if st.get("op") == "pick":
                match = next((o for o in obbs if o["color"] == st.get("target") and o["kind"] in ("cube", "object")), None)
                if match is not None:
                    st["xyz"], st["yaw"] = match["xyz"], match["yaw"]

    def fast_target_xy(self, top_rgb: np.ndarray, hint: str | None) -> np.ndarray | None:
        """Sub-millisecond ~160x120 target centroid tracker for 50 Hz mid-motion pursuit."""
        if top_rgb is None or not hint:
            return None
        h = str(hint).lower().strip()
        if h not in (*CUBE_COLORS, "green", "bin"):
            return None
        c_key = "green" if h == "bin" else h
        stride = max(1, min(top_rgb.shape[0] // 120, top_rgb.shape[1] // 160))
        small = top_rgb[::stride, ::stride]
        mask = self._color_masks(small).get(c_key)
        if mask is None:
            return None
        cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        a_min = max(4.0, 10.0 * (small.shape[0] * small.shape[1]) / (120.0 * 160.0))
        best = max((c for c in cnts if cv2.contourArea(c) >= a_min), key=cv2.contourArea, default=None)
        if best is None:
            return None
        mom = cv2.moments(best)
        cu, cv_p = (mom["m10"] / mom["m00"], mom["m01"] / mom["m00"]) if mom["m00"] > 1e-6 else cv2.minAreaRect(best)[0]
        sx, sy = float(top_rgb.shape[1]) / float(small.shape[1]), float(top_rgb.shape[0]) / float(small.shape[0])
        return self.top_pixel_to_xy(cu * sx, cv_p * sy, z_plane=0.0175)[:2]

    def build_turn0_packet(self, top_rgb: np.ndarray, wrist_rgb: np.ndarray, obbs: list[dict[str, Any]], use_webp: bool = False) -> tuple[bytes, str]:
        """Encode 1:1 un-stitched top_cam JPEG (or compact 384x384 WebP for local 2B VLMs) so 0..1000 box_2d maps 1:1."""
        t0 = time.perf_counter()
        sz = 384 if use_webp else 512
        top_sq = cv2.resize(top_rgb, (sz, sz), interpolation=cv2.INTER_AREA)
        sx, sy = float(sz) / self.w, float(sz) / self.h
        for o in obbs:
            u, v = int(o["uv"][0] * sx), int(o["uv"][1] * sy)
            lbl = f"[{o['id']}:{o['color']}]"
            pos = (max(4, u - 24), max(16, v - 12))
            cv2.circle(top_sq, (u, v), 8 if use_webp else 10, (0, 0, 0), 4)
            cv2.circle(top_sq, (u, v), 8 if use_webp else 10, (255, 255, 0), 2)
            cv2.putText(top_sq, lbl, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.42 if use_webp else 0.46, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(top_sq, lbl, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.42 if use_webp else 0.46, (255, 255, 255), 1, cv2.LINE_AA)
        bgr = cv2.cvtColor(top_sq, cv2.COLOR_RGB2BGR)
        if use_webp:
            ok, buf = cv2.imencode(".webp", bgr, [cv2.IMWRITE_WEBP_QUALITY, 72])
        else:
            ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        compact = [
            {
                "id": o["id"], "c": o["color"], "k": o["kind"], "xyz": o["xyz"], "y": o["yaw"],
                **({"w90": o["wrap_mod90"]} if not o.get("wrap_mod90", True) else {}),
                **({"rim": o["rim_xyz"], "ry": o["rim_yaw"]} if "rim_xyz" in o else {}),
                **({"gap": o["min_gap_m"]} if "min_gap_m" in o else {}),
            }
            for o in obbs
        ]
        self.last_cv_wall_s += time.perf_counter() - t0
        return (buf.tobytes() if ok else b""), json.dumps(compact, separators=(",", ":"))

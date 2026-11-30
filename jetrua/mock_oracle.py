"""Deterministic offline Turn-0 DAG planner consuming Eyes OBB JSON (color, rim-tray & mid-air hold aware)."""
from __future__ import annotations

import json
import re
from typing import Any
import numpy as np


NOOP_PHRASES = ("do not touch", "don't touch", "dont touch", "do nothing", "stay still", "hands off")


def is_noop_instruction(text: str) -> bool:
    low = text.lower().strip()
    return any(p in low for p in NOOP_PHRASES)


def _ordered_colors(text: str) -> list[str]:
    low = text.lower()
    found = [(low.find(c), c) for c in ("red", "orange", "yellow", "blue", "purple", "green") if c in low]
    return [c for _, c in sorted(found)]


def _wants_midair_hold(low: str) -> bool:
    return any(p in low for p in ("hold", "lift", "mid air", "mid-air", "midair", "in the air", "keep up")) and not any(
        p in low for p in ("place", "drop", "put", "into", "in the", "bin", "tray")
    )


def _wants_pick_tray(low: str, cols: list[str], has_bins: bool, has_cubes: bool) -> bool:
    if not has_bins:
        return False
    # Match "pick [up] [the] [green] tray/bin" when tray/bin is the object being picked (NOT "into the tray")
    if re.search(r"\b(pick|grab|lift|hold|raise|take|move)\b(?:\s+up)?(?:\s+the|\s+a)?(?:\s+green)?\s+\b(tray|bin)\b", low):
        return True
    return cols == ["green"] and not has_cubes and not any(w in low for w in ("sweep", "push"))


def mock_neon_plan(task: str, obb_json: str, priors: dict[str, Any] | None = None) -> dict[str, Any]:
    obbs = json.loads(obb_json) if isinstance(obb_json, str) else list(obb_json)
    low = task.lower().strip()
    if is_noop_instruction(low):
        return {"task": task, "steps": []}

    cubes = {o["c"]: o for o in obbs if o.get("k") == "cube"}
    fg_objs = [o for o in obbs if o.get("k") in ("object", "cube")]
    bins = [o for o in obbs if o.get("k") == "bin"]
    zones = {o["c"]: o for o in obbs if o.get("k") == "zone"}
    steps: list[dict[str, Any]] = []
    cols = _ordered_colors(low)
    hold_air = _wants_midair_hold(low)

    if "inspect" in low or low.startswith("look"):
        ref_xyz = fg_objs[0]["xyz"] if fg_objs else (obbs[0]["xyz"] if obbs else [0.22, 0.0, 0.08])
        return {"task": task, "steps": [{"op": "inspect", "xyz": ref_xyz}]}

    # 1. Explicit request to pick/lift the green tray/bin itself (pinch thin rim wall, never grab a random block!)
    if _wants_pick_tray(low, cols, bool(bins), bool(cubes)):
        b = bins[0]
        rim = b.get("rim") or b.get("rim_xyz") or [b["xyz"][0], b["xyz"][1] - 0.050, 0.020]
        ry = float(b.get("ry", b.get("rim_yaw", 1.571)))
        steps = [{"op": "pick", "target": "bin", "xyz": rim, "yaw": ry, "parallax": False, "wrap_mod90": False}]
        if hold_air:
            steps.append({"op": "move", "xyz": [rim[0], rim[1], 0.165], "yaw": ry, "jaw_val": 6.0, "wrap_mod90": False})
        elif any(w in low for w in ("place", "move to", "left", "right", "center")):
            dst_y = -0.06 if "right" in low else (0.0 if "center" in low else b["xyz"][1] - 0.08)
            steps.append({"op": "place", "target": "table", "xyz": [b["xyz"][0], dst_y, 0.025], "yaw": ry})
        return {"task": task, "steps": steps}

    is_stack = task == "so101_stack_cubes" or "stack" in low or "on top of" in low or "onto" in low
    is_sort = task == "so101_sort_two" or "sort" in low
    is_sweep = task == "so101_push_sweep" or "sweep" in low or ("push" in low and ("yellow" in cubes or not cubes))
    cube_cols = [c for c in cols if c != "green"]

    if is_stack and len(cubes) >= 2:
        top_c = cube_cols[0] if (len(cube_cols) >= 2 and cube_cols[0] in cubes and cube_cols[1] in cubes) else (
            "blue" if (cube_cols == ["blue"] and "blue" in cubes and "red" in cubes) else ("red" if "red" in cubes else next(iter(cubes)))
        )
        base_c = cube_cols[1] if (len(cube_cols) >= 2 and cube_cols[1] in cubes and cube_cols[1] != top_c) else next(
            (c for c in ("blue", "red", "yellow", "orange", "purple") if c in cubes and c != top_c), top_c
        )
        top_o, base_o = cubes[top_c], cubes[base_c]
        steps = [
            {"op": "pick", "target": top_c, "xyz": top_o["xyz"], "yaw": top_o["y"], "parallax": True},
            {"op": "place", "target": base_c, "xyz": [base_o["xyz"][0], base_o["xyz"][1], 0.052], "yaw": base_o["y"],
             "stack_align": True, "align_target": base_c},
        ]
    elif is_stack and len(fg_objs) >= 2 and not cube_cols:
        top_o, base_o = fg_objs[0], fg_objs[1]
        steps = [
            {"op": "pick", "target": top_o["c"], "xyz": top_o["xyz"], "yaw": top_o["y"], "parallax": True},
            {"op": "place", "target": base_o["c"], "xyz": [base_o["xyz"][0], base_o["xyz"][1], 0.052], "yaw": base_o["y"],
             "stack_align": True, "align_target": base_o["c"]},
        ]
    elif is_sort and "red" in cubes and "blue" in cubes:
        r, b = cubes["red"], cubes["blue"]
        zr, zb = zones.get("red"), zones.get("blue")
        zr_xyz = [zr["xyz"][0], zr["xyz"][1], 0.020] if zr else [0.22, 0.125, 0.020]
        zb_xyz = [zb["xyz"][0], zb["xyz"][1], 0.020] if zb else [0.22, -0.125, 0.020]
        if "gap" in r or "gap" in b:
            d = np.array(r["xyz"][:2]) - np.array(b["xyz"][:2])
            if np.linalg.norm(d) < 1e-4:
                d = np.array([0.0, 1.0])
            steps.append({"op": "singulate", "target": "red", "xyz": r["xyz"], "dir_xy": (d / np.linalg.norm(d)).tolist(), "refresh": True})
        steps.extend([
            {"op": "pick", "target": "red", "xyz": r["xyz"], "yaw": r["y"], "parallax": True},
            {"op": "place", "target": "zone_red", "xyz": zr_xyz, "yaw": 0.0, "world_frame": zr is None},
            {"op": "pick", "target": "blue", "xyz": b["xyz"], "yaw": b["y"], "parallax": True},
            {"op": "place", "target": "zone_blue", "xyz": zb_xyz, "yaw": 0.0, "world_frame": zb is None},
        ])
    elif is_sweep and ((cube_cols[0] if cube_cols and cube_cols[0] in cubes else "yellow") in cubes or (fg_objs and not cube_cols)):
        sc = cube_cols[0] if (cube_cols and cube_cols[0] in cubes) else ("yellow" if "yellow" in cubes else fg_objs[0]["c"])
        y = cubes[sc] if sc in cubes else fg_objs[0]
        zy = zones.get("green") or (bins[0] if bins else {"xyz": [0.24, 0.12, 0.018]})
        steps = [{"op": "sweep", "target": sc, "xyz": y["xyz"], "goal_xyz": zy["xyz"], "yaw": 0.0}]
    elif cubes and (bins or hold_air):
        if cube_cols and cube_cols[0] not in cubes:
            return {"task": task, "steps": []}
        pick_c = cube_cols[0] if (cube_cols and cube_cols[0] in cubes) else ("red" if "red" in cubes else next(iter(cubes)))
        c = cubes[pick_c]
        steps = [{"op": "pick", "target": pick_c, "xyz": c["xyz"], "yaw": c["y"], "parallax": True}]
        if hold_air:
            steps.append({"op": "move", "xyz": [c["xyz"][0], c["xyz"][1], 0.165], "yaw": c["y"], "jaw_val": 6.0})
        elif bins:
            b = bins[0]
            steps.append({"op": "place", "target": "bin", "xyz": [b["xyz"][0], b["xyz"][1], 0.036], "yaw": 0.0})
    elif fg_objs:
        # Strict color guard: never grab an unlabeled dark object when the user asked for a specific missing color!
        if cols and not (cols == ["green"] and bins and any(w in low for w in ("into", "in the", "inside", "to the"))):
            matched_c = next((o for o in fg_objs if o["c"] == cols[0]), None)
            if matched_c is None:
                return {"task": task, "steps": []}
            pick_o = matched_c
        else:
            pick_o = fg_objs[0]
        w90 = bool(pick_o.get("w90", pick_o.get("k") == "cube"))
        steps = [{"op": "pick", "target": pick_o["c"], "xyz": pick_o["xyz"], "yaw": pick_o["y"], "parallax": True, "wrap_mod90": w90}]
        if hold_air:
            steps.append({"op": "move", "xyz": [pick_o["xyz"][0], pick_o["xyz"][1], 0.165], "yaw": pick_o["y"], "jaw_val": 6.0, "wrap_mod90": w90})
        elif bins or any(w in low for w in ("bin", "tray", "box", "place", "into", "drop")):
            dst = bins[0]["xyz"] if bins else [0.22, 0.12, 0.052]
            steps.append({"op": "place", "target": "bin" if bins else "goal", "xyz": [dst[0], dst[1], max(0.052, float(dst[2]))], "yaw": 0.0})
    elif any(w in low for w in ("pick", "grasp", "grab", "reach", "move")) and not cols:
        steps = [{"op": "inspect", "xyz": [0.22, 0.0, 0.08]}]
    return {"task": task, "steps": steps}

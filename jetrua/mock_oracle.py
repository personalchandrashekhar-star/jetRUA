"""Deterministic offline Turn-0 DAG planner consuming Eyes OBB JSON (color-order & unseen-object aware)."""
from __future__ import annotations

import json
from typing import Any
import numpy as np


NOOP_PHRASES = ("do not touch", "don't touch", "dont touch", "do nothing", "stay still", "hands off")


def is_noop_instruction(text: str) -> bool:
    low = text.lower().strip()
    return any(p in low for p in NOOP_PHRASES)


def _ordered_colors(text: str) -> list[str]:
    low = text.lower()
    found = [(low.find(c), c) for c in ("red", "blue", "yellow") if c in low]
    return [c for _, c in sorted(found)]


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

    if "inspect" in low or low.startswith("look"):
        ref_xyz = fg_objs[0]["xyz"] if fg_objs else (obbs[0]["xyz"] if obbs else [0.22, 0.0, 0.08])
        return {"task": task, "steps": [{"op": "inspect", "xyz": ref_xyz}]}

    is_stack = task == "so101_stack_cubes" or "stack" in low or "on top of" in low or "onto" in low
    is_sort = task == "so101_sort_two" or "sort" in low
    is_sweep = task == "so101_push_sweep" or "sweep" in low or ("push" in low and ("yellow" in cubes or not cubes))

    if is_stack and len(cubes) >= 2:
        top_c = cols[0] if (len(cols) >= 2 and cols[0] in cubes and cols[1] in cubes) else (
            "blue" if (cols == ["blue"] and "blue" in cubes and "red" in cubes) else ("red" if "red" in cubes else next(iter(cubes)))
        )
        base_c = cols[1] if (len(cols) >= 2 and cols[1] in cubes and cols[1] != top_c) else next(
            (c for c in ("blue", "red", "yellow") if c in cubes and c != top_c), top_c
        )
        top_o, base_o = cubes[top_c], cubes[base_c]
        steps = [
            {"op": "pick", "target": top_c, "xyz": top_o["xyz"], "yaw": top_o["y"], "parallax": True},
            {"op": "place", "target": base_c, "xyz": [base_o["xyz"][0], base_o["xyz"][1], 0.052], "yaw": base_o["y"],
             "stack_align": True, "align_target": base_c},
        ]
    elif is_stack and len(fg_objs) >= 2:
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
    elif is_sweep and ((cols[0] if cols and cols[0] in cubes else "yellow") in cubes or fg_objs):
        sc = cols[0] if (cols and cols[0] in cubes) else ("yellow" if "yellow" in cubes else fg_objs[0]["c"])
        y = cubes[sc] if sc in cubes else fg_objs[0]
        zy = zones.get("green") or (bins[0] if bins else {"xyz": [0.24, 0.12, 0.018]})
        steps = [{"op": "sweep", "target": sc, "xyz": y["xyz"], "goal_xyz": zy["xyz"], "yaw": 0.0}]
    elif cubes and bins:
        pick_c = cols[0] if (cols and cols[0] in cubes) else ("red" if "red" in cubes else next(iter(cubes)))
        c, b = cubes[pick_c], bins[0]
        steps = [
            {"op": "pick", "target": pick_c, "xyz": c["xyz"], "yaw": c["y"], "parallax": True},
            {"op": "place", "target": "bin", "xyz": [b["xyz"][0], b["xyz"][1], 0.036], "yaw": 0.0},
        ]
    elif fg_objs:
        # Earnest attempt on unseen foreground object(s) even when no standard HSV cube/bin pair is present
        pick_o = next((o for o in fg_objs if cols and o["c"] == cols[0]), fg_objs[0])
        w90 = bool(pick_o.get("w90", pick_o.get("k") == "cube"))
        steps = [{"op": "pick", "target": pick_o["c"], "xyz": pick_o["xyz"], "yaw": pick_o["y"], "parallax": True, "wrap_mod90": w90}]
        if bins or any(w in low for w in ("bin", "tray", "box", "place", "into", "drop")):
            dst = bins[0]["xyz"] if bins else [0.22, 0.12, 0.036]
            steps.append({"op": "place", "target": "bin" if bins else "goal", "xyz": [dst[0], dst[1], max(0.036, float(dst[2]))], "yaw": 0.0})
    elif any(w in low for w in ("pick", "grasp", "grab", "reach", "move")):
        # Blind/camera-less fallback (e.g. dry-run preview without active RGB stream)
        steps = [{"op": "inspect", "xyz": [0.22, 0.0, 0.08]}]
    return {"task": task, "steps": steps}

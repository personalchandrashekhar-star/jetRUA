"""Deterministic offline Turn-0 DAG planner consuming Eyes OBB JSON (color-order aware)."""
from __future__ import annotations

import json
from typing import Any
import numpy as np


def _ordered_colors(text: str) -> list[str]:
    low = text.lower()
    found = [(low.find(c), c) for c in ("red", "blue", "yellow") if c in low]
    return [c for _, c in sorted(found)]


def mock_neon_plan(task: str, obb_json: str, priors: dict[str, Any] | None = None) -> dict[str, Any]:
    obbs = json.loads(obb_json) if isinstance(obb_json, str) else obb_json
    cubes = {o["c"]: o for o in obbs if o["k"] == "cube"}
    bins = [o for o in obbs if o["k"] == "bin"]
    zones = {o["c"]: o for o in obbs if o["k"] == "zone"}
    steps: list[dict[str, Any]] = []
    low = task.lower()
    cols = _ordered_colors(low)

    is_stack = task == "so101_stack_cubes" or "stack" in low
    is_sort = task == "so101_sort_two" or "sort" in low
    is_sweep = task == "so101_push_sweep" or "sweep" in low or ("push" in low and "yellow" in cubes)

    if is_stack and len(cubes) >= 2:
        # Respect explicit color order e.g. "stack blue on red" -> top=blue, base=red; default red on blue
        top_c = cols[0] if (len(cols) >= 2 and cols[0] in cubes and cols[1] in cubes) else ("blue" if (cols == ["blue"] and "blue" in cubes and "red" in cubes) else ("red" if "red" in cubes else next(iter(cubes))))
        base_c = cols[1] if (len(cols) >= 2 and cols[1] in cubes and cols[1] != top_c) else next((c for c in ("blue", "red", "yellow") if c in cubes and c != top_c), top_c)
        top_o, base_o = cubes[top_c], cubes[base_c]
        steps = [
            {"op": "pick", "target": top_c, "xyz": top_o["xyz"], "yaw": top_o["y"], "parallax": True},
            {"op": "place", "target": base_c, "xyz": [base_o["xyz"][0], base_o["xyz"][1], 0.052], "yaw": base_o["y"],
             "stack_align": True, "align_target": base_c},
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
    elif is_sweep and (cols[0] if cols and cols[0] in cubes else "yellow") in cubes:
        sc = cols[0] if (cols and cols[0] in cubes) else "yellow"
        y = cubes[sc]
        zy = zones.get("green") or (bins[0] if bins else {"xyz": [0.24, 0.12, 0.018]})
        steps = [{"op": "sweep", "target": sc, "xyz": y["xyz"], "goal_xyz": zy["xyz"], "yaw": 0.0}]
    elif cubes and bins:
        # Respect requested color ("pick blue cube into bin" vs default "red")
        pick_c = cols[0] if (cols and cols[0] in cubes) else ("red" if "red" in cubes else next(iter(cubes)))
        c, b = cubes[pick_c], bins[0]
        steps = [
            {"op": "pick", "target": pick_c, "xyz": c["xyz"], "yaw": c["y"], "parallax": True},
            {"op": "place", "target": "bin", "xyz": [b["xyz"][0], b["xyz"][1], 0.036], "yaw": 0.0},
        ]
    return {"task": task, "steps": steps}

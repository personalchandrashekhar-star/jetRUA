"""Deterministic 0-token MockNeon oracle consuming ONLY eyes.py OBB JSON."""
from __future__ import annotations

import json
from typing import Any
import numpy as np


def mock_neon_plan(task: str, obb_json: str, priors: dict[str, Any] | None = None) -> dict[str, Any]:
    obbs = json.loads(obb_json) if isinstance(obb_json, str) else obb_json
    cubes = {o["c"]: o for o in obbs if o["k"] == "cube"}
    bins = [o for o in obbs if o["k"] == "bin"]
    zones = {o["c"]: o for o in obbs if o["k"] == "zone"}
    steps: list[dict[str, Any]] = []

    if task == "so101_pick_place" and "red" in cubes and bins:
        c, b = cubes["red"], bins[0]
        steps = [
            {"op": "pick", "target": "red", "xyz": c["xyz"], "yaw": c["y"], "parallax": True},
            {"op": "place", "target": "bin", "xyz": [b["xyz"][0], b["xyz"][1], 0.036], "yaw": 0.0},
        ]
    elif task == "so101_stack_cubes" and "red" in cubes and "blue" in cubes:
        r, b = cubes["red"], cubes["blue"]
        steps = [
            {"op": "pick", "target": "red", "xyz": r["xyz"], "yaw": r["y"], "parallax": True},
            {"op": "place", "target": "blue", "xyz": [b["xyz"][0], b["xyz"][1], 0.052], "yaw": b["y"],
             "stack_align": True, "align_target": "blue"},
        ]
    elif task == "so101_sort_two" and "red" in cubes and "blue" in cubes:
        r, b = cubes["red"], cubes["blue"]
        zr = zones.get("red")
        zb = zones.get("blue")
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
    elif task == "so101_push_sweep" and "yellow" in cubes:
        y = cubes["yellow"]
        zy = zones.get("green") or (bins[0] if bins else {"xyz": [0.24, 0.12, 0.018]})
        steps = [
            {"op": "sweep", "target": "yellow", "xyz": y["xyz"], "goal_xyz": zy["xyz"], "yaw": 0.0},
        ]
    return {"task": task, "steps": steps}

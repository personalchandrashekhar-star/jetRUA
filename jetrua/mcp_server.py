"""Minimal stdio JSON-RPC 2.0 MCP server exposing jetRUA to Claude Code, Codex & Cursor."""
from __future__ import annotations

import gc
import json
import sys
import time
from typing import Any

import mujoco
import numpy as np

from jetrua.llm import active_config, connect
from jetrua.universal import Harness, _clip_qpos, _collect_freeze_dofs, _mink, _trim_ram, load_robot_spec
from reflex.eyes import Eyes
from reflex.sim_bench import SO101BenchEnv, TASKS, query_memory_mb
from reflex.spine import Spine, _probe_rollout_backend

TOOLS = [
    {"name": "jetrua_info", "description": "Inspect jetRUA runtime, active 1-paste LLM, memory, and supported embodiments.",
     "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "jetrua_connect_llm", "description": "Configure Anthropic/OpenAI/Gemini/OpenRouter/Ollama/Ultra from ONE pasted key or URL.",
     "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
     "inputSchema": {"type": "object", "properties": {"key_or_url": {"type": "string"}, "model": {"type": "string"}}, "required": ["key_or_url"]}},
    {"name": "jetrua_load_robot", "description": "Load bimanual_yam, so101, rebot, or any .xml/.urdf/.usd robot articulation.",
     "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
     "inputSchema": {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]}},
    {"name": "jetrua_observe", "description": "Capture overhead/wrist cameras and oriented bounding boxes (OBBs) from SO-101, reBot, YAM, or custom USD/URDF/MJCF.",
     "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
     "inputSchema": {"type": "object", "properties": {"robot": {"type": "string"}, "task": {"type": "string"}, "seed": {"type": "integer"}}}},
    {"name": "jetrua_dryrun_12ms", "description": "Run dual-MjData d_sandbox IK + tabletop/container collision preflight check for [x,y,z].",
     "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
     "inputSchema": {"type": "object", "properties": {"robot": {"type": "string"}, "xyz": {"type": "array", "items": {"type": "number"}}, "yaw": {"type": "number"}, "jaw": {"type": "number"}, "seed": {"type": "integer"}}, "required": ["xyz"]}},
    {"name": "jetrua_run_task", "description": "Execute a Turn-0 + 50Hz closed-loop manipulation task on SO-101, reBot, YAM, or custom USD/URDF/MJCF.",
     "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": True},
     "inputSchema": {"type": "object", "properties": {"robot": {"type": "string"}, "instruction": {"type": "string"}, "seed": {"type": "integer"}}, "required": ["robot"]}},
]


def close_state() -> None:
    """Release any cached resources and trim native heap."""
    _trim_ram()


def handle_rpc(req: dict[str, Any]) -> dict[str, Any] | None:
    mid, method, params = req.get("id"), req.get("method"), req.get("params") or {}
    if method == "notifications/initialized":
        return None
    if method == "initialize":
        res = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "jetrua", "version": "0.1.0"}}
    elif method == "tools/list":
        res = {"tools": TOOLS}
    elif method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        if name == "jetrua_info":
            _trim_ram()
            ram, vram = query_memory_mb()
            payload: Any = {"llm": active_config(), "rollout_backend": _probe_rollout_backend(), "ram_mb": ram, "vram_mb": vram, "tasks": list(TASKS), "robots": ["bimanual_yam", "so101", "rebot", "*.usd/*.urdf/*.xml"]}
        elif name == "jetrua_connect_llm":
            payload = connect(args["key_or_url"], model=args.get("model"))
        elif name == "jetrua_load_robot":
            info = load_robot_spec(args["target"])
            payload = {"kind": info["kind"], "arm_joints": info["arm_joints"], "tcp_site": info["tcp_site"], "wrist_cam": info["wrist_cam"], "top_cam": info["top_cam"]}
            if "env" in info and hasattr(info["env"], "close"):
                info["env"].close()
        elif name == "jetrua_observe":
            robot = str(args.get("robot") or "so101")
            if robot.lower() in ("so101", "so101_pick_place"):
                env = SO101BenchEnv(args.get("task") if args.get("task") in TASKS else "so101_pick_place")
                try:
                    obs = env.reset(seed=int(args.get("seed", 0)))
                    obbs = Eyes(env.nominal_cameras()).extract_top_obbs(obs["top_rgb"])
                    payload = {"obbs": obbs}
                finally:
                    env.close()
                    _trim_ram()
            else:
                spec = load_robot_spec(robot)
                try:
                    if "env" in spec:
                        env_r = spec["env"]
                        obs = env_r.reset(seed=int(args.get("seed", 0)))
                        m, d = env_r.model, env_r.data
                        w, h = env_r.width, env_r.height
                        top_rgb = obs.get(spec["top_cam"], obs.get("top_rgb"))
                        ws = ((0.10, 0.55), (-0.30, 0.30)) if spec["kind"] == "rebot" else ((0.08, 0.36), (-0.22, 0.22))
                    else:
                        m, d = spec["model"], spec["data"]
                        mujoco.mj_resetData(m, d)
                        mujoco.mj_forward(m, d)
                        w, h = 320, 240
                        ren = mujoco.Renderer(m, h, w)
                        try:
                            ren.update_scene(d, camera=spec["top_cam"])
                            top_rgb = ren.render().copy()
                        finally:
                            ren.close()
                        ws = ((0.08, 0.36), (-0.22, 0.22))
                    cid = m.camera(spec["top_cam"]).id
                    obbs = Eyes({"width": w, "height": h, "top_pos": d.cam_xpos[cid], "top_rot": d.cam_xmat[cid].reshape(3, 3), "top_quat": m.cam_quat[cid], "top_fovy": float(m.cam_fovy[cid]), "wrist_fovy": 60.0}, workspace_bounds=ws).extract_top_obbs(top_rgb)
                    payload = {"robot": spec["kind"], "obbs": obbs}
                finally:
                    if "env" in spec and hasattr(spec["env"], "close"):
                        spec["env"].close()
                    _trim_ram()
        elif name == "jetrua_dryrun_12ms":
            robot = str(args.get("robot") or "so101")
            if robot.lower() in ("so101", "so101_pick_place"):
                env = SO101BenchEnv("so101_pick_place")
                try:
                    obs = env.reset(seed=int(args.get("seed", 0)))
                    sp = Spine(env)
                    sp.set_obstacle_obbs(Eyes(env.nominal_cameras()).extract_top_obbs(obs["top_rgb"]))
                    xyz, yaw = np.asarray(args["xyz"], dtype=np.float64), float(args.get("yaw", 0.0))
                    jaw_deg = float(args["jaw"]) if args.get("jaw") is not None else float(sp.jaw_value())
                    jaw_ctrl = sp.jaw_to_ctrl(jaw_deg)
                    wrap90 = bool(args.get("wrap_mod90", False))
                    q_hi, _ = sp.solve_ik(xyz + np.array([0.0, 0.0, 0.065]), yaw, wrap_mod90=wrap90)
                    q, err = sp.solve_ik(xyz, yaw, wrap_mod90=wrap90)
                    safe_table, col_reason = sp._preflight_detail(q, jaw_ctrl)
                    dr = sp.dryrun_waypoints([np.append(q_hi, jaw_ctrl), np.append(q, jaw_ctrl)])
                    payload = {"reachable": bool(safe_table and dr["safe"] and err < 0.01), "safe_above_table": safe_table,
                               "collision": None if safe_table else col_reason, "ik_err_mm": round(err * 1000.0, 2),
                               "safe": bool(safe_table and dr["safe"]), "wall_ms": dr["wall_ms"], "max_disturb_m": dr["max_disturb_m"]}
                finally:
                    env.close()
                    _trim_ram()
            else:
                spec = load_robot_spec(robot)
                try:
                    t_dr0 = time.perf_counter()
                    m = spec["model"]
                    d_sb = mujoco.MjData(m)
                    if "env" in spec:
                        spec["env"].reset(seed=int(args.get("seed", 0)))
                        d_sb.qpos[:], d_sb.ctrl[:] = spec["env"].data.qpos[:], spec["env"].data.ctrl[:]
                    elif spec["kind"] == "rebot":
                        mujoco.mj_resetDataKeyframe(m, d_sb, 0)
                    else:
                        mujoco.mj_resetData(m, d_sb)
                    mujoco.mj_forward(m, d_sb)
                    free_qadr = [int(m.jnt_qposadr[j]) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
                    init_xy = {qa: d_sb.qpos[qa : qa + 2].copy() for qa in free_qadr}
                    xyz = np.asarray(args["xyz"], dtype=np.float64)
                    tcp_site, arm_jnts = spec["tcp_site"], spec["arm_joints"]
                    sid = m.site(tcp_site).id
                    mink = _mink()
                    cfg = mink.Configuration(m)
                    q0 = _clip_qpos(m, d_sb.qpos)
                    if float(np.linalg.norm([q0[m.joint(n).qposadr[0]] for n in arm_jnts])) < 0.1:
                        seed_vals = [float(np.arctan2(xyz[1], max(xyz[0], 0.05))), 0.35, 1.2, 1.4] + [0.0] * max(0, len(arm_jnts) - 4)
                        for idx, n in enumerate(arm_jnts):
                            jid = m.joint(n).id
                            q0[m.joint(n).qposadr[0]] = np.clip(seed_vals[idx], m.jnt_range[jid, 0] + 1e-4, m.jnt_range[jid, 1] - 1e-4) if m.jnt_limited[jid] else seed_vals[idx]
                    cfg.update(q0)
                    ft = mink.FrameTask(tcp_site, "site", position_cost=1.0, orientation_cost=0.0, lm_damping=1e-3)
                    pt = mink.PostureTask(m, cost=1e-2)
                    pt.set_target(q0)
                    freeze = _collect_freeze_dofs(m)
                    constraints = [mink.DofFreezingTask(m, dof_indices=freeze)] if freeze else None
                    limits = [mink.ConfigurationLimit(m)]
                    for _ in range(55):
                        ft.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(cfg.data.site_xmat[sid].reshape(3, 3)), xyz))
                        cfg.integrate_inplace(np.clip(mink.solve_ik(cfg, [ft, pt], dt=0.05, solver="daqp", damping=1e-2, limits=limits, constraints=constraints), -3.0, 3.0), 0.05)
                        if float(np.linalg.norm(cfg.data.site_xpos[sid] - xyz)) < 0.0015:
                            break
                    d_sb.qpos[:] = cfg.q
                    for n in arm_jnts:
                        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
                        if aid >= 0:
                            d_sb.ctrl[aid] = cfg.q[m.joint(n).qposadr[0]]
                    mujoco.mj_forward(m, d_sb)
                    err = float(np.linalg.norm(d_sb.site_xpos[sid] - xyz))
                    arm_bids = {int(m.jnt_bodyid[m.joint(n).id]) for n in arm_jnts}
                    for g_i in range(m.nbody):
                        if int(m.body_parentid[g_i]) in arm_bids:
                            arm_bids.add(g_i)
                    table_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
                    bin_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "bin")
                    table_hit = any(
                        float(c.dist) < -0.003 and (
                            (c.geom1 == table_bid and int(m.geom_bodyid[c.geom2]) in arm_bids)
                            or (c.geom2 == table_bid and int(m.geom_bodyid[c.geom1]) in arm_bids)
                        )
                        for c in d_sb.contact[: d_sb.ncon]
                    ) if table_bid >= 0 else False
                    bin_hit = any(
                        float(c.dist) < -0.0015 and (
                            (int(m.geom_bodyid[c.geom1]) == bin_bid and int(m.geom_bodyid[c.geom2]) in arm_bids)
                            or (int(m.geom_bodyid[c.geom2]) == bin_bid and int(m.geom_bodyid[c.geom1]) in arm_bids)
                        )
                        for c in d_sb.contact[: d_sb.ncon]
                    ) if bin_bid >= 0 else False
                    safe_table = bool(not table_hit and not bin_hit and d_sb.site_xpos[sid][2] >= 0.005)
                    col_reason = "collision:bin_wall" if bin_hit else ("table_contact" if table_hit else ("z_floor" if d_sb.site_xpos[sid][2] < 0.005 else None))
                    mujoco.mj_step(m, d_sb, nstep=6)
                    finite = bool(np.all(np.isfinite(d_sb.qpos)))
                    max_disturb_m = max((float(np.linalg.norm(d_sb.qpos[qa : qa + 2] - xy0)) for qa, xy0 in init_xy.items()), default=0.0) if finite else 9.99
                    wall_ms = round((time.perf_counter() - t_dr0) * 1000.0, 2)
                    payload = {
                        "robot": spec["kind"], "reachable": bool(safe_table and finite and max_disturb_m < 0.05 and err < 0.015),
                        "safe_above_table": safe_table, "collision": col_reason,
                        "ik_err_mm": round(err * 1000.0, 2), "safe": bool(safe_table and finite and max_disturb_m < 0.05),
                        "wall_ms": wall_ms, "max_disturb_m": round(max_disturb_m, 4),
                    }
                finally:
                    if "env" in spec and hasattr(spec["env"], "close"):
                        spec["env"].close()
                    _trim_ram()
        elif name == "jetrua_run_task":
            h = Harness.from_robot(args["robot"])
            try:
                r = h.run(args.get("instruction", "so101_pick_place"), seed=int(args.get("seed", 0)))
                payload = r.__dict__
            finally:
                h.close()
        else:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Unknown tool: {name}"}}
        res = {"content": [{"type": "text", "text": json.dumps(payload, indent=2)}]}
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Unknown method: {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": res}


def serve_stdio() -> int:
    for raw in sys.stdin:
        s = raw.strip()
        if not s:
            continue
        resp = handle_rpc(json.loads(s))
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(serve_stdio())

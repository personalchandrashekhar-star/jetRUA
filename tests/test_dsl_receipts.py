"""Tests for Option 1 (AST-sandboxed Turn-0 Python `robo.*` + Turn-1 escalation) & Option 2 (`move_pose` receipts)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reflex import (
    Eyes,
    SO101BenchEnv,
    Spine,
    execute_policy_code,
    parse_and_clamp_dag,
    validate_policy_ast,
)


def test_ast_security_and_op_budget() -> None:
    for bad in (
        "import os\nos.system('echo hi')",
        "from math import sin",
        "robo._private()",
        "().__class__.__subclasses__()",
        "open('/etc/passwd')",
        "eval('1+1')",
        "class Evil: pass",
    ):
        with pytest.raises(ValueError):
            validate_policy_ast(bad)

    dag_bad = parse_and_clamp_dag({"task": "t", "code": "import os", "steps": [{"op": "inspect", "xyz": [0.22, 0.0, 0.1]}]})
    assert "code" not in dag_bad and len(dag_bad["steps"]) == 1

    dag_fenced = parse_and_clamp_dag('```python\nr = robo.find("red")\n```', task_fallback="custom")
    assert "code" in dag_fenced and 'robo.find("red")' in dag_fenced["code"]

    env = SO101BenchEnv("so101_pick_place", width=320, height=240)
    try:
        env.reset(seed=0)
        spine = Spine(env)
        t0 = time.perf_counter()
        res = execute_policy_code("while True:\n    x = 1", spine, max_ops=64)
        assert time.perf_counter() - t0 < 1.0
        assert res["escalated"] is True and "max_ops_exceeded" in res["escalate_reason"]
    finally:
        env.close()


def test_move_pose_receipts_and_no_privileged_leak() -> None:
    env = SO101BenchEnv("so101_pick_place", width=320, height=240)
    try:
        env.reset(seed=0)
        spine = Spine(env, z_floor_m=0.02, keepout_boxes=[([0.18, -0.05, 0.0], [0.26, 0.05, 0.20])])

        rec_ko = spine.move_pose([0.22, 0.0, 0.08])
        assert rec_ko["ok"] is False and rec_ko["collision"] == "keepout" and "ik_err_mm" in rec_ko

        rec_fl = spine.move_pose([0.22, 0.12, 0.005])
        assert rec_fl["ok"] is False and rec_fl["collision"] == "z_floor"

        rec_ok = spine.move_pose([0.22, 0.12, 0.09], jaw=50.0)
        assert rec_ok["ok"] is True and rec_ok["collision"] is None and rec_ok["ik_err_mm"] < 10.0
        assert spine.last_receipt == rec_ok

        # Verify _preflight_detail keeps sandbox free objects parked at <= -5.0 (zero privileged state leak)
        q_safe, _ = spine.solve_ik(np.array([0.22, 0.12, 0.09]), 0.0)
        ok, reason = spine._preflight_detail(q_safe, spine.jaw_lo)
        assert ok is True and reason == "ok"
        for qa in spine._sandbox_free_qadr:
            assert float(spine.d_sandbox.qpos[qa]) <= -5.0
    finally:
        env.close()


def test_turn0_python_policy_and_turn1_escalation_live_mujoco() -> None:
    env = SO101BenchEnv("so101_pick_place", width=320, height=240)
    try:
        env.reset(seed=0)
        # Align nominal camera with actual reset camera so top-down OBB pose matches cube center without parallax scan
        cid = env.top_cam_id
        cams = {**env.nominal_cameras(), "top_pos": env.model.cam_pos[cid].copy(), "top_quat": env.model.cam_quat[cid].copy()}
        eyes = Eyes(cams)
        spine = Spine(env)

        code_turn0 = (
            'c = robo.find("red")\n'
            'robo.pose([c["xyz"][0], c["xyz"][1], 0.08], yaw=c["yaw"], jaw=58.0, wrap_mod90=True)\n'
            'robo.pose([c["xyz"][0] - 0.012, c["xyz"][1], 0.0175], yaw=c["yaw"], jaw=58.0, speed=0.09, wrap_mod90=True)\n'
            'r = robo.grasp()\n'
            'if r["held"]:\n'
            '    robo.place("bin")\n'
            'else:\n'
            '    robo.escalate("missed_cube")\n'
        )
        dag = parse_and_clamp_dag({"task": "custom", "code": code_turn0})
        assert "code" in dag
        calls = [0]

        def _replan(_obs_now: dict, _misses: int) -> dict:
            calls[0] += 1
            return {}

        res = spine.execute_dag(dag, eyes=eyes, replan_fn=_replan)
        assert res["escalated"] is False and res["misses"] == 0 and calls[0] == 0
        ok, msg = env.check_success()
        assert ok is True, msg

        # Verify robo.escalate fires replan_fn exactly once with receipts + escalate_reason and recovers on Turn 1
        env.reset(seed=0)
        replan_seen: list[dict] = []

        def _replan_once(obs_now: dict, misses: int) -> dict:
            replan_seen.append({"misses": misses, "reason": obs_now.get("escalate_reason"), "receipts": list(obs_now.get("receipts", []))})
            return {"task": "custom", "code": 'r = robo.pick("red")\nif r["held"]:\n    robo.place("bin")\n'}

        esc_dag = parse_and_clamp_dag({
            "task": "custom",
            "code": 'robo.pose([0.22, 0.12, 0.09], jaw=58.0)\nrobo.escalate("missed_rim")\n',
        })
        res2 = spine.execute_dag(esc_dag, eyes=eyes, replan_fn=_replan_once)
        assert len(replan_seen) == 1
        assert replan_seen[0]["reason"] == "missed_rim"
        assert any("pose" in line for line in replan_seen[0]["receipts"])
        assert res2["escalated"] is False
        ok2, msg2 = env.check_success()
        assert ok2 is True, msg2

        # Verify replan_fn never loops past 1 retry even if Turn-1 also escalates
        replan_count = [0]
        def _replan_escalate(_obs_now: dict, _misses: int) -> dict:
            replan_count[0] += 1
            return {"task": "custom", "code": 'robo.escalate("still_stuck")'}
        res3 = spine.execute_dag(esc_dag, eyes=eyes, replan_fn=_replan_escalate)
        assert replan_count[0] == 1 and res3["escalated"] is True and res3["escalate_reason"] == "still_stuck"

        # Verify RoboProxy._resolve_target preserves wrap_mod90=False from elongated non-cube OBBs
        from reflex.dsl import RoboProxy
        proxy = RoboProxy(spine, eyes=eyes)
        _, yaw_b, _, _, w90_b = proxy._resolve_target({"kind": "object", "color": "object", "xyz": [0.22, -0.04, 0.018], "yaw": -0.91, "wrap_mod90": False}, for_pick=True)
        assert w90_b is False and abs(yaw_b - (-0.91)) < 1e-4
    finally:
        env.close()


def test_redteam_sandbox_escapes_lan_llm_orange_purple_and_bin_keepout() -> None:
    import urllib.error
    import urllib.request
    from jetrua.llm import validate_endpoint_url
    from jetrua.mock_oracle import mock_neon_plan
    from jetrua.viewer import start_viewer_server

    # 1. Public attribute escape, attribute write, pow/lshift/mult & comprehension bombs blocked
    for exploit in (
        "robo.spine.z_floor_m = -99.0",
        "x = robo.spine",
        "x = robo.eyes",
        "x = robo.ws_lo",
        "robo = 123",
        "x = 10 ** 10000000",
        "x = 1 << 100000",
        "x = [0] * 100000000",
    ):
        with pytest.raises(ValueError):
            validate_policy_ast(exploit)

    # 2. LAN / Tailscale / Docker local http:// allowed; public http:// & cloud key exfil rejected
    for ok_url in (
        "http://192.168.1.42:11434/v1/chat/completions",
        "http://10.0.0.15:8000/v1/chat/completions",
        "http://100.92.14.8:11434/v1/chat/completions",
        "http://dgx.tailnet.ts.net:8000/v1/chat/completions",
        "http://host.docker.internal:11434/v1/chat/completions",
    ):
        assert validate_endpoint_url("local", ok_url) == ok_url
    with pytest.raises(ValueError):
        validate_endpoint_url("local", "http://93.184.216.34:11434/v1/chat/completions")
    with pytest.raises(ValueError):
        validate_endpoint_url("openai", "https://evil.example.com/v1/chat/completions")

    # 3. Comprehension CPU bomb bounded by _guard_iter + bin_wall RGB keepout + orange/purple cubes
    env = SO101BenchEnv("so101_pick_place", width=320, height=240)
    try:
        obs = env.reset(seed=0)
        spine = Spine(env)
        t0 = time.perf_counter()
        res_comp = execute_policy_code("a = [x + y for x in range(30) for y in range(30)]", spine, max_ops=40)
        assert time.perf_counter() - t0 < 0.5
        assert res_comp["escalated"] is True and "max_ops_exceeded" in res_comp["escalate_reason"]

        # Runtime pow/mult bombs via variables also caught cleanly
        res_pow = execute_policy_code("e = 5000\nx = 10 ** e", spine)
        assert res_pow["escalated"] is True and "pow_exponent_exceeded" in res_pow["escalate_reason"]

        # Camera-observed bin walls block low horizontal collisions when not picking the bin
        cid = env.top_cam_id
        eyes = Eyes({**env.nominal_cameras(), "top_pos": env.data.cam_xpos[cid].copy(), "top_rot": env.data.cam_xmat[cid].reshape(3, 3)})
        obbs = eyes.extract_top_obbs(obs["top_rgb"])
        bin_obb = next(o for o in obbs if o["kind"] == "bin")
        spine.set_obstacle_obbs(obbs, active_target="red")
        rim_xy = bin_obb["rim_xyz"][:2]
        rec_wall = spine.move_pose([rim_xy[0], rim_xy[1], 0.018])
        assert rec_wall["ok"] is False and rec_wall["collision"] == "collision:bin_wall"
        spine.set_obstacle_obbs(None)

        # Recolor red -> orange and blue -> purple in MuJoCo and verify Eyes + mock_neon_plan + Spine stack
        env.task = "so101_stack_cubes"
        obs = env.reset(seed=2)
        env.model.mat("red_cube_mat").rgba[:] = [1.0, 0.42, 0.04, 1.0]     # orange
        env.model.mat("blue_cube_mat").rgba[:] = [0.68, 0.18, 0.88, 1.0]   # purple
        obs = env.observe()
        eyes_op = Eyes({**env.nominal_cameras(), "top_pos": env.data.cam_xpos[cid].copy(), "top_rot": env.data.cam_xmat[cid].reshape(3, 3)})
        obbs_op = eyes_op.extract_top_obbs(obs["top_rgb"])
        cols_seen = {o["color"] for o in obbs_op if o["kind"] == "cube"}
        assert "orange" in cols_seen and "purple" in cols_seen
        _, oj_op = eyes_op.build_turn0_packet(obs["top_rgb"], obs["wrist_rgb"], obbs_op)
        dag_op = mock_neon_plan("stack orange cube on top of purple cube", oj_op)
        assert dag_op["steps"][0]["target"] == "orange" and dag_op["steps"][1]["align_target"] == "purple"
    finally:
        env.close()

    # 4. Viewer blocks cross-origin CSRF POSTs and arbitrary filesystem paths on /api/robot
    srv, rt, url = start_viewer_server(port=0, probe_hw=False)
    try:
        evil_req = urllib.request.Request(
            url + "/api/prompt",
            data=b'{"prompt":"so101_pick_place"}',
            headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(evil_req, timeout=4.0)
        assert exc_info.value.code == 403

        arb_req = urllib.request.Request(
            url + "/api/robot",
            data=b'{"robot":"/etc/passwd.urdf"}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_arb:
            urllib.request.urlopen(arb_req, timeout=4.0)
        assert exc_arb.value.code == 400
    finally:
        srv.shutdown()
        rt.close()


def test_lightweight_parallel_rollout_grabcut_webp_and_joint_sag_priors(tmp_path: Path) -> None:
    import cv2
    from jetrua.llm import connect
    from reflex.brain import Brain

    # 1. Parallel CPU mujoco.rollout 16-angle push screening + 0 privileged state leak
    env = SO101BenchEnv("so101_sort_two", width=320, height=240)
    try:
        obs = env.reset(seed=0)
        spine = Spine(env)
        eyes = Eyes(env.nominal_cameras())
        ps, pe, yaw, meta = spine.plan_singulate_rollout(np.array([0.23, -0.02]), np.array([-0.5, -0.86]), peer_xy=np.array([0.25, 0.01]))
        assert meta["backend"] == "mujoco-rollout" and meta["candidates"] >= 8 and meta["pred_sep_m"] > 0.065
        assert 0.12 <= float(ps[0]) <= 0.33 and 0.12 <= float(pe[0]) <= 0.33 and np.isfinite(yaw)
        for qa in spine._sandbox_free_qadr:
            assert float(spine.d_sandbox.qpos[qa]) <= -5.0

        # 2. Zero-weight 128x128 GrabCut silhouette + minor-axis yaw on textured wood-grain background
        rng = np.random.default_rng(7)
        wood = np.clip(np.array([185, 148, 108], dtype=np.float32) + rng.normal(0, 12, (240, 320, 3)), 0, 255).astype(np.uint8)
        pts = cv2.boxPoints(((160.0, 125.0), (54.0, 16.0), 35.0)).astype(np.int32)
        cv2.fillConvexPoly(wood, pts, (55, 62, 72))
        gc = eyes.segment_box_2d_grabcut(wood, [380, 380, 660, 620])
        assert gc is not None and gc["wrap_mod90"] is False and abs(gc["uv"][0] - 160.0) < 4.0

        # 3. 384x384 WebP Turn-0 packet (>2.5x smaller) + 2B local VLM preset ("moondream")
        jpg_b, _ = eyes.build_turn0_packet(obs["top_rgb"], obs["wrist_rgb"], [], use_webp=False)
        webp_b, _ = eyes.build_turn0_packet(obs["top_rgb"], obs["wrist_rgb"], [], use_webp=True)
        assert webp_b[:4] == b"RIFF" and len(webp_b) * 2 < len(jpg_b)
        cfg_m = connect("moondream", env_path=tmp_path / ".env")
        assert cfg_m["provider"] == "local" and cfg_m["model"] == "moondream:latest"

        # 4. Encoder joint_sag_rad EMA update & Canary rollback in priors.json
        br = Brain(priors_path=tmp_path / "sag_priors.json")
        p_sag = br.update_priors_sync(True, {"misses": 0, "grasp_history": [{"held": True, "triangulated": True, "raw_xy": [0.22, 0.0], "fk_xy": [0.22, 0.0], "joint_sag_rad": [0.0, 0.04, 0.03, 0.0, 0.0]}]}, [])
        assert len(p_sag["active"]["joint_sag_rad"]) == 5 and p_sag["active"]["joint_sag_rad"][1] > 0.01
    finally:
        env.close()


def test_redteam_rim_grasp_open_air_held_volumetric_bin_and_str_bombs() -> None:
    import json
    from jetrua.mcp_server import handle_rpc

    env = SO101BenchEnv("so101_pick_place", width=320, height=240)
    try:
        obs = env.reset(seed=0)
        cid = env.top_cam_id
        eyes = Eyes({**env.nominal_cameras(), "top_pos": env.data.cam_xpos[cid].copy(), "top_rot": env.data.cam_xmat[cid].reshape(3, 3)})
        spine = Spine(env)

        # 1. Open jaw in empty air MUST report held=False in both move_pose and robo.state()
        r_air = spine.move_pose([0.22, 0.0, 0.12], jaw=58.0)
        assert r_air["ok"] is True and r_air["held"] is False
        res_st = execute_policy_code('s = robo.state()\nassert s["held"] is False', spine, eyes=eyes)
        assert res_st["escalated"] is False

        # 2. Standalone Spine.move_pose & MCP jetrua_dryrun_12ms catch volumetric open-jaw bin wall collisions
        obs_mcp = json.loads(handle_rpc({"id": 1, "method": "tools/call", "params": {"name": "jetrua_observe", "arguments": {"robot": "so101", "seed": 0}}})["result"]["content"][0]["text"])
        b_mcp = next(o for o in obs_mcp["obbs"] if o["kind"] == "bin")
        bx, by = b_mcp["xyz"][:2]
        sp_auto = Spine(env)
        r_vol = sp_auto.move_pose([bx, by - 0.044, 0.018], yaw=1.57, jaw=58.0)
        assert r_vol["ok"] is False and r_vol["collision"] == "collision:bin_wall"
        for qa in sp_auto._sandbox_free_qadr:
            assert float(sp_auto.d_sandbox.qpos[qa]) <= -5.0

        dr_mcp = json.loads(handle_rpc({"id": 2, "method": "tools/call", "params": {"name": "jetrua_dryrun_12ms", "arguments": {"robot": "so101", "xyz": [bx, by - 0.044, 0.018], "yaw": 1.57, "jaw": 58.0, "seed": 0}}})["result"]["content"][0]["text"])
        assert dr_mcp["safe"] is False and dr_mcp["reachable"] is False and dr_mcp["collision"] == "collision:bin_wall"

        # 3. robo.find("bin") -> robo.pose(rim_xyz) -> robo.grasp(thin_rim=True) succeeds & records grasp_history
        code_rim = (
            'b = robo.find("bin")\n'
            'r = robo.pose(b["rim_xyz"], yaw=b["rim_yaw"], jaw=58.0)\n'
            'assert r["ok"] is True\n'
            'g = robo.grasp(thin_rim=True)\n'
            'assert g["held"] is True\n'
        )
        res_rim = spine.execute_dag({"task": "rim_hold", "code": code_rim}, eyes=eyes)
        assert res_rim["escalated"] is False and len(res_rim["grasp_history"]) == 1
        assert res_rim["grasp_history"][0]["held"] is True and res_rim["ep_cam_delta"] == [0.0, 0.0]

        # 4. String/list doubling, .replace(), +=, f-string, %, sum(..., []), := & nested print memory bombs blocked
        for ast_bad in ('s = "x" * 256\ns = s.replace("x", s)', "if (x := 1):\n    pass"):
            with pytest.raises(ValueError):
                validate_policy_ast(ast_bad)
        t0 = time.perf_counter()
        for rt_bomb in (
            "s = [0] * 256\nfor _ in range(18):\n    s = s + s",
            's = "x" * 256\nfor _ in range(18):\n    s += s',
            's = "x" * 256\nfor _ in range(10):\n    s = f"{s}{s}"',
            's = "x" * 256\nfor _ in range(10):\n    s = "%s%s" % (s, s)',
            "s = [0] * 128\nx = sum([s, s, s, s, s], [])",
            's = "x" * 200\nfor _ in range(6):\n    s = [s, s]\nprint(s)',
            "b = 10 ** 9\nx = 2 ** b",
        ):
            r_b = execute_policy_code(rt_bomb, spine)
            assert r_b["escalated"] is True
        assert time.perf_counter() - t0 < 1.0
    finally:
        env.close()


def test_50hz_mid_motion_pursuit_drop_tug_and_lerobot_skill_bridge() -> None:
    import mujoco
    from jetrua.mock_oracle import mock_neon_plan
    from jetrua.universal import Harness

    env = SO101BenchEnv("so101_pick_place", width=320, height=240)
    try:
        # 1. Moving target mid-reach pursuit (+4.2 cm Y nudge during descent)
        env.reset(seed=0)
        cid = env.top_cam_id
        eyes = Eyes({**env.nominal_cameras(), "top_pos": env.data.cam_xpos[cid].copy(), "top_rot": env.data.cam_xmat[cid].reshape(3, 3)})
        sp = Spine(env)
        qa_r = int(env.model.jnt_qposadr[env.model.body_jntadr[env.model.body("cube_red").id]])
        nudged = [False]
        orig_step = env.step_ctrl

        def _nudge_step(q_rad: np.ndarray) -> None:
            orig_step(q_rad)
            if not nudged[0] and env.ctrl_steps > 110 and env.data.site_xpos[sp.site_id][2] < 0.085 and float(np.linalg.norm(env.data.site_xpos[sp.site_id][:2] - env.data.xpos[env.model.body("cube_red").id][:2])) < 0.04:
                nudged[0] = True
                env.data.qpos[qa_r + 1] += 0.042
                mujoco.mj_forward(env.model, env.data)

        env.step_ctrl = _nudge_step  # type: ignore[method-assign]
        res_p = sp.execute_dag({"task": "pursuit", "code": 'r = robo.pick("red", pursuit=True)\nassert r["held"]\nrobo.place("bin")'}, eyes=eyes)
        ok_p, msg_p = env.check_success()
        assert nudged[0] and not res_p["escalated"] and ok_p, msg_p

        # 2. Mid-transfer drop preemption + _verify_recover auto-recovery
        env.reset(seed=0)
        eyes = Eyes({**env.nominal_cameras(), "top_pos": env.data.cam_xpos[cid].copy(), "top_rot": env.data.cam_xmat[cid].reshape(3, 3)})
        sp2 = Spine(env)
        dropped_trig = [False]
        orig2 = env.step_ctrl

        def _knock_step(q_rad: np.ndarray) -> None:
            orig2(q_rad)
            if not dropped_trig[0] and sp2.is_holding() and env.data.site_xpos[sp2.site_id][1] > 0.02:
                dropped_trig[0] = True
                env.data.qpos[qa_r : qa_r + 3] = [0.22, -0.05, 0.0175]
                mujoco.mj_forward(env.model, env.data)

        env.step_ctrl = _knock_step  # type: ignore[method-assign]
        obbs2 = eyes.extract_top_obbs(env.observe()["top_rgb"])
        _, oj2 = eyes.build_turn0_packet(env.observe()["top_rgb"], env.observe()["wrist_rgb"], obbs2)
        sp2.execute_dag(mock_neon_plan("so101_pick_place", oj2), eyes=eyes)
        ok_d, msg_d = env.check_success()
        assert dropped_trig[0] and ok_d, msg_d

        # 3. External human tug compliance yield (< 15 ticks when arm is held still)
        env.reset(seed=0)
        sp3 = Spine(env)
        q_freeze = env.data.qpos[sp3.qadr[: sp3.n_arm]].copy()
        orig3 = env.step_ctrl

        def _tug_step(q_rad: np.ndarray) -> None:
            orig3(q_rad)
            env.data.qpos[sp3.qadr[: sp3.n_arm]] = q_freeze

        env.step_ctrl = _tug_step  # type: ignore[method-assign]
        rec_tug = sp3.move_pose([0.24, 0.12, 0.10], jaw=58.0)
        assert rec_tug["ok"] is False and rec_tug["collision"] == "external_tug"
    finally:
        env.close()

    # 4. Pluggable robo.skill() bridge (callable + LeRobot .select_action) under d_sandbox guard
    h = Harness.from_robot("so101")
    try:
        def _reach_skill(obs: dict) -> dict:
            if float(np.linalg.norm(obs["tcp_xyz"] - np.array([0.25, 0.0, 0.14]))) < 0.02:
                return {"done": True}
            return {"xyz": [0.25, 0.0, 0.14], "jaw": 58.0}

        class _UnsafeLeRobotSkill:
            def select_action(self, obs: dict) -> dict:
                return {"xyz": [0.24, 0.0, -0.08], "jaw": 58.0}

        h.register_skill("servo_reach", _reach_skill)
        h.register_skill("unsafe_net", _UnsafeLeRobotSkill())
        h.register_skill("nan_net", lambda _obs: {"xyz": [float("nan"), 0.0, 0.14], "jaw": 58.0})
        h.register_skill("short_arr_net", lambda _obs: [0.0, 0.0])
        r_ok = h.run('robo.skill("servo_reach", steps=45)')
        r_bad = h.run('rec = robo.skill("unsafe_net", steps=5)\nif not rec["ok"]:\n    robo.escalate(rec["collision"])')
        r_nan = h.run('rec = robo.skill("nan_net", steps=5)\nassert rec["ok"] is False and rec["collision"] == "invalid_action"')
        r_short = h.run('rec = robo.skill("short_arr_net", steps=5)\nassert rec["ok"] is False and rec["collision"] == "invalid_action"')
        assert r_ok.success is True and r_bad.success is False
        assert r_nan.success is False and "ok=False" in r_nan.details
        assert r_short.success is False and "ok=False" in r_short.details
    finally:
        h.close()


def test_dryrun_no_ground_truth_leak_and_true_fk_xy() -> None:
    import mujoco

    env = SO101BenchEnv("so101_pick_place", width=320, height=240)
    try:
        env.reset(seed=0)
        sp = Spine(env)
        qa_r = int(env.model.jnt_qposadr[env.model.body_jntadr[env.model.body("cube_red").id]])
        env.data.qpos[qa_r : qa_r + 3] = [0.22, -0.02, 0.0175]
        mujoco.mj_forward(env.model, env.data)

        q0, _ = sp.solve_ik(np.array([0.175, -0.02, 0.018]), 0.0)
        sp.move_to_joints(q0, sp.cfg.jaw_min)
        q1, _ = sp.solve_ik(np.array([0.27, -0.02, 0.018]), 0.0)
        j_c = sp.jaw_to_ctrl(sp.cfg.jaw_min)
        wps = [np.append(0.5 * (q0 + q1), j_c), np.append(q1, j_c)]

        # Without RGB OBB registration, d_real free-body pose must NOT leak into dryrun_waypoints
        sp.set_obstacle_obbs([], active_target=None)
        dr_blind = sp.dryrun_waypoints(wps, substeps=35)
        assert dr_blind["ok"] is True and dr_blind["max_disturb_m"] == 0.0

        # With RGB OBB registration, sandbox places obstacle at the RGB OBB XY and detects sweep contact
        sp.set_obstacle_obbs([{"kind": "cube", "color": "blue", "xyz": [0.22, -0.02, 0.0175]}], active_target="red")
        dr_obs = sp.dryrun_waypoints(wps, substeps=35)
        assert dr_obs["ok"] is True and dr_obs["max_disturb_m"] > 0.01

        # Verify grasp_history logs true FK at grasp stall distinct from a perturbed nominal xyz[:2]
        sp.set_obstacle_obbs([], active_target=None)
        env.reset(seed=0)
        env.data.qpos[qa_r : qa_r + 3] = [0.22, -0.02, 0.0175]
        mujoco.mj_forward(env.model, env.data)
        held, _ = sp.pick(np.array([0.224, -0.016, 0.0175]), 0.0, parallax=False, target_hint="red")
        assert held is True and sp.grasp_history
        gh = sp.grasp_history[-1]
        assert abs(gh["fk_xy"][0] - gh["triang_xy"][0]) > 0.001 or abs(gh["fk_xy"][1] - gh["triang_xy"][1]) > 0.001
    finally:
        env.close()

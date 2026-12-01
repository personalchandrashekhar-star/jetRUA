"""Tests for 1-paste LLM, Bimanual YAM, reBot B601, LeRobot, binary OpenUSD (.usdc/.usda) & MCP server."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jetrua
from jetrua.llm import connect, detect_provider, validate_endpoint_url
from jetrua.mcp_server import close_state, handle_rpc
from jetrua.universal import ROBOT_SPECS, RebotArena, load_robot_spec


def test_one_paste_llm_autodetect(tmp_path: Path) -> None:
    assert detect_provider("sk-ant-api03-abcdef123456")[0] == "anthropic"
    assert detect_provider("sk-or-v1-abcdef123456")[0] == "openrouter"
    assert detect_provider("sk-proj-abcdef123456")[0] == "openai"
    assert detect_provider("AIzaSyDummyKey1234567")[0] == "gemini"
    assert detect_provider("http://localhost:11434/v1")[0] == "local"
    assert detect_provider("local")[0] == "local"
    assert detect_provider("vllm")[0] == "local"
    assert detect_provider("ultra")[0] == "ultra"

    res_ol = connect("ollama", env_path=tmp_path / ".env.ol")
    assert res_ol["provider"] == "local" and res_ol["model"] == "qwen2.5:3b"

    res = connect("sk-ant-testkey1234567890", env_path=tmp_path / ".env")
    assert res["ok"] is True and res["provider"] == "anthropic"
    assert (tmp_path / ".env").exists()

    # Canonical endpoint allowlist prevents credential exfiltration to arbitrary hosts
    assert validate_endpoint_url("gemini", "https://generativelanguage.googleapis.com/v1beta/models").startswith("https://")
    for bad_prov, bad_url in (("gemini", "https://evil.example.com"), ("anthropic", "http://api.anthropic.com/v1/messages"), ("local", "http://evil.example.com/v1")):
        try:
            validate_endpoint_url(bad_prov, bad_url)
            assert False, f"Expected ValueError for {(bad_prov, bad_url)}"
        except ValueError:
            pass


def test_mcp_stdio_rpc_roundtrip() -> None:
    init = handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init["result"]["serverInfo"]["name"] == "jetrua"
    tools = handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    names = {t["name"] for t in tools["result"]["tools"]}
    assert {"jetrua_info", "jetrua_connect_llm", "jetrua_load_robot", "jetrua_run_task"} <= names
    for t in tools["result"]["tools"]:
        ann = t.get("annotations") or {}
        assert {"readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"} <= set(ann)
        assert all(isinstance(ann[k], bool) for k in ("readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"))
    info = handle_rpc({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "jetrua_info", "arguments": {}}})
    parsed = json.loads(info["result"]["content"][0]["text"])
    assert "robots" in parsed and parsed["ram_mb"] < 1000.0
    dry = handle_rpc({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "jetrua_dryrun_12ms", "arguments": {"xyz": [0.22, 0.0, 0.018]}}})
    assert json.loads(dry["result"]["content"][0]["text"])["reachable"] is True
    obs = handle_rpc({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "jetrua_observe", "arguments": {"seed": 0}}})
    assert len(json.loads(obs["result"]["content"][0]["text"])["obbs"]) >= 1
    close_state()


def test_bimanual_yam_packing_and_sorting() -> None:
    h = jetrua.Harness.from_robot("bimanual_yam")
    try:
        r_pack0 = h.run("pack the boxes into the bin", seed=0)
        r_pack7 = h.run("pack the boxes into the bin", seed=7)
        r_sort = h.run("sort shapes into the board", seed=1)
        assert r_pack0.success is True and r_pack0.robot == "bimanual_yam" and r_pack0.task == "packing"
        assert r_pack7.success is True and r_pack7.robot == "bimanual_yam" and r_pack7.task == "packing"
        assert r_sort.success is True and r_sort.task == "shape_sorting"
        obs = h.backend["env"].observe()
        assert obs["persp_cam"].shape == (480, 640, 3)
        assert obs["left_wrist_cam"].shape == (480, 640, 3) and obs["right_wrist_cam"].shape == (480, 640, 3)
    finally:
        h.close()


def test_rebot_b601_pick_and_place() -> None:
    assert "rebot" in ROBOT_SPECS
    h = jetrua.Harness.from_robot("rebot")
    try:
        assert isinstance(h.backend["env"], RebotArena)
        res = h.run("pick red and blue cubes into tray", seed=0)
        assert res.success is True and res.robot == "rebot", res.details
        ok, msg = h.backend["env"].check_success()
        assert ok is True, msg
        obs = h.backend["env"].observe()
        assert obs["persp_cam"].shape == (480, 640, 3)
        assert obs["top_cam"].shape == (480, 640, 3)
        assert obs["wrist_cam"].shape == (480, 640, 3)
    finally:
        h.close()


def test_openusd_and_lerobot_adapters(tmp_path: Path) -> None:
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    # 1. Real binary .usdc OpenUSD stage creation + pxr traversal + closed-loop mink pick/lift
    usdc_file = tmp_path / "arm_robot.usdc"
    stage = Usd.Stage.CreateNew(str(usdc_file))
    UsdGeom.Xform.Define(stage, "/Robot")
    link_specs = [
        ("link1", (0.0, 0.0, 0.06), "Z", (-160.0, 160.0), 0.5, "capsule", 0.024, 0.06),
        ("link2", (0.0, 0.0, 0.08), "Y", (-150.0, 150.0), 0.8, "capsule", 0.022, 0.12),
        ("link3", (0.0, 0.0, 0.14), "Y", (-150.0, 150.0), 0.6, "capsule", 0.020, 0.12),
        ("link4", (0.0, 0.0, 0.14), "Y", (-150.0, 150.0), 0.3, "cube", 0.032, 0.0),
    ]
    parent = "/Robot"
    for idx, (lname, tr, ax, (lo, hi), mass, gtype, r_or_sz, h) in enumerate(link_specs, 1):
        lp = f"{parent}/{lname}"
        xf = UsdGeom.Xform.Define(stage, lp)
        xf.AddTranslateOp().Set(Gf.Vec3d(*tr))
        UsdPhysics.MassAPI.Apply(xf.GetPrim()).CreateMassAttr(mass)
        if gtype == "capsule":
            cap = UsdGeom.Capsule.Define(stage, f"{lp}/geom")
            cap.CreateRadiusAttr(r_or_sz)
            cap.CreateHeightAttr(h)
            cap.CreateAxisAttr("Z")
        else:
            cb = UsdGeom.Cube.Define(stage, f"{lp}/geom")
            cb.CreateSizeAttr(r_or_sz)
        jp = UsdPhysics.RevoluteJoint.Define(stage, f"{lp}/j{idx}")
        jp.CreateAxisAttr(ax)
        jp.CreateLowerLimitAttr(lo)
        jp.CreateUpperLimitAttr(hi)
        parent = lp
    stage.GetRootLayer().Save()

    h_usdc = jetrua.from_robot(usdc_file)
    try:
        res_usdc = h_usdc.run("pick and lift red cube")
        assert res_usdc.success is True and "usdc" in res_usdc.robot
        assert "joints=4" in res_usdc.details and "eyes_top_cam" in res_usdc.details
    finally:
        h_usdc.close()

    # 2. Minimal ASCII .usda stage also executes honestly
    usd_file = tmp_path / "custom_franka.usda"
    usd_file.write_text(
        '#usda 1.0\ndef Xform "Panda" {\n'
        '  def PhysicsRevoluteJoint "j1" {}\n  def PhysicsRevoluteJoint "j2" {}\n'
        '  def PhysicsRevoluteJoint "j3" {}\n  def PhysicsRevoluteJoint "j4" {}\n}\n'
    )
    h_usd = jetrua.from_robot(usd_file)
    try:
        res_usd = h_usd.run("reach target")
        assert res_usd.success is True and "usd" in res_usd.robot and "joints=4" in res_usd.details
    finally:
        h_usd.close()

    spec = load_robot_spec("so101")
    spec["env"].close()
    del h_usdc, h_usd, spec

    # 3. Corrupt binary .usdc raises ValueError cleanly
    bad_usdc = tmp_path / "corrupt_robot.usdc"
    bad_usdc.write_bytes(b"PXR-USDC\x00\x01binary")
    try:
        jetrua.from_robot(bad_usdc)
        assert False, "Expected ValueError on corrupt .usdc"
    except ValueError:
        pass

    # 4. Honest LeRobot adapter: unverified HW vs verified check_success()
    class _UnverifiedLeRobot:
        def __init__(self) -> None:
            self.actions: list[dict[str, float]] = []

        def get_observation(self):
            return {"shoulder_pan.pos": 0.0, "shoulder_lift.pos": 0.0}

        def send_action(self, act):
            self.actions.append(act)
            return act

    unver = _UnverifiedLeRobot()
    h_unver = jetrua.Harness.from_lerobot(unver)
    h_unver.brain.priors_path = tmp_path / "lr_unver_priors.json"
    try:
        r_lr_unver = h_unver.run("inspect")
        assert len(unver.actions) >= 1
        assert r_lr_unver.success is False and r_lr_unver.robot == "lerobot"
        assert "actions_dispatched_unverified_hw" in r_lr_unver.details
    finally:
        h_unver.close()

    class _VerifiedLeRobot(_UnverifiedLeRobot):
        def check_success(self) -> bool:
            return len(self.actions) >= 1

    ver = _VerifiedLeRobot()
    h_ver = jetrua.Harness.from_lerobot(ver)
    h_ver.brain.priors_path = tmp_path / "lr_ver_priors.json"
    try:
        r_lr_ver = h_ver.run("inspect")
        assert len(ver.actions) >= 1 and r_lr_ver.success is True
    finally:
        h_ver.close()


def test_lerobot_full_arm_physics_pick_place(tmp_path: Path) -> None:
    from reflex.sim_bench import JOINTS, SO101BenchEnv

    class _PhysicsLeRobotHW:
        def __init__(self, env: SO101BenchEnv) -> None:
            self.env = env
            self.actions: list[dict[str, float]] = []

        def get_observation(self) -> dict[str, object]:
            obs = self.env.observe()
            deg = np.rad2deg(obs["q_rad"])
            out: dict[str, object] = {f"{j}.pos": float(deg[i]) for i, j in enumerate(JOINTS)}
            out["observation.images.top"] = obs["top_rgb"]
            out["observation.images.wrist"] = obs["wrist_rgb"]
            return out

        def send_action(self, action: dict[str, float]) -> dict[str, float]:
            self.actions.append(dict(action))
            deg = np.array([float(action[f"{j}.pos"]) for j in JOINTS], dtype=np.float64)
            self.env.step_ctrl(np.deg2rad(deg))
            return action

        def check_success(self) -> bool:
            return bool(self.env.check_success()[0])

    env = SO101BenchEnv("so101_pick_place")
    env.reset(seed=0)
    hw = _PhysicsLeRobotHW(env)
    h = jetrua.Harness.from_lerobot(hw)
    h.brain.priors_path = tmp_path / "lr_phys_priors.json"
    try:
        res = h.run("pick red cube into bin")
        assert res.success is True and res.robot == "lerobot"
        assert len(hw.actions) > 10
        for j in JOINTS:
            vals = [a[f"{j}.pos"] for a in hw.actions]
            assert max(vals) - min(vals) > 0.5, f"joint {j} did not move: span={max(vals) - min(vals):.2f}"
    finally:
        h.close()
        env.close()


def test_bare_urdf_autorgging_and_viewer_robot_switch(tmp_path: Path) -> None:
    import os
    import time
    import urllib.request
    from jetrua.viewer import start_viewer_server

    # 1. Bare URDF with NO <mujoco>, NO actuators, NO cameras, NO objects executes out of the box
    urdf_file = tmp_path / "bare_arm.urdf"
    urdf_file.write_text(
        '<?xml version="1.0"?>\n'
        '<robot name="test_arm">\n'
        '  <link name="base_link"><visual><geometry><cylinder radius="0.04" length="0.06"/></geometry></visual></link>\n'
        '  <link name="link1"><visual><origin xyz="0 0 0.04"/><geometry><capsule radius="0.022" length="0.08"/></geometry></visual></link>\n'
        '  <link name="link2"><visual><origin xyz="0 0 0.07"/><geometry><box size="0.03 0.03 0.14"/></geometry></visual></link>\n'
        '  <link name="link3"><visual><origin xyz="0 0 0.07"/><geometry><box size="0.028 0.028 0.14"/></geometry></visual></link>\n'
        '  <link name="link4"><visual><origin xyz="0 0 0.02"/><geometry><box size="0.03 0.03 0.04"/></geometry></visual></link>\n'
        '  <joint name="j1" type="revolute"><parent link="base_link"/><child link="link1"/><origin xyz="0 0 0.06"/><axis xyz="0 0 1"/><limit lower="-2.8" upper="2.8" effort="10" velocity="2"/></joint>\n'
        '  <joint name="j2" type="revolute"><parent link="link1"/><child link="link2"/><origin xyz="0 0 0.08"/><axis xyz="0 1 0"/><limit lower="-2.6" upper="2.6" effort="10" velocity="2"/></joint>\n'
        '  <joint name="j3" type="revolute"><parent link="link2"/><child link="link3"/><origin xyz="0 0 0.14"/><axis xyz="0 1 0"/><limit lower="-2.6" upper="2.6" effort="10" velocity="2"/></joint>\n'
        '  <joint name="j4" type="revolute"><parent link="link3"/><child link="link4"/><origin xyz="0 0 0.14"/><axis xyz="0 1 0"/><limit lower="-2.6" upper="2.6" effort="10" velocity="2"/></joint>\n'
        '</robot>\n'
    )
    h = jetrua.from_robot(urdf_file)
    try:
        res = h.run("pick blue cube into bin")
        assert res.success is True and "urdf" in res.robot, res.details
        m, d = h.backend["model"], h.backend["data"]
        pb = d.xpos[m.body("cube_blue").id]
        pbin = d.xpos[m.body("bin").id]
        assert float(np.linalg.norm(pb[:2] - pbin[:2])) < 0.08, f"blue={pb.tolist()} bin={pbin.tolist()}"
    finally:
        h.close()

    # 2. ViewerRuntime /api/robot switches to rebot and executes selective instruction while streaming + recording
    prev = os.environ.get("REFLEX_VLM_MODE")
    os.environ["REFLEX_VLM_MODE"] = "mock"
    srv, rt, url = start_viewer_server(port=0, probe_hw=False)
    try:
        def _post(path: str, body: dict) -> dict:
            req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=8.0) as r:
                return json.loads(r.read().decode())

        sw = _post("/api/robot", {"robot": "rebot"})
        assert sw["sim_robot"] == "rebot" and "rebot · sim" in sw["mode"]
        top_before = rt.frames["sim_top"].copy()

        _post("/api/prompt", {"prompt": "pick only blue cube into tray"})
        st = {}
        for _ in range(120):
            with urllib.request.urlopen(url + "/api/state", timeout=5.0) as r:
                st = json.loads(r.read().decode())
            if not st["busy"] and st["has_trajectory"]:
                break
            time.sleep(0.15)
        assert st["has_trajectory"] is True and rt.last_trajectory is not None
        assert rt.last_trajectory["mode"] == "sim:rebot"
        assert rt.last_trajectory["success"] is True, rt.last_trajectory
        assert rt.last_trajectory["num_steps"] > 5
        assert not np.array_equal(rt.frames["sim_top"], top_before)
    finally:
        srv.shutdown()
        rt.close()
        if prev is None:
            os.environ.pop("REFLEX_VLM_MODE", None)
        else:
            os.environ["REFLEX_VLM_MODE"] = prev


def test_redteam_50hz_lerobot_mcp_schema_and_usd_camera_parsing(tmp_path: Path) -> None:
    from jetrua.mcp_server import handle_rpc

    # 1. Verify LeRobot step_ctrl uses fast encoder-only get_joint_positions() without camera sleep/copies
    cam_reads = [0]
    jnt_reads = [0]

    class _Fast50HzBot:
        def get_joint_positions(self) -> dict[str, float]:
            jnt_reads[0] += 1
            return {"shoulder_pan.pos": 0.0, "shoulder_lift.pos": -90.0, "elbow_flex.pos": 90.0, "wrist_flex.pos": 65.0, "wrist_roll.pos": 0.0, "gripper.pos": 10.0}

        def get_observation(self) -> dict[str, object]:
            cam_reads[0] += 1
            return {**self.get_joint_positions(), "top": np.zeros((240, 320, 3), np.uint8), "wrist": np.zeros((240, 320, 3), np.uint8)}

        def send_action(self, action: dict[str, float]) -> dict[str, float]:
            return action

    h_fast = jetrua.Harness.from_lerobot(_Fast50HzBot(), allow_replan=False)
    h_fast.brain.priors_path = tmp_path / "fast_priors.json"
    try:
        res_fast = h_fast.run("inspect")
        assert cam_reads[0] == 1 and jnt_reads[0] > 5 and res_fast.wall_s < 1.0
    finally:
        h_fast.close()

    # 2. Verify Harness.from_robot("so101", allow_replan=True) exposes Turn-1 replanning config
    h_so = jetrua.Harness.from_robot("so101", allow_replan=True)
    try:
        assert h_so.allow_replan is True
    finally:
        h_so.close()

    # 3. Verify MCP jetrua_dryrun_12ms on non-SO101 robot returns full schema (wall_ms, max_disturb_m, safe)
    dr_resp = handle_rpc({"jsonrpc": "2.0", "id": 77, "method": "tools/call", "params": {"name": "jetrua_dryrun_12ms", "arguments": {"robot": "rebot", "xyz": [0.28, 0.0, 0.08]}}})
    assert dr_resp is not None
    dr_payload = json.loads(dr_resp["result"]["content"][0]["text"])
    assert {"reachable", "safe_above_table", "ik_err_mm", "safe", "wall_ms", "max_disturb_m"} <= set(dr_payload)

    # 4. Verify OpenUSD parser preserves authored Camera + TCP Xform and enables link collision (contype=1)
    usda_cam = tmp_path / "cam_arm.usda"
    usda_cam.write_text(
        '#usda 1.0\n'
        'def Xform "World" {\n'
        '    def Camera "my_top_cam" {\n'
        '        double3 xformOp:translate = (0.24, 0.0, 0.60)\n'
        '        uniform token[] xformOpOrder = ["xformOp:translate"]\n'
        '    }\n'
        '    def PhysicsRevoluteJoint "j1" {\n'
        '        uniform token physics:axis = "Z"\n'
        '    }\n'
        '    def PhysicsRevoluteJoint "j2" {\n'
        '        uniform token physics:axis = "Y"\n'
        '    }\n'
        '    def PhysicsRevoluteJoint "j3" {\n'
        '        uniform token physics:axis = "Y"\n'
        '    }\n'
        '    def Xform "ee_site" {\n'
        '        double3 xformOp:translate = (0.0, 0.0, 0.055)\n'
        '        uniform token[] xformOpOrder = ["xformOp:translate"]\n'
        '    }\n'
        '}\n'
    )
    from jetrua.universal import load_robot_spec
    spec_u = load_robot_spec(usda_cam)
    m_u = spec_u["model"]
    assert spec_u["top_cam"] == "my_top_cam"
    assert any(int(m_u.geom_contype[g]) >= 1 and "link_" in (m_u.body(m_u.geom_bodyid[g]).name or "") for g in range(m_u.ngeom))


def test_universal_robo_policy_all_embodiments_lerobot_grasp_and_mcp_annotations(tmp_path: Path) -> None:
    import ast
    from jetrua.mcp_server import TOOLS
    from jetrua.universal import BimanualYAMArena, RebotArena

    # 1. MCP TOOLS declare all 4 boolean annotations as explicit AST dict literals
    mcp_src = (ROOT / "jetrua" / "mcp_server.py").read_text()
    mcp_ast = ast.parse(mcp_src)
    tools_assign = next(n for n in mcp_ast.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "TOOLS" for t in n.targets))
    assert isinstance(tools_assign.value, ast.List) and len(tools_assign.value.elts) == len(TOOLS)
    req_hints = {"readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"}
    for tool_dict in TOOLS:
        ann = tool_dict["annotations"]
        assert set(ann) == req_hints and all(type(v) is bool for v in ann.values())

    # 2. Universal `robo.pose` policy executes across RebotArena, BimanualYAMArena, OpenUSD, and SO-101 without touching cubes
    hover_dag = {"task": "hover_only", "code": "robo.pose([0.25, 0.0, 0.15])", "steps": []}

    rb = RebotArena(width=320, height=240)
    try:
        rb.reset(seed=0)
        pr0 = rb.data.xpos[rb.model.body("cube_red").id].copy()
        ok_rb, _, _ = rb.run_closed_loop(do_reset=False, dag=hover_dag)
        tcp_rb = rb.data.site_xpos[rb.model.site("grasp_site").id]
        assert ok_rb is True and float(np.linalg.norm(tcp_rb - [0.25, 0.0, 0.15])) < 0.015
        assert float(np.linalg.norm(rb.data.xpos[rb.model.body("cube_red").id] - pr0)) < 0.005
    finally:
        rb.close()

    ym = BimanualYAMArena(width=320, height=240)
    try:
        ym.reset(seed=0)
        pb0 = ym.data.xpos[ym.model.body("pack_b").id].copy()
        ok_ym, _, _ = ym.run_closed_loop(do_reset=False, dag=hover_dag)
        tcp_ym = ym.data.site_xpos[ym.model.site("L_grasp_site").id]
        assert ok_ym is True and float(np.linalg.norm(tcp_ym - [0.25, 0.0, 0.15])) < 0.015
        assert float(np.linalg.norm(ym.data.xpos[ym.model.body("pack_b").id] - pb0)) < 0.005
        ok_step, _, _ = ym.run_closed_loop(do_reset=True, dag={"task": "hover_step", "steps": [{"op": "move", "xyz": [0.22, 0.06, 0.14]}]})
        assert ok_step is True
    finally:
        ym.close()

    usda_6 = tmp_path / "hover6.usda"
    usda_6.write_text(
        '#usda 1.0\ndef Xform "World" {\n'
        '  def Xform "link1" {\n'
        '    def Mesh "arm_mesh" {\n'
        '      point3f[] points = [(-0.02,-0.02,0),(0.02,-0.02,0),(0.02,0.02,0),(-0.02,0.02,0),(-0.02,-0.02,0.12),(0.02,-0.02,0.12),(0.02,0.02,0.12),(-0.02,0.02,0.12)]\n'
        '    }\n'
        '  }\n'
        + "\n".join(f'  def PhysicsRevoluteJoint "j{i}" {{}}' for i in range(1, 7))
        + "\n}\n"
    )
    h_u = jetrua.Harness.from_robot(usda_6)
    try:
        h_u.register_skill("pose_ok", lambda obs: {"done": True} if obs["tcp_xyz"][2] > 0.10 else {"xyz": [0.25, 0.0, 0.15]})
        h_u.register_skill("nan_bad", lambda _obs: {"xyz": [float("inf"), 0.0, 0.15]})
        r_u = h_u.run(json.dumps({"task": "usd_check", "code": 'p = robo.pose([0.25, 0.0, 0.15])\nassert p["held"] is False\ns2 = robo.skill("nan_bad", steps=5)\ns1 = robo.skill("pose_ok", steps=10)\nassert s2["ok"] is False and s2["collision"] == "invalid_action" and s1["ok"] is True', "steps": []}))
        assert r_u.success is True and r_u.vlm_calls == 0
    finally:
        h_u.close()

    h_rb = jetrua.Harness.from_robot("rebot")
    try:
        h_rb.register_skill("rb_short", lambda _obs: [0.0, 0.0])
        h_rb.register_skill("rb_ok", lambda _obs: {"done": True})
        r_rb = h_rb.run('b = robo.skill("rb_short", steps=5)\na = robo.skill("rb_ok", steps=5)\nassert b["ok"] is False and b["collision"] == "invalid_action" and a["ok"] is True')
        assert r_rb.success is True
    finally:
        h_rb.close()

    # 3. LeRobotAdapter running low-level `robo.pose + robo.grasp` records grasp_history & reports actions_dispatched_hw_held
    class _StallGraspBot:
        def __init__(self) -> None:
            self.q = {"shoulder_pan.pos": 0.0, "shoulder_lift.pos": -90.0, "elbow_flex.pos": 90.0, "wrist_flex.pos": 65.0, "wrist_roll.pos": 0.0, "gripper.pos": 45.0}

        def get_joint_positions(self) -> dict[str, float]:
            return dict(self.q)

        def get_observation(self) -> dict[str, object]:
            return {**self.q, "top": np.zeros((240, 320, 3), np.uint8), "wrist": np.zeros((240, 320, 3), np.uint8)}

        def send_action(self, action: dict[str, float]) -> dict[str, float]:
            for k, v in action.items():
                self.q[k] = max(22.0, float(v)) if k == "gripper.pos" else float(v)
            return action

    h_hw = jetrua.Harness.from_lerobot(_StallGraspBot(), dry_run=False, allow_replan=False)
    h_hw.brain.priors_path = tmp_path / "hw_grasp_priors.json"
    try:
        r_hw = h_hw.run('robo.pose([0.22, 0.0, 0.05], jaw=58.0)\nrobo.grasp()')
        assert r_hw.success is True and "actions_dispatched_hw_held" in r_hw.details
    finally:
        h_hw.close()

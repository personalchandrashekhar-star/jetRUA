"""Tests for 1-paste LLM, Bimanual YAM, LIBERO, LeRobot, binary OpenUSD (.usdc/.usda) & MCP server."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jetrua
from jetrua.llm import connect, detect_provider
from jetrua.mcp_server import close_state, handle_rpc
from jetrua.universal import LIBEROAdapter, load_robot_spec


def test_one_paste_llm_autodetect(tmp_path: Path) -> None:
    assert detect_provider("sk-ant-api03-abcdef123456")[0] == "anthropic"
    assert detect_provider("sk-or-v1-abcdef123456")[0] == "openrouter"
    assert detect_provider("sk-proj-abcdef123456")[0] == "openai"
    assert detect_provider("AIzaSyDummyKey1234567")[0] == "gemini"
    assert detect_provider("http://localhost:11434/v1")[0] == "local"
    assert detect_provider("moondream")[0] == "local"
    assert detect_provider("molmo")[0] == "local"
    assert detect_provider("ultra")[0] == "ultra"

    res_ol = connect("ollama", env_path=tmp_path / ".env.ol")
    assert res_ol["provider"] == "local" and res_ol["model"] == "qwen2.5-vl:3b"
    res_md = connect("moondream", env_path=tmp_path / ".env.md")
    assert res_md["provider"] == "local" and res_md["model"] == "moondream"
    res_mo = connect("molmo", env_path=tmp_path / ".env.mo")
    assert res_mo["provider"] == "local" and res_mo["model"] == "molmo"

    res = connect("sk-ant-testkey1234567890", env_path=tmp_path / ".env")
    assert res["ok"] is True and res["provider"] == "anthropic"
    assert (tmp_path / ".env").exists()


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
        h.backend["env"].close()


def test_openusd_libero_and_lerobot_adapters(tmp_path: Path) -> None:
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

    # 3. Corrupt binary .usdc raises ValueError cleanly
    bad_usdc = tmp_path / "corrupt_robot.usdc"
    bad_usdc.write_bytes(b"PXR-USDC\x00\x01binary")
    try:
        jetrua.from_robot(bad_usdc)
        assert False, "Expected ValueError on corrupt .usdc"
    except ValueError:
        pass

    # 4. Honest LIBERO adapter: failing mock env -> False, passing mock env -> True
    class _MockLiberoEnv:
        def __init__(self, succeed: bool) -> None:
            self.succeed = succeed
            self.actions: list[np.ndarray] = []

        def reset(self) -> dict:
            img = np.zeros((128, 128, 3), np.uint8)
            img[40:60, 70:90] = (200, 40, 40)
            return {"agentview_image": img, "robot0_eye_in_hand_image": img.copy()}

        def step(self, act: np.ndarray):
            self.actions.append(np.asarray(act, dtype=np.float64))
            return self.reset(), float(self.succeed), True, {"success": True}

        def check_success(self) -> bool:
            return self.succeed

    fail_env = _MockLiberoEnv(succeed=False)
    r_lib_fail = LIBEROAdapter(fail_env, suite="libero_10", task_id=0).run("put bowl on plate")
    assert len(fail_env.actions) >= 1 and np.any(np.abs(fail_env.actions[0][:2]) > 0.0)
    assert r_lib_fail.success is False and r_lib_fail.robot == "libero:libero_10"

    pass_env = _MockLiberoEnv(succeed=True)
    r_lib_pass = LIBEROAdapter(pass_env, suite="libero_10", task_id=0).run("put bowl on plate")
    assert r_lib_pass.success is True and r_lib_pass.robot == "libero:libero_10"

    # 5. Honest LeRobot adapter: unverified HW vs verified check_success()
    class _UnverifiedLeRobot:
        def __init__(self) -> None:
            self.actions: list[dict[str, float]] = []
        def get_observation(self):
            return {"shoulder_pan.pos": 0.0, "shoulder_lift.pos": 0.0}
        def send_action(self, act):
            self.actions.append(act)
            return act

    unver = _UnverifiedLeRobot()
    r_lr_unver = jetrua.Harness.from_lerobot(unver).run("inspect")
    assert len(unver.actions) >= 1
    assert r_lr_unver.success is False and r_lr_unver.robot == "lerobot"
    assert "actions_dispatched_unverified_hw" in r_lr_unver.details

    class _VerifiedLeRobot(_UnverifiedLeRobot):
        def check_success(self) -> bool:
            return len(self.actions) >= 1

    ver = _VerifiedLeRobot()
    r_lr_ver = jetrua.Harness.from_lerobot(ver).run("inspect")
    assert len(ver.actions) >= 1 and r_lr_ver.success is True


def test_mcp_stdio_rpc_roundtrip() -> None:
    init = handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init["result"]["serverInfo"]["name"] == "jetrua"
    tools = handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    names = {t["name"] for t in tools["result"]["tools"]}
    assert {"jetrua_info", "jetrua_connect_llm", "jetrua_load_robot", "jetrua_run_task"} <= names
    info = handle_rpc({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "jetrua_info", "arguments": {}}})
    parsed = json.loads(info["result"]["content"][0]["text"])
    assert "robots" in parsed and parsed["ram_mb"] < 1000.0
    dry = handle_rpc({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "jetrua_dryrun_12ms", "arguments": {"xyz": [0.22, 0.0, 0.018]}}})
    assert json.loads(dry["result"]["content"][0]["text"])["reachable"] is True
    obs = handle_rpc({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "jetrua_observe", "arguments": {"seed": 0}}})
    assert len(json.loads(obs["result"]["content"][0]["text"])["obbs"]) >= 1
    close_state()


@pytest.mark.skipif(not (ROOT / ".libero-venv" / "bin" / "python").exists(), reason="no .libero-venv")
def test_libero_real_subprocess() -> None:
    res = jetrua.Harness.from_libero("libero_object", task_id=0).run(seed=0)
    assert res.success is True
    assert res.robot == "libero:libero_object"
    assert "sim_steps=" in res.details


def test_perception_v2_axis_epipolar_and_triangulation() -> None:
    from jetrua.perception_v2 import _project_point
    from reflex.eyes import Eyes
    from reflex.sim_bench import SO101BenchEnv
    from reflex.spine import Spine

    env = SO101BenchEnv("so101_pick_place")
    try:
        obs = env.reset(seed=0)
        cams = env.nominal_cameras()
        eyes = Eyes(cams)
        spine = Spine(env)
        w, h = eyes.w, eyes.h

        # 1. AxisGuide RGB overlay renders non-zero axis arrows & labels
        blank = np.zeros((h, w, 3), dtype=np.uint8)
        overlay = jetrua.draw_axis_guide(blank, eyes.top_pos, eyes.top_rot, cams["top_fovy"])
        assert int(np.count_nonzero(overlay.sum(axis=2) > 0)) > 150
        assert int(np.count_nonzero(overlay[:, :, 0] > 180)) > 20  # +X red
        assert int(np.count_nonzero(overlay[:, :, 1] > 180)) > 20  # +Y green
        jpg, _ = eyes.build_turn0_packet(obs["top_rgb"], obs["wrist_rgb"], eyes.extract_top_obbs(obs["top_rgb"]))
        assert len(jpg) > 1000

        # 2. Molmo [0..100] & [0..1000] 2D pointing -> metric world XY (< 1 mm)
        gt_plane = np.array([0.23, -0.04, 0.0175], dtype=np.float64)
        uv_top = _project_point(gt_plane, w, h, eyes.top_pos, eyes.top_rot, eyes.top_fy)
        assert uv_top is not None
        molmo_pts = [{"u": uv_top[0] / w * 100.0, "v": uv_top[1] / h * 100.0, "label": "red cube"}]
        qwen_pts = [{"u": uv_top[0] / w * 1000.0, "v": uv_top[1] / h * 1000.0, "label": "red cube"}]
        p_m = jetrua.project_points_2d(molmo_pts, w, h, eyes.top_pos, eyes.top_rot, eyes.top_fy)
        p_q = jetrua.project_points_2d(qwen_pts, w, h, eyes.top_pos, eyes.top_rot, eyes.top_fy)
        assert np.linalg.norm(np.array(p_m[0]["xyz"][:2]) - gt_plane[:2]) < 0.001
        assert np.linalg.norm(np.array(p_q[0]["xyz"][:2]) - gt_plane[:2]) < 0.001

        # 3. Epipolar wrist segment (< 1.5 px) & 2-view triangulation (< 2 mm)
        q_hover, _ = spine.solve_ik(np.array([0.22, 0.03, 0.155]), 0.0)
        wrist_pos, wrist_rot = spine.fk_wrist_cam(np.append(q_hover, spine.jaw_lo))
        gt_3d = np.array([0.22, 0.03, 0.025], dtype=np.float64)
        uv1 = _project_point(gt_3d, w, h, eyes.top_pos, eyes.top_rot, eyes.top_fy)
        uv2 = _project_point(gt_3d, w, h, wrist_pos, wrist_rot, eyes.wrist_fy)
        assert uv1 is not None and uv2 is not None
        assert 0.0 <= uv2[0] < w and 0.0 <= uv2[1] < h
        seg_a, seg_b = jetrua.epipolar_wrist_segment(
            uv1[0], uv1[1], w, h, eyes.top_pos, eyes.top_rot, eyes.top_fy, wrist_pos, wrist_rot, eyes.wrist_fy
        )
        ab = np.array(seg_b) - np.array(seg_a)
        ap = np.array(uv2) - np.array(seg_a)
        t_proj = float(np.clip(np.dot(ap, ab) / max(float(np.dot(ab, ab)), 1e-9), 0.0, 1.0))
        epi_dist_px = float(np.linalg.norm(np.array(uv2) - (np.array(seg_a) + t_proj * ab)))
        assert epi_dist_px < 1.5, f"epipolar distance {epi_dist_px} >= 1.5 px"

        tri = jetrua.triangulate_two_views(
            uv1, eyes.top_pos, eyes.top_rot, eyes.top_fy,
            (uv2[0] + 0.3, uv2[1] - 0.2), wrist_pos, wrist_rot, eyes.wrist_fy, w, h,
        )
        err_3d_m = float(np.linalg.norm(np.asarray(tri["xyz"]) - gt_3d))
        assert err_3d_m < 0.002, f"triangulation error {err_3d_m*1000:.2f} mm >= 2 mm"
        assert tri["reproj_err_px"] < 1.0
    finally:
        env.close()

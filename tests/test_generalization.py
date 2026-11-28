"""Fast unit tests for open-vocab vision, 6-DoF camera calibration, generalized ops, and HW safety."""
from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

import jetrua
from reflex import Eyes, SO101BenchEnv, Spine, parse_and_clamp_dag


def test_open_vocab_box2d_and_color_agnostic_wrist() -> None:
    env = SO101BenchEnv("so101_pick_place", width=320, height=240)
    try:
        eyes = Eyes(env.nominal_cameras())
        dag = parse_and_clamp_dag({
            "task": "pick the ceramic mug",
            "steps": [
                {"op": "pick", "target": "ceramic_mug", "box_2d": [450, 450, 550, 550], "height_m": 0.06, "pitch_deg": -35},
                {"op": "place", "target": "coaster", "goal_box_2d": [300, 600, 400, 700]},
            ],
        })
        eyes.resolve_step_boxes(dag)
        assert dag["steps"][0]["xyz"][2] == 0.06
        assert 0.10 <= dag["steps"][0]["xyz"][0] <= 0.35
        assert "goal_xyz" in dag["steps"][1]

        # Non-HSV dark gray object on white desk in wrist cam
        wrist = np.full((240, 320, 3), 235, dtype=np.uint8)
        cv2.rectangle(wrist, (130, 95), (190, 155), (55, 55, 60), -1)
        c = eyes._find_wrist_centroid(wrist, "ceramic_mug")
        assert c is not None
        assert abs(c[0] - 160.0) < 6.0 and abs(c[1] - 125.0) < 6.0
    finally:
        env.close()


def test_calibrate_top_camera_roundtrip(tmp_path: Path) -> None:
    env = SO101BenchEnv("so101_pick_place", width=320, height=240)
    try:
        nom = env.nominal_cameras()
        eyes = Eyes(nom)
        pts3 = np.array([
            [0.14, -0.10, 0.0],
            [0.30, -0.10, 0.0],
            [0.30, 0.10, 0.0],
            [0.14, 0.10, 0.0],
            [0.22, 0.00, 0.04],
        ], dtype=np.float64)
        # Project synthetic 3D points through nominal camera
        R = eyes.top_rot
        fy = eyes.top_fy
        uvs = []
        for p in pts3:
            p_cam = R.T @ (p - eyes.top_pos)
            u = eyes.w / 2.0 + fy * (p_cam[0] / (-p_cam[2]))
            v = eyes.h / 2.0 - fy * (p_cam[1] / (-p_cam[2]))
            uvs.append([u, v])
        calib_file = tmp_path / "cam_calib.json"
        calib = jetrua.calibrate_top_camera(pts3, uvs, 320, 240, fovy=nom["top_fovy"], save_path=calib_file)
        loaded = jetrua.load_camera_calibration(calib_file)
        assert float(np.linalg.norm(loaded["top_pos"] - eyes.top_pos)) < 0.003
        # Verify re-projection through Eyes matches original XY within 2 mm
        eyes2 = Eyes(loaded)
        xy_rec = eyes2.top_pixel_to_xy(uvs[0][0], uvs[0][1], z_plane=0.0)
        assert float(np.linalg.norm(xy_rec - pts3[0, :2])) < 0.002
        assert calib["width"] == 320
    finally:
        env.close()


def test_generalized_ops_workspace_and_safety() -> None:
    dag = parse_and_clamp_dag(
        {"task": "open drawer", "steps": [
            {"op": "inspect", "xyz": [0.45, 0.0, 0.10]},
            {"op": "pull", "xyz": [0.45, 0.0, 0.05], "goal_xyz": [0.30, 0.0, 0.05], "pitch_deg": -30},
            {"op": "push", "xyz": [0.30, 0.0, 0.05], "goal_xyz": [0.45, 0.0, 0.05]},
            {"op": "move", "xyz": [0.35, 0.25, 0.12]},
        ]},
        workspace_bounds=((0.10, -0.35, 0.01), (0.60, 0.35, 0.40)),
    )
    assert [s["op"] for s in dag["steps"]] == ["inspect", "pull", "push", "move"]
    assert dag["steps"][0]["xyz"][0] == 0.45
    assert dag["steps"][3]["xyz"][1] == 0.25

    env = SO101BenchEnv("so101_pick_place", width=320, height=240)
    try:
        env.reset(seed=0)
        spine = Spine(env, z_floor_m=0.02, max_speed_mps=0.10, keepout_boxes=[([0.18, -0.05, 0.0], [0.26, 0.05, 0.20])])
        q_in_keepout, _ = spine.solve_ik(np.array([0.22, 0.0, 0.08]), 0.0)
        assert spine._preflight_12ms(q_in_keepout, spine.jaw_lo) is False
        q_safe, _ = spine.solve_ik(np.array([0.22, 0.12, 0.08]), 0.0)
        assert spine._preflight_12ms(q_safe, spine.jaw_lo) is True
    finally:
        env.close()


def test_lerobot_dry_run_sends_zero_hw_actions() -> None:
    class _DummyRobot:
        def __init__(self) -> None:
            self.sent: list[dict[str, float]] = []
            self.img = np.zeros((240, 320, 3), dtype=np.uint8)

        def get_observation(self) -> dict[str, object]:
            return {
                "shoulder_pan.pos": 0.0, "shoulder_lift.pos": -30.0, "elbow_flex.pos": 30.0,
                "wrist_flex.pos": 60.0, "wrist_roll.pos": 0.0, "gripper.pos": 20.0,
                "top": self.img, "wrist": self.img,
            }

        def send_action(self, action: dict[str, float]) -> None:
            self.sent.append(action)

    bot = _DummyRobot()
    h = jetrua.Harness.from_lerobot(bot, dry_run=True, max_speed_mps=0.10)
    try:
        import os
        prev = os.environ.get("REFLEX_VLM_MODE")
        os.environ["REFLEX_VLM_MODE"] = "mock"
        try:
            res = h.run("pick the object")
        finally:
            if prev is None:
                os.environ.pop("REFLEX_VLM_MODE", None)
            else:
                os.environ["REFLEX_VLM_MODE"] = prev
        assert len(bot.sent) == 0
        assert "dry_run=True" in res.details
    finally:
        h.close()


def test_red_vs_blue_color_disambiguation_and_hd_scaling() -> None:
    from jetrua.mock_oracle import mock_neon_plan

    env = SO101BenchEnv("so101_stack_cubes", width=640, height=360)
    try:
        obs = env.reset(seed=0)
        eyes = Eyes(env.nominal_cameras())
        obbs = eyes.extract_top_obbs(obs["top_rgb"])
        cube_colors = {o["color"] for o in obbs if o["kind"] == "cube"}
        assert "red" in cube_colors and "blue" in cube_colors

        _, oj = eyes.build_turn0_packet(obs["top_rgb"], obs["wrist_rgb"], obbs)
        d_blue_on_red = mock_neon_plan("stack the blue cube onto the red cube", oj)
        assert d_blue_on_red["steps"][0]["target"] == "blue"
        assert d_blue_on_red["steps"][1]["align_target"] == "red"

        d_red_on_blue = mock_neon_plan("stack the red cube onto the blue cube", oj)
        assert d_red_on_blue["steps"][0]["target"] == "red"
        assert d_red_on_blue["steps"][1]["align_target"] == "blue"
    finally:
        env.close()

"""Fast unit tests for open-vocab vision, 6-DoF camera calibration, generalized ops, and HW safety."""
from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

import jetrua
from jetrua import Eyes, SO101BenchEnv, Spine, parse_and_clamp_dag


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
    from jetrua.brain import mock_neon_plan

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

        d_on_top = mock_neon_plan("put blue cube on top of red cube", oj)
        assert d_on_top["steps"][0]["target"] == "blue"
        assert d_on_top["steps"][1]["align_target"] == "red"
    finally:
        env.close()


def test_unstitched_turn0_unseen_foreground_and_selective_rebot() -> None:
    import os
    from jetrua.brain import mock_neon_plan

    prev = os.environ.get("REFLEX_VLM_MODE")
    os.environ["REFLEX_VLM_MODE"] = "mock"
    env = SO101BenchEnv("so101_pick_place", width=320, height=240)
    try:
        obs = env.reset(seed=0)
        eyes = Eyes(env.nominal_cameras())
        # 1. Turn-0 JPEG is un-stitched 512x512 so 0..1000 box_2d maps 1:1 onto top_cam without 2x X shift
        jpg, _ = eyes.build_turn0_packet(obs["top_rgb"], obs["wrist_rgb"], [])
        dec = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        assert dec.shape == (512, 512, 3)
        u_px, v_px = 240.0, 120.0
        expected_xy = eyes.top_pixel_to_xy(u_px, v_px, z_plane=0.0175)
        dag_b = {"task": "pick", "steps": [{"op": "pick", "target": "mug", "box_2d": [450, 700, 550, 800]}]}
        eyes.resolve_step_boxes(dag_b)
        assert float(np.linalg.norm(np.array(dag_b["steps"][0]["xyz"][:2]) - expected_xy)) < 0.002

        # 2. Unseen non-HSV charcoal object on white table -> detected as kind=="object" & earnestly planned
        synth = np.full((240, 320, 3), 232, dtype=np.uint8)
        cv2.rectangle(synth, (145, 110), (175, 140), (45, 48, 52), -1)
        fg_obbs = eyes.extract_top_obbs(synth)
        assert any(o["kind"] == "object" for o in fg_obbs)
        _, fg_json = eyes.build_turn0_packet(synth, synth, fg_obbs)
        fg_plan = mock_neon_plan("pick up the dark block into the bin", fg_json)
        assert len(fg_plan["steps"]) == 2 and fg_plan["steps"][0]["op"] == "pick"

        # 3. _preflight_12ms rejects deep table-penetrating joint configurations via MuJoCo collision contacts
        spine = Spine(env, z_floor_m=-0.20)
        q_crash = np.array([0.0, 1.35, 0.95, 0.85, 0.0])
        assert spine._preflight_12ms(q_crash, spine.jaw_lo) is False
    finally:
        env.close()

    # 4. RebotArena respects selective ("pick only blue") and negative ("do not touch") instructions & reports vlm_calls=0 in mock mode
    h_reb = jetrua.Harness.from_robot("rebot")
    try:
        r_noop = h_reb.run("do not touch anything", seed=0)
        assert r_noop.success is False and r_noop.vlm_calls == 0 and h_reb.backend["env"].ctrl_steps == 0

        r_blue = h_reb.run("pick only the blue cube into tray", seed=0)
        assert r_blue.success is True and r_blue.vlm_calls == 0, r_blue.details
        m, d = h_reb.backend["env"].model, h_reb.backend["env"].data
        pr, pb = d.xpos[m.body("cube_red").id], d.xpos[m.body("cube_blue").id]
        assert 0.365 <= pb[0] <= 0.475 and not (0.365 <= pr[0] <= 0.475)
    finally:
        h_reb.close()
        if prev is None:
            os.environ.pop("REFLEX_VLM_MODE", None)
        else:
            os.environ["REFLEX_VLM_MODE"] = prev


def test_non_cube_physics_rotated_bar_tall_cylinder_and_concave_lblock() -> None:
    """Prove end-to-end RGB-only grasping in MuJoCo on 3 non-cube, non-HSV objects (bar, tall cylinder, L-block)."""
    import mujoco
    from jetrua.brain import mock_neon_plan
    from jetrua.robots import ASSETS_DIR, JOINTS
    from jetrua.spine import HOME_DEG

    def _run_custom_shape(shape: str) -> tuple[bool, float]:
        scene = mujoco.MjSpec.from_file(str(ASSETS_DIR / "tabletop.xml"))
        arm = mujoco.MjSpec.from_file(str(ASSETS_DIR / "so101.xml"))
        for name in ("timestep", "integrator", "cone", "iterations", "ls_iterations", "impratio"):
            setattr(scene.option, name, getattr(arm.option, name))
        scene.attach(arm, site="so101_mount", prefix="")
        b = scene.worldbody.add_body(name="target_obj", pos=[0.22, -0.04, 0.04])
        b.add_freejoint(name="target_obj_jnt")
        if shape == "bar":
            # 8.4 cm x 1.9 cm elongated charcoal bar rotated 38 deg (fails if treated as 90-deg symmetric cube!)
            yaw_deg = 38.0
            b.quat = [float(np.cos(np.deg2rad(yaw_deg / 2))), 0.0, 0.0, float(np.sin(np.deg2rad(yaw_deg / 2)))]
            g = b.add_geom(name="bar_g", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.042, 0.0095, 0.015], mass=0.028, rgba=[0.22, 0.24, 0.27, 1.0])
            g.condim, g.friction = 6, [1.8, 0.04, 0.005]
        elif shape == "cylinder":
            # 7.2 cm tall upright slate cylinder (tests unclamped 2-height parallax Z beyond 3.5 cm cube height)
            b.pos = [0.22, -0.03, 0.045]
            g = b.add_geom(name="cyl_g", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.015, 0.036, 0.0], mass=0.030, rgba=[0.28, 0.30, 0.34, 1.0])
            g.condim, g.friction = 6, [1.8, 0.04, 0.005]
        else:
            # Concave L-block (two 7.2 cm x 1.8 cm arms: bbox centroid sits in empty air!)
            g1 = b.add_geom(name="l_g1", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.0, 0.026, 0.0], size=[0.036, 0.009, 0.015], mass=0.016, rgba=[0.24, 0.25, 0.28, 1.0])
            g2 = b.add_geom(name="l_g2", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-0.027, -0.009, 0.0], size=[0.009, 0.026, 0.015], mass=0.016, rgba=[0.24, 0.25, 0.28, 1.0])
            for g in (g1, g2):
                g.condim, g.friction = 6, [1.8, 0.04, 0.005]

        env = SO101BenchEnv("so101_pick_place", width=320, height=240)
        try:
            env.renderer.close()
            env.model = scene.compile()
            env.substeps = max(1, round(0.02 / env.model.opt.timestep))
            env.model.opt.timestep = 0.02 / env.substeps
            env.data = mujoco.MjData(env.model)
            env.renderer = mujoco.Renderer(env.model, 240, 320)
            env.qadr = np.array([env.model.joint(n).qposadr[0] for n in JOINTS], dtype=int)
            env.vadr = np.array([env.model.joint(n).dofadr[0] for n in JOINTS], dtype=int)
            env.act_ids = np.array([env.model.actuator(n).id for n in JOINTS], dtype=int)
            env.cam_pos0, env.cam_quat0 = env.model.cam_pos.copy(), env.model.cam_quat.copy()
            # Hide all standard cubes & bins so ONLY the unseen non-HSV shape sits on the desk
            for nm in ("cube_red", "cube_blue", "cube_yellow"):
                env._hide_body(nm, free=True)
            for nm in ("zone_red", "zone_blue", "zone_sweep"):
                env.model.body_pos[env.model.body(nm).id] = [-4.0, -4.0, -1.0]
            q_home = np.deg2rad(HOME_DEG)
            env.data.qpos[env.qadr], env.data.ctrl[env.act_ids] = q_home, q_home
            for _ in range(30):
                mujoco.mj_step(env.model, env.data, nstep=env.substeps)
            bid = env.model.body("target_obj").id
            p0 = env.data.xpos[bid].copy()

            obs = env.observe()
            eyes = Eyes(env.nominal_cameras())
            obbs = eyes.extract_top_obbs(obs["top_rgb"])
            fg_only = [o for o in obbs if o["kind"] == "object"]
            assert len(fg_only) == 1, f"{shape}: expected 1 unseen object OBB, got {fg_only}"
            _, oj = eyes.build_turn0_packet(obs["top_rgb"], obs["wrist_rgb"], obbs)
            dag = mock_neon_plan(f"pick the {shape} into the bin", oj)
            spine = Spine(env)
            res = spine.execute_dag(dag, eyes=eyes)
            p1 = env.data.xpos[bid].copy()
            held = any(g.get("held") for g in res["grasp_history"])
            disp = float(np.linalg.norm(p1[:2] - p0[:2]))
            return held and disp > 0.06, disp
        finally:
            env.close()

    for shp in ("bar", "cylinder", "lblock"):
        ok, disp = _run_custom_shape(shp)
        assert ok, f"Non-cube physics grasp/place failed on {shp} (disp={disp:.3f}m)"


def test_pick_up_green_tray_and_hold_mid_air_ignores_dark_block() -> None:
    """Exact reproduction of user test: 'pick up green tray and hold mid air' must lift the green tray by its rim and never touch the dark block."""
    import mujoco
    from jetrua.brain import mock_neon_plan
    from jetrua import parse_and_clamp_dag
    from jetrua.robots import ASSETS_DIR, JOINTS
    from jetrua.spine import HOME_DEG

    scene = mujoco.MjSpec.from_file(str(ASSETS_DIR / "tabletop.xml"))
    arm = mujoco.MjSpec.from_file(str(ASSETS_DIR / "so101.xml"))
    for name in ("timestep", "integrator", "cone", "iterations", "ls_iterations", "impratio"):
        setattr(scene.option, name, getattr(arm.option, name))
    scene.attach(arm, site="so101_mount", prefix="")
    rb = scene.worldbody.add_body(name="dark_block", pos=[0.225, -0.050, 0.020])
    rb.add_freejoint(name="dark_block_jnt")
    rg = rb.add_geom(name="dark_block_g", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.038, 0.011, 0.017], mass=0.028, rgba=[0.26, 0.21, 0.24, 1.0])
    rg.condim, rg.friction = 6, [1.8, 0.04, 0.005]

    env = SO101BenchEnv("so101_pick_place", width=320, height=240)
    try:
        env.renderer.close()
        env.model = scene.compile()
        env.substeps = max(1, round(0.02 / env.model.opt.timestep))
        env.model.opt.timestep = 0.02 / env.substeps
        env.data = mujoco.MjData(env.model)
        env.renderer = mujoco.Renderer(env.model, 240, 320)
        env.qadr = np.array([env.model.joint(n).qposadr[0] for n in JOINTS], dtype=int)
        env.vadr = np.array([env.model.joint(n).dofadr[0] for n in JOINTS], dtype=int)
        env.act_ids = np.array([env.model.actuator(n).id for n in JOINTS], dtype=int)
        env.cam_pos0, env.cam_quat0 = env.model.cam_pos.copy(), env.model.cam_quat.copy()
        for nm in ("cube_red", "cube_blue", "cube_yellow"):
            env._hide_body(nm, free=True)
        for zn in ("zone_red", "zone_blue", "zone_sweep"):
            env._hide_body(zn, free=False)
        env._set_free_pose("bin", np.array([0.225, 0.125]), 0.0, z=0.0)
        q_home = np.deg2rad(HOME_DEG)
        env.data.qpos[env.qadr], env.data.ctrl[env.act_ids] = q_home, q_home
        for _ in range(25):
            mujoco.mj_step(env.model, env.data, nstep=env.substeps)

        block_bid, bin_bid = env.model.body("dark_block").id, env.model.body("bin").id
        p_block0 = env.data.xpos[block_bid].copy()

        obs = env.observe()
        eyes = Eyes(env.nominal_cameras())
        obbs = eyes.extract_top_obbs(obs["top_rgb"])
        _, oj = eyes.build_turn0_packet(obs["top_rgb"], obs["wrist_rgb"], obbs)

        # Verify Run 1 fix: resolve_step_boxes preserves exact OBB xyz instead of clobbering with coarse box_2d
        fg_obb = next(o for o in obbs if o["kind"] == "object")
        run1_dag = parse_and_clamp_dag({
            "task": "pick rectangle and place it vertically on the table",
            "steps": [
                {"op": "pick", "target": "object", "xyz": list(fg_obb["xyz"]), "box_2d": [428, 531, 572, 606], "yaw": fg_obb["yaw"], "parallax": True},
                {"op": "place", "target": "table", "xyz": [0.23, -0.06, 0.055], "pitch_deg": -35, "height_m": 0.055, "yaw": 0.0},
            ],
        }, obbs=oj)
        eyes.resolve_step_boxes(run1_dag, obbs)
        assert run1_dag["steps"][0]["xyz"][:2] == fg_obb["xyz"][:2]

        # Verify Run 2 verbatim VLM JSON (box_2d on front rim + yaw=0 + parallax=true) snaps perpendicular to rim & lifts tray!
        run2_vlm = parse_and_clamp_dag({
            "task": "pick up green tray and hold mid air",
            "steps": [
                {"op": "pick", "target": "bin", "xyz": [0.2187, 0.068, 0.0175], "box_2d": [608, 297, 628, 435], "yaw": 0.0, "parallax": True},
                {"op": "move", "target": "bin", "xyz": [0.2187, 0.1332, 0.14], "height_m": 0.14},
            ],
        }, obbs=oj)
        eyes.resolve_step_boxes(run2_vlm, obbs)
        assert run2_vlm["steps"][0]["parallax"] is False and run2_vlm["steps"][0]["wrap_mod90"] is False

        spine = Spine(env)
        spine.execute_dag(run2_vlm, eyes=eyes)
        p_block1 = env.data.xpos[block_bid].copy()
        p_bin1 = env.data.xpos[bin_bid].copy()
        assert float(np.linalg.norm(p_block1[:2] - p_block0[:2])) < 0.005, f"Dark block was touched! {p_block0} -> {p_block1}"
        assert float(p_bin1[2]) > 0.065, f"Green tray was not lifted & held mid-air on VLM Run 2 DAG! z={p_bin1[2]:.4f}"
    finally:
        env.close()


def test_invisible_ux_auto_aim_jaw_wiggle_calib_skill_cache_and_plain_errors(tmp_path: Path) -> None:
    import json
    import os
    import mujoco
    from jetrua import (
        Brain,
        Eyes,
        SO101BenchEnv,
        Spine,
        auto_calibrate_from_frames,
        explain_failure,
        from_robot,
    )
    from jetrua.robots import _quat_mul, _euler_to_quat

    # 1. Zero-click jaw-wiggle self-calibration in real MuJoCo (no tags, no clicks, unknown camera pose + FOV)
    env = SO101BenchEnv("so101_pick_place", width=320, height=240)
    try:
        env.reset(seed=2)
        env.model.cam_pos[env.top_cam_id] = env.cam_pos0[env.top_cam_id] + np.array([0.04, -0.05, 0.03])
        env.model.cam_quat[env.top_cam_id] = _quat_mul(env.cam_quat0[env.top_cam_id], _euler_to_quat(*np.deg2rad([6.0, -5.0, 8.0])))
        mujoco.mj_forward(env.model, env.data)
        jaw_gid = env.model.geom("moving_jaw_box3").id
        sp = Spine(env)
        poses = (
            ([0.16, -0.10, 0.06], 0.0),
            ([0.27, -0.11, 0.08], 0.0),
            ([0.28, 0.10, 0.07], 0.0),
            ([0.16, 0.11, 0.06], 0.0),
            ([0.22, -0.05, 0.15], 0.2),
            ([0.24, 0.06, 0.14], -0.2),
            ([0.19, 0.01, 0.11], 0.0),
        )
        fk_pts, frame_pairs = [], []
        for xyz, yaw in poses:
            q_arm, _ = sp.solve_ik(np.array(xyz, dtype=np.float64), yaw)
            env.data.qpos[sp.qadr[: sp.n_arm]] = q_arm
            env.data.ctrl[sp.act_ids[: sp.n_arm]] = q_arm
            env.data.qpos[sp.qadr[-1]] = sp.jaw_to_ctrl(sp.cfg.jaw_max)
            env.data.ctrl[sp.act_ids[-1]] = sp.jaw_to_ctrl(sp.cfg.jaw_max)
            mujoco.mj_forward(env.model, env.data)
            p_open = env.data.geom_xpos[jaw_gid].copy()
            env.renderer.update_scene(env.data, camera="top_cam")
            rgb_open = env.renderer.render().copy()

            env.data.qpos[sp.qadr[-1]] = sp.jaw_to_ctrl(sp.cfg.jaw_min)
            env.data.ctrl[sp.act_ids[-1]] = sp.jaw_to_ctrl(sp.cfg.jaw_min)
            mujoco.mj_forward(env.model, env.data)
            p_closed = env.data.geom_xpos[jaw_gid].copy()
            env.renderer.update_scene(env.data, camera="top_cam")
            rgb_closed = env.renderer.render().copy()

            fk_pts.append(0.5 * (p_open + p_closed))
            frame_pairs.append((rgb_open, rgb_closed))

        cal = auto_calibrate_from_frames(fk_pts, frame_pairs, fovy=None, save_path=tmp_path / "auto_cal.json")
        assert cal is not None and cal["reproj_rmse_px"] < 5.0 and (tmp_path / "auto_cal.json").exists()
        # Move arm back home and verify calibrated Eyes localizes the real red cube within 1.8 cm
        q_home = np.deg2rad([0.0, -98.0, 95.0, -75.0, 0.0, 45.0])
        env.data.qpos[sp.qadr], env.data.ctrl[sp.act_ids] = q_home, q_home
        mujoco.mj_forward(env.model, env.data)
        env.renderer.update_scene(env.data, camera="top_cam")
        top_rgb = env.renderer.render().copy()
        eyes_cal = Eyes(cal)
        obbs = eyes_cal.extract_top_obbs(top_rgb)
        red_obb = next(o for o in obbs if o["color"] == "red")
        true_red_xy = env.data.xpos[env.model.body("cube_red").id][:2]
        assert float(np.linalg.norm(np.array(red_obb["xyz"][:2]) - true_red_xy)) < 0.018

        # 2. Silent 9-way shadow auto-aim shifts clear of a bin-wall keepout blocking nominal (0, 0)
        sp.set_obstacle_obbs([{"kind": "bin", "color": "green", "xyz": [0.22, 0.040, 0.02], "dims_m": [0.08, 0.08]}])
        g_clean, _, dz_clean, dr_bad = sp._select_clean_grasp(np.array([0.22, 0.0], dtype=np.float64), 0.018, 0.0, None, True)
        assert dr_bad is None and float(np.linalg.norm(g_clean - [0.22, 0.0])) >= 0.010 and dz_clean == 0.065
    finally:
        env.close()

    # 3. Instant symbolic skill cache (0 VLM calls on repeat prompts with new positions; safe miss on wrong targets)
    prev_disable = os.environ.pop("JETRUA_DISABLE_PLAN_CACHE", None)
    try:
        br = Brain(priors_path=tmp_path / "priors.json")
        code_sym = 'r = robo.pick("red")\nif r["held"]:\n    robo.place("bin")'
        br.record_verified_plan("Put the red cube into the green bin.", {"task": "pick_place", "code": code_sym, "steps": []})
        oj_moved = json.dumps([
            {"id": "1", "c": "red", "k": "cube", "xyz": [0.26, -0.09, 0.0175], "y": 0.1},
            {"id": "2", "c": "green", "k": "bin", "xyz": [0.21, 0.13, 0.02], "y": 0.0},
        ])
        dag_hit, _, tok_hit = br.compile_dag("Put the red cube into the green bin!", b"", oj_moved)
        assert br.last_usage.get("source") == "skill-cache" and tok_hit == 0 and dag_hit.get("code") == code_sym

        oj_wrong = json.dumps([
            {"id": "1", "c": "purple", "k": "cube", "xyz": [0.26, -0.09, 0.0175], "y": 0.1},
            {"id": "2", "c": "green", "k": "bin", "xyz": [0.21, 0.13, 0.02], "y": 0.0},
        ])
        dag_miss, _, _ = br.compile_dag("Put the red cube into the green bin", b"", oj_wrong)
        assert br.last_usage.get("source") != "skill-cache" and not dag_miss.get("code")

        # Hardcoded coordinates must NOT be cached across layouts
        br.record_verified_plan("Hover fixed", {"task": "pose", "code": "robo.pose([0.22, 0.0, 0.12])", "steps": []})
        assert "hover fixed" not in (br.priors.get("skill_cache") or {})
    finally:
        if prev_disable is not None:
            os.environ["JETRUA_DISABLE_PLAN_CACHE"] = prev_disable

    # 4. Plain-English blocker feedback
    msg_reach = explain_failure("pick the red cube", False, "", obbs=[{"kind": "cube", "color": "red", "xyz": [0.41, 0.0, 0.018]}])
    assert "outside the arm's reach" in msg_reach
    assert "bin wall" in explain_failure("place red in bin", False, "collision:bin_wall")
    msg_miss = explain_failure("pick the purple cube", False, "", obbs=[{"kind": "cube", "color": "red", "xyz": [0.22, 0.0, 0.018]}])
    assert "purple" in msg_miss
    assert callable(from_robot)


def test_hw_auto_calib_builtin_cam_filter_and_cli_info(tmp_path: Path, capsys: Any) -> None:
    import json
    import os
    import mujoco
    from jetrua import JOINTS, SO101BenchEnv, from_lerobot, main
    from jetrua.robots import _euler_to_quat, _quat_mul
    from jetrua.viewer import _is_builtin_camera

    assert _is_builtin_camera("FaceTime HD Camera") is True
    assert _is_builtin_camera("Logitech BRIO") is False and _is_builtin_camera("USB 2.0 Camera") is False

    # Simulated physical SO-101 robot with tilted webcam + zero prior cam calibration
    sim = SO101BenchEnv("so101_pick_place", width=320, height=240)
    prev_cache = os.environ.get("JETRUA_CACHE_DIR")
    os.environ["JETRUA_CACHE_DIR"] = str(tmp_path)
    try:
        sim.reset(seed=0)
        sim.model.cam_pos[sim.top_cam_id] = sim.cam_pos0[sim.top_cam_id] + np.array([0.035, -0.04, 0.025])
        sim.model.cam_quat[sim.top_cam_id] = _quat_mul(sim.cam_quat0[sim.top_cam_id], _euler_to_quat(*np.deg2rad([5.0, -4.0, 6.0])))
        mujoco.mj_forward(sim.model, sim.data)

        class _SimHWBot:
            def get_joint_positions(self) -> dict[str, float]:
                return {f"{j}.pos": float(np.rad2deg(sim.data.qpos[sim.qadr[i]])) for i, j in enumerate(JOINTS)}

            def get_observation(self) -> dict[str, Any]:
                obs = self.get_joint_positions()
                sim.renderer.update_scene(sim.data, camera="top_cam")
                obs["top"] = sim.renderer.render().copy()
                obs["wrist"] = np.zeros_like(obs["top"])
                return obs

            def send_action(self, action: dict[str, float]) -> dict[str, float]:
                q = np.deg2rad([action[f"{j}.pos"] for j in JOINTS])
                sim.data.qpos[sim.qadr], sim.data.ctrl[sim.act_ids] = q, q
                mujoco.mj_forward(sim.model, sim.data)
                return action

        adapter = from_lerobot(_SimHWBot(), dry_run=False)
        try:
            assert adapter._custom_cams is None
            logs: list[str] = []
            cal = adapter.auto_calibrate_hardware(log_fn=logs.append, settle_s=0.0)
            assert cal is not None and cal["reproj_rmse_px"] < 6.0
            assert adapter._custom_cams is not None and (tmp_path / "cam_auto_calib.json").exists()
            assert any("aligned automatically" in m for m in logs)
        finally:
            adapter.close()

        rc = main(["info"])
        assert rc == 0
        info = json.loads(capsys.readouterr().out)
        assert {"llm", "serial_ports", "servo_calibrated", "cameras", "camera_aligned"}.issubset(info)
        assert info["camera_aligned"] is True
    finally:
        sim.close()
        if prev_cache is None:
            os.environ.pop("JETRUA_CACHE_DIR", None)
        else:
            os.environ["JETRUA_CACHE_DIR"] = prev_cache


class MockFeetechTransport:
    """Byte-level Feetech STS3215 Protocol 0 emulator verifying real packet framing & homing math."""

    def __init__(self, initial_actual: dict[int, int]) -> None:
        self.actual = dict(initial_actual)
        self.regs: dict[int, dict[int, int]] = {
            mid: {7: 0, 9: 0, 11: 4095, 31: 0, 33: 0, 40: 0, 55: 0}
            for mid in initial_actual
        }
        self._rx = bytearray()

    @staticmethod
    def _dec(raw: int, bit: int) -> int:
        mag = raw & ((1 << bit) - 1)
        return -mag if ((raw >> bit) & 1) else mag

    def _present(self, mid: int) -> int:
        h = self._dec(self.regs[mid][31], 11)
        return (self.actual[mid] - h) % 4096

    def _emit_status(self, mid: int, params: list[int]) -> None:
        core = [mid, len(params) + 2, 0, *params]
        self._rx.extend([0xFF, 0xFF, *core, (~sum(core)) & 0xFF])

    def write(self, data: bytes) -> int:
        assert len(data) >= 6 and data[0] == 0xFF and data[1] == 0xFF
        sid, plen, inst = data[2], data[3], data[4]
        assert data[-1] == ((~sum(data[2:-1])) & 0xFF)
        params = list(data[5:-1])
        assert len(params) + 2 == plen
        if inst == 0x01:
            if sid in self.regs:
                self._emit_status(sid, [])
        elif inst == 0x02:
            addr, nb = params[0], params[1]
            v = self._present(sid) if addr == 56 else self.regs[sid].get(addr, 0)
            self._emit_status(sid, [v & 0xFF] if nb == 1 else [v & 0xFF, (v >> 8) & 0xFF])
        elif inst == 0x03:
            addr, vals = params[0], params[1:]
            val = vals[0] if len(vals) == 1 else (vals[0] | (vals[1] << 8))
            self.regs[sid][addr] = val
            if addr == 42:
                h = self._dec(self.regs[sid][31], 11)
                goal = self._dec(val, 15)
                self.actual[sid] = (goal + h) % 4096
        elif inst == 0x82:
            addr, nb, ids = params[0], params[1], params[2:]
            for mid in ids:
                v = self._present(mid) if addr == 56 else self.regs[mid].get(addr, 0)
                self._emit_status(mid, [v & 0xFF] if nb == 1 else [v & 0xFF, (v >> 8) & 0xFF])
        elif inst == 0x83:
            addr, nb = params[0], params[1]
            stride = 1 + nb
            for k in range(2, len(params), stride):
                mid = params[k]
                val = params[k + 1] if nb == 1 else (params[k + 1] | (params[k + 2] << 8))
                self.regs[mid][addr] = val
                if addr == 42:
                    h = self._dec(self.regs[mid][31], 11)
                    goal = self._dec(val, 15)
                    self.actual[mid] = (goal + h) % 4096
        return len(data)

    def read(self, n: int) -> bytes:
        out = bytes(self._rx[:n])
        del self._rx[:n]
        return out

    def close(self) -> None:
        return None


def test_direct_feetech_protocol_zero_pose_calib_and_lightweight_hw_extra(tmp_path: Path) -> None:
    import tomllib
    from jetrua.feetech import FeetechSO101, L_POSE_DEG, SO101_MOTOR_IDS
    from jetrua.robots import HOME_DEG, JOINTS, ROOT

    pyproj = tomllib.loads((ROOT / "pyproject.toml").read_text())
    hw_deps = {d.split(">=")[0].split("<")[0].strip().lower() for d in pyproj["project"]["optional-dependencies"]["hw"]}
    assert hw_deps == {"pyserial"}

    # Arbitrary uncentered servo horn assembly positions near wraparound edges (0 / 4095)
    mock = MockFeetechTransport({1: 3900, 2: 120, 3: 2950, 4: 1800, 5: 40, 6: 3100})
    drv = FeetechSO101("/dev/tty.mock", transport=mock, calib_path=tmp_path / "so101_servo_calib.json")
    try:
        drv.connect(configure=True)
        assert drv.calibrated is False
        assert drv.ping(1) is True

        # 1-click L-pose calibration centers motors & aligns to L_POSE_DEG twice idempotently
        drv.calibrate_zero_pose()
        assert drv.calibrated is True and (tmp_path / "so101_servo_calib.json").exists()
        pos0 = drv.read_positions_deg()
        for j in JOINTS:
            assert abs(pos0[f"{j}.pos"] - L_POSE_DEG[j]) < 0.12

        drv.calibrate_zero_pose()
        pos1 = drv.read_positions_deg()
        for j in JOINTS:
            assert abs(pos1[f"{j}.pos"] - L_POSE_DEG[j]) < 0.12

        # SYNC_WRITE + SYNC_READ roundtrip at real HOME_DEG (including negative joint angles)
        cmd = {f"{j}.pos": float(HOME_DEG[i]) for i, j in enumerate(JOINTS)}
        drv.write_positions_deg(cmd)
        obs = drv.read_positions_deg()
        for j in JOINTS:
            assert abs(obs[f"{j}.pos"] - cmd[f"{j}.pos"]) < 0.15

        # Also verify backward-compatible raw->deg math for legacy LeRobot calibration dicts
        drv.calibration = {
            "mode": "lerobot",
            "motors": {
                j: {"id": SO101_MOTOR_IDS[j], "drive_mode": 0, "homing_offset": 0, "range_min": 500, "range_max": 3500}
                for j in JOINTS
            },
        }
        tick_neg90 = drv._deg_to_raw("shoulder_lift", -90.0)
        assert abs(drv._raw_to_deg("shoulder_lift", tick_neg90) + 90.0) < 0.25
        tick_jaw = drv._deg_to_raw("gripper", 35.0)
        assert abs(drv._raw_to_deg("gripper", tick_jaw) - 35.0) < 0.5
    finally:
        drv.disconnect()

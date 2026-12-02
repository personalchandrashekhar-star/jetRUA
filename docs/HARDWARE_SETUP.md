# Real Hardware & Camera Setup Guide (Any Robot Arm)

`jetRUA` controls robot arms using regular USB webcams—both in the built-in simulator (`SO-101`, Seeed `reBot` B601, and drop-in URDF/USD/MJCF files) and on physical **LeRobot** USB arms (`SO-101` works automatically in `jetrua`, or any custom arm via `Harness.from_lerobot`)—no depth camera, gaming GPU, or ROS setup required.

To map 2D webcam pixels onto your desk accurately (`Eyes.top_pixel_to_xy`), mount your main webcam on a fixed overhead boom or desk tripod and run a 60-second 4-point click calibration once.

---

## Camera Mounting Options (Schematic)

<p align="center">
  <img src="./assets/ideal_cam_setup_schematic.png" alt="Ideal World Camera Setup — Top-Down & Side Elevation Schematic" width="100%">
</p>

`jetRUA`'s ray-plane math supports **both** a true overhead mount and an angled desk tripod. Higher elevation angles reduce depth-to-XY projection error ($\Delta xy = \Delta z / \tan\theta$):

| Setup | Elevation ($\theta$) | Recommended Distance | Occlusion Risk | Projection Error per 1 cm Z error |
| :--- | :---: | :---: | :---: | :---: |
| **Option A: Overhead Boom (Best)** | `75° – 90°` | `1.5× – 2.0×` arm reach above table (`45–70 cm` for SO-101) | Minimal | `< 2.5 mm` |
| **Option B: High Side/Front Tripod (Works)** | `40° – 60°` | `1.5× – 2.5×` arm reach diagonally from workspace center | Low (park arm at Home for Turn 0) | `6 – 12 mm` (refined to `< 2 mm` by wrist parallax) |
| **Avoid: Low Side / Laptop Lid** | `< 30°` | — | High (arm & tall objects block view; lid moves) | `> 17 mm` |

### Side View Schematic (Robot-Agnostic)

```text
                [ Option A: Overhead Boom ]
                    (75°–90°, H = 45–70 cm)
                          ┌───────┐
                          │ TOP   │
                          │ CAM   │
                          └───┬───┘
                              │  \
                              │   \   FOV 55°–75°
          [ Option B: Tripod ]│    \  covers full workspace
            (40°–60° elev.)   │     \
               ┌───────┐      │      \
               │ SIDE  │╲     │       \          ┌─────────┐
               │ CAM   │ ╲    │        \         │  ROBOT  │
               └───────┘  ╲   │         \        │   ARM   │
                  │        ╲  │          \       │  (Home) │
                  │         ╲ │   ┌───┐   \      ├─────────┤
            ──────┴──────────╲┴───│OBJ│────┴─────┤  BASE   ├──────
                              ◄───┴───┴───►      └─────────┘
                            Workspace (clear
                            plain matte mat)
```

### Top-Down View Schematic (Avoiding Occlusion)

```text
                 ┌──────────────────────────────────┐
                 │         Tabletop Workspace       │
                 │                                  │
    [Option B]   │      P1 ●              ● P2      │
    Side Tripod ─┼──►                               │
    (45° front-  │            ┌────────┐            │
     side, high) │            │ Objects│            │
                 │            └────────┘            │
                 │      P4 ●              ● P3      │
                 │                                  │
                 └────────────────┬─────────────────┘
                                  │
                           ┌──────┴──────┐
                           │  Robot Base │
                           └─────────────┘
   • P1–P4 = 4 calibration points touched with the gripper tip
   • Keep Option B tripod on the FRONT-LEFT or FRONT-RIGHT corner
     (never behind the robot base, where the arm blocks the view)
   • Mount Wrist Cam rigidly on the gripper looking slightly forward/down
```

---

## 3-Step Hardware Checklist

### 1. Calibrate Robot Servos (Match Model Zero Pose)
Run your robot's native calibration (e.g. LeRobot `so_follower` calibration) slowly and make sure the **zero (`0°`) pose** matches the URDF/MJCF model's zero pose (`shoulder_pan` straight forward, arm upright/level). Even a `5–8°` zero offset shifts IK by `2–3 cm` on the desk.

### 2. Automatic Camera Alignment (No ChArUco Boards or AprilTags)
Unlike traditional ROS setups, you **do not** need printed ChArUco boards, AprilTags, or rulers. When connected to a real webcam + arm, `jetRUA` detects its own moving gripper jaw via `auto_calibrate_from_frames` (`solvePnPRansac` + automatic lens FOV fit) and silently caches both camera pose and per-arm Z/sag offsets under `~/.jetrua/`.

If you ever want to pre-compute a static offline file instead, you can optionally pass `>= 4` known 3D-2D correspondences to `jetrua.calibrate_top_camera(...)`:

```python
import jetrua

# Optional offline calibration helper (not required for normal use)
jetrua.calibrate_top_camera(
    points_3d=[
        [0.14, -0.10, 0.0],
        [0.30, -0.10, 0.0],
        [0.30,  0.10, 0.0],
        [0.14,  0.10, 0.0],
    ],
    pixels_uv=[
        [180, 120], [460, 125], [470, 290], [175, 285]
    ],
    width=640,
    height=360,
    fovy=58.0,
    save_path="~/.jetrua/cam_auto_calib.json",
)
```

### 3. Always Preflight with `dry_run=True` First
Before sending live torque commands, run one `dry_run=True` episode to verify vision, Turn-0 planning, and MuJoCo IK safely without moving the real arm:

```python
import jetrua

h = jetrua.Harness.from_lerobot(
    robot,
    calib_path="artifacts/cam_calib.json",
    max_speed_mps=0.10,     # conservative speed limit for first runs
    z_floor_m=0.012,        # prevents table collisions
    dry_run=True,           # set to False once dry-run looks good
    allow_replan=True,
)
res = h.run("pick up the red block")
print(res)
```

### Practical Tips
- **Matte plain surface:** Avoid glossy tables or table edges matching your object's color (e.g. a red desk border right next to a red cube).
- **USB on macOS (SO-101 / Feetech):** Many Waveshare/Feetech servo boards do not enumerate over USB-C-to-USB-C cables; use a **USB-A to USB-C data cable** via a hub.
- **Wrist camera:** Rigidly fix the wrist camera so it doesn't wobble; once aligned, `jetRUA` automatically tracks residual XY drift and Z-slop in `~/.jetrua/`.

# Real Hardware & Camera Setup Guide (Any Robot Arm)

`jetRUA` delivers out-of-the-box RGB-only tabletop control in simulation (`SO-101`, Seeed `reBot` B601, and drop-in URDF/USD/MJCF) and on physical **LeRobot** hardware (`SO-101` via USB auto-discovery in `jetrua`, or any custom arm via `Harness.from_lerobot`) — **`0` depth sensors, `0 MB` GPU VRAM, `0` ROS boilerplate**.

Because `jetRUA` projects 2D webcam pixels straight onto 3D workspace rays (`Eyes.top_pixel_to_xy`), just mount a standard USB webcam on a fixed overhead or angled desk tripod and run the 60-second 4-point calibration once for millimeter-level 3D accuracy.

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

### 2. Calibrate Your Fixed Camera Once (Overhead OR Side Tripod)
Either use a **ChArUco board** or touch **4+ points** (`P1..P4`) on the table with your gripper tip, record their robot FK `(x, y, z)` positions and clicked `(u, v)` pixel coordinates, and solve the exact 6-DoF camera pose:

```python
import jetrua

# Works identically for BOTH overhead mounts AND angled side tripods (40°–90°)!
jetrua.calibrate_top_camera(
    points_3d=[
        [0.14, -0.10, 0.0],   # P1 (touched with gripper tip)
        [0.30, -0.10, 0.0],   # P2
        [0.30,  0.10, 0.0],   # P3
        [0.14,  0.10, 0.0],   # P4
    ],
    pixels_uv=[
        [180, 120], [460, 125], [470, 290], [175, 285]
    ],
    width=640,
    height=360,
    fovy=58.0,
    save_path="artifacts/cam_calib.json",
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
- **Wrist camera:** Rigidly fix the wrist camera so it doesn't wobble; once calibrated, `jetRUA`'s `priors.json` automatically refines residual XY drift over the first 3–5 episodes.

# Real Hardware & Camera Setup Guide (Any Robot Arm)

`jetRUA` controls robot arms using regular USB webcams—both in the built-in simulator (`SO-101`, Seeed `reBot` B601, and drop-in URDF/USD/MJCF files) and on physical **SO-101** USB arms directly over `pyserial` (~150 KB, no PyTorch, ROS, or `lerobot` download needed—custom LeRobot arms also work via `Harness.from_lerobot`).

No ChArUco boards, AprilTags, or tripods are required: prop your webcam on anything elevated that won't wiggle during a run, click **Set Home** once in `jetrua`, and `jetRUA` automatically spots its own moving gripper to align camera coordinates in ~8 seconds.

---

## Camera Setup (Works With Any Desk Prop)

<p align="center">
  <img src="./assets/ideal_cam_setup_schematic.png" alt="Ideal World Camera Setup — Overhead or Elevated Corner View" width="100%">
</p>

`jetRUA` solves full 3D camera angle and lens field-of-view automatically (`solvePnPRansac` + FOV sweep), so both overhead mounts and diagonal side views work out of the box:

| Setup | Elevation ($\theta$) | What Works | Projection Error |
| :--- | :---: | :--- | :---: |
| **No-Rig Desk Prop (Easiest)** | `35° – 60°` | Clip a regular USB webcam onto a coffee mug, stack of books, or monitor shelf looking diagonally down at the arm + objects | Refined `< 2 mm` by two-height wrist checks |
| **Overhead Boom / Clamp (Best)** | `75° – 90°` | Desk clamp arm `45–70 cm` above the table | `< 2.5 mm` with minimal occlusion |
| **Avoid: Low Surface Level** | `< 25°` | Arm links block objects behind them (and laptop lid webcams shift whenever bumped) | High occlusion |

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

## 3-Step First Run

### 1. Plug In & Install (`~150 KB`, No PyTorch)
```bash
pip install -e ".[hw]"
jetrua
```
**Quick OS / cable notes if no USB arm appears:**
- **MacBooks & Waveshare boards:** Many SO-101 servo boards don't negotiate straight **USB-C to USB-C** cables—use a USB-A-to-USB-C cable through a cheap USB-A hub/adapter if no port shows up.
- **Linux permissions:** If `/dev/ttyACM0` shows `Permission denied`, run `sudo usermod -aG dialout $USER` and log out and back in once.

### 2. One-Click `Set Home` Inside `jetrua` (Zero CLI Tools)
Motors start limp whenever idle so you can pose the arm safely by hand. On a brand-new arm, gently hold the arm in an **upright L-shape pointing straight forward with the gripper closed**, then click **Set Home** in the `jetrua` window once. *(If you already calibrated earlier with HuggingFace LeRobot, `jetRUA` automatically detects and loads that file too.)*

### 3. Automatic Camera Alignment (No Tags or Clicks)
No ChArUco boards, AprilTags, or corner clicks needed. On your first prompt, `jetRUA` spots its own moving gripper across 6 mid-air poses (`~8s` one-time setup) and caches the camera alignment in `~/.jetrua/cam_auto_calib.json`. Bump or move your webcam later? Just click **Re-align cam** in the top bar.

For Python scripts (`Harness.from_lerobot`), you can also test safely first with `dry_run=True`:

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

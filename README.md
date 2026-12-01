# jetRUA

**jetRUA** decouples VLM planning from low-level motor control to drive robot arms at 50 Hz from standard RGB webcams on CPU. The model is called once at episode start to output a structured plan; a local MuJoCo twin handles contact checks, wrist-camera depth triangulation, inverse kinematics, and in-place grasp recovery.

<div align="center">

[![Tests](https://github.com/personalchandrashekhar-star/jetRUA/actions/workflows/ci.yml/badge.svg)](https://github.com/personalchandrashekhar-star/jetRUA/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3b82f6.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![MCP Ready](https://img.shields.io/badge/MCP-Claude%20%7C%20Codex%20%7C%20Cursor-10b981.svg)](./AGENTS.md)

</div>

<p align="center">
  <img src="./docs/assets/hero_bimanual_yam.png" alt="jetRUA Bimanual YAM — Packing vs Shape Sorting" width="100%">
</p>

## Why jetRUA

- **Single-call Turn-0 Python (`robo.*`) or JSON DAG, local 50 Hz loop:** Query any VLM once at Turn 0 (`3.6×` smaller `384×384` WebP for `2B` local VLMs like `moondream` / `qwen2.5vl:3b`, or `512×512` JPEG for cloud VLMs) to emit AST-sandboxed Python or `box_2d` steps, waking the VLM a second time only if `robo.escalate()` fires—`0 MB` runtime GPU VRAM.
- **Parallel shadow-twin CEM (`mujoco.rollout` / `mujoco-warp`) & contact receipts:** Rolls out 12+ candidate singulation/push strokes in parallel via C++ `mujoco.rollout` (`~26 ms`, `0` new deps; auto-upgrades to `mujoco-warp` on CUDA), checks trajectory waypoints & RGB keepouts in `d_sandbox`, and returns `{ok, ik_err_mm, collision, jaw_deg, held}` receipts.
- **Zero-weight `cv2.grabCut` silhouettes + wrist parallax + `priors.json`:** `128×128` ROI GrabCut extracts object silhouettes and medial-axis pinch yaw inside Turn-0 `box_2d` boxes (`~15 ms`, `0 MB` weights instead of `2.5 GB` SAM2), while grasp encoders calibrate both camera XY drift and servo `joint_sag_rad` compliance across runs.
- **Native viewer (`jetrua`):** Opens a port-agnostic desktop window that auto-discovers cameras and serial arms, mutes unused streams, re-probes hardware every 30s, and saves trajectories.

## Quickstart

### Copy this into your LLM

```text
Set up https://github.com/personalchandrashekhar-star/jetRUA for me end-to-end: clone the repo, install it into a Python 3.11+ environment (`pip install -e .`, plus `lerobot feetech-servo-sdk` if a USB robot arm is plugged in), configure the active LLM (`jetrua auth`), register the MCP server (`jetrua mcp`) if supported, verify detected cameras and robots (`jetrua info`), and launch the native jetRUA viewer (`jetrua`).
```

Or from a terminal:

```bash
git clone https://github.com/personalchandrashekhar-star/jetRUA.git && cd jetRUA
pip install -e .
jetrua info                  # check detected robots, cameras, and active LLM
jetrua                       # open native Viewer (or: jetrua --robot rebot | bimanual_yam | arm.urdf)
```

```python
import jetrua

jetrua.connect("<PASTE_ANY_API_KEY_OR_URL>")          # Anthropic / OpenAI / Gemini / OpenRouter / Ollama / "ultra"
harness = jetrua.Harness.from_robot("rebot")          # or "bimanual_yam", "so101", "bot.usd", or from_lerobot(robot)
res = harness.run("pick the red and blue cubes into the tray")
print(res.success, f"{res.wall_s:.2f}s", res.priors_residual_mm)
```

---

## MuJoCo Demos

All videos run continuous unpaused MuJoCo physics at `1.00×` wall-clock speed.

### Seeed `reBot` B601 (`6-DoF` MuJoCo IK Preview)

Closed-loop `mink` QP inverse kinematics picking randomized red and blue cubes into the tray ([▶ Watch MP4](./docs/demos/rebot_pick_place.mp4)). Real `reBot` hardware capture is coming next.

<p align="center">
  <img src="./docs/assets/demo_rebot.gif" alt="jetRUA Seeed reBot B601 MuJoCo IK pick and place preview" width="100%">
</p>

| **Bimanual YAM (`95.0%` · `19/20`)** | **SO-101 Camera-Bumped 4-Task DR (`92.5%` · `74/80`, `20/20` Sort & Pick)** |
| :---: | :---: |
| Dual 6-DoF arms via `top_cam` + dual wrist cams ([▶ MP4](./docs/demos/bimanual_yam_packing.mp4)) | `±2 cm / ±3.5°` camera jitter + parallel `mujoco.rollout` singulation ([▶ MP4](./docs/demos/so101_pick_place.mp4)) |
| <img src="./docs/assets/demo_bimanual_yam.gif" alt="Bimanual YAM demo" width="100%"> | <img src="./docs/assets/demo_pick_place.gif" alt="SO-101 pick-place demo" width="100%"> |

---

## Self-Calibration Across Episodes (MuJoCo DR)

Across 60 deterministic episodes (`3` bumped rigs × `4` tasks × `5` sequential episodes) with `±2 cm / ±3.5°` camera perturbations and zero depth sensors, `priors.json` updates camera XY offsets + joint-sag compliance from triangulated grasp encoders and promotes `single_flyby` speed-ups once `>= 3` consistent grasps accumulate (`83.3%` cold on Ep 1 → `91.7%` by Ep 5, `85.0%` overall; see [`BENCHMARK_REPORT.md`](./BENCHMARK_REPORT.md)):

<p align="center">
  <img src="./docs/assets/learning_curve.svg" alt="jetRUA Ep 1 to Ep 5 self-calibrating learning curve in MuJoCo DR" width="100%">
</p>

---

## Supported Robots & LLMs

| Robot / Source | One-Line Loader | Notes |
| :--- | :--- | :--- |
| **Seeed `reBot` B601** | `Harness.from_robot("rebot")` | 6-DoF + gripper MuJoCo `mink` QP IK (`robo.*` Python, `pick`, `place`/stack, `move`, `push`, `inspect`) |
| **Bimanual YAM (`i2rt_yam`)** | `Harness.from_robot("bimanual_yam")` | Dual 6-DoF arms, `packing`, `shape_sorting`, custom steps, & single-arm `robo.*` Python |
| **SO-101 Tabletop** | `Harness.from_robot("so101")` | 5-DoF + jaw, `robo.*` Python policies (`8/8` live-VLM suite in [`BENCHMARK_REPORT.md`](./BENCHMARK_REPORT.md)), `box_2d`, & 4 DR tasks |
| **LeRobot Hardware** | `Harness.from_lerobot(robot)` | 50 Hz SO-101 follower bridge out of the box (custom arms via `EmbodimentConfig`) |
| **Custom USD / URDF / MJCF** | `Harness.from_robot("bot.usd")` | Parses joints, cameras & TCP sites; executes `robo.*` Python & JSON steps (synthesizes missing gripper/table/cameras) |

- **1-Paste LLM:** `jetrua auth "<KEY_OR_URL>"` supports Anthropic, OpenAI, Gemini, OpenRouter, local/LAN/Tailscale Ollama (`qwen2.5:3b`, `< 8 GB` VRAM), or `agy` — see [`CONNECT_LLM.md`](./CONNECT_LLM.md).
- **MCP Agent Server:** `claude mcp add jetrua -- jetrua mcp` (see [`AGENTS.md`](./AGENTS.md)).

### Real Hardware & Camera Setup

Mount your main RGB webcam either overhead (`75°–90°`) or on a front-side tripod (`40°–60°`), run a 60-second 4-point calibration once (`jetrua.calibrate_top_camera`), and `priors.json` self-calibrates residual drift across episodes — full guide in [`docs/HARDWARE_SETUP.md`](./docs/HARDWARE_SETUP.md).

<p align="center">
  <img src="./docs/assets/ideal_cam_setup_schematic.png" alt="Ideal World Camera Setup — Top-Down & Side Elevation Schematic" width="100%">
</p>

## How It Works

<p align="center">
  <img src="./docs/assets/architecture_map.png" alt="jetRUA Architecture — Turn-0 LLM vs Local 50 Hz CPU Runtime" width="100%">
</p>

1. **1 LLM Call at Turn 0 (+ Lazy Turn-1 `escalate()`):** The LLM inspects the un-stitched `512×512` `top_cam` frame + OBBs and emits either an AST-sandboxed `robo.*` Python policy or a JSON action sequence.
2. **Trajectory & Keepout Preflight + 50 Hz Control:** `jetRUA` checks interpolated waypoints, table contacts, and RGB-derived container walls in a shadow `MjData` twin, refines depth with 2-stop wrist triangulation (`< 2 mm`, no depth sensor), solves 5/6-joint IK on CPU (`0 MB` VRAM), and auto-retries missed grasps in place.
3. **Self-Calibrating `priors.json`:** Triangulated grasp encoder positions update camera XY offsets after each episode (`>= 3`-sample Canary promotion with automatic rollback).

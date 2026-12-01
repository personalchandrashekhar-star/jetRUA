# jetRUA

A lightweight, hackable Python runtime for driving affordable USB robot arms (like the `$110` SO-101) from standard RGB webcams on a laptop CPU—no ROS 2, no C++ daemon, no RGB-D depth sensor, and `0 MB` of runtime GPU VRAM.

A VLM is queried once at Turn 0 to write a short AST-sandboxed Python policy (`robo.*`) or JSON step list (waking a second time only on `robo.escalate()` or a miss). Everything else runs locally in MuJoCo: camera projection, 2-stop wrist parallax, kinematics/contact preflight, damped-least-squares / `mink` IK, and 50 Hz mid-motion reflexes.

<div align="center">

[![Tests](https://github.com/personalchandrashekhar-star/jetRUA/actions/workflows/ci.yml/badge.svg)](https://github.com/personalchandrashekhar-star/jetRUA/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3b82f6.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![MCP Ready](https://img.shields.io/badge/MCP-Claude%20%7C%20Codex%20%7C%20Cursor-10b981.svg)](./AGENTS.md)

</div>

<p align="center">
  <img src="./docs/assets/hero_bimanual_yam.png" alt="jetRUA MuJoCo Tabletop Previews" width="100%">
</p>

## Why Hack With jetRUA

- **Single Turn-0 VLM call (`robo.*` Python or JSON):** Sends one `384×384` WebP (for small local VLMs like `moondream` / `qwen2.5vl:3b`) or `512×512` JPEG overhead view, runs the returned code inside a strict AST sandbox (`reflex/dsl.py`), and only calls the VLM again if `robo.escalate()` triggers.
- **Shadow `MjData` contact preflight & parallel CPU push screening:** Checks interpolated waypoints, joint limits, tabletop/bin-wall collisions, and finite actions in a parallel `MjData` copy (`d_sandbox`) without leaking simulator ground-truth object poses, and screens 16 push directions in parallel via CPU `mujoco.rollout` (`~26 ms`) when blocks are touching.
- **No depth camera needed (`0 MB` VRAM vision):** Pairs tabletop HSV + LAB foreground segmentation and `128×128` ROI `cv2.grabCut` silhouettes inside VLM `box_2d` boxes with a 2-stop wrist-camera triangulation scan on SO-101 to recover depth/XY drift from an uncalibrated or bumped webcam. *(Note: built-in segmentation assumes distinct tabletop objects rather than heavy kitchen clutter.)*
- **50 Hz mid-motion reflexes & `robo.skill()` plug-in bridge:** Uses already-synced encoder state (`0` added serial round-trips) to arrest incipient jaw creep, abort early on mid-air drops, yield on external human tug (`external_tug`), optionally track moving colored targets from non-blocking RAM camera frames (`pursuit=True` / `robo.track`), or hand sub-tasks to custom 50 Hz callables / LeRobot `.select_action` policies via `harness.register_skill(...)`.
- **Single-command desktop viewer (`jetrua`):** Auto-discovers USB cameras and Feetech serial arms, keeps unused cameras off, re-probes ports every 30s, and records joint trajectories.

## Quickstart

### Paste Into Any Coding Agent

```text
Set up https://github.com/personalchandrashekhar-star/jetRUA end-to-end: clone it, install with `pip install -e .` (add `lerobot feetech-servo-sdk` if a physical USB arm is attached), configure an LLM (`jetrua auth`), verify hardware/camera detection (`jetrua info`), and launch `jetrua`.
```

Or run locally:

```bash
git clone https://github.com/personalchandrashekhar-star/jetRUA.git && cd jetRUA
pip install -e .
jetrua info                  # inspect detected serial arms, cameras, and LLM config
jetrua                       # launch native Viewer (or: jetrua --robot rebot | bimanual_yam | arm.urdf)
```

```python
import jetrua

jetrua.connect("<PASTE_ANY_API_KEY_OR_URL>")          # Anthropic / OpenAI / Gemini / OpenRouter / Ollama / "ultra"
harness = jetrua.Harness.from_robot("so101")          # or "rebot", "bimanual_yam", "bot.usd", or from_lerobot(robot)
res = harness.run("Put the red cube into the green bin.")
print(res.success, f"{res.wall_s:.2f}s", res.priors_residual_mm)
```

---

## Benchmarks: Live VLM vs. Offline Controller Stress Tests

We separate **live VLM visual planning** from **offline `0`-VLM controller tests** in [`BENCHMARK_REPORT.md`](./BENCHMARK_REPORT.md):

| Benchmark | LLM Calls | Pass Rate | What It Actually Tests |
| :--- | :---: | :---: | :--- |
| **Unhinted Live-VLM Zero-Shot Suite** ([`run_dsl_eval.py`](./benchmarks/run_dsl_eval.py)) | `23` (`gemini-4-neon-low`) | **`15 / 20` (`75.0%`)** | Plain-English prompts (`0` code hints, `4` tasks × `5` seeds, Turn-1 replan enabled, `1` startup spawn error) |
| **Offline Cross-Embodiment `robo.*` + Mesh USD** | `0` (offline) | **`3 / 3`** | Actual `robo.pick`/`place` on `RebotArena` & `BimanualYAMArena` + `UsdGeom.Mesh` USD preview (`is_holding=False` when gripperless) |
| **SO-101 Offline 4-Task Gate** ([`test_tier0_bench.py`](./tests/test_tier0_bench.py)) | `0` (`mock_neon_plan`) | **`74 / 80` (`92.5%`)** | Deterministic IK, `mujoco.rollout` push screening, wrist parallax & grasp recovery under `±2 cm / ±3.5°` camera jitter |
| **Self-Calibration Flywheel** ([`run_tier2_eval.py`](./tests/run_tier2_eval.py)) | `0` (`--mock`) | **`51 / 60` (`10/12 → 11/12`)** | Encoder-based `priors.json` residual updates across `N=12` eps/epoch × `5` epochs (`±8.3%`/ep variance noted) |
| **Bimanual YAM MuJoCo State-Machine Preview** ([`run_yam_eval.py`](./benchmarks/run_yam_eval.py)) | `0` (scripted) | **`19 / 20` (`95.0%`)** | Scripted dual-arm `mink` QP IK closed-loop preview (`top_cam` + dual wrist cams) over randomized tabletop spawns |

> **Current Scope & Honest Gaps:** Committed metrics and videos are **MuJoCo simulations** (committed physical hardware run logs are still WIP). Built-in 0-VRAM perception relies on tabletop HSV + LAB/GrabCut segmentation, and custom `.usd` / `.urdf` import is an experimental preview (arbitrary complex meshes fall back to convex hulls/primitives or synthesized grippers/tables when missing).

<p align="center">
  <img src="./docs/assets/learning_curve.svg" alt="jetRUA Offline Ep 1 to Ep 5 Self-Calibration Curve" width="100%">
</p>

## Need a Faster Harness?

If you need production-grade throughput, continuous VLM video narration during motion, multi-node hardware safety daemons, or open-world 3D foundation-model perception, check out these stronger Robot-Use Agent harnesses:

- **[fast-rua / ORA](https://github.com/fast-rua/making-rua-fast)** *(UCSD Hao AI Lab)* — `250 Hz` `robotd` hardware safety daemon + async `robot.kernel` pipelining on physical bimanual YAM (~81.4% on LIBERO-Pro).
- **[Reins](https://arxiv.org/abs/2611.16632)** *(MIT CSAIL & Harvard)* — Guarded Action Chains with continuous abort checks and a parallel live Narrator VLM on physical dual-arm AirBot (~88% real-world success on shirts/drawers/cables).
- **[OpenRUA](https://github.com/terminalworld/OpenRUA)** *(`arXiv:2610.02459`)* — Zero-abstraction ROS 2 workspace where coding agents write raw sensor/point-cloud control loops (~99.0% CaP-Bench / 87.0% LIBERO-PRO).
- **[Auriga](https://arxiv.org/abs/2611.01112)** — Calibrated 3D spatial measurement, finger-referenced dual-arm primitives, and visual trajectory previews leading RoboDojo & RoboCasa365.
- **[uni-robot-agent](https://github.com/Open-RUA/uni-robot-agent) & [PEAR](https://github.com/mit-han-lab/pear)** *(`arXiv:2611.18562`)* — Open-weight zero-shot tabletop RUA and sim-RL-trained reasoning models evaluated across 19 real-world tasks and RoboDojo.
- **[Hebbian-Robotics/rua](https://github.com/Hebbian-Robotics/rua)** — Rust + LiveKit low-latency camera streaming runtime proven on physical SO-101 arms.

**Why didn't `jetRUA` adopt their method?** Those harnesses require ROS 2, dedicated C++/Rust real-time daemons, continuous background VLM video streams, or RGB-D point clouds—`jetRUA` deliberately skips them so an enthusiast with a `$110` depthless USB arm and a laptop CPU can `pip install -e .` and hack in single-process Python with zero idle token cost or GPU VRAM.

---

## MuJoCo Simulation Previews

All recordings run unpaused continuous MuJoCo physics at `1.00×` wall-clock speed (`0` VLM calls in the `reBot` and `Bimanual YAM` previews below):

| **Bimanual YAM Scripted Preview (`19/20`)** | **Seeed `reBot` B601 `mink` QP IK (`1/1` CI)** | **SO-101 Camera-Bumped DR (`74/80`)** |
| :---: | :---: | :---: |
| Dual 6-DoF arms ([▶ MP4](./docs/demos/bimanual_yam_packing.mp4)) | Single 6-DoF arm ([▶ MP4](./docs/demos/rebot_pick_place.mp4)) | Monocular wrist parallax ([▶ MP4](./docs/demos/so101_pick_place.mp4)) |
| <img src="./docs/assets/demo_bimanual_yam.gif" alt="Bimanual YAM demo" width="100%"> | <img src="./docs/assets/demo_rebot.gif" alt="reBot demo" width="100%"> | <img src="./docs/assets/demo_pick_place.gif" alt="SO-101 pick-place demo" width="100%"> |

---

## Supported Robots & Hardware Setup

| Robot / Source | Loader | Current Status |
| :--- | :--- | :--- |
| **SO-101 Sim & LeRobot USB** | `Harness.from_robot("so101")` / `from_lerobot(bot)` | Full Turn-0 `robo.*` + 2-stop wrist parallax + `priors.json` + 50 Hz deadline-paced serial bridge |
| **Seeed `reBot` B601** | `Harness.from_robot("rebot")` | 6-DoF `mink` DAQP QP IK MuJoCo preview (`robo.*` Python + `robo.skill` supported) |
| **Bimanual YAM (`i2rt_yam`)** | `Harness.from_robot("bimanual_yam")` | Scripted dual-arm MuJoCo preview (`19/20`) + left-arm `robo.*` Python execution |
| **Custom USD / URDF / MJCF** | `Harness.from_robot("bot.usd")` | Experimental joint/camera/`UsdGeom.Mesh` loader (synthesizes missing gripper/table for quick sandbox tests) |

Mount an ordinary USB webcam overhead (`75°–90°`) or on a tripod (`40°–60°`), run a 60-second 4-point click calibration once (`jetrua.calibrate_top_camera`), and `priors.json` tracks residual camera drift across runs — see [`docs/HARDWARE_SETUP.md`](./docs/HARDWARE_SETUP.md) and [`CONNECT_LLM.md`](./CONNECT_LLM.md).

<p align="center">
  <img src="./docs/assets/ideal_cam_setup_schematic.png" alt="Camera Setup Schematic" width="100%">
</p>

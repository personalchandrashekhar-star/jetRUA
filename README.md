# jetRUA

**Need an LLM to control your robot? This is the leanest way.**

`jetRUA` is an ultra-low-call, **`0 MB` GPU VRAM** Python robot harness that **just works out of the box**. Install **3 prebuilt wheels** (`mujoco`, `numpy`, `opencv-python-headless`), paste any cloud API key or local Ollama URL, and drive simulated or physical USB robot arms (like the `$110` SO-101) from ordinary RGB webcams on a laptop CPU—no ROS 2, no C++ daemons, no RGB-D depth camera, and no CUDA setup.

<div align="center">

[![Tests](https://github.com/personalchandrashekhar-star/jetRUA/actions/workflows/ci.yml/badge.svg)](https://github.com/personalchandrashekhar-star/jetRUA/actions/workflows/ci.yml)
[![Lean Stack](https://img.shields.io/badge/stack-3%20wheels%20%7C%200%20MB%20VRAM-f59e0b.svg)](./pyproject.toml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3b82f6.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![MCP Ready](https://img.shields.io/badge/MCP-Claude%20%7C%20Codex%20%7C%20Cursor-10b981.svg)](./AGENTS.md)

</div>

## Why Enthusiasts & Builders Use jetRUA

- **1 VLM call per task (`1.15` avg with auto-recovery):** Zero chatty 20-step tool loops burning tokens and latency. Sends one compact `384×384` WebP or `512×512` JPEG at Turn 0, runs the emitted `robo.*` Python policy inside a strict AST sandbox (`jetrua/dsl.py`), and only calls the VLM a second time if `robo.escalate()` triggers.
- **`0 MB` GPU VRAM & ordinary USB webcams:** Runs 100% on CPU—no RTX workstation or RealSense depth sensor required. Combines fast HSV/LAB tabletop OBB detection, `128×128` ROI `cv2.grabCut` silhouettes inside VLM `box_2d` boxes, and a 2-stop wrist-camera parallax scan on SO-101 to recover 3D grasp depth from standard RGB cameras.
- **3 wheels, running in 60 seconds:** `pip install -e .` pulls only `mujoco`, `numpy`, and `opencv-python-headless`. Launch `jetrua` and start prompting `so101`, Seeed `reBot` B601, or drop-in `.usd` / `.urdf` / `.xml` arms right away—plug in physical LeRobot hardware whenever you're ready (`pip install -e ".[hw]"`).
- **Shadow-physics preflight & `50 Hz` CPU reflexes:** Screens waypoints for joint limits and table/bin contacts in a parallel `MjData` twin (`d_sandbox`), evaluates 16 push angles in parallel via CPU `mujoco.rollout` (`~26 ms`) when blocks touch, and runs `50 Hz` encoder reflexes (slip arrest, drop abort, external human-tug yield, RAM-camera target pursuit, and custom `robo.skill()` policies) with `0` extra serial round-trips.
- **1-paste LLM auth + Studio UI + MCP server:** Connect Anthropic, OpenAI, Gemini, OpenRouter, or `<2 GB` local VLMs (`moondream`, `qwen2.5vl:3b`) with a single string (`jetrua auth <key_or_url>`), use the built-in dark-mode Studio viewer (`jetrua`), or hand control to `Claude Code`, `Codex`, and `Cursor` via `jetrua mcp`.

## Quickstart — Out of the Box in 60 Seconds

### Paste Into Any Coding Agent

```text
Set up https://github.com/personalchandrashekhar-star/jetRUA end-to-end: clone it, install the 3-wheel runtime with `pip install -e .` (add `.[hw]` if a physical USB arm is attached), configure any LLM with `jetrua auth`, verify camera/arm detection (`jetrua info`), and launch `jetrua`.
```

Or run locally:

```bash
git clone https://github.com/personalchandrashekhar-star/jetRUA.git && cd jetRUA
pip install -e .
jetrua info                  # inspect detected serial arms, cameras, and LLM config
jetrua                       # launch Studio Viewer (or: jetrua --robot rebot | bot.usd | arm.urdf)
```

```python
import jetrua

jetrua.connect("<PASTE_ANY_API_KEY_OR_URL>")          # Anthropic / OpenAI / Gemini / OpenRouter / Ollama / "ultra"
harness = jetrua.Harness.from_robot("so101")          # or "rebot", "bot.usd", "arm.urdf", or from_lerobot(robot)
res = harness.run("Put the red cube into the green bin.")
print(res.success, f"{res.wall_s:.2f}s", res.priors_residual_mm)
```

---

## Benchmarks & Efficiency

We keep **live VLM visual planning** separate from **offline `0`-VLM physics gates** in [`BENCHMARK_REPORT.md`](./BENCHMARK_REPORT.md):

| Benchmark | LLM Calls | Pass Rate | Highlights |
| :--- | :---: | :---: | :--- |
| **Unhinted Live-VLM Zero-Shot Suite** ([`run_dsl_eval.py`](./benchmarks/run_dsl_eval.py)) | `23` (`1.15` avg, `gemini-4-neon-low`) | **`15 / 20` (`75.0%`)** | Plain-English prompts (`0` code hints, `4` tasks × `5` seeds, Turn-1 auto-replan, `0 MB` VRAM) |
| **Cross-Embodiment `robo.*` + Mesh USD** | `0` (offline) | **`2 / 2`** | Identical `robo.pick`/`place` & `robo.pose` policies on `RebotArena` + `UsdGeom.Mesh` USD stage |
| **SO-101 4-Task Controller Gate** ([`test_tier0_bench.py`](./tests/test_tier0_bench.py)) | `0` (`mock_neon_plan`) | **`74 / 80` (`92.5%`)** | Deterministic DLS IK, `mujoco.rollout` push screening, wrist parallax & recovery under `±2 cm / ±3.5°` camera DR |

All committed metrics and videos run in closed-loop MuJoCo physics (`0` ground-truth object pose reads in control; full logs in [`BENCHMARK_REPORT.md`](./BENCHMARK_REPORT.md)). Built-in 0-VRAM segmentation is tuned for distinct tabletop objects (with VLM `box_2d` + `GrabCut` for arbitrary items), custom `.usd`/`.urdf` rigs synthesize missing grippers/tables for quick previewing, and physical USB arms connect via `pip install -e ".[hw]"`.

---

## Live MuJoCo Previews (`1.00×` Wall-Clock, `0 MB` VRAM)

Unpaused continuous physics driven end-to-end on CPU (`0` VLM calls in these controller previews):

| **Seeed `reBot` B601 Pure-MuJoCo DLS IK (`1/1` CI)** | **SO-101 Camera-Bumped DR (`74/80`)** |
| :---: | :---: |
| Single 6-DoF arm ([▶ MP4](./docs/demos/rebot_pick_place.mp4)) | Monocular wrist parallax ([▶ MP4](./docs/demos/so101_pick_place.mp4)) |
| <img src="./docs/assets/demo_rebot.gif" alt="reBot demo" width="100%"> | <img src="./docs/assets/demo_pick_place.gif" alt="SO-101 pick-place demo" width="100%"> |

---

## Desk Webcam Setup (No Depth Camera Needed)

Mount an ordinary USB webcam overhead (`75°–90°`) or on a tripod (`40°–60°`), run a 60-second 4-point calibration once (`jetrua.calibrate_top_camera`), and `priors.json` automatically tracks residual drift across runs — see [`docs/HARDWARE_SETUP.md`](./docs/HARDWARE_SETUP.md) and [`CONNECT_LLM.md`](./CONNECT_LLM.md).

<p align="center">
  <img src="./docs/assets/ideal_cam_setup_schematic.png" alt="Camera Setup Schematic" width="100%">
</p>

---

## Need a Heavyweight / Multi-Daemon Stack?

`jetRUA` is built to be the leanest single-process way to get an LLM moving a robot. If your setup calls for a full ROS 2 workspace, C++/Rust real-time daemons, continuous VLM video streaming, or 3D point-cloud pipelines, check out these Robot-Use Agent stacks:

- **[fast-rua / ORA](https://github.com/fast-rua/making-rua-fast)** *(UCSD Hao AI Lab)* — `250 Hz` `robotd` hardware safety daemon + async `robot.kernel` pipelining on physical bimanual YAM (~81.4% on LIBERO-Pro).
- **[Reins](https://arxiv.org/abs/2611.16632)** *(MIT CSAIL & Harvard)* — Guarded Action Chains with continuous abort checks and a parallel live Narrator VLM on physical dual-arm AirBot (~88% real-world success on shirts/drawers/cables).
- **[OpenRUA](https://github.com/terminalworld/OpenRUA)** *(`arXiv:2610.02459`)* — Zero-abstraction ROS 2 workspace where coding agents write raw sensor/point-cloud control loops (~99.0% CaP-Bench / 87.0% LIBERO-PRO).
- **[Auriga](https://arxiv.org/abs/2611.01112)** — Calibrated 3D spatial measurement, finger-referenced dual-arm primitives, and visual trajectory previews leading RoboDojo & RoboCasa365.
- **[uni-robot-agent](https://github.com/Open-RUA/uni-robot-agent) & [PEAR](https://github.com/mit-han-lab/pear)** *(`arXiv:2611.18562`)* — Open-weight zero-shot tabletop RUA and sim-RL-trained reasoning models evaluated across 19 real-world tasks and RoboDojo.
- **[Hebbian-Robotics/rua](https://github.com/Hebbian-Robotics/rua)** — Rust + LiveKit low-latency camera streaming runtime proven on physical SO-101 arms.

**Why didn't `jetRUA` adopt their architecture?** Because ROS 2, C++/Rust safety daemons, continuous background VLM video streams, and RGB-D point clouds are heavy machinery—`jetRUA` skips all of them on purpose so anyone with a laptop CPU and a `$110` USB arm can `pip install` 3 wheels and start moving hardware in 60 seconds with 1 VLM call per task and `0 MB` VRAM.

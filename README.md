# jetRUA

**Want an LLM to control your robot? This is the simplest way to do it.**

Type what you want in plain English—like *"put the red cube into the green bin"*—and `jetRUA` spots the objects on your desk, checks that the path won't hit anything, and moves your robot arm.

It runs on a **regular laptop CPU** (no GPU needed), uses **normal USB webcams** instead of depth cameras, and installs in seconds with `pip install -e .`. No robot yet? Run `jetrua` to try it immediately in the built-in 3D simulator.

<div align="center">

[![Tests](https://github.com/personalchandrashekhar-star/jetRUA/actions/workflows/ci.yml/badge.svg)](https://github.com/personalchandrashekhar-star/jetRUA/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3b82f6.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Claude Code & Codex](https://img.shields.io/badge/MCP-Claude%20%7C%20Codex%20%7C%20Cursor-10b981.svg)](./AGENTS.md)

</div>

## Quickstart

### Paste Into Claude Code, Codex, or Cursor

```text
Set up https://github.com/personalchandrashekhar-star/jetRUA end-to-end: clone it, install with `pip install -e .` (add `.[hw]` if a physical USB arm is plugged in—only adds lightweight `pyserial`, no PyTorch), check detected hardware with `jetrua info`, and launch `jetrua`.
```

Or run locally:

```bash
git clone https://github.com/personalchandrashekhar-star/jetRUA.git && cd jetRUA
pip install -e .             # add ".[hw]" (~150 KB pyserial) if plugging in a USB arm
jetrua                       # opens jetRUA app: paste your AI key + click "Set Home" right inside the UI
```

```python
import jetrua

jetrua.connect("<PASTE_ANY_API_KEY_OR_URL>")   # Claude / OpenAI / Gemini / OpenRouter / Ollama
harness = jetrua.Harness.from_robot("so101")   # or "rebot", "bot.usd", "arm.urdf", or from_lerobot(robot)
res = harness.run("Put the red cube into the green bin.")
print(res.success, f"{res.wall_s:.2f}s")
```

---

## Live MuJoCo Previews

Real-time continuous physics running on a laptop CPU:

| **Seeed reBot 6-Axis Arm** | **SO-101 Tabletop Arm** |
| :---: | :---: |
| Single 6-axis arm ([▶ MP4](./docs/demos/rebot_pick_place.mp4)) | Two-height wrist parallax ([▶ MP4](./docs/demos/so101_pick_place.mp4)) |
| <img src="./docs/assets/demo_rebot.gif" alt="reBot demo" width="100%"> | <img src="./docs/assets/demo_pick_place.gif" alt="SO-101 pick-place demo" width="100%"> |

---

## Why jetRUA

- **One AI call first time, instant repeat runs:** Most LLM robot demos call the model at every tiny step, racking up API bills and pausing for seconds mid-move. `jetRUA` asks the AI **once** for a short plan, runs smoothly on your laptop CPU, and remembers verified tasks so repeat commands run in `0s` with `0` extra AI calls.
- **Works on a normal laptop with regular webcams:** No gaming GPU and no `$300` depth sensor required. Uses standard RGB camera feeds, aligns camera coordinates automatically by spotting its own moving gripper (no ChArUco boards or AprilTags), and uses two-height wrist checks on the `$110` SO-101.
- **Installs in seconds, works out of the box:** Only needs three standard Python packages (`mujoco`, `numpy`, `opencv`), and USB arm support (`pip install -e ".[hw]"`) only adds `pyserial` (~150 KB—no PyTorch, ROS, or C++ builds). Run `jetrua` to paste your AI key, zero your arm with one click (`Set Home`), or test immediately in simulation.
- **Self-checking safety & clear feedback:** Tests grasp variations in background physics before moving so fingers don't clip bin walls or neighbors, stops if an object slips or slides off target, yields if you push the arm by hand, and explains blockers in plain English.
- **Bring any AI model (cloud or free local):** Paste an API key for Claude, GPT, Gemini, or OpenRouter—or type `ollama` (`moondream`, `qwen2.5vl:3b`)—right inside the `jetrua` app (or via `jetrua auth`). Also connects directly to **Claude Code**, **Codex**, and **Cursor**.

---

## Test Results

| Test | AI Calls | Score | What Was Tested |
| :--- | :---: | :---: | :--- |
| **Live AI Tasks** ([`run_dsl_eval.py`](./benchmarks/run_dsl_eval.py)) | `23` total (`1.15` per run, `gemini-4-neon-low`) | **`15 / 20` (`75%`)** | 4 plain-English tasks × 5 random layouts (pick & place, stacking, pushing, sorting) with zero code hints |
| **Other Robot Models** | `0` (offline) | **`2 / 2`** | Same control API tested on a 6-axis Seeed `reBot` arm and an imported `.usd` robot model |
| **Controller & Camera Bump Stress Test** ([`test_tier0_bench.py`](./tests/test_tier0_bench.py)) | `0` (offline) | **`74 / 80` (`92.5%`)** | 80 simulated runs testing grasping, nudging touching blocks apart, and handling bumped cameras (`±2 cm / ±3.5°`) |

All test scores and videos here were recorded in the MuJoCo physics simulator (full logs in [`BENCHMARK_REPORT.md`](./BENCHMARK_REPORT.md)). Built-in vision works best with distinct objects on an uncluttered desk; to drive a physical USB arm like the SO-101, install hardware support with `pip install -e ".[hw]"` (just `pyserial`, no PyTorch required).

---

## Desk Camera Setup

Point any ordinary USB webcam at your desk—propped on a mug, a stack of books, a small stand, or an overhead boom. There are no ChArUco boards, AprilTags, or external calibration tools required: click **Set Home** once inside `jetrua`, and `jetRUA` automatically aligns 3D webcam coordinates by spotting its own moving gripper (see [`docs/HARDWARE_SETUP.md`](./docs/HARDWARE_SETUP.md) and [`CONNECT_LLM.md`](./CONNECT_LLM.md)).

<p align="center">
  <img src="./docs/assets/ideal_cam_setup_schematic.png" alt="Camera Setup Schematic" width="100%">
</p>

---

## Need a Heavier Robotics Stack?

`jetRUA` is designed to be the easiest single-install way to get an LLM moving a robot arm. If you need a full research or industrial stack with ROS 2, C++/Rust real-time services, live video streaming, or 3D depth cameras, check out these projects:

- **[fast-rua / ORA](https://github.com/fast-rua/making-rua-fast)** *(UCSD Hao AI Lab)* — `250 Hz` C++/system safety daemon + async execution pipelining on a dual-arm YAM cell (~81.4% on LIBERO-Pro).
- **[Reins](https://arxiv.org/abs/2611.16632)** *(MIT CSAIL & Harvard)* — Guarded Action Chains with continuous abort checks and a live companion narrator model on dual-arm AirBot (~88% real-world success on shirts/drawers/cables).
- **[OpenRUA](https://github.com/terminalworld/OpenRUA)** *(`arXiv:2610.02459`)* — ROS 2 workspace where coding agents write direct sensor and 3D point-cloud control loops (~99.0% CaP-Bench / 87.0% LIBERO-PRO).
- **[Auriga](https://arxiv.org/abs/2611.01112)** — 3D spatial measurement, finger-referenced dual-arm primitives, and visual path previews leading RoboDojo & RoboCasa365.
- **[uni-robot-agent](https://github.com/Open-RUA/uni-robot-agent) & [PEAR](https://github.com/mit-han-lab/pear)** *(`arXiv:2611.18562`)* — Open-weight zero-shot tabletop agents and simulation-trained reasoning models across 19 real-world tasks.
- **[Hebbian-Robotics/rua](https://github.com/Hebbian-Robotics/rua)** — Rust + LiveKit low-latency camera streaming runtime proven on physical SO-101 arms.

**Why doesn't `jetRUA` use their approach?** Those stacks rely on ROS 2, background C++/Rust services, continuous AI video streams, or 3D depth sensors—`jetRUA` skips all of that so you can `pip install` on a regular laptop and get an LLM moving a `$110` USB arm in under a minute.

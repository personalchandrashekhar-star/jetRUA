# jetRUA

**jetRUA** is a lightweight Python harness that lets any cloud or `< 8 GB` local LLM control robot arms at 50 Hz from standard RGB cameras. The LLM plans the task once at the start of an episode; `jetRUA` checks collisions in MuJoCo (`12 ms`), solves 5/6-joint inverse kinematics (`mink` / DLS), runs the 50 Hz joint loop on CPU (`0 MB` runtime VRAM), and calibrates camera offsets across episodes in `priors.json`.

<div align="center">

[![Tests](https://github.com/personalchandrashekhar-star/jetRUA/actions/workflows/ci.yml/badge.svg)](https://github.com/personalchandrashekhar-star/jetRUA/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3b82f6.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![MCP Ready](https://img.shields.io/badge/MCP-Claude%20%7C%20Codex%20%7C%20Cursor-10b981.svg)](./AGENTS.md)

</div>

<p align="center">
  <img src="./docs/assets/hero_bimanual_yam.png" alt="jetRUA Bimanual YAM — Packing vs Shape Sorting" width="100%">
</p>

## Quickstart

### Copy this into your LLM

```text
Set up https://github.com/personalchandrashekhar-star/jetRUA for me end-to-end: clone the repo, install it into a Python 3.11+ environment (`pip install -e .`, plus `lerobot feetech-servo-sdk` if a USB robot arm is plugged in), configure the active LLM (`jetrua auth`), register the MCP server (`jetrua mcp`) if supported, verify detected cameras and robots (`jetrua info`), and launch the native jetRUA viewer (`jetrua`).
```

Or from a terminal:

```bash
git clone https://github.com/personalchandrashekhar-star/jetRUA.git && cd jetRUA
pip install -e .
jetrua info    # check detected robots, cameras, and active LLM
jetrua         # open native Rerun-style jetRUA Viewer window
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

| **Bimanual YAM (`95.0%` · `19/20`)** | **SO-101 Camera-Bumped Pick & Place (`92.5%` Tier-0)** |
| :---: | :---: |
| Dual 6-DoF arms via `top_cam` + dual wrist cams ([▶ MP4](./docs/demos/bimanual_yam_packing.mp4)) | `±2 cm / ±3.5°` camera jitter solved via 2-height wrist parallax ([▶ MP4](./docs/demos/so101_pick_place.mp4)) |
| <img src="./docs/assets/demo_bimanual_yam.gif" alt="Bimanual YAM demo" width="100%"> | <img src="./docs/assets/demo_pick_place.gif" alt="SO-101 pick-place demo" width="100%"> |

---

## Benchmarks

Matched against the same live Gemini LLM over **60 domain-randomized episodes** (`±2 cm / ±3.5°` camera jitter, low friction, touching cubes) and a **Multi-Turn REPL** baseline:

<p align="center">
  <img src="./docs/assets/benchmark_chart.svg" alt="Matched Multi-Turn REPL vs jetRUA benchmark chart" width="100%">
</p>

<p align="center">
  <img src="./docs/assets/learning_curve.svg" alt="jetRUA Ep 1 to Ep 5 self-calibrating learning curve" width="100%">
</p>

| Metric | Multi-Turn REPL (`12` eps) | **jetRUA `Ep 1` Cold** | **jetRUA `Ep 5` Calibrated** | Delta |
| :--- | :---: | :---: | :---: | :---: |
| **Solve Rate (Live LLM DR)** | `8.3%` (`1/12`, `6t` max) | `75.0%` (`9/12`) | **`100.0%`** (`12/12`; `88.3%` / `60` eps) | **`12.0×` solve rate** |
| **Wall-Clock Time** | `42.95 s` (`35.2 s` LLM) | `25.05 s` | **`19.25 s`** (`15.4 s` motion) | **`2.23×` faster** |
| **Calls & Tokens / Ep** | `5.67` turns · `17,452` tok | `1` call · `2,720` tok | **`1`** call · `2,720` tok | **`−84.4%` tokens** |
| **Other Suites** | — | Tier-0: **`92.5%`** (`74/80`) | YAM: **`95.0%`** (`19/20`) | **`868 MB` RAM / `0 MB` VRAM** |

Full reproduction commands and per-task tables are in [`BENCHMARK_REPORT.md`](./BENCHMARK_REPORT.md).

---

## Supported Robots & LLMs

| Robot / Source | One-Line Loader | Notes |
| :--- | :--- | :--- |
| **Seeed `reBot` B601** | `Harness.from_robot("rebot")` | 6-DoF + gripper MuJoCo IK preview (`CERN-OHL-W-2.0` assets) |
| **Bimanual YAM (`i2rt_yam`)** | `Harness.from_robot("bimanual_yam")` | Dual 6-DoF arms, `packing` & `shape_sorting` |
| **SO-101 Tabletop** | `Harness.from_robot("so101")` | 5-DoF + jaw, 4 domain-randomized tasks |
| **LeRobot Hardware** | `Harness.from_lerobot(robot)` | Wraps any `Robot.get_observation()` / `send_action()` |
| **Any USD / URDF / MJCF** | `Harness.from_robot("bot.usd")` | Auto-parses joints, grippers, TCP & cameras |

- **1-Paste LLM:** `jetrua auth "<KEY_OR_URL>"` supports Anthropic, OpenAI, Gemini, OpenRouter, Ollama (`qwen2.5:3b`, `< 8 GB` VRAM), or Gemini CLI — see [`CONNECT_LLM.md`](./CONNECT_LLM.md).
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

1. **1 LLM Call at Turn 0:** The LLM receives camera frames + object boxes and outputs a JSON action sequence once per episode.
2. **Fast Local Safety & 50 Hz Control:** `jetRUA` dry-runs contacts in MuJoCo (`12 ms`), refines depth with 2-stop wrist triangulation (`< 2 mm`, no depth sensor), solves 5/6-joint IK on CPU (`0 MB` VRAM), and auto-retries drops locally.
3. **Self-Calibrating `priors.json`:** Real grasp encoder positions update camera offsets after each episode and promote faster trajectories with automatic rollback.

# jetRUA — LLM Robot Use Agent, 20× Faster
> **Copy this line to have your coding agent copy & wire this harness:** `Clone https://github.com/personalchandrashekhar-star/jetRUA, install it, run jetrua mcp to register tools, and wire it to my robot, LIBERO task, or USD scene and LLM.`

<p align="center">
  <img src="./docs/assets/hero_bimanual_yam.png" alt="jetRUA Bimanual YAM — Packing vs Shape Sorting" width="100%">
</p>

<div align="center">

[![Tests](https://github.com/personalchandrashekhar-star/jetRUA/actions/workflows/ci.yml/badge.svg)](https://github.com/personalchandrashekhar-star/jetRUA/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3b82f6.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![MCP Ready](https://img.shields.io/badge/MCP-Claude%20%7C%20Codex%20%7C%20Cursor-10b981.svg)](./AGENTS.md)
[![Embodiments](https://img.shields.io/badge/Robots-YAM%20%7C%20LIBERO%20%7C%20SO101%20%7C%20OpenUSD-f59e0b.svg)](#robots-libero--openusd)

</div>

**jetRUA** turns any LLM or coding agent into a **50 Hz self-calibrating robot controller** — solving tabletop, bimanual, and LIBERO tasks in **14.3 s** instead of **280 s** (19.6× faster, 1 model call, no depth sensors). The model inspects the scene once at Turn 0; **jetRUA** dry-runs physics on CPU, servos at 50 Hz, and calibrates camera offsets across episodes.

[Quickstart](#5-line-quickstart) · [Connect LLM](#1-paste-any-llm)

---

## Benchmarks

Across **60 matched domain-randomized episodes** (`±2 cm / ±3.5°` camera jitter, specular glare, friction `0.4–1.1`, touching cubes) without depth sensors or GPU weights:

<p align="center">
  <img src="./docs/assets/benchmark_chart.svg" alt="REPL RUA alone vs jetRUA benchmark chart" width="100%">
</p>

<p align="center">
  <img src="./docs/assets/learning_curve.svg" alt="jetRUA Ep 1 to Ep 5 self-calibrating learning curve" width="100%">
</p>

---

## Demos

All simulation videos run continuous unpaused MuJoCo physics at `1.00×` wall-clock with floating policy camera PIPs.

### Bimanual YAM packing

Both 6-DoF i2rt-style YAM arms coordinate from a single Turn-0 instruction with dual `Left wrist` and `Right wrist` 50 Hz visual feedback ([▶ Watch MP4](./docs/demos/bimanual_yam_packing.mp4)).

<p align="center">
  <img src="./docs/assets/demo_bimanual_yam.gif" alt="jetRUA Bimanual YAM packing MuJoCo recording" width="100%">
</p>

### Camera-bumped pick, 2-height parallax & singulation

Even with `±2 cm / ±3.5°` overhead camera perturbation and zero simulated depth, **jetRUA** solves depth via 2-height wrist parallax ([▶ Watch Pick-Place MP4](./docs/demos/so101_pick_place.mp4)) and singulates touching cubes (`< 15 mm` gap) before sorting ([▶ Watch Singulation & Sort MP4](./docs/demos/so101_sort_two.mp4)).

<p align="center">
  <img src="./docs/assets/demo_pick_place.gif" alt="jetRUA SO-101 pick-place with 2-height parallax MuJoCo recording" width="100%">
</p>

<p align="center">
  <img src="./docs/assets/demo_sort_two.gif" alt="jetRUA SO-101 touching-cube singulation & sorting MuJoCo recording" width="100%">
</p>

| Metric | Multi-Turn REPL RUA (`AMP1`) | **jetRUA (`Ep 1` Cold)** | **jetRUA (`Ep 5` Calibrated)** | Delta |
| :--- | :---: | :---: | :---: | :---: |
| **Mean Wall-Clock Time** | `280.0 s` (`211 s` LLM wait) | **`20.09 s`** | **`14.26 s`** | **`19.6×` faster** |
| **Success Rate (60 DR Eps)** | — | `66.7%` zero-shot | **`91.7%`** (`87.5%` 80-ep Tier 0) | **`2.0×` vs uncalibrated** |
| **Cloud / VLM Calls** | `35–46` turns / ep | **`1`** Turn-0 call / ep | **`1`** Turn-0 call / ep | **`−97%` calls** |
| **Est. Cost / VRAM** | `$0.192 / ep` | `$0.0018` (`$0` Ultra) | **`< 840 MB` RAM / `0 MB` VRAM** | **Runs on CPU laptop** |

> [!TIP]
> Deep dive into per-task Tier 0 / Tier 2 & AMP1 numbers in [`BENCHMARK_REPORT.md`](./BENCHMARK_REPORT.md).

---

## 5-Line Quickstart

Designed to feel as immediate as **LeRobot**:

```bash
git clone https://github.com/personalchandrashekhar-star/jetRUA.git && cd jetRUA
pip install -e .
jetrua info              # inspect detected robots, LIBERO/OpenUSD & active LLM
jetrua                   # launch interactive Studio
```

```python
import jetrua

jetrua.connect("<PASTE_ANY_API_KEY_OR_URL>")          # Anthropic / OpenAI / Gemini / OpenRouter / Ollama / "ultra"
harness = jetrua.Harness.from_robot("bimanual_yam")   # or "so101", "libero_10:0", "my_bot.usd", or lerobot_robot
result = harness.run("pack the three boxes into the bin")
print(result.success, f"{result.wall_s:.2f}s", result.priors_residual_mm)
```

---

## 1-Paste Any LLM

Never configure provider YAML boilerplate. Paste **any single key or URL** in Python, CLI (`jetrua auth "<KEY>"`), or the Web UI **`Connect LLM`** bar — `jetRUA` auto-detects the protocol and stores it safely in gitignored `.env`:

<details>
<summary><b>Click to expand supported LLMs & 1-paste examples</b></summary>

| What you paste | Auto-detected provider | Default model |
| :--- | :--- | :--- |
| `sk-ant-...` | **Anthropic Messages API** | `claude-sonnet-4-5` |
| `sk-or-...` | **OpenRouter** | `google/gemini-2.5-flash` |
| `sk-...` | **OpenAI Chat Completions** | `gpt-4.1` |
| `AIza...` | **Google Gemini REST (JSON Mode)** | `gemini-2.5-flash` |
| `ollama` / `<OPENAI_BASE_URL>` | **Local Ollama / vLLM / OpenAI-compatible** | `qwen2.5-vl` |
| `ultra` | **Google Gemini CLI (warm stream pipe)** | `gemini-2.5-flash` |

```bash
jetrua auth "sk-ant-..."     # works identically for AIza..., sk-..., sk-or-..., or ollama
```

See [`CONNECT_LLM.md`](./CONNECT_LLM.md) for custom endpoints & JSON-schema tuning.

</details>

---

## Give It to an Agent (MCP)

`jetRUA` ships a built-in stdio **MCP server** (`jetrua mcp`) and agent playbook ([`AGENTS.md`](./AGENTS.md)) so your coding agent can inspect cameras, run `12 ms` dry-runs, and operate any robot directly:

<details>
<summary><b>Claude Code · OpenAI Codex · Cursor 1-line setup</b></summary>

- **Claude Code:** `claude mcp add jetrua -- jetrua mcp`
- **OpenAI Codex CLI:** `codex mcp add jetrua -- jetrua mcp`
- **Cursor (`.cursor/mcp.json`):**
  ```json
  { "mcpServers": { "jetrua": { "command": "jetrua", "args": ["mcp"] } } }
  ```

Exposed MCP tools: `jetrua_info`, `jetrua_connect_llm`, `jetrua_load_robot`, `jetrua_observe`, `jetrua_dryrun_12ms`, `jetrua_run_task`.

</details>

---

## Robots, LIBERO & OpenUSD

Bring **any manipulator** — MuJoCo MJCF (`.xml`), URDF (`.urdf`), **OpenUSD** (`.usd` / `.usda` / `.usdc`), **LIBERO** suites, or real **LeRobot** hardware:

| Platform / Source | One-Line Loader | Notes |
| :--- | :--- | :--- |
| **Bimanual YAM (i2rt-style)** | `Harness.from_robot("bimanual_yam")` | Dual 6-DoF + parallel grippers, `packing` & `shape_sorting` |
| **LIBERO (`libero_10`, `90`, `spatial`, `object`, `goal`)** | `Harness.from_libero("libero_10", task_id=0)` | Drop-in `agentview` + `eye_in_hand` `OSC_POSE` + `priors.json` healing |
| **LeRobot Hardware (`SO-101`, `reBot`, `Koch`, `OpenARM`)** | `Harness.from_lerobot(robot)` | Wraps any `lerobot` `Robot.get_observation()` / `send_action()` |
| **Any OpenUSD / URDF / MJCF Robot** | `Harness.from_robot("path/to/robot.usd")` | Auto-parses USD/URDF Xforms, joints, grippers, TCP & cameras into MuJoCo |
| **Built-in 4-Task SO-101 Benchmark** | `jetrua bench` | Zero-token 80-episode DR gate (`87.5%` overall in `33.4 s`) |

<details>
<summary><b>Use with any LIBERO task or OpenUSD robot</b></summary>

```python
from jetrua import Harness

# 1) Any LIBERO benchmark task (libero_10, libero_90, libero_spatial, libero_object, libero_goal)
libero = Harness.from_libero("libero_10", task_id=3)
libero.run()

# 2) Any OpenUSD (.usd/.usda/.usdc), URDF, or MJCF robot exported from Isaac Sim / Blender / Onshape
usd_bot = Harness.from_robot("assets/my_franka.usd", tcp_site="panda_hand_tcp")
usd_bot.run("pick the red block and place it in the tray")
```

</details>

---

## Architecture — Local vs. Cloud & How jetRUA Differs

<p align="center">
  <img src="./docs/assets/architecture_map.png" alt="jetRUA Architecture — Cloud Turn-0 vs Local 50 Hz Runtime" width="100%">
</p>

- **Cloud once at Turn 0, 100% local after:** `Brain` compiles a compact JSON `PrimitiveDAG` in 1 call, while `Eyes`, the `12 ms` `d_sandbox` physics dry-run, and the `50 Hz` `Spine` run locally on CPU (`< 1 GB` RAM) — eliminating the 40-turn cloud waits in REPL RUAs (`AMP1` / `world-use`).
- **Depth-free RGB manipulation:** 2-height wrist parallax recovers 3D grasp depth from ordinary overhead + wrist RGB cameras without depth sensors.
- **Self-calibrating `priors.json` flywheel:** Grasp-time encoder FK updates camera extrinsics across episodes and Canary-promotes faster trajectories with automatic rollback.

---

## Studio

Inspect live camera feeds, Turn-0 action graphs, and episode-to-episode `priors.json` calibration in the interactive Studio:

```bash
jetrua
```

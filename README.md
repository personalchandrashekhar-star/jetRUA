# jetRUA — 1-Call Turn-0 Robot Harness for Any LLM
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

**jetRUA** turns any LLM or coding agent into a **50 Hz self-calibrating robot controller** — achieving **83.3%** (vs **8.3%** matched multi-turn REPL, **2.0×** faster wall-clock, **−82%** tokens) on domain-randomized tabletop tasks, **95.0%** on randomized Bimanual YAM, and **96.7%** on real `libero_object` (`29/30`, zero depth sensors). The VLM inspects the scene once at Turn 0; **jetRUA** contact-dry-runs on CPU, servos at 50 Hz, and calibrates camera offsets across episodes.

[Quickstart](#5-line-quickstart) · [Connect LLM](#1-paste-any-llm)

---

## Benchmarks

Evaluated with live Gemini VLM across **60 domain-randomized episodes** (`±2 cm / ±3.5°` camera jitter, friction `0.4–1.1`, touching cubes) and matched **Multi-Turn REPL** runs, plus real **LIBERO** and closed-loop **Menagerie `i2rt_yam`** benchmarks:

<p align="center">
  <img src="./docs/assets/benchmark_chart.svg" alt="Matched Multi-Turn REPL vs jetRUA benchmark chart" width="100%">
</p>

<p align="center">
  <img src="./docs/assets/learning_curve.svg" alt="jetRUA Ep 1 to Ep 5 self-calibrating live-VLM learning curve" width="100%">
</p>

---

## Demos

All simulation videos run continuous unpaused MuJoCo physics at `1.00×` wall-clock with live policy camera insets.

### Real LIBERO `libero_object` (`29/30` · `96.7%`)

Closed-loop 7-DoF `OSC_POSE` control with offline RGB OpenCV grounding + 2-height `robot0_eye_in_hand` parallax and `priors.json` extrinsics calibration (`0` VLM tokens; live Turn-0 VLM optional via API key), evaluated against LIBERO's BDDL predicate ([▶ Watch LIBERO MP4](./docs/demos/libero_object.mp4)).

<p align="center">
  <img src="./docs/assets/demo_libero.gif" alt="jetRUA LIBERO libero_object closed-loop MuJoCo recording" width="100%">
</p>

### Bimanual YAM packing (`19/20` · `95.0%`)

Dual Menagerie `i2rt_yam` arms (`top_cam` RGB detection over `±2.5–3.0 cm` randomized spawns + dual wrist-cam centering + `mink` QP IK; fixed `shape_sorting` board slots) ([▶ Watch MP4](./docs/demos/bimanual_yam_packing.mp4)).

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

| Metric | Multi-Turn REPL Baseline (Matched VLM) | **jetRUA (`Ep 1` Cold)** | **jetRUA (`Ep 5` Calibrated)** | Delta |
| :--- | :---: | :---: | :---: | :---: |
| **Solve Rate (Live VLM DR)** | `8.3%` (`1/12`, `6t` max) | `58.3%` (`7/12`) | **`83.3%`** (`10/12`; `76.7%` / `60` live eps) | **`10.0×` solve rate** |
| **Mean Wall-Clock Time** | `42.95 s` (`35.2 s` VLM wait) | `25.97 s` (`18.9 s` motion) | **`21.10 s`** (`13.49 s` motion + `7.5 s` VLM) | **`2.04×` faster total** |
| **Model Calls & Tokens / Ep** | `5.67` turns · `17,452` tok | **`1`** Turn-0 call · `3,074` tok | **`1`** Turn-0 call · `3,074` tok | **`−82.4%` calls & tokens** |
| **YAM & LIBERO Suites** | — | YAM: **`95.0%`** (`19/20` closed-loop) | `libero_object`: **`96.7%`** (`29/30`, `8.17 s`) | **`< 660 MB` RAM / `0 MB` VRAM** |

> [!TIP]
> Token counts (`3,074` tok/ep) report fresh Turn-0 tokens (`fresh_tokens`); the matched Multi-Turn REPL baseline ran `max_turns=6` with text OBB observations. Full per-episode metrics, scripts, and LIBERO setup details are in [`BENCHMARK_REPORT.md`](./BENCHMARK_REPORT.md).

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
| `ollama` / `moondream` / `molmo` / `<URL>` | **Local `< 8 GB` VLM (Ollama / vLLM)** | `qwen2.5-vl:3b` (`~2.4 GB` VRAM) |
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
| **Built-in 4-Task SO-101 Benchmark** | `jetrua bench` | Deterministic 80-ep DR gate (**`95.0%`** / `76 of 80`) + Red-Team DR (`14/16`) |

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

- **Cloud or `< 8 GB` local VLM once at Turn 0, 100% CPU local after:** `Brain` compiles a compact JSON `PrimitiveDAG` in 1 call (supporting cloud APIs or `< 8 GB` Ollama VLMs like `qwen2.5-vl:3b`, `moondream`, and `molmo`), while `Eyes`, the dual-`MjData` `mj_step` contact dry-run, `mink` / DLS IK, and the `50 Hz` `Spine` + Event-Triggered Local Verifier (`0` extra VLM calls) run locally on CPU (`< 1,100` Core LOC, `0 MB` runtime VRAM).
- **Depth-free RGB perception (`AxisGuide` + Epipolar Pointing):** Turn-0 RGB overlays calibrated robot base `+X/+Y/+Z` arrows (`AxisGuide`), supports normalized `[0..100]` / `[0..1000]` 2D open-vocab pointing, and solves depth via epipolar wrist-ray matching & 2-view triangulation (`< 2 mm` error, zero depth sensors).
- **Self-calibrating `priors.json` flywheel:** Grasp-time encoder FK updates camera extrinsics across episodes and Canary-promotes faster trajectories with automatic rollback.

---

## Studio

Inspect live camera feeds, Turn-0 action graphs, and episode-to-episode `priors.json` calibration in the interactive Studio:

```bash
jetrua
```

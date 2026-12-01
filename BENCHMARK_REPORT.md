# Benchmark Report: MuJoCo Simulation Results & Reproducibility

All benchmarks below are **closed-loop MuJoCo physics evaluations** (`0` ground-truth object `xpos` reads during control; perception runs strictly from rendered RGB camera frames). Every number is generated from committed evaluation scripts and per-episode logs in `artifacts/`.

---

## 1. Self-Calibrating `priors.json` Flywheel (`SO101BenchEnv` MuJoCo 4-Task DR)

Evaluated across **60 deterministic episodes** (`4 tasks × 3 bumped camera rigs × 5 sequential episodes` via `python tests/run_tier2_eval.py --mock`, zero API keys required to reproduce; also runnable against any live VLM via `python tests/run_tier2_eval.py`) with zero depth sensors, randomized object placement, touching cubes, and **`±2 cm / ±3.5°` top-camera perturbations**:

| Metric (`artifacts/tier2_eval.json`) | **`Ep 1` Cold** (`12` eps) | **`Ep 5` Calibrated** (`12` eps) | Overall (`60` eps) |
| :--- | :---: | :---: | :---: |
| **Sim Solve Rate** | `83.3%` (`10 / 12`) | **`91.7%`** (`11 / 12`) | **`85.0%`** (`51 / 60`) |
| **50 Hz Sim Motion Time** | `14.13 s` (`0 / 12` Canary) | **`13.91 s`** (`11.75 s` on Ep 4, `10 / 12` Canary) | `< 0.6 s` CPU compute / ep |
| **Canary Promotion Gate** | `0 / 12` (`>= 3` triangulated grasps req.) | `10 / 12` promoted (`0.155 m/s` + `joint_sag_rad`) | Automatic rollback on miss |
| **Runtime Footprint** | `956.1 MB` peak RAM / `0.0 MB` VRAM | `956.1 MB` peak RAM / **`0.0 MB` VRAM** | 100% CPU runtime |

### Per-Task Breakdown (`60/60` episodes)
- `so101_push_sweep`: Ep 1 `3/3` → Ep 5 `3/3`, overall `15/15` (`100.0%`)
- `so101_pick_place`: Ep 1 `3/3` → Ep 5 `3/3`, overall `14/15` (`93.3%`)
- `so101_sort_two`: Ep 1 `2/3` → Ep 5 `3/3`, overall `11/15` (`73.3%`)
- `so101_stack_cubes`: Ep 1 `2/3` → Ep 5 `2/3`, overall `11/15` (`73.3%`)

---

## 2. Multi-Robot MuJoCo Closed-Loop Suites (RGB-Only)

| Simulated Suite / Robot | Script & Artifact | Episodes | Pass Rate | Motion / Compute Time | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Bimanual `i2rt_yam` (`packing` + `shape_sorting`)** | `benchmarks/run_yam_eval.py` → `artifacts/yam_eval.json` | `20` | **`95.0%` (`19/20`)** | `5.16 s` sim motion (`0.51 s` CPU) | `10/10` packing + `9/10` shape sorting over `±2.5–3.0 cm` randomized spawns (`top_cam` + dual wrist cams + lazy `mink` QP IK) |
| **Seeed `reBot` B601 (`6-DoF` MuJoCo IK Preview)** | `tests/test_universal.py::test_rebot_b601_pick_and_place` | `1` (CI) | **`100%` (`1/1`)** | `13.44 s` sim motion | `mink` QP IK (`solver="daqp"`, `1.15 rad/s` cap) + RGB `top_cam` grasp, stack, push & tray ops |
| **SO-101 Tier-0 Offline 4-Task Gate** | `tests/test_tier0_bench.py` → `artifacts/tier0_bench.json` | `80` | **`92.5%` (`74/80`)** | `7.34s–23.83s` sim motion | **`20/20` pick-place, `20/20` sort-two** (parallel C++ `mujoco.rollout` CEM singulation), `17/20` stack, `17/20` sweep under `±2 cm / ±3.5°` camera DR |
| **Turn-0 Python `robo.*` Policy Suite (Live VLM)** | `benchmarks/run_dsl_eval.py` → `artifacts/dsl_eval.json` | `8` + `3` | **`100%` (`8/8` + `3/3`)** | `7.70 s` sim (`10.61 s` VLM) | Live `Gemini 4 Neon (Low)` (`8` VLM calls, `2757.1` tok avg) emitting `robo.*` Python (`pick_place`, `stack_cubes`, `push_sweep`, `tray_rim_grasp`) + `3/3` cross-embodiment (`rebot`, `bimanual_yam`, `OpenUSD`) |
| **SO-101 Red-Team Adversarial DR** | `tests/test_redteam_dr.py` | `16` | **CI-verified** | `< 15 s` batch CPU | High glare (`0.92` spec), low friction (`0.40`), `±2 cm / ±3.5°` camera bump + touching spawns |

---

## 3. Reproduce Any Number

```bash
pip install -e ".[usd]"
pytest tests/test_tier0_bench.py -s -q              # 80-ep SO-101 deterministic MuJoCo gate -> artifacts/tier0_bench.json
python tests/run_tier2_eval.py --mock               # 60-ep deterministic priors.json flywheel -> artifacts/tier2_eval.json
python benchmarks/run_yam_eval.py                   # 20-seed closed-loop Menagerie i2rt_yam eval -> artifacts/yam_eval.json
python benchmarks/run_dsl_eval.py --seeds 2         # 8-ep live-VLM robo.* Python + 3-robot suite (use --mock offline)
pytest tests/test_dsl_receipts.py tests/test_redteam_dr.py tests/test_universal.py -q
```

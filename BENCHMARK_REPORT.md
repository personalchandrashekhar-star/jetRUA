# Benchmark Report: MuJoCo Simulation Results & Reproducibility

All benchmarks below are **closed-loop MuJoCo physics evaluations** (`0` ground-truth object `xpos` reads during control; perception runs strictly from rendered RGB camera frames). Every number is generated from committed evaluation scripts and per-episode logs in `artifacts/`.

---

## 1. Self-Calibrating `priors.json` Flywheel (`SO101BenchEnv` MuJoCo 4-Task DR)

Evaluated across **60 live-Gemini episodes** (`4 tasks × 3 bumped camera rigs × 5 sequential episodes`, zero depth sensors, randomized object placement, touching cubes, and **`±2 cm / ±3.5°` top-camera perturbations**):

| Metric (`artifacts/tier2_eval.json`) | **`Ep 1` Cold** (`12` eps) | **`Ep 5` Calibrated** (`12` eps) | Overall (`60` live eps) |
| :--- | :---: | :---: | :---: |
| **Sim Solve Rate** | `75.0%` (`9 / 12`) | **`100.0%`** (`12 / 12`) | **`88.3%`** (`53 / 60`, `0` fallbacks) |
| **Sim Motion + Live LLM Time** | `25.05 s` (`20.69 s` motion + LLM) | **`19.25 s`** (`15.37 s` 50 Hz motion + `4.91 s` LLM) | `< 0.6 s` CPU compute / ep |
| **LLM Calls & Tokens / Ep** | `1` Turn-0 call · `2,720` tok | **`1`** Turn-0 call · `2,720` tok | `163,179` total tok |
| **Runtime Footprint** | `867.9 MB` RAM / `0.0 MB` VRAM | `867.9 MB` RAM / **`0.0 MB` VRAM** | 100% CPU runtime |

### Per-Task Breakdown (`60/60` episodes)
- `so101_pick_place`: Ep 1 `3/3` → Ep 5 `3/3`, overall `15/15` (`100.0%`)
- `so101_push_sweep`: Ep 1 `2/3` → Ep 5 `3/3`, overall `14/15` (`93.3%`)
- `so101_stack_cubes`: Ep 1 `2/3` → Ep 5 `3/3`, overall `13/15` (`86.7%`)
- `so101_sort_two`: Ep 1 `2/3` → Ep 5 `3/3`, overall `11/15` (`73.3%`)

---

## 2. Multi-Robot MuJoCo Closed-Loop Suites (RGB-Only)

| Simulated Suite / Robot | Script & Artifact | Episodes | Pass Rate | Motion / Compute Time | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Bimanual `i2rt_yam` (`packing` + `shape_sorting`)** | `benchmarks/run_yam_eval.py` → `artifacts/yam_eval.json` | `20` | **`95.0%` (`19/20`)** | `5.16 s` sim motion (`0.46 s` CPU) | `10/10` packing + `9/10` shape sorting over `±2.5–3.0 cm` randomized spawns (`top_cam` + dual wrist cams + `mink` QP IK) |
| **Seeed `reBot` B601 (`6-DoF` MuJoCo IK Preview)** | `tests/test_universal.py::test_rebot_b601_pick_and_place` | `1` (CI) | **`100%` (`1/1`)** | `13.44 s` sim motion | `mink` QP IK (`solver="daqp"`, `1.15 rad/s` cap) + RGB `top_cam` grasp into tray |
| **SO-101 Tier-0 Offline 4-Task Gate** | `tests/test_tier0_bench.py` → `artifacts/tier0_bench.json` | `80` | **`92.5%` (`74/80`)** | `8.33s–25.71s` sim motion | Deterministic OBB grounding + `12 ms` `mj_step` contact dry-run + in-place `+5.5 cm` local retry |
| **SO-101 Red-Team Adversarial DR** | `tests/test_redteam_dr.py` | `16` | **`87.5%` (`14/16`)** | `< 12 s` batch CPU | High glare (`0.92` spec), low friction (`0.40`), `±2 cm / ±3.5°` camera bump + touching spawns |

---

## 3. Reproduce Any Number

```bash
pip install -e ".[usd]"
jetrua auth "<GEMINI_OR_OPENAI_OR_ANTHROPIC_KEY>"   # optional; Tier-0 & YAM require 0 API tokens
pytest tests/test_tier0_bench.py -s -q              # 80-ep SO-101 deterministic MuJoCo gate
python tests/run_tier2_eval.py                      # 60-ep live-LLM priors.json MuJoCo flywheel
python benchmarks/run_yam_eval.py                   # 20-seed closed-loop Menagerie i2rt_yam eval
pytest tests/test_universal.py -q                   # reBot B601 IK, YAM, OpenUSD, LeRobot & MCP
```

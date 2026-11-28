# Benchmark Report: MuJoCo Simulation Results & Reproducibility

All benchmarks below are **closed-loop MuJoCo physics evaluations** (`0` object `xpos` ground-truth reads during control; perception runs strictly from rendered RGB camera frames). Every number is generated from committed evaluation scripts and per-episode logs in `artifacts/`.

---

## 1. Live-LLM Ablation Under Camera Perturbations (`SO101BenchEnv` MuJoCo 4-Task DR)

Both configurations ran against the **same live Gemini VLM** with zero depth sensors, randomized object placement, touching cubes, and **`±2 cm / ±3.5°` top-camera rig perturbations**.

> **Scope note:** The Multi-Turn REPL baseline measures what happens when an LLM issues raw step-by-step `[x, y, z, jaw]` moves from uncalibrated overhead OBBs within a 6-turn budget (`max_turns=6`, without `jetRUA`'s Turn-0 DAG compilation, 2-height wrist parallax triangulation, or `priors.json` calibration). Because camera bumps shift overhead ray projections by `2–4 cm` and multi-object tasks (`sort_two`) exceed 6 single-waypoint turns, uncalibrated step-by-step control breaks down quickly.

| Metric (MuJoCo DR Sim) | Uncalibrated Multi-Turn REPL (`artifacts/repl_baseline.json`) | **jetRUA (`Ep 1` Cold)** (`artifacts/tier2_eval.json`) | **jetRUA (`Ep 5` Calibrated)** (`artifacts/tier2_eval.json`) | Delta (`Ep 5` vs REPL) |
| :--- | :---: | :---: | :---: | :---: |
| **Episodes Evaluated** | `12` (`4 tasks × 3 seeds`, `6`-turn budget) | `12` (`Ep 1` across `3` bumped camera rigs) | `12` (`Ep 5` across `3` rigs; `60` live total) | **`60/60` live VLM (`0` fallbacks)** |
| **Sim Solve Rate** | `8.3%` (`1 / 12`) | `75.0%` (`9 / 12`) | **`100.0%`** (`12 / 12`; `88.3%` / `53/60` overall) | **`+25%` Ep 1 → Ep 5 calibration gain** |
| **Sim Motion + Live LLM Time** | `42.95 s` (`35.19 s` LLM + `7.76 s` sim motion) | `25.05 s` (`20.69 s` motion + LLM) | **`19.25 s`** (`15.37 s` 50 Hz sim motion + `4.91 s` mean LLM; `< 0.6 s` CPU) | **`2.23×` faster** |
| **LLM Calls / Episode** | `5.67` turns / ep | **`1`** Turn-0 call / ep | **`1`** Turn-0 call / ep | **`−82.4%` model calls** |
| **Tokens / Episode** | `17,452` tok (`209,422` total / `12` eps) | `2,720` mean tok / ep (`163,179` / `60` eps) | **`2,720`** mean tok / ep | **`−84.4%` tokens** |
| **Runtime Footprint** | — | `867.9 MB` peak RAM / **`0.0 MB` VRAM** | `867.9 MB` peak RAM / **`0.0 MB` VRAM** | **100% CPU runtime** |

### Per-Task Live-LLM Sim Breakdown (`artifacts/tier2_eval.json`, 60/60 episodes)
- `so101_pick_place`: Ep 1 `3/3` → Ep 5 `3/3`, overall `15/15` (`100.0%`)
- `so101_stack_cubes`: Ep 1 `2/3` → Ep 5 `3/3`, overall `13/15` (`86.7%`)
- `so101_sort_two`: Ep 1 `2/3` → Ep 5 `3/3`, overall `11/15` (`73.3%`)
- `so101_push_sweep`: Ep 1 `2/3` → Ep 5 `3/3`, overall `14/15` (`93.3%`)

---

## 2. Multi-Robot MuJoCo Closed-Loop Evaluations (RGB-Only, Zero Object `xpos` Reads)

| Simulated Suite / Robot | Script & Artifact | Episodes | Pass Rate | Motion / Compute Time | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Bimanual `i2rt_yam` (`packing` + `shape_sorting`)** | `benchmarks/run_yam_eval.py` → `artifacts/yam_eval.json` | `20` | **`95.0%` (`19/20`)** | `5.16 s` sim motion (`0.46 s` CPU) | `10/10` packing + `9/10` shape sorting over `±2.5–3.0 cm` randomized spawns using `top_cam` + dual wrist-cam centering + `mink` QP IK |
| **Seeed `reBot` B601 (`6-DoF` MuJoCo IK Preview)** | `tests/test_universal.py::test_rebot_b601_pick_and_place` | `1` (CI) | **`100%` (`1/1`)** | `13.44 s` sim motion (`18.6 s` w/ LLM) | `mink` QP IK (`solver="daqp"`, `1.15 rad/s` cap) + RGB `top_cam` grasp into tray |
| **SO-101 Tier-0 Offline 4-Task Gate** | `tests/test_tier0_bench.py` → `artifacts/tier0_bench.json` | `80` | **`92.5%` (`74/80`)** | `8.33s–25.71s` sim motion | Deterministic OBB grounding + `12 ms` `mj_step` contact dry-run + in-place `+5.5 cm` local CPU retry |
| **SO-101 Red-Team Adversarial DR** | `tests/test_redteam_dr.py` | `16` | **`87.5%` (`14/16`)** | `< 12 s` batch CPU | High glare (`0.92` spec), low friction (`0.40`), `±2 cm / ±3.5°` camera bump + touching spawns |

---

## 3. Reproduce Any Number

Configure any API key first (`jetrua auth "<GEMINI_OR_OPENAI_OR_ANTHROPIC_KEY>"` or local Ollama):

```bash
pip install -e ".[usd]"
pytest tests/test_tier0_bench.py -s -q     # 80-ep SO-101 deterministic MuJoCo gate (0 API tokens)
python tests/run_tier2_eval.py             # 60-ep live-LLM priors.json MuJoCo flywheel
python benchmarks/run_repl_baseline.py     # 12-ep uncalibrated Multi-Turn REPL ablation (max_turns=6)
python benchmarks/run_yam_eval.py          # 20-seed closed-loop Menagerie i2rt_yam MuJoCo eval
pytest tests/test_universal.py -q          # reBot B601 IK, YAM, OpenUSD, LeRobot & MCP tests
```

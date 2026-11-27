# Benchmark Report: Empirical Results & Reproducibility

Every figure below is generated directly from committed evaluation scripts and raw per-episode logs in `artifacts/`:

---

## 1. Live-LLM Matched Head-to-Head (`SO101BenchEnv` 4-Task DR Suite)

Both systems ran against the **exact same live Gemini LLM** (`gemini-ultra-live`), with zero depth sensors, randomized object placement, touching cubes, and `±2 cm / ±3.5°` camera rig perturbations:

| Metric | Multi-Turn REPL Baseline (`artifacts/repl_baseline.json`) | **jetRUA (`Ep 1` Cold)** (`artifacts/tier2_eval.json`) | **jetRUA (`Ep 5` Calibrated)** (`artifacts/tier2_eval.json`) | Verified Delta (Ep 5 vs REPL) |
| :--- | :---: | :---: | :---: | :---: |
| **Episodes Evaluated** | `12` (`4 tasks × 3 seeds`, max `6` turns) | `12` (`Ep 1` across `3` camera rigs) | `12` (`Ep 5` across `3` camera rigs; `60` live total) | **`60/60` live LLM (`0` fallbacks)** |
| **Success Rate** | `8.3%` (`1 / 12`) | `75.0%` (`9 / 12`) | **`100.0%`** (`12 / 12`; `88.3%` / `53/60` overall) | **`12.0×` solve rate** |
| **Total Wall-Clock Time** | `42.95 s` (`35.19 s` LLM + `7.76 s` motion) | `25.05 s` (`20.69 s` motion + LLM) | **`19.25 s`** (`15.37 s` motion + `4.91 s` mean LLM) | **`2.23×` faster wall-clock** |
| **LLM Calls / Episode** | `5.67` turns / ep | **`1`** Turn-0 call / ep | **`1`** Turn-0 call / ep | **`−82.4%` model calls** |
| **Tokens / Episode** | `17,452` tok (`209,422` total / `12` eps) | `2,720` mean tok / ep (`163,179` / `60` eps) | `2,720` mean tok / ep | **`−84.4%` tokens** |
| **Memory Footprint** | — | `867.9 MB` peak RAM / `0.0 MB` VRAM | **`867.9 MB` peak RAM / `0.0 MB` VRAM** | CPU-only |

### Per-Task Live-LLM Breakdown (`artifacts/tier2_eval.json`, 60/60 live episodes)
- `so101_pick_place`: Ep 1 `3/3` → Ep 5 `3/3`, overall `15/15` (`100.0%`)
- `so101_stack_cubes`: Ep 1 `2/3` → Ep 5 `3/3`, overall `13/15` (`86.7%`)
- `so101_sort_two`: Ep 1 `2/3` → Ep 5 `3/3`, overall `11/15` (`73.3%`)
- `so101_push_sweep`: Ep 1 `2/3` → Ep 5 `3/3`, overall `14/15` (`93.3%`)

---

## 2. Multi-Robot Closed-Loop Evaluations (RGB-Only, Zero Object `xpos` Reads)

| Suite / Robot | Script & Artifact | Episodes | Pass Rate | Mean Motion / Wall | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Bimanual `i2rt_yam` (`packing` + `shape_sorting`)** | `benchmarks/run_yam_eval.py` → `artifacts/yam_eval.json` | `20` | **`95.0%` (`19/20`)** | `5.16 s` motion (`0.46 s` CPU) | `10/10` packing + `9/10` shape sorting over `±2.5–3.0 cm` randomized spawns using `top_cam` + dual wrist-cam centering + `mink` QP IK |
| **Seeed `reBot` B601 (`6-DoF` MuJoCo IK Preview)** | `tests/test_universal.py::test_rebot_b601_pick_and_place` | `1` (CI) | **`100%` (`1/1`)** | `13.44 s` motion (`18.6 s` w/ LLM) | `mink` QP IK (`solver="daqp"`, `1.15 rad/s` cap) + RGB `top_cam` grasp into tray; simulated preview until real hardware capture is added |
| **SO-101 Tier-0 Offline 4-Task Gate** | `tests/test_tier0_bench.py` → `artifacts/tier0_bench.json` | `80` | **`92.5%` (`74/80`)** | `8.33s–25.71s` motion | Deterministic OBB grounding + `12 ms` `mj_step` contact dry-run + local CPU auto-retry |
| **SO-101 Red-Team Adversarial DR** | `tests/test_redteam_dr.py` | `16` | **`87.5%` (`14/16`)** | `< 12 s` batch | High glare (`0.92` spec), low friction (`0.40`), `±2 cm / ±3.5°` camera bump + touching spawns |

---

## 3. Reproduce Any Number

```bash
pip install -e ".[usd]"
pytest tests/test_tier0_bench.py -s -q     # 80-ep SO-101 deterministic gate
python tests/run_tier2_eval.py             # 60-ep live-LLM priors.json flywheel
python benchmarks/run_repl_baseline.py     # 12-ep matched Multi-Turn REPL baseline (max_turns=6)
python benchmarks/run_yam_eval.py          # 20-seed closed-loop Menagerie i2rt_yam eval
pytest tests/test_universal.py -q          # reBot B601 IK, YAM, OpenUSD, LeRobot & MCP tests
```

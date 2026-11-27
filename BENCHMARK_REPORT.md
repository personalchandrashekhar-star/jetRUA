# Benchmark Report: Empirical Results & Reproducibility

Every figure below is generated directly from committed evaluation scripts and raw per-episode logs in `artifacts/`:

---

## 1. Live-VLM Matched Head-to-Head (`SO101BenchEnv` 4-Task DR Suite)

Both systems ran against the **exact same live Gemini VLM (`vlm_source: gemini-ultra-live`)**, with zero depth sensors, randomized object/cube placement, and `±2 cm / ±3.5°` camera rig perturbations:

| Metric | Multi-Turn REPL Baseline (`artifacts/repl_baseline.json`) | **jetRUA (`Ep 1` Cold)** (`artifacts/tier2_eval.json`) | **jetRUA (`Ep 5` Calibrated)** (`artifacts/tier2_eval.json`) | Verified Delta (Ep 5 vs REPL) |
| :--- | :---: | :---: | :---: | :---: |
| **Episodes Evaluated** | `12` (`4 tasks × 3 seeds`, max `6` turns) | `12` (`Ep 1` across `3` camera rigs) | `12` (`Ep 5` across `3` camera rigs; `60` live total) | **`60/60` live VLM (`0` fallbacks)** |
| **Success Rate** | `8.3%` (`1 / 12`) | `58.3%` (`7 / 12`) | **`83.3%`** (`10 / 12`; `76.7%` across all `60` eps) | **`10.0×` solve rate** |
| **Total Wall-Clock Time** | `42.95 s` (`35.19 s` VLM + `7.76 s` motion) | `25.97 s` (`18.94 s` motion + VLM) | **`21.10 s`** (`13.49 s` motion + `7.49 s` CLI VLM) | **`2.04×` faster wall-clock** |
| **VLM Calls / Episode** | `5.67` turns / ep | **`1`** Turn-0 call / ep | **`1`** Turn-0 call / ep | **`−82.4%` model calls** |
| **Tokens / Episode** | `17,452` tok (`209,422` total / `12` eps) | `3,074` mean tok / ep (`184,434` / `60` eps) | `3,074` mean tok / ep | **`−82.4%` VLM tokens** |
| **Memory Footprint** | — | `657.1 MB` peak RAM / `0.0 MB` VRAM | **`657.1 MB` peak RAM / `0.0 MB` VRAM** | CPU-only |

### Per-Task Live-VLM Breakdown (`artifacts/tier2_eval.json`, 60/60 live episodes)
- `so101_pick_place`: Ep 1 `2/3` → Ep 5 `3/3`, overall `13/15` (`86.7%`)
- `so101_stack_cubes`: Ep 1 `2/3` → Ep 5 `3/3`, overall `11/15` (`73.3%`)
- `so101_sort_two`: Ep 1 `1/3` → Ep 5 `2/3`, overall `11/15` (`73.3%`)
- `so101_push_sweep`: Ep 1 `2/3` → Ep 5 `2/3`, overall `11/15` (`73.3%`)

---

## 2. Multi-Embodiment Closed-Loop Evaluations (RGB-Only, Zero Object `xpos` Reads)

| Suite / Robot | Script & Artifact | Episodes | Pass Rate | Mean Motion / Wall | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`LIBERO` (`libero_object`, 10 tasks × 3 seeds)** | `benchmarks/run_libero_eval.py` → `artifacts/libero_eval.json` | `30` | **`96.7%` (`29/30`)** | `8.17 s` (`190.6` steps) | True BDDL `env.check_success()`; RGB-only 2-height parallax + `OSC_POSE`; final residual `[9.88, -1.33] mm` (`0` VLM tokens — OpenCV grounding) |
| **Bimanual `i2rt_yam` (`packing` + `shape_sorting`)** | `benchmarks/run_yam_eval.py` → `artifacts/yam_eval.json` | `20` | **`95.0%` (`19/20`)** | `5.16 s` motion (`0.86 s` CPU) | `10/10` packing + `9/10` shape sorting over `±2.5–3.0 cm` randomized spawns using `top_cam` + dual wrist-cam centering + `mink` QP IK (fixed `sort_board` slots) |
| **SO-101 Tier-0 Offline 4-Task Gate** | `tests/test_tier0_bench.py` → `artifacts/tier0_bench.json` | `80` | **`95.0%` (`76/80`)** | `8.33s–25.92s` motion (`37.96 s` batch) | Deterministic OBB grounding + `mj_step` contact dry-run + Event-Triggered Local Verifier (`100%` pick-place, `90%` stack, `90%` sort-two, `100%` push-sweep) |
| **SO-101 Red-Team Adversarial DR** | `tests/test_redteam_dr.py` | `16` | **`87.5%` (`14/16`)** | `< 12 s` batch | Glare (`0.92` spec), low friction (`0.40`), `±2 cm / ±3.5°` camera bump + touching spawns (`4/4` pick-place, `4/4` stack, `2/4` sort-two, `4/4` push-sweep) |

---

## 3. Reproduce Any Number

```bash
pip install -e ".[usd]"
pytest tests/test_tier0_bench.py -s -q                     # 80-ep SO-101 deterministic gate
python tests/run_tier2_eval.py                             # 60-ep live-VLM priors.json flywheel
python benchmarks/run_repl_baseline.py                     # 12-ep matched Multi-Turn REPL baseline (max_turns=6, text OBBs)
python benchmarks/run_yam_eval.py                          # 20-seed closed-loop Menagerie i2rt_yam eval

# Isolated LIBERO evaluation venv (Python 3.11 + robosuite==1.4.1 + bddl + LIBERO)
uv venv --python 3.11 .libero-venv && uv pip install --python .libero-venv/bin/python robosuite==1.4.1 mujoco==3.2.7 bddl easydict cloudpickle gym opencv-python-headless "numpy<2"
.libero-venv/bin/python benchmarks/run_libero_eval.py      # 30-ep real LIBERO libero_object eval
```

> Methodology notes: `3,074 tok/ep` in `tier2_eval.json` counts fresh Turn-0 tokens (`fresh_tokens`); the matched REPL baseline ran `max_turns=6` with uncalibrated text OBB observations (`no image attachments per turn`); and `libero_object` used offline RGB OpenCV grounding (`0` VLM tokens). External literature context: multi-turn reasoning loops on long-horizon kitchen/articulated tasks such as Apple AMP1 (`arxiv.org/html/2611.09892v4`) report `~280 s` mean episode latency across `35–46` turns; all speedup & accuracy ratios in `README.md` charts use our matched live `repl_baseline.json` vs `tier2_eval.json` runs above.

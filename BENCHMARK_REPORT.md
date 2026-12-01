# Benchmark Report: Live VLM vs. Offline MuJoCo Suites

Every benchmark below runs closed-loop physics in MuJoCo (`0` ground-truth free-body `xpos` reads in `Spine` control/preflight; perception reads rendered RGB camera frames and encoder joint angles). Every result corresponds to a committed script and JSON log in `artifacts/`.

---

## 1. Unhinted Zero-Shot Live-VLM Suite (`benchmarks/run_dsl_eval.py`)

Evaluated live against **`gemini-4-neon-low`** across **20 episodes** (`4 plain-English tasks × 5 seeds`) using [`benchmarks/run_dsl_eval.py`](./benchmarks/run_dsl_eval.py) (`artifacts/dsl_eval.json`). Prompts contain **only natural-language goals + the generic JSON output format rule**—zero Python function names, variable names, or `if/else` templates. Turn-1 escalation replanning is enabled on misses (`mean_vlm_calls = 1.15`).

| Metric (`artifacts/dsl_eval.json`) | Value | Notes |
| :--- | :---: | :--- |
| **Overall Live-VLM Solve Rate** | **`15 / 20` (`75.0%`)** | Unhinted plain-English prompts |
| **Valid `robo.*` Code Emitted** | `19 / 20` | `vlm_push_sweep` seed `0` hit a concurrent CLI `ultra-error` (`0` VLM calls) |
| **VLM Calls / Mean Wall Time** | `23` total (`1.15` avg) / `28.74 s` | Turn-1 retries triggered cleanly on misses (`s=2` pick-place, `s=1` sort-two recovered) |
| **Mean Tokens / Mean Sim Motion** | `4,476.2` tok / `13.02 s` | `0.0 MB` VRAM, CPU MuJoCo physics |

### Per-Task Live-VLM Breakdown (`N = 5` seeds each)
- `vlm_pick_place` (*"Put the red cube into the green bin."*): **`4 / 5` (`80%`)** — passed seeds `0, 1, 2, 4` (`s=2` recovered via Turn-1); seed `3` failed to grasp.
- `vlm_stack_cubes` (*"Stack the red cube on top of the blue cube."*): **`3 / 5` (`60%`)** — passed seeds `1, 2, 3`; seeds `0, 4` missed alignment (`stack_xy_err = 0.042–0.045 m`).
- `vlm_push_sweep` (*"Push the yellow cube onto the green square."*): **`4 / 5` (`80%`, `4 / 4` when VLM responded)** — seed `0` errored before VLM output; seeds `1, 2, 3, 4` passed.
- `vlm_sort_two` (*"Put the red cube on the red square and the blue cube on the blue square."*): **`4 / 5` (`80%`)** — passed seeds `0, 1, 2, 4` (VLM autonomously wrote vector push separation on touching `gap < 0.015` scenes in `s=0` and `s=2`); seed `3` placed blue off-zone (`db = 0.070 m`).

### Offline Cross-Embodiment `robo.*` Manipulation & Mesh USD (`0` VLM calls): `3 / 3`
- **`rebot` (`RebotArena`):** Executed `robo.pick("red")` + `robo.place("green")` cleanly (`6.66 s` sim motion, `red=[0.42, 0.003, 0.024]`).
- **`bimanual_yam` (`BimanualYAMArena`):** Executed `robo.find("green")` + `robo.pick(...)` + `robo.place([0.20, 0.03, 0.06])` on the mint block (`8.32 s` sim motion, `disp_m = 0.1347`).
- **`custom:usda_mesh` (`arm6_mesh.usda`):** Compiled `UsdGeom.Mesh` vertices into a MuJoCo `<asset>` mesh hull, reached `[0.25, 0.0, 0.15]`, and verified `is_holding() is False` without a gripper (`0.106 s` wall time).

---

## 2. Offline Controller & Physics Stress Suites (`0` LLM Calls)

These suites run deterministically with **`0` VLM calls** (using `mock_neon_plan` or scripted state machines) to stress-test kinematics, camera perturbations, and physics contact handling:

| Offline Suite | Script & Artifact | Episodes | Pass Rate | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **SO-101 4-Task Controller Gate** | `tests/test_tier0_bench.py` → `artifacts/tier0_bench.json` | `80` (`0` VLM) | **`74 / 80` (`92.5%`)** | `20/20` pick-place, `20/20` sort-two (16-angle `mujoco.rollout` push screening), `17/20` stack, `17/20` sweep under `±2 cm / ±3.5°` camera DR |
| **SO-101 Self-Calibration Flywheel** | `tests/run_tier2_eval.py --mock` → `artifacts/tier2_eval.json` | `60` (`0` VLM) | **`51 / 60` (`85.0%`)** | `10/12` (`83.3%`) Ep 1 → `9/12` Ep 3 → **`11/12` (`91.7%`)** Ep 5 over `N=12` eps/epoch (`±8.3%`/ep quantization); `0.0 MB` VRAM, `956.1 MB` peak RAM |
| **Bimanual YAM Scripted Preview** | `benchmarks/run_yam_eval.py` → `artifacts/yam_eval.json` | `20` (`0` VLM) | **`19 / 20` (`95.0%`)** | Scripted dual-arm `mink` QP IK (`BimanualYAMArena.run_closed_loop`, `5.16 s` sim motion) across randomized spawns |
| **SO-101 Adversarial Stress DR** | `tests/test_redteam_dr.py` | `16` (`0` VLM) | **CI-verified** | `0.92` specular glare, `0.40` low friction, `±2 cm / ±3.5°` camera bump, touching spawns |
| **Seeed `reBot` B601 `mink` IK Preview** | `tests/test_universal.py::test_rebot_b601_pick_and_place` | `1` (CI, `0` VLM) | **`1 / 1`** | `mink` DAQP QP IK (`13.44 s` sim motion) |

---

## 3. Known Limitations & Scope

1. **Simulation-only artifacts so far:** All committed evaluation JSONs above were recorded in MuJoCo; physical hardware run logs/videos are not yet committed.
2. **Tabletop segmentation assumptions:** Zero-VRAM `Eyes` relies on calibrated HSV + LAB foreground segmentation and `128×128` ROI `cv2.grabCut`; heavy household/kitchen clutter requires VLM `box_2d` grounding or an external detector.
3. **Experimental USD/URDF rig builder:** Arbitrary `.usd` / `.urdf` files missing cameras, tabletop props, or grippers have proxy fixtures synthesized around parsed joints/meshes for MuJoCo previewing.

---

## 4. Reproduce

```bash
pip install -e ".[usd]"
python benchmarks/run_dsl_eval.py --seeds 5          # 20-ep unhinted live-VLM suite (use --mock offline)
pytest tests/test_tier0_bench.py -s -q               # 80-ep offline SO-101 controller gate -> artifacts/tier0_bench.json
python tests/run_tier2_eval.py --mock                # 60-ep offline priors.json flywheel -> artifacts/tier2_eval.json
python benchmarks/run_yam_eval.py                    # 20-seed scripted MuJoCo i2rt_yam preview -> artifacts/yam_eval.json
pytest tests/test_tier1_fuzz.py tests/test_generalization.py tests/test_viewer.py tests/test_dsl_receipts.py tests/test_redteam_dr.py tests/test_universal.py -q
```

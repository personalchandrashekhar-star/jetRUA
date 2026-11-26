# `jetRUA` — Sub-20s Domain-Randomized SO-101 Manipulation Harness

`jetRUA` runs directly on your **Google Gemini Ultra subscription** (`agy` persistent `stream-json` session, zero separate Gemini API keys needed!) — executing **1 Turn-0 `gemini-4-neon-low` compilation** + **`12ms` dual-`MjData` dry-run** + **50 Hz local wrist visual servo & 2-height parallax** + **Canary-gated `priors.json` flywheel**.

## Architecture (`< 1,100` Core LOC, `< 1.0 GB` RAM/VRAM, `0` Depth Sensors)
- [`reflex/brain.py`](reflex/brain.py): Warm `AgyNeonStream` (`agy --model gemini-4-neon-low --effort low --input-format stream-json`), OBB-ID DAG normalization, malformed JSON recovery, and Canary-promoted `priors.json` residual calibration.
- [`reflex/eyes.py`](reflex/eyes.py): RGB-only dual-camera perception (`Lab` CLAHE + `p80` saturation glare rejection, 2-height wrist parallax depth, `1024x512` `[top|wrist]` Set-of-Mark JPEG stitcher).
- [`reflex/spine.py`](reflex/spine.py): Dual-`MjData` (`d_real` + `12ms d_sandbox` preflight), altitude-adaptive 5-DoF DLS IK (`0.53 mm` mean accuracy), `0.014 m` jaw-asymmetry centering, continuous jaw-stall detection, and 50 Hz visual retry.
- [`reflex/sim_bench.py`](reflex/sim_bench.py): 4-task domain-randomized SO-101 MuJoCo suite (`so101_pick_place`, `so101_stack_cubes`, `so101_sort_two`, `so101_push_sweep`).
- [`reflex/web_race.py`](reflex/web_race.py) / [`jetrua/web_race.py`](jetrua/web_race.py): Solo `jetRUA` Live Studio (`1` Turn-0 Ultra call + 50 Hz local servo, all 4 tasks, `Auto Ep 1->5` flywheel, 0-token `MockNeon` toggle).

## Quickstart
```bash
# Launch Solo jetRUA Gemini Ultra Live Studio (http://127.0.0.1:8080)
.venv/bin/python -m jetrua --port 8080

# Run deterministic Tier 0 80-ep DR benchmark (0 tokens)
.venv/bin/python -m jetrua bench

# Run Tier 2 Ep 1 -> Ep 5 compounding learning curve eval
.venv/bin/python -m jetrua eval
```

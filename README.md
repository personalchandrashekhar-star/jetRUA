# `jetRUA` — Sub-20s Domain-Randomized SO-101 Manipulation Harness

`jetRUA` (`reflex` core) replaces multi-turn cloud stop-and-think VLM loops (`280s` mean wall-clock in AMP1) with a **single Turn-0 Gemini Neon compilation** + **`12ms` dual-`MjData` dry-run** + **50 Hz local wrist visual servo & 2-height parallax** + **Canary-gated `priors.json` flywheel**.

## Architecture (`< 1,000` Core LOC, `< 1.0 GB` RAM/VRAM, `0` Depth Sensors)
- [`reflex/sim_bench.py`](reflex/sim_bench.py): 4-task domain-randomized SO-101 MuJoCo suite (`so101_pick_place`, `so101_stack_cubes`, `so101_sort_two`, `so101_push_sweep`) with `±2 cm / ±3.5°` camera jitter, specular glare, and friction randomization.
- [`reflex/eyes.py`](reflex/eyes.py): RGB-only dual-camera perception (`Lab` CLAHE + `p80` saturation glare rejection, 2-height wrist parallax depth, `1024x512` `[top|wrist]` Set-of-Mark JPEG stitcher).
- [`reflex/spine.py`](reflex/spine.py): Dual-`MjData` (`d_real` + `12ms d_sandbox` preflight), altitude-adaptive 5-DoF DLS IK (`0.53 mm` mean accuracy), `0.014 m` jaw-asymmetry centering, continuous jaw-stall detection, and 50 Hz visual micro-retry.
- [`reflex/brain.py`](reflex/brain.py): Turn-0 `gemini-neon` compiler (`google.genai` + stdlib REST fallback + 0-token `MockNeon`), malformed JSON recovery, and Canary-promoted `priors.json` residual calibration with instant rollback.
- [`reflex/web_race.py`](reflex/web_race.py) / [`jetrua/web_race.py`](jetrua/web_race.py): Apples-to-Apples SO-101 Sudden-Death Browser Web GUI (`Raw Gemini Neon` naive synchronous loop vs `Gemini Neon + jetRUA` under identical seed & DR jitter, unpaused `1.0x` physics, atomic sudden-death termination).

## Quickstart
```bash
# Launch Live Apples-to-Apples SO-101 Sudden-Death Race Web GUI
.venv/bin/python -m jetrua.web_race --port 8080

# Run deterministic Tier 0 80-ep DR benchmark (0 tokens)
.venv/bin/python -m jetrua bench

# Run Tier 2 Ep 1 -> Ep 5 compounding learning curve eval
.venv/bin/python -m jetrua eval
```

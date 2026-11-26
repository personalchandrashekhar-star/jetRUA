# `jetRUA` — Sub-20s SO-101 Harness Powered by Gemini Neon

## 0. Model Allowlist & Routing
- `architect_and_builder`: `gemini-4-carbon` (core architecture, thread-cancellation & sudden-death lock safety)
- `creative_and_redteam`: `claude-opus-5-5` (dark-mode race HUD aesthetic & sudden-death / DR red-teaming)
- `swarm_and_cron`: `gemini-4-hydrogen` (parallel test verification, AMP1 comparison, 15m status cron)
- `robot_runtime_brain`: `gemini-neon` (`REFLEX_ROBOT_MODEL="gemini-neon"`)
- `robot_async_watchdog`: `gemini-4-hydrogen` (`REFLEX_WATCHDOG_MODEL="gemini-4-hydrogen"`)

## 1. Targets & Hard Constraints
- **Accuracy & Latency:** Ep 1 `>50%` in `18–32s`; Ep 5 `80–90%` in `12–16s` via encoder FK residual + Canary `priors.json`.
- **Hard Caps:** `< 1.0 GB` VRAM/RAM, `< 1,100` core LOC across core `reflex/*.py`, RGB-only dual cams (`top_cam` + `wrist_cam`), CPU MuJoCo `>=3.2`.
- **Benchmark Tasks:** `so101_pick_place`, `so101_stack_cubes`, `so101_sort_two`, `so101_push_sweep`.

## 2. Gate 6 Deliverable — `jetRUA` Sudden-Death Race Web GUI (`python -m jetrua.web_race --port 8080`)
- **Strict Apples-to-Apples (`so101_pick_place`):** Identical seed, identical camera jitter, and the same VLM (`gemini-neon`) on both panels (`Raw Gemini Neon` synchronous waypoint loop on Left vs `Gemini Neon + jetRUA` Turn-0 DAG + `12ms` `d_sandbox` + 50Hz wrist servo + 2-height parallax + `priors.json` flywheel on Right).
- **Unpaused 1.0x Physics & Hard Sudden-Death Lock:** Both MuJoCo worlds step continuously against wall-clock; the exact millisecond `cube_in_target_zone and gripper_open and cube_vel < 0.01` holds for `10` steps, halt both simulators immediately, cancel losing panel threads/calls, stamp `WINNER` on winner and `HALTED MID-TASK` on loser.
- **Browser UI:** `aiohttp` HTTP + 30 FPS WebSocket vanilla HTML/CSS/Canvas dark HUD with `[Start Race (Ep n)]`, `[Next Episode (n+1 — Keep jetRUA Priors)]`, `[Reset Priors]`, `[Toggle MockNeon (0 Tokens) / Live Gemini Neon]`, and `Seed`.

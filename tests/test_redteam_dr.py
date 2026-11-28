"""Adversarial Red-Team Domain-Randomization suite (camera bump + touching + glare + low friction)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reflex.eyes import Eyes
from reflex.sim_bench import SO101BenchEnv, TASKS
from reflex.spine import Spine
from jetrua.mock_oracle import mock_neon_plan


def test_redteam_adversarial_dr() -> None:
    results = {}
    for task in TASKS:
        env = SO101BenchEnv(task)
        spine = Spine(env)
        ok_cnt = 0
        for s in range(4):
            obs = env.reset(seed=s, touching=(task == "so101_sort_two"), adversarial=True)
            eyes = Eyes(env.nominal_cameras())
            obbs = eyes.extract_top_obbs(obs["top_rgb"])
            _, obb_json = eyes.build_turn0_packet(obs["top_rgb"], obs["wrist_rgb"], obbs)
            dag = mock_neon_plan(task, obb_json)
            assert len(dag["steps"]) > 0, f"{task} seed={s} empty DAG under glare/bump!"
            spine.execute_dag(dag, eyes=eyes)
            ok, _ = env.check_success()
            ok_cnt += int(ok)
        env.close()
        results[task] = ok_cnt
        assert ok_cnt >= 2, f"Red-team {task} passed only {ok_cnt}/4 (< 50%)"
    print("REDTEAM_ADVERSARIAL_DR:", results)

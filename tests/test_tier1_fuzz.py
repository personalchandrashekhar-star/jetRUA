"""Tier 1 text-only schema recovery, workspace clamping, and Canary rollback tests."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jetrua.brain import Brain, parse_and_clamp_dag


def test_malformed_json_recovery_and_clamp() -> None:
    fenced = 'Sure! ```json\n{"task":"so101_pick_place","steps":[{"op":"pick","target":"red","xyz":[0.99,-0.99,0.001],}]}\n```'
    dag = parse_and_clamp_dag(fenced)
    assert len(dag["steps"]) == 1
    xyz = dag["steps"][0]["xyz"]
    assert xyz == [0.34, -0.2, 0.008], f"Clamp failed: {xyz}"

    truncated = '{"task":"so101_sort_two","steps":[{"op":"singulate","target":"red","xyz":[0.22,0.01,0.02]'
    dag2 = parse_and_clamp_dag(truncated)
    assert dag2["task"] == "so101_sort_two" and len(dag2["steps"]) == 1

    garbage = "I cannot see the image clearly"
    dag3 = parse_and_clamp_dag(garbage, task_fallback="so101_push_sweep")
    assert dag3 == {"task": "so101_push_sweep", "steps": []}


def test_canary_promotion_and_rollback(tmp_path: Path) -> None:
    p_file = tmp_path / "priors.json"
    brain = Brain(priors_path=p_file)
    assert brain.priors["active"]["parallax_mode"] == "two_stop"
    assert brain.priors["canary"]["promoted"] is False

    # Ep 1 single sample calibrates residual but does NOT prematurely promote Canary (requires >=3 consistent grasps)
    brain.submit_episode_async(
        True,
        {"misses": 0, "grasp_history": [{"held": True, "triangulated": True, "raw_xy": [0.24, 0.02], "fk_xy": [0.22, 0.01]}]},
        [],
    )
    brain.flush_watchdog()
    assert brain.priors["canary"]["promoted"] is False
    assert brain.priors["active"]["cam_xy_residual_m"] == [-0.02, -0.01]

    # Ep 2 + Ep 3 consistent triangulated grasps promote Canary to single_flyby + 0.155 m/s
    for _ in range(2):
        brain.update_priors_sync(
            True,
            {"misses": 0, "grasp_history": [{"held": True, "triangulated": True, "raw_xy": [0.22, 0.01], "fk_xy": [0.22, 0.01]}]},
            [],
        )
    assert brain.priors["canary"]["promoted"] is True
    assert brain.priors["active"]["parallax_mode"] == "single_flyby"
    assert brain.priors["active"]["cam_xy_residual_m"] == [-0.02, -0.01]

    # Inject post-promotion failure -> Canary MUST roll back immediately
    brain.update_priors_sync(False, {"misses": 2, "grasp_history": []}, [])
    assert brain.priors["canary"]["promoted"] is False
    assert brain.priors["canary"]["rollback_count"] == 1
    assert brain.priors["active"]["parallax_mode"] == "two_stop"
    assert brain.priors["active"]["cruise_speed_mps"] == 0.135

"""Closed-loop Turn-0 Python `robo.*` DSL benchmark (live VLM or `--mock`) + cross-embodiment verification."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jetrua.universal import BimanualYAMArena, Harness, RebotArena
from reflex.brain import AgyNeonStream, Brain, find_agy_bin
from reflex.eyes import Eyes
from reflex.sim_bench import SO101BenchEnv, query_memory_mb
from reflex.spine import Spine

DSL_CASES: tuple[tuple[str, str, str, str], ...] = (
    (
        "dsl_pick_place",
        "so101_pick_place",
        (
            'Write a Turn-0 Python policy JSON {"task":"dsl_pick_place","code":"..."} using ONLY `robo` '
            '(do NOT emit "steps"): call `r = robo.pick("red")`; if `r["held"]`, call `robo.place("bin")`, '
            'else `robo.escalate("missed_red")`.'
        ),
        'r = robo.pick("red")\nif r["held"]:\n    robo.place("bin")\nelse:\n    robo.escalate("missed_red")',
    ),
    (
        "dsl_stack_cubes",
        "so101_stack_cubes",
        (
            'Write a Turn-0 Python policy JSON {"task":"dsl_stack_cubes","code":"..."} using ONLY `robo` '
            '(do NOT emit "steps"): call `r = robo.pick("red")`; if `r["held"]`, call '
            '`robo.place("blue", stack_align=True)`, else `robo.escalate("missed_red")`.'
        ),
        'r = robo.pick("red")\nif r["held"]:\n    robo.place("blue", stack_align=True)\nelse:\n    robo.escalate("missed_red")',
    ),
    (
        "dsl_push_sweep",
        "so101_push_sweep",
        (
            'Write a Turn-0 Python policy JSON {"task":"dsl_push_sweep","code":"..."} using ONLY `robo` '
            '(do NOT emit "steps"): find the yellow cube `y = robo.find("yellow")` and green zone '
            '`z = robo.find("green")`, then call `robo.push(y["xyz"], z["xyz"])`.'
        ),
        'y = robo.find("yellow")\nz = robo.find("green")\nrobo.push(y["xyz"], z["xyz"])',
    ),
    (
        "dsl_tray_rim_grasp",
        "so101_pick_place",
        (
            'Write a Turn-0 Python policy JSON {"task":"dsl_tray_rim_grasp","code":"..."} using ONLY `robo` '
            '(do NOT emit "steps"): find the green bin `b = robo.find("bin")`, move to its thin wall rim '
            'via `robo.pose(b["rim_xyz"], yaw=b["rim_yaw"], jaw=58.0)`, then clamp the wall via '
            '`g = robo.grasp(thin_rim=True)`; if not `g["held"]`, call `robo.escalate("missed_rim")`.'
        ),
        'b = robo.find("bin")\nrobo.pose(b["rim_xyz"], yaw=b["rim_yaw"], jaw=58.0)\ng = robo.grasp(thin_rim=True)\nif not g["held"]:\n    robo.escalate("missed_rim")',
    ),
)


def run_cross_embodiment_dsl() -> list[dict[str, Any]]:
    """Verify `robo.pose` Python policy execution across reBot, Bimanual YAM, and OpenUSD."""
    dag = {"task": "hover_only", "code": "robo.pose([0.25, 0.0, 0.15])", "steps": []}
    out: list[dict[str, Any]] = []

    rb = RebotArena(width=320, height=240)
    try:
        rb.reset(seed=0)
        ok_rb, sim_s, msg_rb = rb.run_closed_loop(do_reset=False, dag=dag)
        tcp_rb = rb.data.site_xpos[rb.model.site("grasp_site").id].round(4).tolist()
        out.append({"robot": "rebot", "success": bool(ok_rb), "sim_motion_s": sim_s, "tcp_xyz": tcp_rb, "details": msg_rb})
    finally:
        rb.close()

    ym = BimanualYAMArena(width=320, height=240)
    try:
        ym.reset(seed=0)
        ok_ym, sim_s, msg_ym = ym.run_closed_loop(do_reset=False, dag=dag)
        tcp_ym = ym.data.site_xpos[ym.model.site("L_grasp_site").id].round(4).tolist()
        out.append({"robot": "bimanual_yam", "success": bool(ok_ym), "sim_motion_s": sim_s, "tcp_xyz": tcp_ym, "details": msg_ym})
    finally:
        ym.close()

    td = Path(tempfile.mkdtemp(prefix="jetrua_dsl_usd_"))
    usda = td / "arm6.usda"
    usda.write_text(
        '#usda 1.0\ndef Xform "World" {\n'
        + "\n".join(f'  def PhysicsRevoluteJoint "j{i}" {{}}' for i in range(1, 7))
        + "\n}\n"
    )
    h_usd = Harness.from_robot(usda)
    try:
        r_usd = h_usd.run(json.dumps(dag))
        out.append({"robot": "custom:usda", "success": bool(r_usd.success), "wall_s": r_usd.wall_s, "details": r_usd.details})
    finally:
        h_usd.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="Use deterministic mock Python policies instead of live VLM")
    ap.add_argument("--seeds", type=int, default=2, help="Seeds per DSL task")
    args = ap.parse_args()

    if args.mock:
        os.environ["REFLEX_VLM_MODE"] = "mock"
    else:
        os.environ["REFLEX_VLM_MODE"] = "live"

    stream: AgyNeonStream | None = None
    if not args.mock and find_agy_bin():
        stream = AgyNeonStream(model=os.environ.get("AGY_MODEL") or "Gemini 4 Neon (Low)")

    episodes: list[dict[str, Any]] = []
    tmp_priors = Path(tempfile.mkdtemp(prefix="jetrua_dsl_")) / "priors.json"
    brain = Brain(priors_path=tmp_priors)

    try:
        for seed in range(args.seeds):
            brain = Brain(priors_path=tmp_priors.parent / f"priors_rig{seed}.json")
            for case_id, sim_task, prompt, mock_code in DSL_CASES:
                env = SO101BenchEnv(sim_task, width=320, height=240)
                try:
                    obs = env.reset(seed=seed, rig_seed=seed)
                    eyes = Eyes(env.nominal_cameras(), priors=brain.priors["active"])
                    obbs = eyes.extract_top_obbs(obs["top_rgb"])
                    pkt, oj = eyes.build_turn0_packet(obs["top_rgb"], obs["wrist_rgb"], obbs, use_webp=True)

                    oracle = (lambda _t, _o, _p, c=mock_code, cid_=case_id: {"task": cid_, "code": c, "steps": []}) if args.mock else None
                    t_v0 = time.perf_counter()
                    dag, vlm_dt, tok = brain.compile_dag(prompt, pkt, oj, oracle_fn=oracle, stream=stream)
                    vlm_wall = round(time.perf_counter() - t_v0, 3)
                    src = str(brain.last_usage.get("source") or ("mock" if args.mock else "none"))
                    vlm_calls = 0 if src in ("mock", "direct", "llm-error", "ultra-error", "none") else 1

                    spine = Spine(env)
                    res = spine.execute_dag(dag, eyes=eyes, priors=brain.priors["active"])
                    if case_id == "dsl_tray_rim_grasp":
                        gh = res.get("grasp_history", [])
                        ok = bool(not res.get("escalated") and gh and gh[-1].get("held") is True)
                        msg = f"rim_held={ok} jaw_deg={round(spine.jaw_value(), 2)}"
                    else:
                        ok, msg = env.check_success()
                        brain.update_priors_sync(ok, res, obbs)

                    ram_mb, vram_mb = query_memory_mb()
                    ep = {
                        "case": case_id,
                        "sim_task": sim_task,
                        "seed": seed,
                        "success": bool(ok),
                        "source": src,
                        "model": str(brain.last_usage.get("model") or brain.model),
                        "vlm_calls": vlm_calls,
                        "tokens": int(tok),
                        "vlm_wall_s": round(float(vlm_dt or vlm_wall), 3),
                        "sim_motion_s": round(env.ctrl_steps * 0.02, 2),
                        "emitted_code": str(dag.get("code") or ""),
                        "escalated": bool(res.get("escalated", False)),
                        "logs": res.get("logs", []),
                        "details": msg,
                        "ram_mb": ram_mb,
                        "vram_mb": vram_mb,
                    }
                    episodes.append(ep)
                    print(f"[{case_id} s={seed}] ok={ok} src={src} tok={tok} vlm_s={ep['vlm_wall_s']} sim_s={ep['sim_motion_s']} code_len={len(ep['emitted_code'])}")
                finally:
                    env.close()
    finally:
        if stream is not None:
            stream.close()

    cross = run_cross_embodiment_dsl()
    n_ep = len(episodes)
    n_ok = sum(1 for e in episodes if e["success"])
    n_code = sum(1 for e in episodes if e["emitted_code"])
    summary = {
        "mode": "mock_dsl" if args.mock else "live_vlm",
        "episodes": n_ep,
        "passed": n_ok,
        "pass_rate_pct": round(100.0 * n_ok / max(n_ep, 1), 1),
        "code_emitted_count": n_code,
        "total_vlm_calls": sum(int(e["vlm_calls"]) for e in episodes),
        "mean_tokens": round(float(np.mean([e["tokens"] for e in episodes])), 1) if episodes else 0.0,
        "mean_vlm_wall_s": round(float(np.mean([e["vlm_wall_s"] for e in episodes])), 3) if episodes else 0.0,
        "mean_sim_motion_s": round(float(np.mean([e["sim_motion_s"] for e in episodes])), 2) if episodes else 0.0,
        "cross_embodiment_passed": sum(1 for c in cross if c["success"]),
        "cross_embodiment_total": len(cross),
        "cross_embodiment": cross,
        "per_episode": episodes,
    }
    out_path = ROOT / "artifacts" / "dsl_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {out_path}: {n_ok}/{n_ep} ({summary['pass_rate_pct']}%) | cross={summary['cross_embodiment_passed']}/{summary['cross_embodiment_total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

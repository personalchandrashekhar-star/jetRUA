"""Unhinted natural-language live-VLM `robo.*` evaluation + offline cross-embodiment verification."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import tempfile
import threading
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

FORMAT_RULE = 'Reply ONLY with minified JSON {"task":str,"code":str} Python using `robo` (omit "steps").'

DSL_CASES: tuple[tuple[str, str, str, str], ...] = (
    (
        "vlm_pick_place",
        "so101_pick_place",
        "Put the red cube into the green bin.",
        'r = robo.pick("red")\nif r["held"]:\n    robo.place("bin")\nelse:\n    robo.escalate("missed_red")',
    ),
    (
        "vlm_stack_cubes",
        "so101_stack_cubes",
        "Stack the red cube on top of the blue cube.",
        'r = robo.pick("red")\nif r["held"]:\n    robo.place("blue", stack_align=True)\nelse:\n    robo.escalate("missed_red")',
    ),
    (
        "vlm_push_sweep",
        "so101_push_sweep",
        "Push the yellow cube onto the green square.",
        'y = robo.find("yellow")\nz = robo.find("green")\nrobo.push(y["xyz"], z["xyz"])',
    ),
    (
        "vlm_sort_two",
        "so101_sort_two",
        "Put the red cube on the red square and the blue cube on the blue square.",
        'r = robo.pick("red")\nif r["held"]:\n    robo.place("zone_red")\nb = robo.pick("blue")\nif b["held"]:\n    robo.place("zone_blue")',
    ),
)


def run_cross_embodiment_dsl() -> list[dict[str, Any]]:
    """Offline controller check (0 VLM calls): real cube manipulation on reBot/YAM + UsdGeom.Mesh USD arm."""
    out: list[dict[str, Any]] = []

    rb = RebotArena(width=320, height=240)
    try:
        rb.reset(seed=0)
        code_rb = 'r = robo.pick("red")\nif r["held"]:\n    robo.place("green")'
        _, sim_s, msg_rb = rb.run_closed_loop(do_reset=False, dag={"task": "rebot_pick_red", "code": code_rb, "steps": []})
        ok_rb, chk_rb = rb.check_success(targets=("red",))
        out.append({"robot": "rebot", "vlm_calls": 0, "success": bool(ok_rb), "sim_motion_s": sim_s, "details": f"{chk_rb} {msg_rb}"})
    finally:
        rb.close()

    ym = BimanualYAMArena(width=320, height=240)
    try:
        ym.reset(seed=0)
        p0_mint = ym.data.xpos[ym.model.body("pack_b").id].copy()
        code_ym = 'm = robo.find("green")\nif m:\n    robo.pick(m["xyz"])\n    robo.place([0.20, 0.03, 0.06])'
        ok_ym, sim_s, msg_ym = ym.run_closed_loop(do_reset=False, dag={"task": "yam_pack_mint", "code": code_ym, "steps": []})
        p1_mint = ym.data.xpos[ym.model.body("pack_b").id].copy()
        disp_ym = float(np.linalg.norm(p1_mint[:2] - p0_mint[:2]))
        out.append({"robot": "bimanual_yam", "vlm_calls": 0, "success": bool(ok_ym and disp_ym > 0.04), "sim_motion_s": sim_s, "disp_m": round(disp_ym, 4), "details": msg_ym})
    finally:
        ym.close()

    td = Path(tempfile.mkdtemp(prefix="jetrua_dsl_usd_"))
    usda = td / "arm6_mesh.usda"
    usda.write_text(
        '#usda 1.0\ndef Xform "World" {\n'
        '  def Xform "link1" {\n'
        '    def Mesh "link_mesh" {\n'
        '      point3f[] points = [(-0.02,-0.02,0),(0.02,-0.02,0),(0.02,0.02,0),(-0.02,0.02,0),(-0.02,-0.02,0.12),(0.02,-0.02,0.12),(0.02,0.02,0.12),(-0.02,0.02,0.12)]\n'
        '    }\n'
        '  }\n'
        + "\n".join(f'  def PhysicsRevoluteJoint "j{i}" {{}}' for i in range(1, 7))
        + "\n}\n"
    )
    h_usd = Harness.from_robot(usda)
    try:
        dag_u = {"task": "usd_pose", "code": 'r = robo.pose([0.25, 0.0, 0.15])\nassert r["held"] is False', "steps": []}
        r_usd = h_usd.run(json.dumps(dag_u))
        out.append({"robot": "custom:usda_mesh", "vlm_calls": 0, "success": bool(r_usd.success), "wall_s": r_usd.wall_s, "details": r_usd.details})
    finally:
        h_usd.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="Use deterministic offline Python policies instead of live VLM")
    ap.add_argument("--seeds", type=int, default=5, help="Seeds per task (default 5 -> 20 episodes)")
    ap.add_argument("--workers", type=int, default=0, help="Concurrent evaluation workers (default 4 live, 1 mock)")
    args = ap.parse_args()

    if args.mock:
        os.environ["REFLEX_VLM_MODE"] = "mock"
    else:
        os.environ["REFLEX_VLM_MODE"] = "live"

    model_id = os.environ.get("AGY_MODEL") or "gemini-4-neon-low"
    workers = args.workers if args.workers > 0 else (1 if args.mock else 4)
    use_agy = (not args.mock) and bool(find_agy_bin())
    tmp_priors = Path(tempfile.mkdtemp(prefix="jetrua_dsl_")) / "priors.json"

    tls = threading.local()
    streams_lock = threading.Lock()
    streams: list[AgyNeonStream] = []

    def _get_stream() -> AgyNeonStream | None:
        if not use_agy:
            return None
        s = getattr(tls, "stream", None)
        if s is None:
            s = AgyNeonStream(model=model_id)
            tls.stream = s
            with streams_lock:
                streams.append(s)
        return s

    def _run_one(item: tuple[int, int, str, str, str, str]) -> tuple[int, int, dict[str, Any]]:
        seed, c_idx, case_id, sim_task, plain_prompt, mock_code = item
        stream = _get_stream()
        brain = Brain(priors_path=tmp_priors.parent / f"priors_rig{seed}_c{c_idx}.json", model=model_id)
        env = SO101BenchEnv(sim_task, width=320, height=240)
        try:
            obs = env.reset(seed=seed, rig_seed=seed)
            eyes = Eyes(env.nominal_cameras(), priors=brain.priors["active"])
            obbs = eyes.extract_top_obbs(obs["top_rgb"])
            pkt, oj = eyes.build_turn0_packet(obs["top_rgb"], obs["wrist_rgb"], obbs, use_webp=True)

            prompt = f"{plain_prompt} {FORMAT_RULE}"
            oracle = (lambda _t, _o, _p, c=mock_code, cid_=case_id: {"task": cid_, "code": c, "steps": []}) if args.mock else None
            t_v0 = time.perf_counter()
            dag, vlm_dt, tok = brain.compile_dag(prompt, pkt, oj, oracle_fn=oracle, stream=stream)
            vlm_wall = round(time.perf_counter() - t_v0, 3)
            src = str(brain.last_usage.get("source") or ("mock" if args.mock else "none"))
            vlm_calls = 0 if src in ("mock", "direct", "llm-error", "ultra-error", "none") else 1
            extra_calls, extra_tok, extra_vlm_s = [0], [0], [0.0]

            def _replan(obs_now: dict[str, Any], _misses: int) -> dict[str, Any]:
                if args.mock:
                    return {}
                o_now = eyes.extract_top_obbs(obs_now["top_rgb"])
                j_now, oj_now = eyes.build_turn0_packet(obs_now["top_rgb"], obs_now["wrist_rgb"], o_now, use_webp=True)
                rq = f"{plain_prompt} Retry after issue: {obs_now.get('escalate_reason', 'miss')} receipts={json.dumps(obs_now.get('receipts', []))}. {FORMAT_RULE}"
                d2, dt2, tk2 = brain.compile_dag(rq, j_now, oj_now, stream=stream)
                s2 = str(brain.last_usage.get("source") or "none")
                if s2 not in ("mock", "direct", "llm-error", "ultra-error", "none"):
                    extra_calls[0] += 1
                    extra_tok[0] += int(tk2)
                    extra_vlm_s[0] += float(dt2 or 0.0)
                return eyes.resolve_step_boxes(d2, o_now, top_rgb=obs_now["top_rgb"])

            spine = Spine(env)
            res = spine.execute_dag(dag, eyes=eyes, priors=brain.priors["active"], replan_fn=(None if args.mock else _replan))
            ok, msg = env.check_success()
            brain.update_priors_sync(ok, res, obbs)

            ram_mb, vram_mb = query_memory_mb()
            tot_calls = vlm_calls + extra_calls[0]
            tot_tok = int(tok) + extra_tok[0]
            tot_vlm_s = round(float(vlm_dt or vlm_wall) + extra_vlm_s[0], 3)
            ep = {
                "case": case_id,
                "sim_task": sim_task,
                "prompt": plain_prompt,
                "seed": seed,
                "success": bool(ok),
                "source": src,
                "model": str(brain.last_usage.get("model") or brain.model),
                "vlm_calls": tot_calls,
                "tokens": tot_tok,
                "vlm_wall_s": tot_vlm_s,
                "sim_motion_s": round(env.ctrl_steps * 0.02, 2),
                "emitted_code": str(dag.get("code") or ""),
                "escalated": bool(res.get("escalated", False)),
                "logs": res.get("logs", []),
                "details": msg,
                "ram_mb": ram_mb,
                "vram_mb": vram_mb,
            }
            print(f"[{case_id} s={seed}] ok={ok} calls={tot_calls} tok={tot_tok} vlm_s={tot_vlm_s} sim_s={ep['sim_motion_s']} code={ep['emitted_code']!r}", flush=True)
            return seed, c_idx, ep
        finally:
            env.close()

    jobs = [
        (seed, c_idx, case_id, sim_task, plain_prompt, mock_code)
        for seed in range(args.seeds)
        for c_idx, (case_id, sim_task, plain_prompt, mock_code) in enumerate(DSL_CASES)
    ]
    raw_results: list[tuple[int, int, dict[str, Any]]] = []
    try:
        if workers <= 1:
            for item in jobs:
                raw_results.append(_run_one(item))
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                raw_results = list(ex.map(_run_one, jobs))
    finally:
        for s in streams:
            s.close()

    raw_results.sort(key=lambda t: (t[0], t[1]))
    episodes = [t[2] for t in raw_results]

    cross = run_cross_embodiment_dsl()
    n_ep = len(episodes)
    n_ok = sum(1 for e in episodes if e["success"])
    n_code = sum(1 for e in episodes if e["emitted_code"])
    summary = {
        "mode": "mock_dsl" if args.mock else "unhinted_live_vlm",
        "format_rule": FORMAT_RULE,
        "episodes": n_ep,
        "passed": n_ok,
        "pass_rate_pct": round(100.0 * n_ok / max(n_ep, 1), 1),
        "code_emitted_count": n_code,
        "total_vlm_calls": sum(int(e["vlm_calls"]) for e in episodes),
        "mean_vlm_calls": round(float(np.mean([e["vlm_calls"] for e in episodes])), 2) if episodes else 0.0,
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

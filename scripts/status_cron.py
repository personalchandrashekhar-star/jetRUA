#!/usr/bin/env python3
"""15m & Gate-boundary status reporter for `reflex` (Hydrogen-compatible)."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE_PATH = ROOT / "STATE.json"
LOG_PATH = ROOT / "artifacts" / "status.log"


def git_diff_stat() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--short"], text=True, stderr=subprocess.DEVNULL
        ).strip().splitlines()
        return f"{len(out)} changed/untracked" if out else "clean"
    except Exception:
        return "no-git"


def core_loc() -> int:
    core = ("__init__.py", "sim_bench.py", "spine.py", "eyes.py", "brain.py")
    return sum(len((ROOT / "reflex" / f).read_text(errors="ignore").splitlines()) for f in core if (ROOT / "reflex" / f).exists())


def build_report(gate: int | None = None) -> str:
    state = json.loads(STATE_PATH.read_text())
    gates = state["gates"]
    done_pct = sum(g["weight_pct"] for g in gates.values() if g["status"] == "done")
    rem_pct = round(max(0.0, 100.0 - done_pct), 1)
    state["development_remaining_pct"] = rem_pct
    loc = core_loc()
    state["metrics"]["core_loc"] = loc
    STATE_PATH.write_text(json.dumps(state, indent=2) + "\n")

    m = state["metrics"]
    t0 = f"{m['tier0_pass_rate']*100:.1f}%" if m.get("tier0_pass_rate") is not None else "n/a"
    t2 = (
        f"Ep1={m['tier2_ep1_pass_rate']*100:.0f}%({m['tier2_ep1_wall_s']:.1f}s)"
        f"->Ep5={m['tier2_ep5_pass_rate']*100:.0f}%({m['tier2_ep5_wall_s']:.1f}s)"
        if m.get("tier2_ep1_pass_rate") is not None
        else "n/a"
    )
    active = [k for k, v in gates.items() if v["status"] == "in_progress"]
    tag = f"Gate {gate}" if gate else (active[0] if active else ("COMPLETE" if rem_pct == 0 else "pending"))
    lines = [
        f"[jetRUA status @ {time.strftime('%H:%M:%S')}] Stage={tag} | DevRemaining={rem_pct:.1f}%",
        f"  LOC: {loc}/1100 | Git: {git_diff_stat()}",
        f"  Bench: Tier0={t0} | Tier2={t2}",
        f"  Memory: RAM_peak={m.get('peak_ram_mb', 0):.1f}MB | VRAM={m.get('vram_mb', 0):.1f}MB (<1000MB cap)",
        f"  Tokens: {m.get('tokens_spent', 0)} spent | Model={state.get('target_model')}",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--now", action="store_true")
    ap.add_argument("--gate", type=int, default=None)
    args = ap.parse_args()
    report = build_report(args.gate)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a") as f:
        f.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()

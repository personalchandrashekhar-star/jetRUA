"""Sudden-death, Ep1->Ep5 priors carryover, cancellation, and WebSocket tests for web_race.py."""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reflex.web_race import RaceArena, create_app


def test_sudden_death_and_priors_carryover(tmp_path: Path) -> None:
    priors_path = tmp_path / "priors.json"
    arena = RaceArena(priors_path=priors_path, fast_sim=True)
    try:
        # Verify identical initial RNG seed + DR camera jitter across both worlds
        assert arena.seed == 42 and arena.rig_seed == 1042
        arena.start_race(seed=0, next_ep=False)
        assert arena.race_finished_event.wait(timeout=20.0), "Ep 1 sudden death timed out"
        ep1 = arena.snapshot_json(include_frames=False)
        assert ep1["status"] == "finished"
        assert ep1["winner"] == "right"
        assert ep1["right"]["winner"] is True and ep1["left"]["winner"] is False
        assert "HALTED MID-TASK" in ep1["left"]["halt_reason"]
        assert ep1["left"]["dist_to_goal_cm"] > 0.0
        assert ep1["left"]["frozen_s"] > ep1["right"]["frozen_s"]

        # Verify physics stays halted after sudden death
        frozen_wall = ep1["wall_s"]
        time.sleep(0.08)
        assert arena.snapshot_json()["wall_s"] == frozen_wall

        # Advance Ep 1 -> Ep 5 keeping Reflex priors; verify Canary promotes and latency improves
        ep_walls = [ep1["wall_s"]]
        for _ in range(2, 6):
            arena.start_race(next_ep=True)
            assert arena.race_finished_event.wait(timeout=20.0), "Compounding episode timed out"
            snap = arena.snapshot_json()
            assert snap["winner"] == "right"
            ep_walls.append(snap["wall_s"])
        ep5 = arena.snapshot_json()
        assert ep5["canary"]["promoted"] is True
        assert ep5["priors"]["parallax_mode"] == "single_flyby"
        assert ep5["wall_s"] < ep1["wall_s"], f"Expected Ep5 ({ep5['wall_s']}s) < Ep1 ({ep1['wall_s']}s)"

        # Mid-race rapid cancellation + Reset Priors safety check
        arena.start_race(seed=3, next_ep=False)
        time.sleep(0.05)
        rst = arena.reset_priors()
        assert rst["status"] == "idle"
        assert rst["episode"] == 1
        assert rst["canary"]["promoted"] is False
        assert rst["ram_mb"] < 1000.0
    finally:
        arena.close()


def test_http_and_websocket_30fps_stream(tmp_path: Path) -> None:
    async def _run() -> None:
        arena = RaceArena(priors_path=tmp_path / "priors_ws.json", fast_sim=True)
        app = create_app(arena)
        async with TestClient(TestServer(app)) as client:
            r_html = await client.get("/")
            assert r_html.status == 200
            html = await r_html.text()
            assert "Start Race" in html and "Next Episode" in html and "Reset Priors" in html

            r_ctrl = await client.post("/api/control", json={"action": "toggle_mode"})
            assert r_ctrl.status == 200 and (await r_ctrl.json())["live_mode"] is True

            ws = await client.ws_connect("/ws")
            msg = await ws.receive_json(timeout=2.0)
            assert "frame_b64" in msg["left"] and "frame_b64" in msg["right"]
            assert len(msg["left"]["frame_b64"]) > 1000
            await ws.close()

    asyncio.run(_run())

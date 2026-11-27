"""Tests for Solo jetRUA Studio, Gemini Ultra OBB normalization, priors carryover, and WS stream."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
import sys

from aiohttp.test_utils import TestClient, TestServer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reflex.brain import parse_and_clamp_dag
from reflex.web_race import SoloArena, create_app


def test_parse_normalizes_ultra_obb_ids() -> None:
    obbs = '[{"id":"1","c":"red","k":"cube","xyz":[0.23,-0.05,0.0175],"y":0.2},{"id":"2","c":"green","k":"bin","xyz":[0.22,0.12,0.0175],"y":0.0}]'
    raw = '{"task":"so101_pick_place","steps":[{"op":"pick","target":"1","xyz":[0.23,-0.05,0.0175],"parallax":false},{"op":"place","target":"2","xyz":[0.22,0.12,0.0175]}]}'
    dag = parse_and_clamp_dag(raw, "so101_pick_place", obbs)
    assert dag["steps"][0]["target"] == "red"
    assert dag["steps"][1]["target"] == "bin"
    assert dag["steps"][1]["xyz"][2] >= 0.036

    sw_obbs = '[{"id":"1","c":"yellow","k":"cube","xyz":[0.22,-0.04,0.0175],"y":0.0},{"id":"2","c":"green","k":"zone","xyz":[0.24,0.11,0.0175],"y":0.0}]'
    sw = parse_and_clamp_dag('{"task":"so101_push_sweep","steps":[{"op":"sweep","target":"1","xyz":[0.22,-0.04,0.0175]}]}', "so101_push_sweep", sw_obbs)
    assert sw["steps"][0]["target"] == "yellow"
    assert sw["steps"][0]["goal_xyz"] == [0.24, 0.11, 0.0175]


def test_solo_ep1_to_ep5_and_task_switch(tmp_path: Path) -> None:
    arena = SoloArena(priors_path=tmp_path / "priors.json", fast_sim=True)
    try:
        arena.start_episode(task="so101_pick_place", seed=0, next_ep=False)
        assert arena.done_event.wait(timeout=15.0)
        ep1 = arena.snapshot_json()
        assert ep1["status"] == "finished" and ep1["agent"]["success"] is True
        assert ep1["agent"]["api_calls"] == 1

        for _ in range(2, 6):
            arena.start_episode(next_ep=True)
            assert arena.done_event.wait(timeout=15.0)
        ep5 = arena.snapshot_json()
        assert ep5["canary"]["promoted"] is True
        assert ep5["priors"]["parallax_mode"] == "single_flyby"
        assert ep5["wall_s"] <= ep1["wall_s"]

        arena.start_episode(task="so101_push_sweep", seed=1, next_ep=False)
        time.sleep(0.05)
        rst = arena.reset_priors()
        assert rst["status"] == "idle" and rst["episode"] == 1 and rst["ram_mb"] < 1000.0
    finally:
        arena.close()


def test_solo_studio_http_and_ws_stream(tmp_path: Path) -> None:
    async def _run() -> None:
        arena = SoloArena(priors_path=tmp_path / "priors_ws.json", fast_sim=True)
        try:
            app = create_app(arena)
            async with TestClient(TestServer(app)) as client:
                r = await client.get("/")
                assert r.status == 200
                txt = await r.text()
                assert "Gemini Ultra" in txt and "Auto Ep 1-&gt;5" in txt or "Auto Ep 1->5" in txt

                c = await client.post("/api/control", json={"action": "set_cfg", "task": "so101_stack_cubes", "model": "gemini-2.5-flash"})
                assert c.status == 200 and (await c.json())["task"] == "so101_stack_cubes"

                ws = await client.ws_connect("/ws")
                msg = await ws.receive_json(timeout=2.0)
                assert len(msg["frame_b64"]) > 1000
                await ws.close()

                ym = await client.post("/api/control", json={"action": "start", "embodiment": "bimanual_yam", "task": "packing", "live_mode": False})
                assert ym.status == 200 and (await ym.json())["embodiment"] == "bimanual_yam"
                assert await asyncio.to_thread(arena.done_event.wait, 25.0)
                snap = arena.snapshot_json()
                assert snap["status"] == "finished" and snap["agent"]["success"] is True
        finally:
            arena.close()

    asyncio.run(_run())

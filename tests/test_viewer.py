"""End-to-end tests for the port-agnostic Rerun-inspired jetRUA Viewer."""
from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path

from jetrua.viewer import start_viewer_server
from reflex.brain import Brain, parse_and_clamp_dag


def test_parse_normalizes_obb_ids_and_canary_promotion(tmp_path: Path) -> None:
    obbs = '[{"id":"1","c":"red","k":"cube","xyz":[0.23,-0.05,0.0175],"y":0.2},{"id":"2","c":"green","k":"bin","xyz":[0.22,0.12,0.0175],"y":0.0}]'
    dag = parse_and_clamp_dag('{"task":"so101_pick_place","steps":[{"op":"pick","target":"1","xyz":[0.23,-0.05,0.0175],"parallax":false},{"op":"place","target":"2","xyz":[0.22,0.12,0.0175]}]}', "so101_pick_place", obbs)
    assert dag["steps"][0]["target"] == "red" and dag["steps"][1]["target"] == "bin" and dag["steps"][1]["xyz"][2] >= 0.036

    br = Brain(priors_path=tmp_path / "priors.json")
    p = br.update_priors_sync(True, {"misses": 0, "grasp_history": [{"held": True, "raw_xy": [0.20, 0.0], "fk_xy": [0.21, -0.01]}]}, [])
    assert p["canary"]["promoted"] is True and p["active"]["parallax_mode"] == "single_flyby"
    p_rb = br.update_priors_sync(False, {"misses": 2, "grasp_history": []}, [])
    assert p_rb["canary"]["promoted"] is False and p_rb["canary"]["rollback_count"] == 1


def _req(url: str, method: str = "GET", body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=8.0) as r:
        return json.loads(r.read().decode())


def test_port_agnostic_viewer_toggle_refresh_prompt_and_save_traj() -> None:
    prev = os.environ.get("REFLEX_VLM_MODE")
    os.environ["REFLEX_VLM_MODE"] = "mock"
    srv1, rt1, url1 = start_viewer_server(port=0, probe_hw=False)
    srv2, rt2, url2 = start_viewer_server(port=0, probe_hw=False)
    try:
        # 1. Port-agnostic: two simultaneous instances pick distinct ephemeral ports cleanly
        assert url1 != url2
        html = urllib.request.urlopen(url1 + "/", timeout=5.0).read().decode()
        assert "Save trajectory" in html and "Logs (" in html and "30000" in html

        # 2. Initial state exposes sim cameras when probe_hw=False
        s0 = _req(url1 + "/api/state")
        assert len(s0["cameras"]) == 2 and all(c["enabled"] for c in s0["cameras"])
        epoch0 = s0["refresh_epoch"]

        # 3. Disable a camera & verify restore state, then re-enable
        cid = s0["cameras"][0]["id"]
        s_off = _req(url1 + "/api/camera/toggle", "POST", {"id": cid, "enable": False})
        assert any(c["id"] == cid and not c["enabled"] for c in s_off["cameras"])
        s_on = _req(url1 + "/api/camera/toggle", "POST", {"id": cid, "enable": True})
        assert any(c["id"] == cid and c["enabled"] for c in s_on["cameras"])

        # 4. Manual refresh + 30s auto-refresh watchdog increment refresh_epoch unconditionally
        s_ref = _req(url1 + "/api/refresh", "POST", {})
        assert s_ref["refresh_epoch"] > epoch0
        rt1.refresh_interval_s = 0.25
        rt1.last_refresh_ts = time.time() - 1.0
        time.sleep(1.2)
        assert _req(url1 + "/api/state")["refresh_epoch"] > s_ref["refresh_epoch"]

        # 5. Run a prompt & save trajectory of last run
        _req(url1 + "/api/prompt", "POST", {"prompt": "so101_pick_place"})
        for _ in range(80):
            st = _req(url1 + "/api/state")
            if not st["busy"] and st["has_trajectory"]:
                break
            time.sleep(0.15)
        assert st["has_trajectory"] is True
        saved = _req(url1 + "/api/save_trajectory", "POST", {})
        assert saved["ok"] is True and saved["steps"] > 5
        saved_file = Path(__file__).resolve().parent.parent / saved["path"]
        assert saved_file.exists()
        saved_file.unlink(missing_ok=True)
    finally:
        srv1.shutdown(); rt1.close()
        srv2.shutdown(); rt2.close()
        if prev is None:
            os.environ.pop("REFLEX_VLM_MODE", None)
        else:
            os.environ["REFLEX_VLM_MODE"] = prev

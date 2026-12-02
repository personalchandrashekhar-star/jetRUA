"""End-to-end tests for the port-agnostic Rerun-inspired jetRUA Viewer."""
from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path

from jetrua.viewer import _crop_16x9_resize, start_viewer_server
from jetrua.brain import Brain, parse_and_clamp_dag
import numpy as np


def test_parse_normalizes_obb_ids_and_canary_promotion(tmp_path: Path) -> None:
    obbs = '[{"id":"1","c":"red","k":"cube","xyz":[0.23,-0.05,0.0175],"y":0.2},{"id":"2","c":"green","k":"bin","xyz":[0.22,0.12,0.0175],"y":0.0}]'
    dag = parse_and_clamp_dag('{"task":"so101_pick_place","steps":[{"op":"pick","target":"1","xyz":[0.23,-0.05,0.0175],"parallax":false},{"op":"place","target":"2","xyz":[0.22,0.12,0.0175]}]}', "so101_pick_place", obbs)
    assert dag["steps"][0]["target"] == "red" and dag["steps"][1]["target"] == "bin" and dag["steps"][1]["xyz"][2] >= 0.036

    br = Brain(priors_path=tmp_path / "priors.json")
    # 1 sample must NOT prematurely promote Canary (std([x]) == 0 hole fixed)
    p1 = br.update_priors_sync(True, {"misses": 0, "grasp_history": [{"held": True, "triangulated": True, "raw_xy": [0.20, 0.0], "fk_xy": [0.21, -0.01]}]}, [])
    assert p1["canary"]["promoted"] is False
    # Untriangulated single_flyby grasps must NOT drift cam_xy_residual_m
    res_before = list(p1["active"]["cam_xy_residual_m"])
    p_flyby = br.update_priors_sync(True, {"misses": 0, "grasp_history": [{"held": True, "triangulated": False, "raw_xy": [0.20, 0.0], "fk_xy": [0.25, -0.05]}]}, [])
    assert p_flyby["active"]["cam_xy_residual_m"] == res_before
    # >=3 consistent triangulated grasps promote Canary cleanly
    br.update_priors_sync(True, {"misses": 0, "grasp_history": [{"held": True, "triangulated": True, "raw_xy": [0.20, 0.0], "fk_xy": [0.20, 0.0]}]}, [])
    p3 = br.update_priors_sync(True, {"misses": 0, "grasp_history": [{"held": True, "triangulated": True, "raw_xy": [0.20, 0.0], "fk_xy": [0.20, 0.0]}]}, [])
    assert p3["canary"]["promoted"] is True and p3["active"]["parallax_mode"] == "single_flyby"
    p_rb = br.update_priors_sync(False, {"misses": 2, "grasp_history": []}, [])
    assert p_rb["canary"]["promoted"] is False and p_rb["canary"]["rollback_count"] == 1

    # 4:3 (480x640) webcam frame is center-cropped to 16:9 without vertical squish
    raw_4x3 = np.zeros((480, 640, 3), dtype=np.uint8)
    raw_4x3[200:280, 280:360] = 255  # 80x80 square in center
    cropped = _crop_16x9_resize(raw_4x3, 640, 360)
    ys, xs = np.where(cropped[:, :, 0] > 128)
    assert abs((ys.max() - ys.min()) - (xs.max() - xs.min())) <= 2


def _req(url: str, method: str = "GET", body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=8.0) as r:
        return json.loads(r.read().decode())


def test_port_agnostic_viewer_toggle_refresh_prompt_and_save_traj(tmp_path: Path) -> None:
    env_keys = ("REFLEX_VLM_MODE", "JETRUA_PROVIDER", "JETRUA_MODEL", "JETRUA_BASE_URL", "JETRUA_API_KEY", "GEMINI_API_KEY", "REFLEX_ROBOT_MODEL", "JETRUA_CACHE_DIR")
    saved_env = {k: os.environ.get(k) for k in env_keys}
    os.environ["REFLEX_VLM_MODE"] = "mock"
    os.environ["JETRUA_CACHE_DIR"] = str(tmp_path)
    srv1, rt1, url1 = start_viewer_server(port=0, probe_hw=False, env_path=tmp_path / ".env")
    srv2, rt2, url2 = start_viewer_server(port=0, probe_hw=False, env_path=tmp_path / ".env")
    try:
        # 1. Port-agnostic: two simultaneous instances pick distinct ephemeral ports cleanly
        assert url1 != url2
        html = urllib.request.urlopen(url1 + "/", timeout=5.0).read().decode()
        assert "Save trajectory" in html and "Logs (" in html and "30000" in html and "/api/auth" in html and "/api/hw/home" in html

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
        for _ in range(240):
            st = _req(url1 + "/api/state")
            if not st["busy"]:
                break
            time.sleep(0.15)
        assert st["has_trajectory"] is True, f"status={st.get('status')} logs={st.get('logs')}"
        saved = _req(url1 + "/api/save_trajectory", "POST", {})
        assert saved["ok"] is True and saved["steps"] > 5
        saved_file = Path(__file__).resolve().parent.parent / saved["path"]
        assert saved_file.exists()
        saved_file.unlink(missing_ok=True)

        # 6. In-app 1-paste AI key auth & 1-click Home + camera re-align controls
        auth_res = _req(url1 + "/api/auth", "POST", {"key_or_url": "AIzaSyFakeStudioKey98765"})
        assert auth_res["ok"] is True and auth_res["llm"] == "gemini" and auth_res["llm_needs_key"] is False
        assert "AIzaSyFakeStudioKey98765" in (tmp_path / ".env").read_text()

        from jetrua.feetech import FeetechSO101
        from tests.test_generalization import MockFeetechTransport

        mock_drv = FeetechSO101("/dev/tty.mock", transport=MockFeetechTransport({1: 2100, 2: 2200, 3: 1900, 4: 2048, 5: 2000, 6: 1950}), calib_path=tmp_path / "servo.json")
        mock_drv.connect(configure=False)
        rt1.hw_bot, rt1.serial_port, rt1.hw_calibrated = mock_drv, "/dev/tty.mock", False
        assert _req(url1 + "/api/state")["hw_calibrated"] is False
        home_res = _req(url1 + "/api/hw/home", "POST", {})
        assert home_res["ok"] is True and home_res["hw_calibrated"] is True
        realign_res = _req(url1 + "/api/hw/realign_cam", "POST", {})
        assert realign_res["ok"] is True
        for _ in range(60):
            if not _req(url1 + "/api/state")["busy"]:
                break
            time.sleep(0.05)
    finally:
        srv1.shutdown(); rt1.close()
        srv2.shutdown(); rt2.close()
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

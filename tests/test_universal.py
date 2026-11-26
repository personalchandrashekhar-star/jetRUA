"""Tests for 1-paste LLM, Bimanual YAM, LIBERO, LeRobot, OpenUSD (.usda) & MCP server."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jetrua
from jetrua.llm import connect, detect_provider
from jetrua.mcp_server import handle_rpc
from jetrua.universal import LIBEROAdapter, load_robot_spec


def test_one_paste_llm_autodetect(tmp_path: Path) -> None:
    assert detect_provider("sk-ant-api03-abcdef123456")[0] == "anthropic"
    assert detect_provider("sk-or-v1-abcdef123456")[0] == "openrouter"
    assert detect_provider("sk-proj-abcdef123456")[0] == "openai"
    assert detect_provider("AIzaSyDummyKey1234567")[0] == "gemini"
    assert detect_provider("http://localhost:11434/v1")[0] == "local"
    assert detect_provider("ultra")[0] == "ultra"

    res = connect("sk-ant-testkey1234567890", env_path=tmp_path / ".env")
    assert res["ok"] is True and res["provider"] == "anthropic"
    assert (tmp_path / ".env").exists()


def test_bimanual_yam_packing_and_sorting() -> None:
    h = jetrua.Harness.from_robot("bimanual_yam")
    r_pack = h.run("pack the three boxes into the bin", seed=0)
    r_sort = h.run("sort shapes into the board", seed=1)
    assert r_pack.success is True and r_pack.robot == "bimanual_yam" and r_pack.task == "packing"
    assert r_sort.success is True and r_sort.task == "shape_sorting"
    obs = h.backend["env"].observe()
    assert obs["persp_cam"].shape == (480, 640, 3)
    assert obs["left_wrist_cam"].shape == (480, 640, 3) and obs["right_wrist_cam"].shape == (480, 640, 3)
    h.backend["env"].close()


def test_openusd_libero_and_lerobot_adapters(tmp_path: Path) -> None:
    usd_file = tmp_path / "custom_franka.usda"
    usd_file.write_text(
        '#usda 1.0\ndef Xform "Panda" {\n'
        '  def PhysicsRevoluteJoint "j1" {}\n  def PhysicsRevoluteJoint "j2" {}\n'
        '  def PhysicsRevoluteJoint "j3" {}\n  def PhysicsRevoluteJoint "j4" {}\n}\n'
    )
    h_usd = jetrua.from_robot(usd_file)
    res_usd = h_usd.run("reach target")
    assert res_usd.success is True and "usd" in res_usd.robot and "joints=4" in res_usd.details
    spec = load_robot_spec("so101")
    spec["env"].close()

    bad_usdc = tmp_path / "binary_robot.usdc"
    bad_usdc.write_bytes(b"PXR-USDC\x00\x01binary")
    try:
        jetrua.from_robot(bad_usdc)
        assert False, "Expected ValueError on PXR-USDC without usd-core"
    except ValueError as exc:
        assert "usd-core" in str(exc)

    class _MockLiberoEnv:
        def reset(self) -> dict:
            return {"agentview_image": np.zeros((128, 128, 3), np.uint8), "robot0_eye_in_hand_image": np.zeros((128, 128, 3), np.uint8)}
        def step(self, act: np.ndarray):
            return self.reset(), 1.0, True, {"success": True}
        def check_success(self) -> bool:
            return True

    r_lib = LIBEROAdapter(_MockLiberoEnv(), suite="libero_10", task_id=0).run("put bowl on plate")
    assert r_lib.success is True and r_lib.robot == "libero:libero_10"

    class _MockLeRobot:
        def get_observation(self):
            return {"shoulder_pan.pos": 0.0}
        def send_action(self, act):
            return act

    r_lr = jetrua.Harness.from_lerobot(_MockLeRobot()).run("inspect")
    assert r_lr.success is True and r_lr.robot == "lerobot"


def test_mcp_stdio_rpc_roundtrip() -> None:
    init = handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init["result"]["serverInfo"]["name"] == "jetrua"
    tools = handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    names = {t["name"] for t in tools["result"]["tools"]}
    assert {"jetrua_info", "jetrua_connect_llm", "jetrua_load_robot", "jetrua_run_task"} <= names
    info = handle_rpc({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "jetrua_info", "arguments": {}}})
    parsed = json.loads(info["result"]["content"][0]["text"])
    assert "robots" in parsed and parsed["ram_mb"] < 1000.0
    dry = handle_rpc({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "jetrua_dryrun_12ms", "arguments": {"xyz": [0.22, 0.0, 0.018]}}})
    assert json.loads(dry["result"]["content"][0]["text"])["reachable"] is True
    obs = handle_rpc({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "jetrua_observe", "arguments": {"seed": 0}}})
    assert len(json.loads(obs["result"]["content"][0]["text"])["obbs"]) >= 1

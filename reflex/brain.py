"""Gemini Neon Turn-0 DAG compiler + async Hydrogen watchdog + Canary priors.json."""
from __future__ import annotations

import base64
import copy
import json
import os
import re
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

REFLEX_ROBOT_MODEL = os.environ.get("REFLEX_ROBOT_MODEL", "gemini-neon")
REFLEX_WATCHDOG_MODEL = os.environ.get("REFLEX_WATCHDOG_MODEL", "gemini-4-hydrogen")
VALID_OPS = ("singulate", "pick", "place", "sweep")

NEON_SYSTEM_PROMPT = (
    "You are jetRUA Turn-0 planner on SO-101. Input: 1024x512 [top|wrist] SoM JPEG + OBB JSON. "
    "Return ONLY minified JSON {\"task\":str,\"steps\":[{\"op\":\"singulate|pick|place|sweep\","
    "\"target\":str,\"xyz\":[x,y,z],\"goal_xyz\":[x,y,z],\"yaw\":rad,\"parallax\":bool,"
    "\"stack_align\":bool,\"dir_xy\":[dx,dy]}]}. If two cubes have gap<0.015, emit singulate first."
)


def parse_and_clamp_dag(raw: str | dict[str, Any], task_fallback: str = "so101_pick_place") -> dict[str, Any]:
    """Recover malformed/truncated JSON and clamp coordinates into safe workspace."""
    if isinstance(raw, dict):
        data = copy.deepcopy(raw)
    elif isinstance(raw, list):
        data = {"task": task_fallback, "steps": copy.deepcopy(raw)}
    else:
        txt = re.sub(r"```(?:json)?|```", "", str(raw)).strip()
        start = txt.find("{")
        txt = txt[start:] if start >= 0 else "{}"
        txt = re.sub(r",\s*([}\]])", r"\1", txt)
        for suffix in ("", "]}", "}]}", "\"}]}", "\"]}"):
            try:
                data = json.loads(txt + suffix)
                break
            except Exception:
                data = None
        if not isinstance(data, dict):
            data = {"task": task_fallback, "steps": []}

    steps_out: list[dict[str, Any]] = []
    raw_steps = data.get("steps") if isinstance(data.get("steps"), list) else data.get("dag")
    for st in raw_steps if isinstance(raw_steps, list) else []:
        if not isinstance(st, dict):
            continue
        op = st.get("op") or st.get("primitive")
        if op not in VALID_OPS:
            continue
        xyz = np.asarray(st.get("xyz", st.get("target_xyz", [0.22, 0.0, 0.018])), dtype=np.float64)
        if xyz.shape != (3,):
            xyz = np.array([0.22, 0.0, 0.018])
        xyz = np.clip(xyz, [0.14, -0.20, 0.008], [0.34, 0.20, 0.22])
        clean = dict(st)
        clean["op"] = op
        clean["xyz"] = [round(float(v), 4) for v in xyz]
        if "goal_xyz" in clean:
            g = np.clip(np.asarray(clean["goal_xyz"], dtype=np.float64), [0.14, -0.20, 0.008], [0.34, 0.20, 0.22])
            clean["goal_xyz"] = [round(float(v), 4) for v in g]
        steps_out.append(clean)
    return {"task": str(data.get("task") or task_fallback), "steps": steps_out}


def load_priors(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text())
    return {
        "version": 1,
        "active": {
            "cam_xy_residual_m": [0.0, 0.0],
            "cruise_speed_mps": 0.095,
            "parallax_mode": "two_stop",
            "episodes_calibrated": 0,
            "residual_std_m": 1.0,
            "residual_history": [],
        },
        "last_good_snapshot": {},
        "canary": {"promoted": False, "rollback_count": 0, "last_event": "init"},
    }


def save_priors(path: Path, priors: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(priors, indent=2) + "\n")
    tmp.replace(path)


class Brain:
    """Turn-0 Gemini Neon planner + off-path Hydrogen Canary compiler."""

    def __init__(self, priors_path: Path | None = None, model: str | None = None) -> None:
        self.priors_path = priors_path or (Path(__file__).resolve().parent.parent / "priors.json")
        self.model = model or REFLEX_ROBOT_MODEL
        self.priors = load_priors(self.priors_path)
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self.tokens_spent = 0

    def compile_dag(
        self,
        task: str,
        jpg_bytes: bytes,
        obb_json: str,
        oracle_fn: Any = None,
        bridge_plans: dict[str, Any] | None = None,
        episode_key: str | None = None,
    ) -> tuple[dict[str, Any], float, int]:
        """Single blocking Turn-0 inference call (<1.5s budget)."""
        t0 = time.perf_counter()
        if bridge_plans and episode_key and episode_key in bridge_plans:
            entry = bridge_plans[episode_key]
            dag = parse_and_clamp_dag(entry.get("dag", entry), task)
            tok = int(entry.get("tokens", 680))
            self.tokens_spent += tok
            return dag, time.perf_counter() - t0, tok

        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if api_key and os.environ.get("REFLEX_VLM_MODE", "") != "mock":
            prompt = f"task={task} priors={json.dumps(self.priors['active']['cam_xy_residual_m'])} obbs={obb_json}"
            try:
                from google import genai
                from google.genai import types
                client = genai.Client(api_key=api_key)
                resp = client.models.generate_content(
                    model=self.model,
                    contents=[types.Part.from_bytes(data=jpg_bytes, mime_type="image/jpeg"), prompt],
                    config=types.GenerateContentConfig(system_instruction=NEON_SYSTEM_PROMPT, temperature=0.0, max_output_tokens=280),
                )
                um = getattr(resp, "usage_metadata", None)
                tok = int(getattr(um, "total_token_count", 720) or 720)
                self.tokens_spent += tok
                return parse_and_clamp_dag(resp.text or "{}", task), time.perf_counter() - t0, tok
            except Exception:
                try:
                    body = json.dumps({
                        "system_instruction": {"parts": [{"text": NEON_SYSTEM_PROMPT}]},
                        "contents": [{"parts": [
                            {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(jpg_bytes).decode()}},
                            {"text": prompt},
                        ]}],
                        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 280},
                    }).encode()
                    req = urllib.request.Request(
                        f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={api_key}",
                        data=body, headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(req, timeout=8.0) as r:
                        res = json.loads(r.read().decode())
                    txt = res["candidates"][0]["content"]["parts"][0]["text"]
                    tok = int(res.get("usageMetadata", {}).get("totalTokenCount", 720) or 720)
                    self.tokens_spent += tok
                    return parse_and_clamp_dag(txt, task), time.perf_counter() - t0, tok
                except Exception:
                    pass

        if oracle_fn is not None:
            dag = parse_and_clamp_dag(oracle_fn(task, obb_json, self.priors.get("active")), task)
            return dag, time.perf_counter() - t0, 0
        return {"task": task, "steps": []}, time.perf_counter() - t0, 0

    def update_priors_sync(self, success: bool, spine_res: dict[str, Any], raw_obbs: list[dict[str, Any]]) -> dict[str, Any]:
        """Encoder-derived residual update + Canary promotion/rollback."""
        with self._lock:
            p = self.priors
            act = p["active"]
            can = p["canary"]
            misses = int(spine_res.get("misses", 0))
            if can.get("promoted") and (not success or misses >= 2):
                p["active"] = copy.deepcopy(p["last_good_snapshot"])
                can["promoted"] = False
                can["rollback_count"] = int(can.get("rollback_count", 0)) + 1
                can["last_event"] = "rollback"
                save_priors(self.priors_path, p)
                return p

            deltas = []
            for gh in spine_res.get("grasp_history", []):
                if gh.get("held"):
                    d = np.array(gh["fk_xy"]) - np.array(gh["raw_xy"])
                    if np.linalg.norm(d) < 0.06:
                        deltas.append(d.tolist())
            if deltas:
                hist = list(act.get("residual_history", []))
                cur_res = np.asarray(act.get("cam_xy_residual_m", [0.0, 0.0]), dtype=np.float64)
                # raw_xy already included cur_res, so new total residual = cur_res + mean(deltas)
                new_samples = [(cur_res + np.asarray(d)).tolist() for d in deltas]
                hist = (hist + new_samples)[-8:]
                arr = np.asarray(hist, dtype=np.float64)
                act["residual_history"] = [[round(float(x), 4), round(float(y), 4)] for x, y in hist]
                act["cam_xy_residual_m"] = [round(float(v), 4) for v in arr.mean(axis=0)]
                act["residual_std_m"] = round(float(np.linalg.norm(arr.std(axis=0))), 5)
                act["episodes_calibrated"] = int(act.get("episodes_calibrated", 0)) + 1
                if act["episodes_calibrated"] >= 1 and act["residual_std_m"] < 0.015 and not can.get("promoted"):
                    p["last_good_snapshot"] = copy.deepcopy(act)
                    act["parallax_mode"] = "single_flyby"
                    act["cruise_speed_mps"] = 0.155
                    can["promoted"] = True
                    can["last_event"] = "promoted"
            save_priors(self.priors_path, p)
            return p

    def submit_episode_async(self, success: bool, spine_res: dict[str, Any], raw_obbs: list[dict[str, Any]]) -> None:
        th = threading.Thread(target=self.update_priors_sync, args=(success, spine_res, raw_obbs), daemon=True)
        th.start()
        self._threads.append(th)

    def flush_watchdog(self) -> None:
        for th in self._threads:
            th.join(timeout=2.0)
        self._threads.clear()

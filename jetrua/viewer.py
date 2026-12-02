"""jetRUA Studio — Visual app for simulated and USB robot arms."""
from __future__ import annotations

import glob
import html
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np

import webbrowser

import jetrua
from jetrua.brain import default_cache_path
from jetrua.feetech import FeetechSO101, has_any_servo_calibration
from jetrua.llm import ENV_PATH, active_config, connect as connect_llm_cfg
from jetrua.robots import Harness

ROOT = Path(__file__).resolve().parent.parent
TRAJ_DIR = ROOT / "artifacts" / "trajectories"
HW_PRIORS_PATH = ROOT / "artifacts" / "so101_hw_priors.json"
CAM_CALIB_PATH = ROOT / "artifacts" / "so101_cam_calib.json"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
REFRESH_INTERVAL_S = 30.0


def _crop_16x9_resize(bgr: np.ndarray, w: int = 640, h: int = 360) -> np.ndarray:
    """Center-crop camera frames (e.g. 4:3 640x480 webcams) to 16:9 before resizing so fx == fy square pixels hold."""
    ih, iw = bgr.shape[:2]
    target_ar = w / float(h)
    cur_ar = iw / float(max(ih, 1))
    if abs(cur_ar - target_ar) > 0.03:
        if cur_ar < target_ar:
            nh = max(1, int(round(iw / target_ar)))
            y0 = max(0, (ih - nh) // 2)
            bgr = bgr[y0 : y0 + nh, :]
        else:
            nw = max(1, int(round(ih * target_ar)))
            x0 = max(0, (iw - nw) // 2)
            bgr = bgr[:, x0 : x0 + nw]
    return cv2.resize(bgr, (w, h))


def _find_serial_ports() -> list[str]:
    patterns = ("/dev/cu.usbmodem*", "/dev/cu.usbserial*", "/dev/cu.wchusbserial*", "/dev/ttyACM*", "/dev/ttyUSB*")
    out: list[str] = []
    for pat in patterns:
        out.extend(sorted(glob.glob(pat)))
    return sorted(dict.fromkeys(out))


def _probe_camera_names(max_cams: int = 4) -> dict[int, str]:
    """Best-effort OS camera device names without opening VideoCapture LEDs."""
    names: dict[int, str] = {}
    try:
        if sys.platform == "darwin":
            raw = subprocess.check_output(["system_profiler", "SPCameraDataType", "-json"], stderr=subprocess.DEVNULL, text=True, timeout=2.0)
            items = json.loads(raw).get("SPCameraDataType") or []
            for idx, item in enumerate(items[:max_cams]):
                if isinstance(item, dict) and item.get("_name"):
                    names[idx] = str(item["_name"]).strip()
        elif sys.platform.startswith("linux"):
            for idx in range(max_cams):
                p = Path(f"/sys/class/video4linux/video{idx}/name")
                if p.exists():
                    names[idx] = p.read_text().strip()
    except Exception:
        pass
    return names


def _is_builtin_camera(name: str) -> bool:
    low = (name or "").lower()
    return any(k in low for k in ("facetime", "built-in", "integrated", "continuity", "iphone", "ir camera", "front camera"))


def probe_hardware_summary(max_cams: int = 4) -> dict[str, Any]:
    """Fast non-intrusive probe of USB serial arms, camera names, and calibration caches for `jetrua info`."""
    ports = _find_serial_ports()
    servo_cal = has_any_servo_calibration()
    cam_names = _probe_camera_names(max_cams=max_cams)
    cams = [{"index": idx, "name": name, "builtin": _is_builtin_camera(name)} for idx, name in sorted(cam_names.items())]
    cam_aligned = bool(CAM_CALIB_PATH.exists() or default_cache_path("cam_auto_calib").exists())
    serial_hint = ""
    for p in ports:
        if not os.access(p, os.R_OK | os.W_OK):
            serial_hint = f"USB arm detected on {p}, but OS blocked access — run: sudo usermod -aG dialout $USER (then log out & back in)"
            break
    out: dict[str, Any] = {
        "serial_ports": ports,
        "servo_calibrated": bool(servo_cal),
        "cameras": cams,
        "camera_aligned": cam_aligned,
    }
    if serial_hint:
        out["serial_hint"] = serial_hint
    return out


class ViewerRuntime:
    """Port-agnostic camera + robot runtime with mandatory 30s modality refresh & trajectory recording."""

    def __init__(self, probe_hw: bool = True, max_cams: int = 4, robot: str = "so101", env_path: Path | None = None) -> None:
        self.lock = threading.RLock()
        self.probe_hw = probe_hw
        self.max_cams = max_cams
        self.sim_robot = str(robot or "so101").strip() or "so101"
        self.env_path = env_path if env_path is not None else ENV_PATH
        self._allowed_robots = {"so101", "rebot", self.sim_robot}
        self._stop = False

        # Camera state: id -> {"label": str, "enabled": bool, "healthy": bool, "last_ts": float, "cap": Any}
        self.cameras: dict[str, dict[str, Any]] = {}
        self.disabled_cams: set[str] = set()
        self._auto_muted_phys: set[str] = set()
        self._user_toggled_cams: set[str] = set()
        self._hw_calib_attempted: bool = False
        self.frames: dict[str, np.ndarray] = {}

        # Hardware / Sim state (lazy MuJoCo sim on worker thread avoids macOS CGL cross-thread deadlocks & 0 idle RAM)
        self.serial_port: str | None = None
        self.serial_hint: str = ""
        self.hw_bot: Any = None
        self.hw_calibrated: bool = False
        self.torque_on: bool = False
        for k, txt in (("sim_top", "sim_top · ready"), ("sim_wrist", "sim_wrist · ready")):
            canvas = np.full((360, 640, 3), 15, dtype=np.uint8)
            cv2.putText(canvas, txt, (235, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (110, 125, 145), 1, cv2.LINE_AA)
            self.frames[k] = canvas

        self.busy = False
        self.status = "Ready"
        self.logs: list[str] = []
        self.last_trajectory: dict[str, Any] | None = None
        self.last_saved_path: str = ""

        self.refresh_epoch = 0
        self.last_refresh_ts = 0.0
        self.refresh_interval_s = REFRESH_INTERVAL_S

        self.refresh_modalities(reason="init")
        threading.Thread(target=self._cam_reader_loop, daemon=True).start()
        threading.Thread(target=self._watchdog_30s_loop, daemon=True).start()

    def _log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self.logs = (self.logs + [f"{ts}  {msg}"])[-60:]

    def _sync_sim_frames(self, obs: dict[str, Any] | None = None) -> None:
        o = obs if obs is not None else self.sim_env.observe()
        self.frames["sim_top"] = cv2.resize(cv2.cvtColor(o["top_rgb"], cv2.COLOR_RGB2BGR), (640, 360))
        self.frames["sim_wrist"] = cv2.resize(cv2.cvtColor(o["wrist_rgb"], cv2.COLOR_RGB2BGR), (640, 360))

    def refresh_modalities(self, reason: str = "manual") -> dict[str, Any]:
        """Re-probe all cameras and robot serial ports (runs every 30s + on manual refresh)."""
        with self.lock:
            self.last_refresh_ts = time.time()
            self.refresh_epoch += 1

            if self.probe_hw:
                # 1. Probe USB robot serial ports safely (do not interrupt active motion)
                ports = _find_serial_ports()
                if not ports and self.hw_bot is not None and not self.busy:
                    try:
                        self.hw_bot.bus.disconnect()
                    except Exception:
                        pass
                    self.hw_bot, self.serial_port, self.torque_on = None, None, False
                    self._log("Hardware arm disconnected — switched to MuJoCo sim")
                elif ports and self.hw_bot is None and not self.busy:
                    try:
                        try:
                            bot: Any = FeetechSO101(ports[0])
                            bot.connect(configure=True)
                            self.hw_calibrated = bool(bot.calibrated)
                        except RuntimeError as rt_err:
                            if "Missing 'pyserial'" not in str(rt_err):
                                raise
                            from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
                            cfg = SO101FollowerConfig(port=ports[0], id="so101_follower", use_degrees=True)
                            bot = SO101Follower(cfg)
                            bot.bus.connect()
                            self.hw_calibrated = bot.calibration_fpath.exists()
                            if self.hw_calibrated and bot.calibration:
                                bot.bus.write_calibration(bot.calibration)
                            bot.bus.disable_torque()
                        self.hw_bot, self.serial_port, self.torque_on, self.serial_hint = bot, ports[0], False, ""
                        self.disabled_cams -= self._auto_muted_phys
                        self._auto_muted_phys.clear()
                        self._log(f"Connected arm on {ports[0]}")
                        if not self.hw_calibrated:
                            self._log("New arm connected — hold arm in upright L-shape (jaw closed) and click 'Set Home' once.")
                    except PermissionError:
                        self.serial_hint = f"USB arm detected on {ports[0]}, but Linux blocked access — run: sudo usermod -aG dialout $USER (then log out & back in)"
                        self._log(self.serial_hint)
                    except Exception as exc:
                        self._log(f"Serial probe ({ports[0]}): {exc}")

                # 2. Re-probe physical cameras 0..max_cams-1 regardless of prior state
                cam_names = _probe_camera_names(self.max_cams)
                seen_phys = False
                for idx in range(self.max_cams):
                    cid = f"cam_{idx}"
                    dev_name = cam_names.get(idx, "").strip()
                    role = "wrist" if idx == 0 else ("overhead" if idx == 1 else "side")
                    lbl = f"cam_{idx} · {dev_name[:20]} · {role}" if dev_name else f"cam_{idx} · {role}"
                    if cid in self.disabled_cams:
                        old = self.cameras.get(cid)
                        if old and old.get("cap") is not None:
                            try:
                                old["cap"].release()
                            except Exception:
                                pass
                        if cid in self.cameras:
                            self.cameras[cid].update({"enabled": False, "healthy": False, "cap": None, "label": lbl})
                            seen_phys = True
                        continue

                    # In robot-less sim mode, auto-mute newly detected laptop webcams into topbar + chips so sim_top/sim_wrist stay visible!
                    if self.hw_bot is None and cid not in self.cameras:
                        probe_cap = cv2.VideoCapture(idx)
                        ok_p = probe_cap.isOpened() and probe_cap.read()[0]
                        probe_cap.release()
                        if ok_p:
                            self.disabled_cams.add(cid)
                            self._auto_muted_phys.add(cid)
                            self.cameras[cid] = {
                                "id": cid, "index": idx, "label": lbl,
                                "enabled": False, "healthy": False, "last_ts": time.time(), "cap": None,
                            }
                        continue

                    cur = self.cameras.get(cid)
                    cap = cur.get("cap") if cur else None
                    stale = cur is None or cap is None or not cap.isOpened() or (time.time() - float(cur.get("last_ts", 0.0)) > 4.0)
                    if stale:
                        if cap is not None:
                            try:
                                cap.release()
                            except Exception:
                                pass
                        new_cap = cv2.VideoCapture(idx)
                        try:
                            new_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        except Exception:
                            pass
                        ok, bgr = (new_cap.read() if new_cap.isOpened() else (False, None))
                        if ok and bgr is not None:
                            self.frames[cid] = _crop_16x9_resize(bgr, 640, 360)
                            self.cameras[cid] = {
                                "id": cid, "index": idx, "label": lbl,
                                "enabled": True, "healthy": True, "last_ts": time.time(), "cap": new_cap,
                            }
                            seen_phys = True
                        else:
                            new_cap.release()
                            if cid in self.cameras:
                                self.cameras[cid].update({"healthy": False, "cap": None})
                    else:
                        seen_phys = True

                # Auto-mute built-in laptop/Continuity cameras when external USB cameras are attached in hardware mode
                if self.hw_bot is not None:
                    phys_on = [c for cid_c, c in self.cameras.items() if cid_c.startswith("cam_") and c.get("enabled")]
                    ext_on = [c for c in phys_on if not _is_builtin_camera(cam_names.get(int(c.get("index", -1)), str(c.get("label", ""))))]
                    if ext_on:
                        for c in phys_on:
                            cid_b = str(c["id"])
                            b_name = cam_names.get(int(c.get("index", -1)), str(c.get("label", "")))
                            if _is_builtin_camera(b_name) and cid_b not in self._user_toggled_cams:
                                if c.get("cap") is not None:
                                    try:
                                        c["cap"].release()
                                    except Exception:
                                        pass
                                c.update({"enabled": False, "healthy": False, "cap": None})
                                self.disabled_cams.add(cid_b)
                                self._log(f"Auto-muted built-in camera ({b_name}) — click + chip to re-enable")
                    rem_on = [c for cid_c, c in self.cameras.items() if cid_c.startswith("cam_") and c.get("enabled")]
                    if len(rem_on) == 1:
                        dn = cam_names.get(int(rem_on[0].get("index", -1)), "").strip()
                        rem_on[0]["label"] = f"{rem_on[0]['id']} · {dn[:20]} · overhead" if dn else f"{rem_on[0]['id']} · overhead"

                # Only hide sim cameras when a physical robot is actually connected and physical cameras exist
                if self.hw_bot is not None and seen_phys:
                    for sc in ("sim_top", "sim_wrist"):
                        self.cameras.pop(sc, None)
                else:
                    self._ensure_sim_cameras()
            else:
                self._ensure_sim_cameras()

            if reason in ("init", "manual"):
                n_on = sum(1 for c in self.cameras.values() if c.get("enabled"))
                mode = self.serial_port or "sim"
                self._log(f"Modalities refreshed ({reason}): {n_on} active camera(s), mode={mode}")
            return self.state()

    def _ensure_sim_cameras(self) -> None:
        for cid, lbl in (("sim_top", "cam_top · sim"), ("sim_wrist", "cam_wrist · sim")):
            en = cid not in self.disabled_cams
            self.cameras[cid] = {
                "id": cid, "index": -1, "label": lbl,
                "enabled": en, "healthy": en, "last_ts": time.time(), "cap": None,
            }

    def _cam_reader_loop(self) -> None:
        while not self._stop:
            for cid, meta in list(self.cameras.items()):
                if not meta.get("enabled") or meta.get("cap") is None:
                    continue
                cap = meta["cap"]
                try:
                    if cap.isOpened():
                        ok, bgr = cap.read()
                        if ok and bgr is not None:
                            self.frames[cid] = _crop_16x9_resize(bgr, 640, 360)
                            meta["last_ts"] = time.time()
                            meta["healthy"] = True
                        else:
                            meta["healthy"] = False
                except Exception:
                    meta["healthy"] = False
            time.sleep(0.04)

    def _watchdog_30s_loop(self) -> None:
        while not self._stop:
            time.sleep(1.0)
            if time.time() - self.last_refresh_ts >= self.refresh_interval_s:
                try:
                    self.refresh_modalities(reason="30s_auto")
                except Exception as exc:
                    self._log(f"Auto-refresh warning: {exc}")

    def toggle_camera(self, cid: str, enable: bool | None = None) -> dict[str, Any]:
        with self.lock:
            self._user_toggled_cams.add(cid)
            want_on = (cid in self.disabled_cams) if enable is None else bool(enable)
            if want_on:
                self.disabled_cams.discard(cid)
                self._auto_muted_phys.discard(cid)
                self._log(f"Enabled {cid}")
            else:
                self.disabled_cams.add(cid)
                meta = self.cameras.get(cid)
                if meta and meta.get("cap") is not None:
                    try:
                        meta["cap"].release()
                    except Exception:
                        pass
                    meta["cap"] = None
                    meta["enabled"] = False
                self._log(f"Disabled {cid}")
            return self.refresh_modalities(reason="toggle")

    def connect_llm(self, key_or_url: str, model: str | None = None) -> dict[str, Any]:
        raw = str(key_or_url or "").strip()
        if not raw:
            return {"ok": False, "error": "Paste an API key, Ollama/vLLM URL, or 'ollama'"}
        if raw.lower() == "mock":
            os.environ["REFLEX_VLM_MODE"] = "mock"
            self._log("Switched AI to offline mock mode")
            return {**self.state(), "ok": True, "provider": "mock", "model": "mock"}
        try:
            res = connect_llm_cfg(raw, model=(model or None), env_path=self.env_path)
            os.environ["REFLEX_VLM_MODE"] = "live"
            self._log(f"Connected AI: {res['provider']} ({res['model']})")
            return {**self.state(), **res}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def calibrate_home_pose(self) -> dict[str, Any]:
        with self.lock:
            if self.busy:
                return {"ok": False, "error": "Stop current motion before setting Home"}
            if self.hw_bot is None:
                return {"ok": False, "error": "No USB robot arm connected"}
            if not hasattr(self.hw_bot, "calibrate_zero_pose"):
                return {"ok": False, "error": "Run `lerobot-calibrate` for this LeRobot device"}
            try:
                self.hw_bot.calibrate_zero_pose()
                self.hw_calibrated = True
                self.torque_on = False
                default_cache_path("cam_auto_calib").unlink(missing_ok=True)
                self._hw_calib_attempted = False
                self.status = "Home pose saved (Ready)"
                self._log("Home pose saved! Camera will auto-align on your first run.")
                return {**self.state(), "ok": True}
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

    def realign_camera(self) -> dict[str, Any]:
        with self.lock:
            if self.busy:
                return {"ok": False, "error": "Wait for current move to finish"}
            default_cache_path("cam_auto_calib").unlink(missing_ok=True)
            self._hw_calib_attempted = False
            if self.hw_bot is None:
                self._log("Cleared saved camera alignment")
                return {**self.state(), "ok": True}
            self.busy = True
            self.status = "Aligning camera with gripper..."
            self._log(self.status)

        def _cal_worker() -> None:
            try:
                ok_c, details, msg = self._execute_hw("", time.perf_counter(), [], calibrate_only=True)
                self.status = "Camera aligned (Ready)" if ok_c else (msg or "Camera alignment incomplete")
                if details:
                    self._log(details)
            except Exception as exc:
                self.status = f"Error: {exc}"
                self._log(self.status)
            finally:
                self.busy = False

        threading.Thread(target=_cal_worker, daemon=True).start()
        return {**self.state(), "ok": True}

    def set_robot(self, robot: str) -> dict[str, Any]:
        with self.lock:
            if self.busy:
                return {"ok": False, "error": "Execution already in progress"}
            name = str(robot or "so101").strip() or "so101"
            p = Path(name).expanduser()
            is_dropin = p.suffix.lower() in (".xml", ".urdf", ".usd", ".usda", ".usdc") and p.is_file()
            if name not in self._allowed_robots and not is_dropin:
                return {"ok": False, "error": f"Robot '{name}' not in allowed presets (so101, rebot, or local .usd/.urdf/.xml file)"}
            self.sim_robot = name
            self._log(f"Switched sim robot to {name}")
            return {**self.state(), "ok": True}

    def stop_motion(self) -> dict[str, Any]:
        self.busy = False
        if self.hw_bot is not None:
            try:
                with self.lock:
                    self.hw_bot.bus.disable_torque()
                    self.torque_on = False
            except Exception:
                pass
        self.status = "Stopped (torque off)" if self.hw_bot is not None else "Stopped"
        self._log(self.status)
        return self.state()

    def run_prompt(self, prompt: str) -> dict[str, Any]:
        text = prompt.strip()
        if not text:
            return {"ok": False, "error": "Empty prompt"}
        low = text.lower()
        if low in ("stop", "off", "relax", "estop"):
            return self.stop_motion()
        if self.busy:
            return {"ok": False, "error": "Execution already in progress"}

        self.busy = True
        self.status = f"Running: {text}"
        self._log(f"> {text}")

        def _worker() -> None:
            t0 = time.perf_counter()
            steps_rec: list[dict[str, Any]] = []
            try:
                if self.hw_bot is not None:
                    ok, details, msg = self._execute_hw(text, t0, steps_rec)
                    mode = f"hw:{self.serial_port}"
                else:
                    ok, details, msg = self._execute_sim(text, t0, steps_rec)
                    mode = f"sim:{self.sim_robot}"
                wall_s = round(time.perf_counter() - t0, 2)
                self.last_trajectory = {
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "prompt": text,
                    "mode": mode,
                    "success": bool(ok),
                    "wall_s": wall_s,
                    "num_steps": len(steps_rec),
                    "steps": steps_rec,
                }
                if ok:
                    self.status = f"Done ({wall_s}s, {len(steps_rec)} steps)"
                    self._log(f"{self.status} — {details}")
                else:
                    self.status = msg or f"Completed ({wall_s}s, {len(steps_rec)} steps)"
                    self._log(f"{self.status} ({details})")
            except Exception as exc:
                self.status = f"Error: {exc}"
                self._log(self.status)
            finally:
                self.busy = False

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "status": self.status}

    def _update_sim_frames_rgb(self, top_rgb: np.ndarray, wrist_rgb: np.ndarray) -> None:
        self.frames["sim_top"] = _crop_16x9_resize(cv2.cvtColor(top_rgb, cv2.COLOR_RGB2BGR), 640, 360)
        self.frames["sim_wrist"] = _crop_16x9_resize(cv2.cvtColor(wrist_rgb, cv2.COLOR_RGB2BGR), 640, 360)

    def _execute_sim(self, prompt: str, t0: float, steps_rec: list[dict[str, Any]]) -> tuple[bool, str, str]:
        h = Harness.from_robot(self.sim_robot, width=320, height=240)
        spec = h.backend if isinstance(h.backend, dict) else {}
        env_obj = spec.get("env")
        m = spec.get("model") or getattr(env_obj, "model", None)
        ren = mujoco.Renderer(m, 240, 320) if (m is not None and env_obj is None) else None
        arm_jnts = list(spec.get("arm_joints") or [])
        qadr = [m.joint(n).qposadr[0] for n in arm_jnts] if (m is not None and arm_jnts) else []
        tcp_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, spec.get("tcp_site") or "") if m is not None else -1
        top_cam = spec.get("top_cam") or "top_cam"
        wrist_cam = spec.get("wrist_cam") or "wrist_cam"
        stride = [0]

        def _render_pair(mod: mujoco.MjModel, dat: mujoco.MjData, t_cam: str, w_cam: str) -> None:
            if not self.busy:
                raise RuntimeError("Stopped by user")
            if env_obj is not None and hasattr(env_obj, "observe"):
                o_now = env_obj.observe()
                top_rgb = o_now.get(t_cam, o_now.get("top_rgb"))
                w_rgb = o_now.get(w_cam, o_now.get("wrist_rgb", top_rgb))
                if top_rgb is not None:
                    self._update_sim_frames_rgb(top_rgb, w_rgb if w_rgb is not None else top_rgb)
                return
            if ren is None:
                return
            ren.update_scene(dat, camera=t_cam)
            top_rgb = ren.render().copy()
            if w_cam and mujoco.mj_name2id(mod, mujoco.mjtObj.mjOBJ_CAMERA, w_cam) >= 0:
                ren.update_scene(dat, camera=w_cam)
                w_rgb = ren.render().copy()
            else:
                w_rgb = top_rgb
            self._update_sim_frames_rgb(top_rgb, w_rgb)

        def _frame_cb(mod: mujoco.MjModel, dat: mujoco.MjData, t_cam: str, w_cam: str) -> None:
            _render_pair(mod, dat, t_cam, w_cam)
            if env_obj is None:
                q_vals = dat.qpos[qadr] if qadr else dat.qpos[: min(6, mod.nq)]
                rec: dict[str, Any] = {
                    "t_s": round(time.perf_counter() - t0, 4),
                    "q_deg": [round(float(v), 2) for v in np.rad2deg(q_vals)],
                }
                if tcp_id >= 0:
                    rec["tcp_xyz"] = [round(float(v), 4) for v in dat.site_xpos[tcp_id]]
                steps_rec.append(rec)

        def _step_cb(env_s: Any, _cmd: np.ndarray) -> None:
            if not self.busy:
                raise RuntimeError("Stopped by user")
            stride[0] += 1
            if stride[0] % 4 == 0:
                dat = env_s.data
                q_vals = dat.qpos[qadr] if qadr else dat.qpos[: min(6, env_s.model.nq)]
                rec: dict[str, Any] = {
                    "t_s": round(time.perf_counter() - t0, 4),
                    "q_deg": [round(float(v), 2) for v in np.rad2deg(q_vals)],
                }
                if tcp_id >= 0:
                    rec["tcp_xyz"] = [round(float(v), 4) for v in dat.site_xpos[tcp_id]]
                steps_rec.append(rec)
            if stride[0] % 60 == 0:
                _render_pair(env_s.model, env_s.data, top_cam, wrist_cam)

        try:
            self._log(f"Running {self.sim_robot}: {prompt[:80]}")
            seed = 0 if os.environ.get("REFLEX_VLM_MODE") == "mock" else int(time.time()) % 100
            res = h.run(prompt, seed=seed, frame_cb=_frame_cb, step_cb=_step_cb)
            return res.success, res.details, res.message
        finally:
            if ren is not None:
                ren.close()
            h.close()

    def _execute_hw(self, prompt: str, t0: float, steps_rec: list[dict[str, Any]], calibrate_only: bool = False) -> tuple[bool, str, str]:
        phys_ids = [cid for cid, m in self.cameras.items() if m.get("enabled") and m.get("healthy") and cid.startswith("cam_")]
        active_ids = phys_ids or [cid for cid, m in self.cameras.items() if m.get("enabled") and m.get("healthy")]
        if len(active_ids) <= 1:
            top_id = active_ids[0] if active_ids else None
            wrist_id = None
        else:
            ext_ids = [cid for cid in active_ids if not _is_builtin_camera(str(self.cameras.get(cid, {}).get("label", "")))]
            pool = ext_ids if len(ext_ids) >= 2 else active_ids
            wrist_id = pool[0]
            top_id = pool[-1]

        class _Bridge:
            def __init__(self, rt: ViewerRuntime) -> None:
                self.rt = rt
                self._last_act_ts = 0.0

            def get_joint_positions(self) -> dict[str, float]:
                """Fast 50 Hz encoder-only read used by `step_ctrl` (zero sleep, zero frame copies)."""
                with self.rt.lock:
                    if hasattr(self.rt.hw_bot, "read_positions_deg"):
                        return dict(self.rt.hw_bot.read_positions_deg())
                    obs: dict[str, float] = {}
                    for j in JOINTS:
                        v = float(self.rt.hw_bot.bus.read("Present_Position", j, normalize=self.rt.hw_calibrated))
                        obs[f"{j}.pos"] = v if self.rt.hw_calibrated else (v - 2048.0) * 360.0 / 4096.0
                return obs

            def get_observation(self) -> dict[str, Any]:
                """Full camera + encoder read (flushes 1-2 post-motion UVC frames ONLY on explicit camera snapshots)."""
                since_act = time.perf_counter() - self._last_act_ts
                if self._last_act_ts > 0.0 and 0.0 < since_act < 0.055:
                    time.sleep(0.055 - since_act)
                obs: dict[str, Any] = dict(self.get_joint_positions())
                obs["top"] = cv2.cvtColor(self.rt.frames[top_id], cv2.COLOR_BGR2RGB) if top_id and top_id in self.rt.frames else np.zeros((360, 640, 3), np.uint8)
                obs["wrist"] = cv2.cvtColor(self.rt.frames[wrist_id], cv2.COLOR_BGR2RGB) if wrist_id and wrist_id in self.rt.frames else np.zeros((360, 640, 3), np.uint8)
                return obs

            def peek_rgb(self) -> dict[str, np.ndarray]:
                """Zero-sleep RAM frame read for 50 Hz mid-motion visual pursuit."""
                top = cv2.cvtColor(self.rt.frames[top_id], cv2.COLOR_BGR2RGB) if top_id and top_id in self.rt.frames else np.zeros((360, 640, 3), np.uint8)
                wrist = cv2.cvtColor(self.rt.frames[wrist_id], cv2.COLOR_BGR2RGB) if wrist_id and wrist_id in self.rt.frames else np.zeros((360, 640, 3), np.uint8)
                return {"top_rgb": top, "wrist_rgb": wrist}

            def send_action(self, action: dict[str, float]) -> dict[str, float]:
                if not self.rt.busy:
                    raise RuntimeError("Stopped by user")
                t_step = self._last_act_ts or time.perf_counter()
                with self.rt.lock:
                    if not self.rt.torque_on:
                        self.rt.hw_bot.bus.enable_torque()
                        self.rt.torque_on = True
                    if hasattr(self.rt.hw_bot, "write_positions_deg"):
                        self.rt.hw_bot.write_positions_deg(action)
                        q_deg = [round(float(action.get(f"{j}.pos", 0.0)), 2) for j in JOINTS]
                    else:
                        q_deg = []
                        for j in JOINTS:
                            val = float(action.get(f"{j}.pos", 0.0))
                            self.rt.hw_bot.bus.write("Goal_Position", j, val, normalize=self.rt.hw_calibrated)
                            q_deg.append(round(val, 2))
                steps_rec.append({"t_s": round(time.perf_counter() - t0, 4), "q_deg": q_deg})
                rem = 0.02 - (time.perf_counter() - t_step)
                if rem > 0.0005:
                    time.sleep(rem)
                self._last_act_ts = time.perf_counter()
                return action

        h = jetrua.Harness.from_lerobot(
            _Bridge(self),
            calib_path=(CAM_CALIB_PATH if CAM_CALIB_PATH.exists() else None),
            max_speed_mps=0.14,
            z_floor_m=0.010,
            dry_run=False,
        )
        try:
            auto_cal_file = default_cache_path("cam_auto_calib")
            if calibrate_only:
                if top_id is None:
                    return False, "No active desk camera to align", "Plug in a USB webcam or enable a camera first."
                self._hw_calib_attempted = True
                cal = h.backend.auto_calibrate_hardware(log_fn=self._log)
                if cal is not None:
                    return True, f"Camera aligned (RMSE {cal['reproj_rmse_px']} px)", "Camera aligned (Ready)"
                return False, "Couldn't see gripper in enough poses", "Couldn't spot the gripper clearly — make sure the whole arm is visible."
            if not self._hw_calib_attempted and not CAM_CALIB_PATH.exists() and not auto_cal_file.exists() and top_id is not None:
                self._hw_calib_attempted = True
                self.status = "Aligning camera with gripper (one-time ~8s setup)..."
                self._log(self.status)
                h.backend.auto_calibrate_hardware(log_fn=self._log)
            res = h.run(prompt)
            return res.success, res.details, res.message
        finally:
            h.close()

    def save_last_trajectory(self) -> dict[str, Any]:
        if not self.last_trajectory or not self.last_trajectory.get("steps"):
            return {"ok": False, "error": "No trajectory recorded yet — run a prompt first"}
        TRAJ_DIR.mkdir(parents=True, exist_ok=True)
        fname = f"traj_{time.strftime('%Y%m%d_%H%M%S')}.json"
        fpath = TRAJ_DIR / fname
        fpath.write_text(json.dumps(self.last_trajectory, indent=2) + "\n")
        rel = f"artifacts/trajectories/{fname}"
        self.last_saved_path = rel
        self._log(f"Saved trajectory ({self.last_trajectory['num_steps']} steps) -> {rel}")
        return {"ok": True, "path": rel, "steps": self.last_trajectory["num_steps"]}

    def jpeg(self, cid: str) -> bytes:
        bgr = self.frames.get(cid)
        if bgr is None:
            bgr = np.full((360, 640, 3), 16, dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 78])
        return buf.tobytes() if ok else b""

    def state(self) -> dict[str, Any]:
        elapsed = max(0.0, time.time() - self.last_refresh_ts)
        rem = max(0, int(round(self.refresh_interval_s - elapsed)))
        cams_out = [
            {"id": m["id"], "label": m["label"], "enabled": bool(m["enabled"]), "healthy": bool(m["healthy"])}
            for m in self.cameras.values()
        ]
        sim_lbl = Path(self.sim_robot).name if Path(self.sim_robot).suffix else self.sim_robot
        cfg = active_config()
        vlm_mode = os.environ.get("REFLEX_VLM_MODE", "live")
        agy_ok = shutil.which("agy") is not None
        llm_needs_key = (vlm_mode != "mock") and (not cfg.get("configured") or (cfg.get("provider") == "ultra" and not agy_ok))
        return {
            "mode": f"so101 · {Path(self.serial_port).name}" if self.serial_port else f"{sim_lbl} · sim",
            "sim_robot": self.sim_robot,
            "available_robots": list(dict.fromkeys(["so101", "rebot", self.sim_robot])),
            "hardware": self.serial_port is not None,
            "hw_calibrated": bool(self.hw_calibrated),
            "cam_aligned": bool(CAM_CALIB_PATH.exists() or default_cache_path("cam_auto_calib").exists()),
            "serial_hint": self.serial_hint,
            "busy": self.busy,
            "status": self.status,
            "cameras": cams_out,
            "logs": self.logs[-40:],
            "has_trajectory": bool(self.last_trajectory and self.last_trajectory.get("steps")),
            "last_saved_path": self.last_saved_path,
            "refresh_epoch": self.refresh_epoch,
            "next_refresh_s": rem,
            "llm": "mock" if vlm_mode == "mock" else cfg.get("provider", "ultra"),
            "llm_model": "mock" if vlm_mode == "mock" else cfg.get("model", ""),
            "llm_needs_key": bool(llm_needs_key),
        }

    def close(self) -> None:
        self._stop = True
        with self.lock:
            for m in self.cameras.values():
                if m.get("cap") is not None:
                    try:
                        m["cap"].release()
                    except Exception:
                        pass
            if self.hw_bot is not None:
                try:
                    self.hw_bot.bus.disable_torque()
                    self.hw_bot.bus.disconnect()
                except Exception:
                    pass


VIEWER_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8" /><meta name="viewport" content="width=device-width, initial-scale=1.0" /><title>jetRUA</title>
<style>
  :root { --bg-canvas:#0d1014; --bg-panel:#14181f; --bg-elevated:#191f28; --bg-hover:#202733; --border:#232933; --border-strong:#2f3745; --text-primary:#e6ebf2; --text-secondary:#8b95a5; --text-muted:#566070; --accent:#3b82f6; --green:#34d399; --amber:#f59e0b; --red:#ef4444; --font-sans:"Inter",-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; --font-mono:"JetBrains Mono","SF Mono",ui-monospace,Menlo,monospace; }
  * { box-sizing:border-box; margin:0; padding:0; }
  html, body { width:100%; height:100%; background:var(--bg-canvas); color:var(--text-primary); font-family:var(--font-sans); font-size:12px; line-height:1.4; overflow:hidden; -webkit-font-smoothing:antialiased; }
  .app { display:flex; flex-direction:column; height:100vh; width:100vw; }
  .topbar { height:36px; flex-shrink:0; display:flex; align-items:center; justify-content:space-between; padding:0 12px; background:var(--bg-panel); border-bottom:1px solid var(--border); }
  .topbar-left { display:flex; align-items:center; gap:10px; min-width:0; }
  .brand { display:flex; align-items:center; gap:7px; font-weight:600; font-size:12.5px; letter-spacing:-0.01em; }
  .brand-dot { width:7px; height:7px; border-radius:2px; background:var(--accent); }
  .status-pill { display:inline-flex; align-items:center; gap:5px; height:20px; padding:0 8px; border-radius:999px; background:rgba(52,211,153,0.08); border:1px solid rgba(52,211,153,0.22); color:var(--green); font-family:var(--font-mono); font-size:10px; white-space:nowrap; }
  .status-pill.busy { background:rgba(59,130,246,0.12); border-color:rgba(59,130,246,0.32); color:#93c5fd; }
  .status-pill-dot { width:5px; height:5px; border-radius:50%; background:currentColor; }
  .robot-select { height:22px; padding:0 6px; background:var(--bg-canvas); border:1px solid var(--border); border-radius:4px; color:var(--text-secondary); font-family:var(--font-mono); font-size:10.5px; cursor:pointer; outline:none; }
  .robot-select:hover:not(:disabled) { border-color:var(--border-strong); color:var(--text-primary); }
  .robot-select:disabled { opacity:0.45; cursor:default; }
  .divider-v { width:1px; height:14px; background:var(--border); display:none; }
  .disabled-chips { display:flex; align-items:center; gap:6px; overflow-x:auto; }
  .chip-restore { display:inline-flex; align-items:center; gap:4px; height:22px; padding:0 8px; background:var(--bg-canvas); border:1px dashed var(--border-strong); border-radius:4px; color:var(--text-secondary); font-family:var(--font-mono); font-size:10.5px; cursor:pointer; white-space:nowrap; transition:background 120ms,color 120ms,border-color 120ms; }
  .chip-restore:hover { background:var(--bg-hover); color:var(--text-primary); border-style:solid; }
  .topbar-right { display:flex; align-items:center; gap:8px; flex-shrink:0; }
  .status-inline { color:var(--text-muted); font-family:var(--font-mono); font-size:10.5px; max-width:280px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .btn-subtle { display:inline-flex; align-items:center; gap:5px; height:24px; padding:0 8px; background:transparent; border:1px solid var(--border); border-radius:4px; color:var(--text-secondary); font-family:var(--font-sans); font-size:11px; font-weight:500; cursor:pointer; }
  .btn-subtle:hover:not(:disabled) { background:var(--bg-hover); color:var(--text-primary); border-color:var(--border-strong); }
  .btn-subtle:disabled { opacity:0.42; cursor:default; }
  .btn-subtle svg { width:11px; height:11px; stroke:currentColor; fill:none; stroke-width:1.8; }
  .refresh-btn { display:inline-flex; align-items:center; gap:5px; height:24px; padding:0 8px; background:transparent; border:1px solid var(--border); border-radius:4px; color:var(--text-muted); font-family:var(--font-mono); font-size:10.5px; cursor:pointer; }
  .refresh-btn:hover { background:var(--bg-hover); color:var(--text-primary); border-color:var(--border-strong); }
  .refresh-glyph { color:var(--text-secondary); font-size:12px; display:inline-block; transition:transform 240ms; }
  .refresh-btn.spinning .refresh-glyph { transform:rotate(180deg); }
  .ai-btn { display:inline-flex; align-items:center; gap:5px; height:24px; padding:0 8px; background:var(--bg-canvas); border:1px solid var(--border); border-radius:4px; color:var(--text-secondary); font-family:var(--font-mono); font-size:10.5px; cursor:pointer; }
  .ai-btn:hover { background:var(--bg-hover); color:var(--text-primary); border-color:var(--border-strong); }
  .ai-btn.warn { border-color:rgba(245,158,11,0.45); color:#fcd34d; background:rgba(245,158,11,0.08); }
  .ai-dot { width:5px; height:5px; border-radius:50%; background:var(--green); }
  .ai-btn.warn .ai-dot { background:var(--amber); }
  .ai-popover { position:fixed; top:42px; right:12px; z-index:40; width:390px; max-width:calc(100vw - 24px); background:var(--bg-panel); border:1px solid var(--border-strong); border-radius:6px; padding:10px 12px; box-shadow:0 12px 32px rgba(0,0,0,0.45); display:none; flex-direction:column; gap:8px; }
  .ai-popover.open { display:flex; }
  .ai-popover-title { font-size:11.5px; font-weight:600; color:var(--text-primary); display:flex; justify-content:space-between; align-items:center; }
  .ai-popover-hint { font-size:11px; color:var(--text-secondary); }
  .ai-popover-row { display:flex; gap:6px; }
  .ai-key-input { flex:1; height:28px; padding:0 9px; background:var(--bg-canvas); border:1px solid var(--border-strong); border-radius:4px; color:var(--text-primary); font-family:var(--font-mono); font-size:11px; outline:none; }
  .ai-key-input:focus { border-color:var(--accent); }
  .btn-primary { height:28px; padding:0 12px; background:var(--accent); border:none; border-radius:4px; color:#fff; font-family:var(--font-sans); font-size:11px; font-weight:600; cursor:pointer; white-space:nowrap; }
  .btn-primary:hover { filter:brightness(1.1); }
  .setup-banner { display:none; align-items:center; justify-content:space-between; gap:12px; padding:7px 12px; background:rgba(245,158,11,0.10); border-bottom:1px solid rgba(245,158,11,0.28); color:#fde68a; font-size:11.5px; flex-shrink:0; }
  .setup-banner.open { display:flex; }
  .btn-amber { height:24px; padding:0 10px; background:rgba(245,158,11,0.20); border:1px solid rgba(245,158,11,0.48); border-radius:4px; color:#fef3c7; font-size:11px; font-weight:600; cursor:pointer; white-space:nowrap; }
  .btn-amber:hover { background:rgba(245,158,11,0.32); }
  .hw-only { display:none; }
  .tile-grid { flex:1; min-height:0; display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:1px; background:var(--border); }
  .tile-grid.single { grid-template-columns:1fr; }
  .tile-grid.three { grid-template-columns:repeat(3,minmax(0,1fr)); }
  .empty-state { grid-column:1/-1; background:var(--bg-canvas); display:flex; align-items:center; justify-content:center; color:var(--text-muted); font-family:var(--font-mono); font-size:11.5px; }
  .cam-tile { display:flex; flex-direction:column; background:var(--bg-canvas); min-width:0; min-height:0; }
  .cam-tabbar { height:28px; padding:0 8px 0 10px; display:flex; align-items:center; justify-content:space-between; background:var(--bg-panel); border-bottom:1px solid var(--border); flex-shrink:0; }
  .cam-tab { display:inline-flex; align-items:center; gap:6px; height:28px; font-family:var(--font-mono); font-size:11px; color:var(--text-primary); }
  .cam-tab-dot { width:5px; height:5px; border-radius:50%; background:var(--accent); }
  .cam-tab-dot.stale { background:var(--amber); }
  .cam-role { color:var(--text-secondary); }
  .cam-hide-btn { display:inline-flex; align-items:center; gap:4px; height:20px; padding:0 6px; background:transparent; border:none; border-radius:3px; color:var(--text-muted); font-family:var(--font-sans); font-size:10.5px; cursor:pointer; }
  .cam-hide-btn:hover { background:var(--bg-hover); color:var(--text-primary); }
  .cam-hide-btn svg { width:12px; height:12px; stroke:currentColor; fill:none; stroke-width:1.7; }
  .cam-view { flex:1; min-height:0; display:flex; align-items:center; justify-content:center; background:#090b0e; overflow:hidden; }
  .cam-view img { width:100%; height:100%; object-fit:contain; display:block; }
  .prompt-strip { height:44px; flex-shrink:0; display:flex; align-items:center; gap:8px; padding:0 12px; background:var(--bg-panel); border-top:1px solid var(--border); }
  .prompt-input-wrap { flex:1; display:flex; align-items:center; gap:8px; height:30px; padding:0 10px; background:var(--bg-canvas); border:1px solid var(--border); border-radius:4px; }
  .prompt-input-wrap:focus-within { border-color:var(--border-strong); }
  .prompt-prefix { font-family:var(--font-mono); font-size:11.5px; color:var(--text-muted); }
  .prompt-input { flex:1; background:transparent; border:none; outline:none; color:var(--text-primary); font-family:var(--font-sans); font-size:12px; }
  .prompt-input::placeholder { color:var(--text-muted); }
  .stop-btn { display:inline-flex; align-items:center; gap:5px; height:30px; padding:0 11px; background:rgba(239,68,68,0.08); border:1px solid rgba(239,68,68,0.28); border-radius:4px; color:#fca5a5; font-family:var(--font-sans); font-size:11px; font-weight:500; cursor:pointer; }
  .stop-btn:hover { background:rgba(239,68,68,0.16); border-color:rgba(239,68,68,0.48); color:#fecaca; }
  .stop-dot { width:7px; height:7px; border-radius:1px; background:var(--red); }
  .logs-drawer { background:var(--bg-panel); border-top:1px solid var(--border); flex-shrink:0; }
  .logs-header { height:28px; padding:0 12px; display:flex; align-items:center; justify-content:space-between; cursor:pointer; user-select:none; }
  .logs-header:hover { background:var(--bg-elevated); }
  .logs-left { display:flex; align-items:center; gap:6px; font-size:11px; font-weight:500; color:var(--text-secondary); }
  .logs-preview { font-family:var(--font-mono); font-size:10.5px; color:var(--text-muted); max-width:65%; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .logs-chevron { width:11px; height:11px; stroke:var(--text-muted); fill:none; stroke-width:2; transition:transform 120ms; }
  .logs-drawer.collapsed .logs-chevron { transform:rotate(-90deg); }
  .logs-body { border-top:1px solid var(--border); padding:6px 12px 8px; background:#0f1318; font-family:var(--font-mono); font-size:11px; line-height:1.55; color:var(--text-secondary); max-height:96px; overflow-y:auto; }
  .logs-drawer.collapsed .logs-body { display:none; }
  .log-row { white-space:pre-wrap; word-break:break-word; }
</style></head>
<body>
<div class="app">
  <header class="topbar">
    <div class="topbar-left">
      <div class="brand"><span class="brand-dot"></span><span>jetRUA</span></div>
      <span class="status-pill" id="modePill"><span class="status-pill-dot"></span><span id="modeTxt">connecting</span></span>
      <select class="robot-select" id="robotSelect" title="Select simulated robot"></select>
      <span class="divider-v" id="chipDivider"></span>
      <div class="disabled-chips" id="disabledChips"></div>
    </div>

    <div class="topbar-right">
      <span class="status-inline" id="statusInline"></span>
      <button class="btn-subtle hw-only" id="setHomeBtn" title="Zero motors to upright L-pose (jaw closed)">Set Home</button>
      <button class="btn-subtle hw-only" id="realignCamBtn" title="Re-align webcam after moving or bumping it">Re-align cam</button>
      <button class="ai-btn" id="aiBtn" title="Configure AI API key or local Ollama model">
        <span class="ai-dot"></span>
        <span id="aiTxt">AI</span>
      </button>
      <button class="btn-subtle" id="saveTrajBtn" disabled title="Save trajectory of last run">
        <svg viewBox="0 0 16 16"><path d="M3 13h10M8 2v8M5 7l3 3 3-3"/></svg>
        <span id="saveTrajTxt">Save trajectory</span>
      </button>
      <button class="refresh-btn" id="refreshBtn" title="Modalities auto-refresh every 30s — click to refresh now">
        <span class="refresh-glyph">↻</span>
        <span id="refreshSec">30s</span>
      </button>
    </div>
  </header>

  <div class="setup-banner" id="setupBanner">
    <span id="setupBannerMsg"></span>
    <button class="btn-amber" id="bannerActionBtn" style="display:none">Set Home</button>
  </div>

  <div class="ai-popover" id="aiPopover">
    <div class="ai-popover-title">
      <span>Connect AI Model</span>
      <span style="color:var(--text-muted);font-weight:400;font-size:10.5px">Saved locally in .env</span>
    </div>
    <div class="ai-popover-hint" id="aiHint">Paste a Claude, OpenAI, Gemini, or OpenRouter API key — or type 'ollama' for free local models.</div>
    <div class="ai-popover-row">
      <input class="ai-key-input" id="aiKeyInput" type="password" placeholder="sk-ant-... / AIza... / sk-... / ollama / http://..." />
      <button class="btn-primary" id="aiSaveBtn">Save</button>
    </div>
  </div>

  <main class="tile-grid" id="tileGrid"></main>

  <div class="prompt-strip">
    <div class="prompt-input-wrap">
      <span class="prompt-prefix">&gt;</span>
      <input class="prompt-input" id="promptInput" type="text" autofocus placeholder="Type what you want the robot to do and press Enter (e.g. put the red cube into the green bin)..." />
    </div>
    <button class="stop-btn" id="stopBtn" title="Stop motion immediately">
      <span class="stop-dot"></span>
      <span>Stop</span>
    </button>
  </div>

  <section class="logs-drawer collapsed" id="logsDrawer">
    <div class="logs-header" id="logsToggle">
      <div class="logs-left">
        <svg class="logs-chevron" viewBox="0 0 12 12"><polyline points="2.5,4.5 6,8 9.5,4.5"/></svg>
        <span id="logsCount">Logs (0)</span>
      </div>
      <span class="logs-preview" id="logsPreview"></span>
    </div>
    <div class="logs-body" id="logsBody"></div>
  </section>
</div>

<script>
const CSRF_TOKEN = '__JETRUA_CSRF__';
const eyeOffSvg = `<svg viewBox="0 0 16 16"><path d="M2 2l12 12M6.6 6.6a2 2 0 002.8 2.8M4.1 4.4C2.6 5.5 1.5 8 1.5 8s2.4 4.5 6.5 4.5c1.3 0 2.5-.4 3.5-1M10.4 3.9c2 .8 3.6 2.8 4.1 4.1 0 0-.8 1.6-2.2 2.9"/></svg>`;
let lastSig = '';
let lastEpoch = -1;
let lastLogLen = -1;

function escHtml(s) {
  return String(s ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
}

async function apiPost(path, body = {}) {
  const r = await fetch(path, {
    method: 'POST',
    headers: {'Content-Type': 'application/json', 'X-JetRUA-Token': CSRF_TOKEN},
    body: JSON.stringify(body),
  });
  return r.json();
}

function renderCameras(cameras, epoch) {
  const active = cameras.filter(c => c.enabled);
  const disabled = cameras.filter(c => !c.enabled);
  const sig = JSON.stringify(cameras.map(c => [c.id, c.enabled, c.healthy])) + ':' + epoch;
  if (sig === lastSig) return;
  lastSig = sig;
  lastEpoch = epoch;

  const chips = document.getElementById('disabledChips');
  const div = document.getElementById('chipDivider');
  chips.innerHTML = '';
  div.style.display = disabled.length ? 'block' : 'none';
  disabled.forEach(cam => {
    const btn = document.createElement('button');
    btn.className = 'chip-restore';
    btn.title = `Enable ${cam.label}`;
    btn.textContent = `+ ${cam.label}`;
    btn.onclick = () => apiPost('/api/camera/toggle', {id: cam.id, enable: true}).then(syncState);
    chips.appendChild(btn);
  });

  const grid = document.getElementById('tileGrid');
  grid.className = 'tile-grid' + (active.length <= 1 ? ' single' : active.length === 3 ? ' three' : '');
  grid.innerHTML = '';
  if (active.length === 0) {
    const empty = document.createElement('div');
    empty.className = 'empty-state';
    empty.textContent = disabled.length
      ? 'All cameras hidden — click a + chip above to enable or ↻ to scan'
      : 'No camera detected — plug in any USB webcam and prop it on a mug, stack of books, or stand looking down at the desk (or click ↻)';
    grid.appendChild(empty);
    return;
  }

  active.forEach(cam => {
    const parts = String(cam.label || '').split(' · ');
    const tile = document.createElement('div');
    tile.className = 'cam-tile';
    tile.innerHTML = `
      <div class="cam-tabbar">
        <div class="cam-tab">
          <span class="cam-tab-dot ${cam.healthy ? '' : 'stale'}"></span>
          <span>${escHtml(parts[0])}</span>
          <span class="cam-role">${parts[1] ? '· ' + escHtml(parts[1]) : ''}</span>
        </div>
        <button class="cam-hide-btn" title="Disable ${escHtml(cam.label)}">
          ${eyeOffSvg}
          <span>Hide</span>
        </button>
      </div>
      <div class="cam-view">
        <img src="/stream/${encodeURIComponent(cam.id)}?e=${epoch}&t=${Date.now()}" alt="${escHtml(cam.label)}" />
      </div>
    `;
    tile.querySelector('.cam-hide-btn').onclick = () => apiPost('/api/camera/toggle', {id: cam.id, enable: false}).then(syncState);
    grid.appendChild(tile);
  });
}

let lastNeedsKey = false;
function applyState(s) {
  if (!s || !s.cameras) return;
  lastNeedsKey = !!s.llm_needs_key;
  const pill = document.getElementById('modePill');
  pill.className = 'status-pill' + (s.busy ? ' busy' : '');
  document.getElementById('modeTxt').textContent = s.busy ? `${s.mode} · running` : `${s.mode} · ready`;
  const rsel = document.getElementById('robotSelect');
  rsel.style.display = s.hardware ? 'none' : 'inline-block';
  rsel.disabled = !!s.busy;

  const aiBtn = document.getElementById('aiBtn');
  aiBtn.className = 'ai-btn' + (s.llm_needs_key ? ' warn' : '');
  document.getElementById('aiTxt').textContent = s.llm_needs_key ? 'Set AI key' : `AI · ${s.llm || 'ready'}`;

  const showHw = !!s.hardware;
  document.getElementById('setHomeBtn').style.display = showHw ? 'inline-flex' : 'none';
  document.getElementById('realignCamBtn').style.display = showHw ? 'inline-flex' : 'none';
  document.getElementById('setHomeBtn').disabled = !!s.busy;
  document.getElementById('realignCamBtn').disabled = !!s.busy;

  const banner = document.getElementById('setupBanner');
  const bMsg = document.getElementById('setupBannerMsg');
  const bBtn = document.getElementById('bannerActionBtn');
  if (s.serial_hint) {
    banner.className = 'setup-banner open';
    bMsg.textContent = s.serial_hint;
    bBtn.style.display = 'none';
  } else if (showHw && !s.hw_calibrated) {
    banner.className = 'setup-banner open';
    bMsg.textContent = 'One-time setup: Gently hold the arm in an upright L-shape pointing straight forward (gripper closed), then click Set Home.';
    bBtn.style.display = 'inline-block';
    bBtn.disabled = !!s.busy;
  } else {
    banner.className = 'setup-banner';
  }
  const avail = s.available_robots || ['so101', 'rebot'];
  const rSig = JSON.stringify(avail);
  if (rsel.dataset.sig !== rSig) {
    rsel.dataset.sig = rSig;
    rsel.innerHTML = '';
    avail.forEach(r => {
      const opt = document.createElement('option');
      opt.value = r;
      opt.textContent = `${r} · sim`;
      rsel.appendChild(opt);
    });
  }
  if (s.sim_robot && rsel.value !== s.sim_robot) rsel.value = s.sim_robot;
  document.getElementById('statusInline').textContent = s.status || '';
  document.getElementById('refreshSec').textContent = `${s.next_refresh_s ?? 30}s`;

  const saveBtn = document.getElementById('saveTrajBtn');
  saveBtn.disabled = !s.has_trajectory;

  renderCameras(s.cameras, s.refresh_epoch || 0);

  const logs = s.logs || [];
  document.getElementById('logsCount').textContent = `Logs (${logs.length})`;
  document.getElementById('logsPreview').textContent = logs.length ? logs[logs.length - 1] : '';
  if (logs.length !== lastLogLen) {
    lastLogLen = logs.length;
    const body = document.getElementById('logsBody');
    body.innerHTML = logs.map(l => `<div class="log-row"></div>`).join('');
    Array.from(body.children).forEach((el, i) => { el.textContent = logs[i]; });
    body.scrollTop = body.scrollHeight;
  }
}

async function syncState() {
  try {
    const r = await fetch('/api/state', {cache: 'no-store'});
    applyState(await r.json());
  } catch (e) {}
}

async function triggerRefresh() {
  const btn = document.getElementById('refreshBtn');
  btn.classList.add('spinning');
  lastSig = '';
  try { applyState(await apiPost('/api/refresh')); } catch (e) {}
  setTimeout(() => btn.classList.remove('spinning'), 260);
}

document.getElementById('refreshBtn').onclick = triggerRefresh;
document.getElementById('robotSelect').onchange = (ev) => { apiPost('/api/robot', {robot: ev.target.value}).then(applyState); };
document.getElementById('stopBtn').onclick = () => apiPost('/api/stop').then(applyState);
document.getElementById('logsToggle').onclick = () => document.getElementById('logsDrawer').classList.toggle('collapsed');

async function runSetHome() {
  const res = await apiPost('/api/hw/home');
  if (!res.ok && res.error) alert(res.error);
  applyState(res);
}
document.getElementById('setHomeBtn').onclick = runSetHome;
document.getElementById('bannerActionBtn').onclick = runSetHome;
document.getElementById('realignCamBtn').onclick = async () => {
  const res = await apiPost('/api/hw/realign_cam');
  if (!res.ok && res.error) alert(res.error);
  syncState();
};

const aiPop = document.getElementById('aiPopover');
const aiInp = document.getElementById('aiKeyInput');
function toggleAiPopover(forceOpen) {
  const open = forceOpen === undefined ? !aiPop.classList.contains('open') : !!forceOpen;
  aiPop.classList.toggle('open', open);
  if (open) aiInp.focus();
}
document.getElementById('aiBtn').onclick = () => toggleAiPopover();
async function saveAiKey() {
  const val = aiInp.value.trim();
  if (!val) return;
  const res = await apiPost('/api/auth', {key_or_url: val});
  if (res.ok) {
    aiInp.value = '';
    toggleAiPopover(false);
    applyState(res);
    document.getElementById('promptInput').focus();
  } else {
    document.getElementById('aiHint').textContent = res.error || 'Could not save key';
  }
}
document.getElementById('aiSaveBtn').onclick = saveAiKey;
aiInp.addEventListener('keydown', (ev) => {
  if (ev.key === 'Enter') saveAiKey();
  if (ev.key === 'Escape') toggleAiPopover(false);
});

document.getElementById('saveTrajBtn').onclick = async () => {
  const txt = document.getElementById('saveTrajTxt');
  const d = await apiPost('/api/save_trajectory');
  if (d.ok) {
    txt.textContent = 'Saved';
    setTimeout(() => { txt.textContent = 'Save trajectory'; }, 1800);
    syncState();
  }
};

document.getElementById('promptInput').addEventListener('keydown', async (ev) => {
  if (ev.key !== 'Enter') return;
  if (lastNeedsKey) {
    toggleAiPopover(true);
    document.getElementById('aiHint').textContent = 'Add an AI key (or type "ollama" / "mock") once, then press Enter to run.';
    return;
  }
  const inp = ev.target, val = inp.value.trim();
  if (!val) return;
  inp.select();
  await apiPost('/api/prompt', {prompt: val});
  syncState();
});

setInterval(syncState, 500);
// Unconditional 30s frontend modality & stream refresh even if backend state is unchanged
setInterval(triggerRefresh, 30000);
syncState();
</script>
</body>
</html>"""


def start_viewer_server(host: str = "127.0.0.1", port: int = 0, probe_hw: bool = True, robot: str = "so101", env_path: Path | None = None) -> tuple[ThreadingHTTPServer, ViewerRuntime, str]:
    """Start port-agnostic HTTP server (`port=0` picks any free OS port automatically)."""
    rt = ViewerRuntime(probe_hw=probe_hw, robot=robot, env_path=env_path)
    csrf_token = secrets.token_urlsafe(24)
    allowed_hosts = {"127.0.0.1", "localhost", "::1", host.lower()}
    actual_port_box = [port]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _check_host(self) -> bool:
            raw_host = (self.headers.get("Host") or "").strip()
            if not raw_host:
                return True
            parsed = urllib.parse.urlparse(f"http://{raw_host}")
            return (parsed.hostname or "").lower() in allowed_hosts

        def _check_csrf(self) -> bool:
            if not self._check_host():
                return False
            sec_site = (self.headers.get("Sec-Fetch-Site") or "").lower()
            if sec_site in ("cross-site", "same-site"):
                return False
            origin = self.headers.get("Origin")
            if origin is not None:
                if origin.lower() == "null":
                    return False
                po = urllib.parse.urlparse(origin)
                if po.scheme != "http" or (po.hostname or "").lower() not in allowed_hosts or po.port != actual_port_box[0]:
                    return False
                if self.headers.get("X-JetRUA-Token") != csrf_token:
                    return False
            referer = self.headers.get("Referer")
            if referer is not None:
                pr = urllib.parse.urlparse(referer)
                if pr.scheme != "http" or (pr.hostname or "").lower() not in allowed_hosts or pr.port != actual_port_box[0]:
                    return False
            return True

        def _send_json(self, data: Any, status: int = 200) -> None:
            raw = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if not self._check_host():
                self._send_json({"ok": False, "error": "forbidden_host"}, 403)
                return
            u = urllib.parse.urlparse(self.path)
            if u.path == "/":
                raw = VIEWER_HTML.replace("__JETRUA_CSRF__", html.escape(csrf_token)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif u.path == "/api/state":
                self._send_json(rt.state())
            elif u.path.startswith("/stream/"):
                cid = u.path.split("/stream/", 1)[1]
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    while not rt._stop:
                        m = rt.cameras.get(cid)
                        if m is not None and not m.get("enabled"):
                            break
                        jpg = rt.jpeg(cid)
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                        time.sleep(0.06)
                except Exception:
                    pass
            elif u.path.startswith("/frame/"):
                cid = u.path.split("/frame/", 1)[1]
                jpg = rt.jpeg(cid)
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            if not self._check_csrf():
                self._send_json({"ok": False, "error": "csrf_blocked"}, 403)
                return
            u = urllib.parse.urlparse(self.path)
            q = urllib.parse.parse_qs(u.query)
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length > 65536:
                self._send_json({"ok": False, "error": "payload_too_large"}, 413)
                return
            if length > 0 and not (self.headers.get("Content-Type") or "").lower().startswith("application/json"):
                self._send_json({"ok": False, "error": "json_content_type_required"}, 415)
                return
            body = json.loads(self.rfile.read(length).decode()) if length > 0 else {}
            if u.path == "/api/refresh":
                self._send_json(rt.refresh_modalities(reason="manual"))
            elif u.path == "/api/camera/toggle":
                cid = str(body.get("id") or q.get("id", [""])[0])
                en = body.get("enable") if "enable" in body else (None if "enable" not in q else q["enable"][0] == "1")
                self._send_json(rt.toggle_camera(cid, enable=en))
            elif u.path == "/api/prompt":
                p = str(body.get("prompt") or q.get("prompt", [""])[0])
                self._send_json(rt.run_prompt(p))
            elif u.path == "/api/robot":
                rob = str(body.get("robot") or q.get("robot", ["so101"])[0])
                res_r = rt.set_robot(rob)
                self._send_json(res_r, 200 if res_r.get("ok", True) else 400)
            elif u.path == "/api/stop":
                self._send_json(rt.stop_motion())
            elif u.path == "/api/auth":
                res_a = rt.connect_llm(str(body.get("key_or_url") or ""), model=body.get("model"))
                self._send_json(res_a, 200 if res_a.get("ok", True) else 400)
            elif u.path == "/api/hw/home":
                res_h = rt.calibrate_home_pose()
                self._send_json(res_h, 200 if res_h.get("ok", True) else 400)
            elif u.path == "/api/hw/realign_cam":
                res_c = rt.realign_camera()
                self._send_json(res_c, 200 if res_c.get("ok", True) else 400)
            elif u.path == "/api/save_trajectory":
                self._send_json(rt.save_last_trajectory())
            else:
                self._send_json({"ok": False, "error": "not_found"}, 404)

    class _DaemonHTTPServer(ThreadingHTTPServer):
        daemon_threads = True

    srv = _DaemonHTTPServer((host, port), Handler)
    actual_port = srv.server_address[1]
    actual_port_box[0] = actual_port
    url = f"http://{host}:{actual_port}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, rt, url


def _open_chromeless_fallback(url: str) -> bool:
    """Fallback OS app window, or system default browser if Chrome/Edge aren't installed."""
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        shutil.which("google-chrome") or "",
        shutil.which("chromium") or "",
        shutil.which("chromium-browser") or "",
    ]
    for bin_path in candidates:
        if bin_path and os.path.isfile(bin_path):
            subprocess.Popen([bin_path, f"--app={url}", "--window-size=1280,820"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
    try:
        if webbrowser.open(url):
            return True
    except Exception:
        pass
    return False


def run_viewer(host: str = "127.0.0.1", port: int = 0, headless: bool = False, probe_hw: bool = True, robot: str = "so101") -> int:
    """Launch jetRUA Viewer in a native desktop window (no localhost Chrome tab)."""
    srv, rt, url = start_viewer_server(host=host, port=port, probe_hw=probe_hw, robot=robot)
    try:
        if headless or os.environ.get("JETRUA_HEADLESS") == "1":
            print(f"jetRUA Viewer ready ({url})", flush=True)
            while True:
                time.sleep(1.0)
        try:
            import webview  # type: ignore
            webview.create_window("jetRUA", url, width=1280, height=820, min_size=(840, 540), background_color="#0d1014")
            webview.start()
            return 0
        except Exception:
            if _open_chromeless_fallback(url):
                while True:
                    time.sleep(1.0)
            print(f"jetRUA Viewer ready at {url}", flush=True)
            while True:
                time.sleep(1.0)
    except KeyboardInterrupt:
        return 0
    finally:
        srv.shutdown()
        rt.close()

"""Turn-0 DAG compiler + async calibration watchdog + Canary priors.json."""
from __future__ import annotations

import ast, atexit, copy, json, os, re, shutil, subprocess, tempfile, threading, time
from pathlib import Path
from typing import Any
import numpy as np

REFLEX_ROBOT_MODEL = os.environ.get("REFLEX_ROBOT_MODEL", "gemini-4-neon-low")
REFLEX_WATCHDOG_MODEL = os.environ.get("REFLEX_WATCHDOG_MODEL", "gemini-4-neon-low")
VALID_OPS = ("singulate", "pick", "place", "sweep", "push", "pull", "move", "inspect", "pose")

NEON_SYSTEM_PROMPT = (
    "You are jetRUA Turn-0 robot planner. Do NOT call any tools. Reply ONLY minified JSON: either "
    '{"task":str,"steps":[{"op":"singulate|pick|place|sweep|push|pull|move|inspect|pose","target":str,"xyz":[x,y,z],"goal_xyz":[x,y,z],"box_2d":[ymin,xmin,ymax,xmax],"goal_box_2d":[ymin,xmin,ymax,xmax],"yaw":rad,"pitch_deg":deg,"jaw_val":deg,"height_m":m,"parallax":bool,"wrap_mod90":bool,"stack_align":bool,"align_target":str,"dir_xy":[dx,dy]}]} '
    'OR {"task":str,"code":"..."} Python policy using `robo` (`find(name)->{"xyz":[x,y,z],"yaw":rad,"rim_xyz":[x,y,z],"rim_yaw":rad,"gap":m}|None`, '
    '`pick(name_or_xyz,yaw=0.0,pursuit=False)->{"held":bool,"xyz":[x,y,z]}`, `place(name_or_xyz,stack_align=False)->dict`, '
    '`push(start_xyz,goal_xyz)->dict`, `sweep(start_xyz,goal_xyz)->dict`, `pose(xyz,yaw=0.0,pitch_deg=None,jaw=None)->dict`, '
    '`grasp(thin_rim=False)->{"held":bool}`, `open_jaw()->dict`, `track(color,steps=36)->dict`, `skill(name,steps=150)->dict`, `escalate(reason)`). '
    "Match exact object colors/types requested in task (never swap colors or grab a block when asked for the green tray/bin!). "
    "To pick the tray/bin itself, emit op=pick,target='bin' (auto-grasps thin rim wall); if asked to hold/keep in mid-air, omit place and append op=move,xyz=[x,y,0.165],jaw_val=6.0. "
    "For objects not in obbs, emit box_2d (0-1000) and optional height_m/pitch_deg (-35 for side-grasp). "
    "For cube tasks: use exact color/zone name (red,orange,yellow,blue,purple,bin,zone_red,zone_blue,zone_sweep), parallax=true on pick; when stacking A onto B, pick A then place with target=B,z=0.052,stack_align=true,align_target=B (or `robo.place(B, stack_align=True)`); sweep yellow onto green via `sweep`/`push`; if gap<0.015 singulate or separate first."
)


def find_agy_bin() -> str | None:
    p = os.environ.get("AGY_BIN") or str(Path.home() / ".local" / "bin" / "agy")
    return p if os.path.isfile(p) else shutil.which("agy")


class AgyNeonStream:
    """Warm persistent `agy --input-format stream-json` bridge using Gemini Ultra auth."""

    def __init__(self, model: str = REFLEX_ROBOT_MODEL) -> None:
        self.model, self._lock, self._proc = model, threading.Lock(), None
        self._cwd, self.status, self.turns, self.last_error = tempfile.mkdtemp(prefix="jetrua_agy_"), "idle", 0, ""
        self.prev_usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0}

    def _spawn(self) -> None:
        agy = find_agy_bin()
        if not agy:
            raise FileNotFoundError("agy CLI not found")
        self.close_proc()
        agy_m = os.environ.get("AGY_MODEL") or (
            self.model if (self.model and not self.model.startswith("gemini-2.") and " " not in self.model) else "gemini-4-neon-low"
        )
        self.model = agy_m
        cmd = [
            agy, "--dangerously-skip-permissions",
            *(["--model", agy_m] if agy_m else []),
            *(["--effort", os.environ["AGY_EFFORT"]] if os.environ.get("AGY_EFFORT") else []),
            "--disable-slash-commands", "--input-format", "stream-json", "--output-format", "stream-json",
        ]
        self._proc = subprocess.Popen(
            cmd, cwd=self._cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
        )
        self.turns, self.prev_usage = 0, {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0}
        self._update_delta((self._send_raw(f"{NEON_SYSTEM_PROMPT}\nReply ONLY {{\"ready\":true}}.")).get("usage") or {})

    def _send_raw(self, prompt: str) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdin and self._proc.stdout
        self._proc.stdin.write(json.dumps({"event": "user", "message": {"content": prompt}}) + "\n")
        self._proc.stdin.flush()
        for line in self._proc.stdout:
            s = line.strip()
            if s.startswith("{"):
                ev = json.loads(s)
                if ev.get("event") == "result":
                    res = ev["result"]
                    if res.get("status") == "ERROR":
                        raise RuntimeError(str(res.get("error") or "agy error"))
                    self.turns += 1
                    return res
        raise RuntimeError("agy stream closed unexpectedly")

    def _update_delta(self, u: dict[str, Any]) -> dict[str, int]:
        cur = {k: int(u.get(k, 0) or 0) for k in ("input_tokens", "output_tokens", "cache_read_tokens")}
        out = {
            "fresh_tokens": max(0, cur["input_tokens"] - self.prev_usage["input_tokens"]) + max(0, cur["output_tokens"] - self.prev_usage["output_tokens"]),
            "cached_tokens": max(0, cur["cache_read_tokens"] - self.prev_usage["cache_read_tokens"]),
            "output_tokens": max(0, cur["output_tokens"] - self.prev_usage["output_tokens"]),
        }
        self.prev_usage = cur
        return out

    def warmup_async(self) -> None:
        if find_agy_bin() is None or self.status in ("warming", "ready"):
            return
        self.status = "warming"
        def _bg() -> None:
            try:
                with self._lock:
                    if self._proc is None or self._proc.poll() is not None:
                        self._spawn()
                self.status = "ready"
            except Exception as exc:
                self.last_error, self.status = str(exc), "error"
        threading.Thread(target=_bg, daemon=True).start()

    def ask_dag(self, task: str, priors_xy: list[float], obb_json: str, jpg_bytes: bytes = b"") -> tuple[str, dict[str, int], float]:
        t0 = time.perf_counter()
        with self._lock:
            if self._proc is None or self._proc.poll() is not None or self.turns >= 5:
                self._spawn()
            ext = "webp" if (len(jpg_bytes) >= 12 and jpg_bytes[:4] == b"RIFF" and jpg_bytes[8:12] == b"WEBP") else "jpg"
            img_ref = ""
            if jpg_bytes:
                img_path = Path(self._cwd) / f"turn0_{self.turns}.{ext}"
                img_path.write_bytes(jpg_bytes)
                img_ref = f" @{img_path.name}"
            prompt_txt = f"Do NOT call shell/write tools. Inspect{img_ref} and return ONLY minified JSON. task={task} priors={json.dumps(priors_xy)} obbs={obb_json}"
            try:
                res = self._send_raw(prompt_txt)
            except Exception:
                self.close_proc()
                self._spawn()
                if jpg_bytes:
                    img_path = Path(self._cwd) / f"turn0_{self.turns}.{ext}"
                    img_path.write_bytes(jpg_bytes)
                    prompt_txt = f"Do NOT call shell/write tools. Inspect @{img_path.name} and return ONLY minified JSON. task={task} priors={json.dumps(priors_xy)} obbs={obb_json}"
                res = self._send_raw(prompt_txt)
            self.status = "ready"
            return str(res.get("response", "{}")), self._update_delta(res.get("usage") or {}), time.perf_counter() - t0

    def close_proc(self) -> None:
        if self._proc is not None:
            for fn in (lambda: self._proc.stdin and self._proc.stdin.close(), lambda: self._proc.terminate(), lambda: self._proc.wait(timeout=1.0)):
                try:
                    fn()
                except Exception:
                    pass
            self._proc = None

    def close(self) -> None:
        with self._lock:
            self.close_proc()
        shutil.rmtree(self._cwd, ignore_errors=True)

    def abort_and_rewarm(self) -> None:
        p = self._proc
        if p is not None and p.poll() is None:
            for fn in (lambda: p.kill(), lambda: p.wait(timeout=0.5)):
                try:
                    fn()
                except Exception:
                    pass
        self.status = "idle"
        self.warmup_async()


def parse_and_clamp_dag(
    raw: str | dict[str, Any] | list[Any], task_fallback: str = "so101_pick_place", obbs: list[dict[str, Any]] | str | None = None,
    workspace_bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
) -> dict[str, Any]:
    """Recover malformed/truncated JSON, normalize OBB IDs/flags, and clamp into workspace."""
    ws_lo, ws_hi = workspace_bounds or ((0.14, -0.20, 0.008), (0.34, 0.20, 0.22))
    if isinstance(raw, dict):
        data = copy.deepcopy(raw)
    elif isinstance(raw, list):
        data = {"task": task_fallback, "steps": copy.deepcopy(raw)}
    else:
        raw_s = str(raw)
        py_m = re.search(r"```(?:python|py)\s*\n(.*?)```", raw_s, re.DOTALL | re.IGNORECASE)
        if py_m and not re.search(r"```json\s*\n", raw_s, re.IGNORECASE) and not raw_s.lstrip().startswith("{"):
            data = {"task": task_fallback, "code": py_m.group(1).strip(), "steps": []}
        else:
            txt = re.sub(r"```(?:json)?|```", "", raw_s).strip()
            start = txt.find("{")
            txt = re.sub(r",\s*([}\]])", r"\1", txt[start:] if start >= 0 else "{}")
            data = None
            for suffix in ("", "]}", "}]}", "\"}]}", "\"]}"):
                try:
                    data = json.loads(txt + suffix)
                    break
                except Exception:
                    pass
            if not isinstance(data, dict):
                data = {"task": task_fallback, "steps": []}
    valid_code = ""
    if isinstance(data.get("code"), str) and data["code"].strip():
        from jetrua.dsl import validate_policy_ast
        try:
            validate_policy_ast(data["code"].strip())
            valid_code = data["code"].strip()
        except Exception:
            valid_code = ""
    obb_list = json.loads(obbs) if isinstance(obbs, str) else (obbs or [])
    id_map = {str(o.get("id")): ("bin" if (o.get("k") or o.get("kind")) == "bin" else (o.get("c") or o.get("color"))) for o in obb_list}
    bin_obb = next((o for o in obb_list if (o.get("k") or o.get("kind")) == "bin"), None)
    kind_by_tgt: dict[str, str] = {}
    for o in obb_list:
        c, k = str(o.get("c") or o.get("color") or ""), str(o.get("k") or o.get("kind") or "")
        if k == "bin": kind_by_tgt["bin"] = "bin"
        if c: kind_by_tgt[c] = "zone" if (k == "zone" or kind_by_tgt.get(c) == "zone") else k
    task = str(data.get("task") or task_fallback)
    raw_steps = data.get("steps") if isinstance(data.get("steps"), list) else data.get("dag")
    steps_out: list[dict[str, Any]] = []
    for st in raw_steps if isinstance(raw_steps, list) else []:
        if not isinstance(st, dict) or (op := (st.get("op") or st.get("primitive"))) not in VALID_OPS:
            continue
        raw_xyz = (st.get("goal_xyz") if op == "place" and st.get("goal_xyz") else None) or st.get("xyz") or st.get("target_xyz") or [0.22, 0.0, 0.018]
        xyz = np.asarray(raw_xyz, dtype=np.float64)
        xyz = np.array([0.22, 0.0, 0.018]) if xyz.shape != (3,) else np.clip(xyz, ws_lo, ws_hi)
        clean = {**st, "op": op, "xyz": [round(float(v), 4) for v in xyz]}
        if str(clean.get("target")) in id_map:
            clean["target"] = id_map[str(clean["target"])]
        if str(clean.get("target") or "").lower() in ("tray", "green_tray", "green_bin"):
            clean["target"] = "bin"
        if op == "pick":
            tgt_p = str(clean.get("target") or "")
            if (tgt_p == "bin" or (tgt_p == "green" and bin_obb is not None)) and bin_obb is not None and "box_2d" not in st:
                rim = bin_obb.get("rim") or bin_obb.get("rim_xyz") or [bin_obb["xyz"][0], bin_obb["xyz"][1] - 0.050, 0.020]
                ry = float(bin_obb.get("ry", bin_obb.get("rim_yaw", 1.571)))
                clean["target"] = "bin"
                clean["xyz"] = [round(float(v), 4) for v in np.clip(np.asarray(rim, dtype=np.float64), ws_lo, ws_hi)]
                clean["yaw"] = round(ry, 3)
                clean["wrap_mod90"] = False
                clean["parallax"] = False
            else:
                clean["parallax"] = True if "parallax" not in st else bool(st["parallax"])
        elif op == "place":
            tgt = str(clean.get("target") or ""); tk = kind_by_tgt.get(tgt, "")
            if tgt == "bin" or tk == "bin": clean["xyz"][2] = round(max(float(clean["xyz"][2]), 0.036), 4)
            elif tk == "cube" or st.get("stack_align"):
                clean["xyz"][2] = round(max(float(clean["xyz"][2]), 0.052), 4)
                clean["stack_align"], clean["align_target"] = True, clean.get("align_target") or tgt or "blue"
        elif op == "sweep" and "goal_xyz" not in clean and obb_list:
            yg = next((o for o in obb_list if (o.get("c") or o.get("color")) == "yellow"), None)
            gg = next((o for o in obb_list if (o.get("c") or o.get("color")) == "green"), None)
            if yg:
                clean["xyz"], clean["target"] = yg["xyz"], "yellow"
            if gg:
                clean["goal_xyz"] = gg["xyz"]
        if clean.get("goal_xyz"):
            g = np.clip(np.asarray(clean["goal_xyz"], dtype=np.float64), ws_lo, ws_hi)
            clean["goal_xyz"] = [round(float(v), 4) for v in g]
        steps_out.append(clean)
    out: dict[str, Any] = {"task": task, "steps": steps_out}
    if valid_code:
        out["code"] = valid_code
    return out


def default_cache_path(name: str = "default") -> Path:
    """Invisible per-user calibration & skill cache under ~/.jetrua (falls back to artifacts/)."""
    safe_name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", name)
    base = Path(os.environ.get("JETRUA_CACHE_DIR") or (Path.home() / ".jetrua"))
    try:
        base.mkdir(parents=True, exist_ok=True)
        return base / f"{safe_name}.json"
    except Exception:
        return Path(__file__).resolve().parent.parent / "artifacts" / f"{safe_name}.json"


def _is_num_xyz_ast(node: ast.AST) -> bool:
    if not isinstance(node, (ast.List, ast.Tuple)) or len(node.elts) != 3:
        return False
    for el in node.elts:
        val = el.operand if isinstance(el, ast.UnaryOp) and isinstance(el.op, (ast.UAdd, ast.USub)) else el
        if not isinstance(val, ast.Constant) or not isinstance(val.value, (int, float)):
            return False
    return True


def _extract_symbolic_targets(code: str) -> tuple[bool, set[str]]:
    """Return (is_cacheable_symbolic, required_target_names) rejecting hardcoded XYZ coordinates."""
    if not code or not code.strip():
        return False, set()
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError:
        return False, set()
    targets: set[str] = set()
    has_motion = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "robo":
                meth = node.func.attr
                if meth in ("pick", "place", "push", "sweep", "pull", "track"):
                    has_motion = True
                elif meth == "pose":
                    return False, set()
                if meth in ("pick", "place", "pose", "push", "sweep", "pull") and any(_is_num_xyz_ast(a) for a in node.args):
                    return False, set()
                if meth in ("find", "pick", "place", "push", "sweep") and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    val = node.args[0].value.lower().strip()
                    if val:
                        targets.add(val)
    return bool(has_motion and targets), targets


def _normalize_prompt_key(task: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", task.lower()).split())


def _skill_cache_matches(targets: list[str] | set[str], obb_json: str) -> bool:
    try:
        obbs = json.loads(obb_json) if isinstance(obb_json, str) else list(obb_json or [])
    except Exception:
        return False
    if not targets or not obbs:
        return False
    for tgt in targets:
        t = str(tgt).lower().strip()
        hit = None
        for o in obbs:
            kind = str(o.get("k") or o.get("kind") or "").lower()
            col = str(o.get("c") or o.get("color") or "").lower()
            if t in ("bin", "tray", "green_tray", "green_bin") and kind == "bin":
                hit = o; break
            if t.startswith("zone_") and kind == "zone" and col == t.removeprefix("zone_"):
                hit = o; break
            if col == t or kind == t:
                hit = o; break
        if hit is None or not isinstance(hit.get("xyz"), list) or len(hit["xyz"]) < 2:
            return False
        hx, hy = float(hit["xyz"][0]), float(hit["xyz"][1])
        if not (0.10 <= hx <= 0.345 and float(np.hypot(hx, hy)) <= 0.355):
            return False
    return True


def load_priors(path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {
        "version": 1,
        "active": {
            "cam_xy_residual_m": [0.0, 0.0], "joint_sag_rad": [], "z_offset_m": 0.0, "cruise_speed_mps": 0.135,
            "parallax_mode": "two_stop", "episodes_calibrated": 0, "residual_std_m": 1.0, "residual_history": [],
        },
        "skill_cache": {},
        "last_good_snapshot": {}, "canary": {"promoted": False, "rollback_count": 0, "last_event": "init"},
    }
    if path.exists():
        raw = json.loads(path.read_text())
        if isinstance(raw, dict):
            if isinstance(raw.get("active"), dict):
                out["active"].update(raw["active"])
            if isinstance(raw.get("skill_cache"), dict):
                out["skill_cache"] = raw["skill_cache"]
            for k in ("version", "last_good_snapshot", "canary"):
                if k in raw:
                    out[k] = raw[k]
    return out


def save_priors(path: Path, priors: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(priors, indent=2) + "\n"); tmp.replace(path)


class Brain:
    """Turn-0 VLM planner + off-path Canary priors & invisible skill cache."""

    _shared_ultra_stream: AgyNeonStream | None = None

    def __init__(self, priors_path: Path | None = None, model: str | None = None) -> None:
        self.priors_path = priors_path or default_cache_path("so101_priors")
        self.model = model or REFLEX_ROBOT_MODEL
        self.priors = load_priors(self.priors_path)
        self._lock, self._threads, self.tokens_spent, self.last_usage = threading.Lock(), [], 0, {}

    def record_verified_plan(self, instruction: str, dag: dict[str, Any]) -> None:
        """Silently cache a verified coordinate-free `robo.*` plan for instant 0-call repeat runs."""
        if os.environ.get("JETRUA_DISABLE_PLAN_CACHE") == "1":
            return
        code = str((dag or {}).get("code") or "").strip()
        ok_sym, req_targets = _extract_symbolic_targets(code)
        key = _normalize_prompt_key(instruction)
        if not ok_sym or not key:
            return
        with self._lock:
            sc = self.priors.setdefault("skill_cache", {})
            sc[key] = {"code": code, "targets": sorted(req_targets)}
            if len(sc) > 64:
                for k_old in list(sc.keys())[: len(sc) - 64]:
                    sc.pop(k_old, None)
            save_priors(self.priors_path, self.priors)

    def compile_dag(
        self, task: str, jpg_bytes: bytes, obb_json: str, oracle_fn: Any = None,
        bridge_plans: dict[str, Any] | None = None, episode_key: str | None = None, stream: AgyNeonStream | None = None,
        workspace_bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
    ) -> tuple[dict[str, Any], float, int]:
        """Single Turn-0 inference call (skill cache -> configured REST API -> Ultra stream -> mock oracle)."""
        t0 = time.perf_counter()
        ts = task.strip()
        if ts.startswith("{") or re.match(r"^(?:```(?:python|py)\b|(?:[a-zA-Z_]\w*\s*=\s*)?robo\.)", ts):
            raw_direct: Any = {"task": "direct_policy", "code": ts, "steps": []} if not ts.startswith(("{", "```")) else ts
            direct_dag = parse_and_clamp_dag(raw_direct, "direct_policy", obb_json, workspace_bounds=workspace_bounds)
            if direct_dag.get("code") or direct_dag.get("steps"):
                self.last_usage = {"fresh_tokens": 0, "cached_tokens": 0, "model": "direct", "raw": ts, "source": "direct"}
                return direct_dag, time.perf_counter() - t0, 0
        if os.environ.get("JETRUA_DISABLE_PLAN_CACHE") != "1":
            key = _normalize_prompt_key(task)
            cached = (self.priors.get("skill_cache") or {}).get(key)
            if isinstance(cached, dict) and isinstance(cached.get("code"), str) and _skill_cache_matches(cached.get("targets") or [], obb_json):
                cached_dag = parse_and_clamp_dag({"task": task, "code": cached["code"], "steps": []}, task, obb_json, workspace_bounds=workspace_bounds)
                if cached_dag.get("code"):
                    self.last_usage = {"fresh_tokens": 0, "cached_tokens": 0, "model": "skill-cache", "raw": cached["code"], "source": "skill-cache"}
                    return cached_dag, time.perf_counter() - t0, 0
        if bridge_plans and episode_key and episode_key in bridge_plans:
            entry = bridge_plans[episode_key]
            tok = int(entry.get("tokens", 680)); self.tokens_spent += tok
            return parse_and_clamp_dag(entry.get("dag", entry), task, obb_json, workspace_bounds=workspace_bounds), time.perf_counter() - t0, tok
        live_ok = os.environ.get("REFLEX_VLM_MODE", "") != "mock"
        if live_ok:
            try:
                from jetrua.llm import active_config, call_configured_llm
                r = call_configured_llm(NEON_SYSTEM_PROMPT, f"task={task} priors={json.dumps(self.priors['active']['cam_xy_residual_m'])} obbs={obb_json}", jpg_bytes)
                if r is not None:
                    self.tokens_spent += r[1]; self.last_usage = {**r[2], "fresh_tokens": r[1], "cached_tokens": 0, "raw": r[0]}
                    return parse_and_clamp_dag(r[0], task, obb_json, workspace_bounds=workspace_bounds), time.perf_counter() - t0, r[1]
                if stream is None and active_config().get("provider") == "ultra" and not os.environ.get("PYTEST_CURRENT_TEST") and find_agy_bin():
                    if Brain._shared_ultra_stream is None:
                        Brain._shared_ultra_stream = AgyNeonStream(model=self.model)
                        atexit.register(Brain._shared_ultra_stream.close)
                    stream = Brain._shared_ultra_stream
            except Exception as exc:
                self.last_usage = {"error": str(exc), "source": "llm-error"}
        if stream is not None and live_ok:
            try:
                raw_txt, u, dt = stream.ask_dag(task, self.priors["active"]["cam_xy_residual_m"], obb_json, jpg_bytes=jpg_bytes)
                tok = int(u.get("fresh_tokens", 0)); self.tokens_spent += tok
                self.last_usage = {**u, "model": stream.model, "raw": raw_txt, "source": "gemini-ultra"}
                return parse_and_clamp_dag(raw_txt, task, obb_json, workspace_bounds=workspace_bounds), dt, tok
            except Exception as exc:
                self.last_usage = {"error": str(exc), "source": "ultra-error"}
        if oracle_fn is not None:
            dag = parse_and_clamp_dag(oracle_fn(task, obb_json, self.priors.get("active")), task, obb_json, workspace_bounds=workspace_bounds)
            self.last_usage = {"fresh_tokens": 0, "cached_tokens": 0, "model": "mock-turn0", "raw": json.dumps(dag), "source": "mock"}
            return dag, time.perf_counter() - t0, 0
        self.last_usage = {"fresh_tokens": 0, "cached_tokens": 0, "model": "", "raw": "", "source": "mock"}
        return {"task": task, "steps": []}, time.perf_counter() - t0, 0

    def update_priors_sync(self, success: bool, spine_res: dict[str, Any], raw_obbs: list[dict[str, Any]]) -> dict[str, Any]:
        """Encoder-derived residual update (only from true 2-stop triangulated grasps) + >=3-sample Canary gate."""
        with self._lock:
            p, act, can = self.priors, self.priors["active"], self.priors["canary"]
            if can.get("promoted") and (not success or int(spine_res.get("misses", 0)) >= 2):
                p["active"] = copy.deepcopy(p["last_good_snapshot"])
                can["promoted"], can["rollback_count"], can["last_event"] = False, int(can.get("rollback_count", 0)) + 1, "rollback"
                save_priors(self.priors_path, p)
                return p
            # Only integrate residuals from 2-stop triangulated grasps (prevents single_flyby plane-height bias drift!)
            deltas = [
                (np.array(gh["fk_xy"]) - np.array(gh["raw_xy"])).tolist()
                for gh in spine_res.get("grasp_history", [])
                if gh.get("held") and gh.get("triangulated", True) and np.linalg.norm(np.array(gh["fk_xy"]) - np.array(gh["raw_xy"])) < 0.06
            ]
            if deltas:
                cur_res = np.asarray(act.get("cam_xy_residual_m", [0.0, 0.0]), dtype=np.float64)
                hist = (list(act.get("residual_history", [])) + [(cur_res + np.asarray(d)).tolist() for d in deltas])[-8:]
                arr = np.asarray(hist, dtype=np.float64)
                act["residual_history"] = [[round(float(x), 4), round(float(y), 4)] for x, y in hist]
                act["cam_xy_residual_m"] = [round(float(v), 4) for v in arr.mean(axis=0)]
                act["residual_std_m"] = round(float(np.linalg.norm(arr.std(axis=0))), 5) if len(hist) >= 2 else 1.0
                act["episodes_calibrated"] = int(act.get("episodes_calibrated", 0)) + 1
                if len(hist) >= 3 and act["residual_std_m"] < 0.015 and not can.get("promoted"):
                    p["last_good_snapshot"] = copy.deepcopy(act)
                    act["parallax_mode"], act["cruise_speed_mps"] = "single_flyby", 0.155
                    can["promoted"], can["last_event"] = True, "promoted"
            sags = [
                np.asarray(gh["joint_sag_rad"], dtype=np.float64)
                for gh in spine_res.get("grasp_history", [])
                if gh.get("held") and isinstance(gh.get("joint_sag_rad"), list) and len(gh["joint_sag_rad"]) > 0
            ]
            if sags:
                mean_sag = np.mean(np.stack(sags, axis=0), axis=0)
                prev_sag = np.asarray(act.get("joint_sag_rad") or np.zeros_like(mean_sag), dtype=np.float64)
                if prev_sag.shape != mean_sag.shape:
                    prev_sag = np.zeros_like(mean_sag)
                upd_sag = np.clip(0.6 * prev_sag + 0.4 * mean_sag, -0.08, 0.08)
                act["joint_sag_rad"] = [round(float(v), 5) for v in upd_sag]
            z_deltas = [
                float(gh["z_healed_delta"])
                for gh in spine_res.get("grasp_history", [])
                if gh.get("held") and "z_healed_delta" in gh
            ]
            if z_deltas:
                act["z_offset_m"] = round(float(np.clip(0.5 * float(act.get("z_offset_m", 0.0)) + 0.5 * float(np.mean(z_deltas)), -0.008, 0.010)), 5)
            save_priors(self.priors_path, p)
            return p

    def submit_episode_async(self, success: bool, spine_res: dict[str, Any], raw_obbs: list[dict[str, Any]]) -> None:
        th = threading.Thread(target=self.update_priors_sync, args=(success, spine_res, raw_obbs), daemon=True)
        th.start(); self._threads.append(th)

    def flush_watchdog(self) -> None:
        [th.join(timeout=2.0) for th in self._threads]
        self._threads.clear()


NOOP_PHRASES = ("do not touch", "don't touch", "dont touch", "do nothing", "stay still", "hands off")


def is_noop_instruction(text: str) -> bool:
    low = text.lower().strip()
    return any(p in low for p in NOOP_PHRASES)


def _ordered_colors(text: str) -> list[str]:
    low = text.lower()
    found = [(low.find(c), c) for c in ("red", "orange", "yellow", "blue", "purple", "green") if c in low]
    return [c for _, c in sorted(found)]


def _wants_midair_hold(low: str) -> bool:
    return any(p in low for p in ("hold", "lift", "mid air", "mid-air", "midair", "in the air", "keep up")) and not any(
        p in low for p in ("place", "drop", "put", "into", "in the", "bin", "tray")
    )


def _wants_pick_tray(low: str, cols: list[str], has_bins: bool, has_cubes: bool) -> bool:
    if not has_bins:
        return False
    if re.search(r"\b(pick|grab|lift|hold|raise|take|move)\b(?:\s+up)?(?:\s+the|\s+a)?(?:\s+green)?\s+\b(tray|bin)\b", low):
        return True
    return cols == ["green"] and not has_cubes and not any(w in low for w in ("sweep", "push"))


def mock_neon_plan(task: str, obb_json: str, priors: dict[str, Any] | None = None) -> dict[str, Any]:
    """Deterministic offline Turn-0 planner consuming Eyes OBB JSON (used only when REFLEX_VLM_MODE=mock or CI)."""
    obbs = json.loads(obb_json) if isinstance(obb_json, str) else list(obb_json)
    low = task.lower().strip()
    if is_noop_instruction(low):
        return {"task": task, "steps": []}

    cubes = {o["c"]: o for o in obbs if o.get("k") == "cube"}
    fg_objs = [o for o in obbs if o.get("k") in ("object", "cube")]
    bins = [o for o in obbs if o.get("k") == "bin"]
    zones = {o["c"]: o for o in obbs if o.get("k") == "zone"}
    steps: list[dict[str, Any]] = []
    cols = _ordered_colors(low)
    hold_air = _wants_midair_hold(low)

    if "inspect" in low or low.startswith("look"):
        ref_xyz = fg_objs[0]["xyz"] if fg_objs else (obbs[0]["xyz"] if obbs else [0.22, 0.0, 0.08])
        return {"task": task, "steps": [{"op": "inspect", "xyz": ref_xyz}]}

    if _wants_pick_tray(low, cols, bool(bins), bool(cubes)):
        b = bins[0]
        rim = b.get("rim") or b.get("rim_xyz") or [b["xyz"][0], b["xyz"][1] - 0.050, 0.020]
        ry = float(b.get("ry", b.get("rim_yaw", 1.571)))
        steps = [{"op": "pick", "target": "bin", "xyz": rim, "yaw": ry, "parallax": False, "wrap_mod90": False}]
        if hold_air:
            steps.append({"op": "move", "xyz": [rim[0], rim[1], 0.165], "yaw": ry, "jaw_val": 6.0, "wrap_mod90": False})
        elif any(w in low for w in ("place", "move to", "left", "right", "center")):
            dst_y = -0.06 if "right" in low else (0.0 if "center" in low else b["xyz"][1] - 0.08)
            steps.append({"op": "place", "target": "table", "xyz": [b["xyz"][0], dst_y, 0.025], "yaw": ry})
        return {"task": task, "steps": steps}

    is_stack = task == "so101_stack_cubes" or "stack" in low or "on top of" in low or "onto" in low
    is_sort = task == "so101_sort_two" or "sort" in low
    is_sweep = task == "so101_push_sweep" or "sweep" in low or ("push" in low and ("yellow" in cubes or not cubes))
    cube_cols = [c for c in cols if c != "green"]

    if is_stack and len(cubes) >= 2:
        top_c = cube_cols[0] if (len(cube_cols) >= 2 and cube_cols[0] in cubes and cube_cols[1] in cubes) else (
            "blue" if (cube_cols == ["blue"] and "blue" in cubes and "red" in cubes) else ("red" if "red" in cubes else next(iter(cubes)))
        )
        base_c = cube_cols[1] if (len(cube_cols) >= 2 and cube_cols[1] in cubes and cube_cols[1] != top_c) else next(
            (c for c in ("blue", "red", "yellow", "orange", "purple") if c in cubes and c != top_c), top_c
        )
        top_o, base_o = cubes[top_c], cubes[base_c]
        steps = [
            {"op": "pick", "target": top_c, "xyz": top_o["xyz"], "yaw": top_o["y"], "parallax": True},
            {"op": "place", "target": base_c, "xyz": [base_o["xyz"][0], base_o["xyz"][1], 0.052], "yaw": base_o["y"],
             "stack_align": True, "align_target": base_c},
        ]
    elif is_stack and len(fg_objs) >= 2 and not cube_cols:
        top_o, base_o = fg_objs[0], fg_objs[1]
        steps = [
            {"op": "pick", "target": top_o["c"], "xyz": top_o["xyz"], "yaw": top_o["y"], "parallax": True},
            {"op": "place", "target": base_o["c"], "xyz": [base_o["xyz"][0], base_o["xyz"][1], 0.052], "yaw": base_o["y"],
             "stack_align": True, "align_target": base_o["c"]},
        ]
    elif is_sort and "red" in cubes and "blue" in cubes:
        r, b = cubes["red"], cubes["blue"]
        zr, zb = zones.get("red"), zones.get("blue")
        zr_xyz = [zr["xyz"][0], zr["xyz"][1], 0.020] if zr else [0.22, 0.125, 0.020]
        zb_xyz = [zb["xyz"][0], zb["xyz"][1], 0.020] if zb else [0.22, -0.125, 0.020]
        if "gap" in r or "gap" in b:
            d = np.array(r["xyz"][:2]) - np.array(b["xyz"][:2])
            if np.linalg.norm(d) < 1e-4:
                d = np.array([0.0, 1.0])
            steps.append({"op": "singulate", "target": "red", "xyz": r["xyz"], "dir_xy": (d / np.linalg.norm(d)).tolist(), "refresh": True})
        steps.extend([
            {"op": "pick", "target": "red", "xyz": r["xyz"], "yaw": r["y"], "parallax": True},
            {"op": "place", "target": "zone_red", "xyz": zr_xyz, "yaw": 0.0, "world_frame": zr is None},
            {"op": "pick", "target": "blue", "xyz": b["xyz"], "yaw": b["y"], "parallax": True},
            {"op": "place", "target": "zone_blue", "xyz": zb_xyz, "yaw": 0.0, "world_frame": zb is None},
        ])
    elif is_sweep and ((cube_cols[0] if cube_cols and cube_cols[0] in cubes else "yellow") in cubes or (fg_objs and not cube_cols)):
        sc = cube_cols[0] if (cube_cols and cube_cols[0] in cubes) else ("yellow" if "yellow" in cubes else fg_objs[0]["c"])
        y = cubes[sc] if sc in cubes else fg_objs[0]
        zy = zones.get("green") or (bins[0] if bins else {"xyz": [0.24, 0.12, 0.018]})
        steps = [{"op": "sweep", "target": sc, "xyz": y["xyz"], "goal_xyz": zy["xyz"], "yaw": 0.0}]
    elif cubes and (bins or hold_air):
        if cube_cols and cube_cols[0] not in cubes:
            return {"task": task, "steps": []}
        pick_c = cube_cols[0] if (cube_cols and cube_cols[0] in cubes) else ("red" if "red" in cubes else next(iter(cubes)))
        c = cubes[pick_c]
        steps = [{"op": "pick", "target": pick_c, "xyz": c["xyz"], "yaw": c["y"], "parallax": True}]
        if hold_air:
            steps.append({"op": "move", "xyz": [c["xyz"][0], c["xyz"][1], 0.165], "yaw": c["y"], "jaw_val": 6.0})
        elif bins:
            b = bins[0]
            steps.append({"op": "place", "target": "bin", "xyz": [b["xyz"][0], b["xyz"][1], 0.036], "yaw": 0.0})
    elif fg_objs:
        if cols and not (cols == ["green"] and bins and any(w in low for w in ("into", "in the", "inside", "to the"))):
            matched_c = next((o for o in fg_objs if o["c"] == cols[0]), None)
            if matched_c is None:
                return {"task": task, "steps": []}
            pick_o = matched_c
        else:
            pick_o = fg_objs[0]
        w90 = bool(pick_o.get("w90", pick_o.get("k") == "cube"))
        steps = [{"op": "pick", "target": pick_o["c"], "xyz": pick_o["xyz"], "yaw": pick_o["y"], "parallax": True, "wrap_mod90": w90}]
        if hold_air:
            steps.append({"op": "move", "xyz": [pick_o["xyz"][0], pick_o["xyz"][1], 0.165], "yaw": pick_o["y"], "jaw_val": 6.0, "wrap_mod90": w90})
        elif bins or any(w in low for w in ("bin", "tray", "box", "place", "into", "drop")):
            dst = bins[0]["xyz"] if bins else [0.22, 0.12, 0.052]
            steps.append({"op": "place", "target": "bin" if bins else "goal", "xyz": [dst[0], dst[1], max(0.052, float(dst[2]))], "yaw": 0.0})
    elif any(w in low for w in ("pick", "grasp", "grab", "reach", "move")) and not cols:
        steps = [{"op": "inspect", "xyz": [0.22, 0.0, 0.08]}]
    return {"task": task, "steps": steps}

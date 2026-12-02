"""AST-sandboxed Turn-0 Python `robo.*` policy runtime with op-budget & Turn-1 escalation."""
from __future__ import annotations

import ast
import copy
import math
from typing import Any

import numpy as np

from jetrua.spine import Spine

_FORBIDDEN_NODES = (
    ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Lambda, ast.Delete, ast.NamedExpr,
    ast.AsyncFunctionDef, ast.Await, ast.Yield, ast.YieldFrom, ast.With, ast.AsyncWith, ast.ClassDef,
)
_FORBIDDEN_NAMES = frozenset({
    "eval", "exec", "compile", "open", "__import__", "getattr", "setattr", "delattr",
    "globals", "locals", "vars", "dir", "input", "breakpoint", "type",
    "_tick", "_guard_iter", "_safe_add", "_safe_mod", "_safe_pow", "_safe_mul", "_safe_lshift", "_safe_fstr",
})
_FORBIDDEN_ATTRS = frozenset({
    "replace", "join", "format", "format_map", "zfill", "ljust", "rjust", "center",
    "expandtabs", "encode", "decode", "extend", "fromkeys", "mro", "tb_frame", "gi_frame",
})
_ALLOWED_ROBO_ATTRS = frozenset({
    "obbs", "find", "pose", "grasp", "open_jaw", "pick", "place", "push", "sweep", "pull", "track", "skill", "state", "log", "escalate",
})


class RoboEscalate(RuntimeError):
    """Raised by `robo.escalate(reason)` to trigger lazy Turn-1 VLM replanning."""


def _safe_add(a: Any, b: Any) -> Any:
    if isinstance(a, (list, tuple, str, bytes)) and isinstance(b, (list, tuple, str, bytes)):
        if len(a) + len(b) > 512:
            raise ValueError("seq_len_exceeded")
    res = a + b
    if isinstance(res, int) and res.bit_length() > 128:
        raise ValueError("int_magnitude_exceeded")
    return res


def _safe_pow(a: Any, b: Any) -> Any:
    if isinstance(b, (int, float)):
        if not isinstance(a, (int, float)) or abs(a) > 2:
            if abs(b) > 16:
                raise ValueError("pow_exponent_exceeded")
        elif abs(a) >= 2 and abs(b) > 128:
            raise ValueError("pow_exponent_exceeded")
    res = a ** b
    if isinstance(res, int) and res.bit_length() > 128:
        raise ValueError("pow_magnitude_exceeded")
    return res


def _safe_mul(a: Any, b: Any) -> Any:
    if isinstance(a, (list, tuple, str, bytes)) and isinstance(b, int):
        if len(a) * max(0, b) > 256:
            raise ValueError("seq_repeat_exceeded")
    elif isinstance(b, (list, tuple, str, bytes)) and isinstance(a, int):
        if len(b) * max(0, a) > 256:
            raise ValueError("seq_repeat_exceeded")
    res = a * b
    if isinstance(res, int) and res.bit_length() > 128:
        raise ValueError("int_magnitude_exceeded")
    return res


def _safe_lshift(a: Any, b: Any) -> Any:
    if isinstance(b, int) and (b < 0 or b > 32):
        raise ValueError("lshift_exceeded")
    return a << b


def _safe_mod(a: Any, b: Any) -> Any:
    if isinstance(a, (str, bytes)):
        raise ValueError("str_mod_forbidden")
    return a % b


def _safe_fstr(*parts: Any) -> str:
    out: list[str] = []
    tot = 0
    for p in parts:
        s = _safe_str(p)
        tot += len(s)
        if tot > 512:
            raise ValueError("seq_len_exceeded")
        out.append(s)
    return "".join(out)


def _safe_str(x: Any = "", _depth: int = 0) -> str:
    if _depth > 2:
        raise ValueError("seq_len_exceeded")
    if isinstance(x, (list, tuple, set)):
        if len(x) > 32:
            raise ValueError("seq_len_exceeded")
        inner = ", ".join(_safe_str(v, _depth + 1) for v in x)
        s = f"[{inner}]" if isinstance(x, list) else f"({inner})"
    elif isinstance(x, dict):
        if len(x) > 32:
            raise ValueError("seq_len_exceeded")
        inner = ", ".join(f"{_safe_str(k, _depth + 1)}: {_safe_str(v, _depth + 1)}" for k, v in x.items())
        s = "{" + inner + "}"
    else:
        s = str(x)
    if len(s) > 512:
        raise ValueError("seq_len_exceeded")
    return s


def _safe_sum(it: Any, start: Any = 0) -> Any:
    if not isinstance(start, (int, float)):
        raise ValueError("sum_non_numeric")
    acc = start
    cnt = 0
    for v in it:
        cnt += 1
        if cnt > 512 or not isinstance(v, (int, float)):
            raise ValueError("sum_exceeded")
        acc = acc + v
    return acc


def _safe_seq(cls: Any, *args: Any) -> Any:
    out = cls(*args)
    if len(out) > 512:
        raise ValueError("seq_len_exceeded")
    return out


def validate_policy_ast(code: str) -> ast.Module:
    """Parse and statically verify policy code against dangerous AST nodes, dunders, attribute writes, and bombs."""
    if len(code) > 8192:
        raise ValueError("policy_code_too_long")
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_NODES):
            raise ValueError(f"forbidden_ast:{type(node).__name__}")
        if isinstance(node, ast.Attribute):
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                raise ValueError(f"forbidden_attr_write:{node.attr}")
            if node.attr.startswith("_") or node.attr in _FORBIDDEN_ATTRS:
                raise ValueError(f"forbidden_attr:{node.attr}")
            if isinstance(node.value, ast.Name) and node.value.id == "robo" and node.attr not in _ALLOWED_ROBO_ATTRS:
                raise ValueError(f"forbidden_robo_attr:{node.attr}")
        if isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_NAMES or node.id.startswith("__"):
                raise ValueError(f"forbidden_name:{node.id}")
            if isinstance(node.ctx, (ast.Store, ast.Del)) and node.id in ("robo", "math", "np_pi"):
                raise ValueError(f"forbidden_rebind:{node.id}")
        if isinstance(node, ast.AugAssign) and not isinstance(node.target, ast.Name):
            raise ValueError("forbidden_augassign_target")
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)) and abs(node.right.value) > 16:
                raise ValueError("forbidden_pow_constant")
            if isinstance(node.op, ast.LShift) and isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) and node.right.value > 32:
                raise ValueError("forbidden_lshift_constant")
            if isinstance(node.op, ast.Mult):
                for seq_n, cnt_n in ((node.left, node.right), (node.right, node.left)):
                    if isinstance(cnt_n, ast.Constant) and isinstance(cnt_n.value, int) and cnt_n.value > 256 and isinstance(seq_n, (ast.List, ast.Tuple, ast.Constant)):
                        if not isinstance(seq_n, ast.Constant) or isinstance(seq_n.value, (str, bytes)):
                            raise ValueError("forbidden_seq_repeat")
    return tree


class _LoopGuard(ast.NodeTransformer):
    def _wrap(self, node: Any) -> Any:
        self.generic_visit(node)
        tick = ast.Expr(value=ast.Call(func=ast.Name(id="_tick", ctx=ast.Load()), args=[], keywords=[]))
        node.body = [tick, *node.body]
        return node

    visit_While = visit_For = visit_FunctionDef = _wrap

    def visit_comprehension(self, node: ast.comprehension) -> ast.comprehension:
        self.generic_visit(node)
        node.iter = ast.Call(func=ast.Name(id="_guard_iter", ctx=ast.Load()), args=[node.iter], keywords=[])
        return node

    def visit_JoinedStr(self, node: ast.JoinedStr) -> ast.AST:
        self.generic_visit(node)
        parts = [v.value if isinstance(v, ast.FormattedValue) else v for v in node.values]
        return ast.Call(func=ast.Name(id="_safe_fstr", ctx=ast.Load()), args=parts, keywords=[])

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.target, ast.Name) and isinstance(node.op, (ast.Add, ast.Mod, ast.Mult, ast.Pow, ast.LShift)):
            fn = (
                "_safe_add" if isinstance(node.op, ast.Add)
                else "_safe_mod" if isinstance(node.op, ast.Mod)
                else "_safe_mul" if isinstance(node.op, ast.Mult)
                else "_safe_pow" if isinstance(node.op, ast.Pow)
                else "_safe_lshift"
            )
            call = ast.Call(func=ast.Name(id=fn, ctx=ast.Load()), args=[ast.Name(id=node.target.id, ctx=ast.Load()), node.value], keywords=[])
            return ast.Assign(targets=[ast.Name(id=node.target.id, ctx=ast.Store())], value=call)
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.Add):
            return ast.Call(func=ast.Name(id="_safe_add", ctx=ast.Load()), args=[node.left, node.right], keywords=[])
        if isinstance(node.op, ast.Mod):
            return ast.Call(func=ast.Name(id="_safe_mod", ctx=ast.Load()), args=[node.left, node.right], keywords=[])
        if isinstance(node.op, ast.Pow):
            return ast.Call(func=ast.Name(id="_safe_pow", ctx=ast.Load()), args=[node.left, node.right], keywords=[])
        if isinstance(node.op, ast.Mult):
            return ast.Call(func=ast.Name(id="_safe_mul", ctx=ast.Load()), args=[node.left, node.right], keywords=[])
        if isinstance(node.op, ast.LShift):
            return ast.Call(func=ast.Name(id="_safe_lshift", ctx=ast.Load()), args=[node.left, node.right], keywords=[])
        return node


class RoboProxy:
    """Workspace-clamped, op-budgeted robot proxy exposed as `robo` inside Turn-0 Python policies."""

    __slots__ = ("_spine", "_eyes", "_priors", "_ws_lo", "_ws_hi", "_max_ops", "_ops", "_logs", "_last_obb", "_init_obbs", "_ep_cam_delta", "_held_color", "_place_retries")

    def __init__(
        self, spine: Any, eyes: Any = None, priors: dict[str, Any] | None = None,
        workspace_bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
        max_ops: int = 64, init_obbs: list[dict[str, Any]] | None = None,
    ) -> None:
        self._spine, self._eyes, self._priors = spine, eyes, priors or {}
        self._ws_lo, self._ws_hi = workspace_bounds or ((0.08, -0.22, 0.008), (0.36, 0.22, 0.22))
        self._max_ops, self._ops, self._logs = int(max_ops), 0, []
        self._last_obb: dict[str, Any] | None = None
        self._init_obbs: list[dict[str, Any]] = list(init_obbs or [])
        self._ep_cam_delta: list[float] = [0.0, 0.0]
        self._held_color: str | None = None
        self._place_retries: int = 0

    def _tick(self) -> None:
        self._ops += 1
        if self._ops > self._max_ops:
            raise RuntimeError("max_ops_exceeded")

    def _guard_iter(self, iterable: Any) -> list[Any]:
        out: list[Any] = []
        for item in iterable:
            self._tick()
            out.append(item)
        return out

    def _clamp(self, xyz: Any) -> np.ndarray:
        arr = np.asarray(xyz, dtype=np.float64)
        if arr.shape != (3,):
            raise ValueError(f"expected_3d_xyz:{arr.shape}")
        return np.clip(arr, self._ws_lo, self._ws_hi)

    def _find_obb(self, hint: str | None = None) -> dict[str, Any] | None:
        if self._eyes is None:
            return None
        obbs = self._eyes.extract_top_obbs(self._spine.env.observe()["top_rgb"])
        if hint is None:
            return max((o for o in obbs if o.get("kind") in ("object", "cube")), key=lambda o: float(o.get("area", 0)), default=None)
        h = str(hint).lower().strip()
        if h in ("bin", "tray", "green_tray", "green_bin"):
            return next((o for o in obbs if o.get("kind") == "bin"), None)
        if h.startswith("zone_"):
            zc = h.removeprefix("zone_")
            return next((o for o in obbs if o.get("kind") == "zone" and str(o.get("color", "")).lower() == zc), None)
        fg = [o for o in obbs if o.get("kind") in ("cube", "object")]
        by_id = next((o for o in obbs if str(o.get("id", "")) == h), None)
        if by_id is not None:
            return by_id
        for pool in (fg, obbs):
            hit = max((o for o in pool if str(o.get("color", "")).lower() == h or str(o.get("kind", "")).lower() == h), key=lambda o: float(o.get("area", 0)), default=None)
            if hit is not None:
                return hit
        return None

    def _apply_cam_delta(self, obb: dict[str, Any]) -> dict[str, Any]:
        dx, dy = float(self._ep_cam_delta[0]), float(self._ep_cam_delta[1])
        if abs(dx) <= 1e-5 and abs(dy) <= 1e-5:
            return obb
        out = dict(obb)
        xyz = obb.get("xyz")
        if isinstance(xyz, (list, tuple)) and len(xyz) == 3:
            out["_raw_xy"] = [float(xyz[0]), float(xyz[1])]
            out["xyz"] = [round(float(xyz[0]) + dx, 4), round(float(xyz[1]) + dy, 4), float(xyz[2])]
        rim = obb.get("rim_xyz")
        if isinstance(rim, (list, tuple)) and len(rim) == 3:
            out["rim_xyz"] = [round(float(rim[0]) + dx, 4), round(float(rim[1]) + dy, 4), float(rim[2])]
        out["_cal"] = True
        return out

    def _resolve_target(self, target_or_xyz: Any, for_pick: bool) -> tuple[np.ndarray, float, str | None, bool, bool]:
        dx, dy = float(self._ep_cam_delta[0]), float(self._ep_cam_delta[1])
        has_cal = abs(dx) > 1e-5 or abs(dy) > 1e-5
        if isinstance(target_or_xyz, str):
            obb = self._find_obb(target_or_xyz)
            if obb is None:
                raise ValueError(f"target_not_found:{target_or_xyz}")
            return self._resolve_target(obb, for_pick=for_pick)
        if isinstance(target_or_xyz, dict):
            kind = str(target_or_xyz.get("kind") or target_or_xyz.get("k") or "")
            hint = "bin" if kind == "bin" else (target_or_xyz.get("color") or target_or_xyz.get("c"))
            already_cal = bool(target_or_xyz.get("_cal"))
            if for_pick and hint == "bin":
                raw = list(target_or_xyz.get("rim_xyz") or target_or_xyz.get("rim") or [target_or_xyz["xyz"][0], target_or_xyz["xyz"][1] - 0.050, 0.020])
                if has_cal and not already_cal:
                    raw = [float(raw[0]) + dx, float(raw[1]) + dy, float(raw[2])]
                yaw = float(target_or_xyz.get("rim_yaw", target_or_xyz.get("ry", 1.571)))
                return self._clamp(raw), yaw, "bin", True, False
            yaw = float(target_or_xyz.get("yaw", target_or_xyz.get("y", 0.0)))
            w90 = bool(target_or_xyz.get("wrap_mod90", target_or_xyz.get("w90", kind == "cube")))
            raw_xyz = list(target_or_xyz["xyz"])
            if has_cal and not already_cal and not (for_pick and isinstance(hint, str) and hint in ("red", "orange", "yellow", "blue", "purple")):
                raw_xyz = [float(raw_xyz[0]) + dx, float(raw_xyz[1]) + dy, float(raw_xyz[2])]
            return self._clamp(raw_xyz), yaw, (str(hint) if hint else None), (hint == "bin"), w90
        return self._clamp(target_or_xyz), 0.0, None, False, True

    def obbs(self) -> list[dict[str, Any]]:
        self._tick()
        if self._eyes is None:
            return []
        return [self._apply_cam_delta(o) for o in self._eyes.extract_top_obbs(self._spine.env.observe()["top_rgb"])]

    def find(self, hint: str | None = None) -> dict[str, Any] | None:
        self._tick()
        obb = self._find_obb(hint)
        self._last_obb = obb
        if obb is not None and hasattr(self._spine, "set_obstacle_obbs"):
            if str(obb.get("kind") or "") == "bin":
                self._spine.set_obstacle_obbs(None)
            elif self._init_obbs:
                self._spine.set_obstacle_obbs(self._init_obbs, active_target=str(obb.get("color") or hint or ""))
        return self._apply_cam_delta(obb) if obb is not None else None

    def pose(
        self, xyz: Any, yaw: float = 0.0, pitch_deg: float | None = None, jaw: float | None = None,
        speed: float | None = None, wrap_mod90: bool = False, allow_rim: bool = False,
    ) -> dict[str, Any]:
        self._tick()
        p = self._clamp(xyz)
        if allow_rim and hasattr(self._spine, "set_obstacle_obbs"):
            self._spine.set_obstacle_obbs(None)
        rec = self._spine.move_pose(p, yaw=float(yaw), pitch_deg=pitch_deg, jaw=jaw, speed=speed, wrap_mod90=bool(wrap_mod90))
        self.log(f"pose {np.round(p, 3).tolist()} ok={rec['ok']} col={rec['collision']} err={rec['ik_err_mm']}mm")
        return rec

    def grasp(self, thin_rim: bool = False) -> dict[str, Any]:
        self._tick()
        _, stalled = self._spine.grasp_until_stall(thin_rim=bool(thin_rim)) if "thin_rim" in getattr(self._spine.grasp_until_stall, "__code__", ()).co_varnames else self._spine.grasp_until_stall()
        stall_req = (0.0004 if self._spine.cfg.is_linear_jaw else 0.08) if thin_rim else self._spine.cfg.stall_delta
        held = bool(stalled > self._spine.cfg.jaw_min + stall_req)
        fk_pos = self._spine.current_tcp_xyz() if hasattr(self._spine, "current_tcp_xyz") else self._spine.fk_tcp(self._spine.d_real.qpos[self._spine.qadr])[0]
        raw_xy = [float(fk_pos[0]), float(fk_pos[1])]
        if self._last_obb is not None and isinstance(self._last_obb.get("xyz"), list):
            is_b = str(self._last_obb.get("kind") or "") == "bin"
            ref_pt = (self._last_obb.get("rim_xyz") or fk_pos) if is_b else self._last_obb["xyz"]
            obb_xy = np.asarray(ref_pt[:2], dtype=np.float64)
            if float(np.linalg.norm(np.asarray(fk_pos[:2]) - obb_xy)) < 0.085:
                raw_xy = [float(obb_xy[0]), float(obb_xy[1])]
                if held and not is_b:
                    self._ep_cam_delta = [round(float(fk_pos[0] - obb_xy[0]), 5), round(float(fk_pos[1] - obb_xy[1]), 5)]
        self._spine.grasp_history.append({
            "held": held, "stalled": float(stalled), "triangulated": False,
            "raw_xy": raw_xy, "fk_xy": [float(fk_pos[0]), float(fk_pos[1])], "tcp_z": float(fk_pos[2]),
        })
        rec = {"held": held, "jaw_deg": round(float(stalled), 2)}
        self.log(f"grasp held={held} jaw={rec['jaw_deg']}")
        return rec

    def open_jaw(self, deg: float | None = None) -> dict[str, Any]:
        self._tick()
        if hasattr(self._spine, "open_jaw_to"):
            return self._spine.open_jaw_to(deg)
        q_arm = self._spine.d_real.qpos[self._spine.qadr[: self._spine.n_arm]].copy()
        return self._spine.move_to_joints(q_arm, self._spine.cfg.jaw_max if deg is None else float(deg))

    def pick(self, target_or_xyz: Any, yaw: float = 0.0, pitch_deg: float | None = None, parallax: bool = True, wrap_mod90: bool | None = None, pursuit: bool = False) -> dict[str, Any]:
        self._tick()
        xyz, obb_yaw, hint, is_bin, obb_w90 = self._resolve_target(target_or_xyz, for_pick=True)
        raw_xy = np.asarray(target_or_xyz["_raw_xy"], dtype=np.float64) if (isinstance(target_or_xyz, dict) and "_raw_xy" in target_or_xyz) else xyz[:2].copy()
        use_yaw = obb_yaw if (isinstance(target_or_xyz, (dict, str)) and yaw == 0.0) else float(yaw)
        use_parallax = False if is_bin else bool(parallax)
        use_wrap = False if is_bin else (obb_w90 if wrap_mod90 is None else bool(wrap_mod90))
        pitch = None if pitch_deg is None else float(np.deg2rad(float(pitch_deg)))
        if is_bin:
            self._spine.set_obstacle_obbs(None)
        elif hasattr(self._spine, "set_obstacle_obbs") and self._init_obbs:
            self._spine.set_obstacle_obbs(self._init_obbs, active_target=str(hint or ""))
        pick_kw: dict[str, Any] = {
            "eyes": self._eyes, "target_hint": hint, "parallax": use_parallax,
            "parallax_mode": str(self._priors.get("parallax_mode", "two_stop")), "pitch": pitch, "wrap_mod90": use_wrap,
        }
        if "pursuit" in getattr(self._spine.pick, "__code__", ()).co_varnames:
            pick_kw["pursuit"] = bool(pursuit)
        held, ref_xyz = self._spine.pick(xyz, use_yaw, **pick_kw)
        self._held_color = hint if (held and isinstance(hint, str) and hint in ("red", "orange", "yellow", "blue", "purple")) else None
        if held and not is_bin and float(np.linalg.norm(np.asarray(ref_xyz[:2]) - raw_xy)) < 0.085:
            self._ep_cam_delta = [round(float(ref_xyz[0] - raw_xy[0]), 5), round(float(ref_xyz[1] - raw_xy[1]), 5)]
        res = {"ok": bool(held), "held": bool(held), "xyz": [round(float(v), 4) for v in ref_xyz], "jaw_deg": round(float(self._spine.jaw_value()), 2)}
        self.log(f"pick {hint or 'xyz'} held={res['held']}")
        return res

    def _verify_placed_xy(self, expected_xy: np.ndarray, color: str) -> float | None:
        if self._eyes is None or not hasattr(self._spine.env, "observe"):
            return None
        obs_after = self._spine.env.observe()
        top_rgb = obs_after.get("top_rgb") if isinstance(obs_after, dict) else None
        if not isinstance(top_rgb, np.ndarray) or not np.any(top_rgb > 0):
            return None
        obbs_after = self._eyes.extract_top_obbs(top_rgb)
        hit = next((o for o in obbs_after if o.get("kind") in ("cube", "object") and str(o.get("color")) == color and isinstance(o.get("xyz"), list)), None)
        if hit is None:
            return None
        dx, dy = float(self._ep_cam_delta[0]), float(self._ep_cam_delta[1])
        hit_xy = np.array([float(hit["xyz"][0]) + dx, float(hit["xyz"][1]) + dy], dtype=np.float64)
        return float(np.linalg.norm(hit_xy - expected_xy))

    def place(self, target_or_xyz: Any, yaw: float = 0.0, pitch_deg: float | None = None, stack_align: bool = False) -> dict[str, Any]:
        self._tick()
        placed_color, self._held_color = self._held_color, None
        xyz, obb_yaw, hint, is_bin, _ = self._resolve_target(target_or_xyz, for_pick=False)
        if is_bin or hint == "bin":
            xyz[2] = max(float(xyz[2]), 0.036)
        if stack_align:
            xyz[2] = max(float(xyz[2]), 0.052)
        if hasattr(self._spine, "set_obstacle_obbs") and self._init_obbs:
            self._spine.set_obstacle_obbs(self._init_obbs, active_target=None)
        use_yaw = obb_yaw if (isinstance(target_or_xyz, (dict, str)) and yaw == 0.0) else float(yaw)
        pitch = None if pitch_deg is None else float(np.deg2rad(float(pitch_deg)))
        self._spine.place(xyz, use_yaw, eyes=self._eyes, stack_align=bool(stack_align), target_hint=(hint or "blue"), pitch=pitch)
        rec = dict(self._spine.last_receipt)
        if rec.get("ok", True) and not (is_bin or hint == "bin") and placed_color is not None:
            tol = 0.036 if stack_align else 0.048
            err_xy = self._verify_placed_xy(xyz[:2], placed_color)
            if err_xy is not None and err_xy > tol:
                if self._place_retries < 1:
                    self._place_retries += 1
                    re_pick = self.pick(placed_color, parallax=False)
                    if re_pick.get("held"):
                        xyz2, yaw2, hint2, _, _ = self._resolve_target(target_or_xyz, for_pick=False)
                        if stack_align:
                            xyz2[2] = max(float(xyz2[2]), 0.052)
                        self._spine.place(xyz2, yaw2 if yaw == 0.0 else float(yaw), eyes=self._eyes, stack_align=bool(stack_align), target_hint=(hint2 or hint or "blue"), pitch=pitch)
                        rec = dict(self._spine.last_receipt)
                        err_xy = self._verify_placed_xy(xyz2[:2], placed_color)
                if err_xy is not None and err_xy > tol:
                    rec = {**rec, "ok": False, "placed_err_m": round(err_xy, 4), "collision": "place_missed_target"}
                    self._spine.last_receipt = dict(rec)
        self.log(f"place {hint or 'xyz'} ok={rec.get('ok', True)}")
        return rec

    def push(self, start_xyz: Any, goal_xyz: Any, yaw: float = 0.0) -> dict[str, Any]:
        self._tick()
        s_pos, _, s_hint, _, _ = self._resolve_target(start_xyz, for_pick=False)
        g_pos, _, _, _, _ = self._resolve_target(goal_xyz, for_pick=False)
        if s_hint is None and self._init_obbs:
            dx, dy = float(self._ep_cam_delta[0]), float(self._ep_cam_delta[1])
            best = min(
                (o for o in self._init_obbs if o.get("kind") in ("cube", "object") and isinstance(o.get("xyz"), list)),
                key=lambda o: float(np.hypot(s_pos[0] - (float(o["xyz"][0]) + dx), s_pos[1] - (float(o["xyz"][1]) + dy))),
                default=None,
            )
            if best is not None and float(np.hypot(s_pos[0] - (float(best["xyz"][0]) + dx), s_pos[1] - (float(best["xyz"][1]) + dy))) < 0.04:
                s_hint = str(best.get("color") or "") or None
        if self._eyes is not None and hasattr(self._spine, "sweep"):
            has_delta = any(abs(v) > 1e-5 for v in self._ep_cam_delta)
            self._spine.sweep(s_pos, g_pos, eyes=self._eyes, target_hint=(s_hint or "yellow"), shift_goal=not has_delta)
        else:
            self._spine.push(s_pos, g_pos, yaw=float(yaw))
        rec = dict(self._spine.last_receipt) if self._spine.last_receipt else {"ok": True}
        self.log(f"push {s_hint or 'xyz'} ok={rec.get('ok', True)}")
        return rec

    def sweep(self, start_xyz: Any, goal_xyz: Any, yaw: float = 0.0) -> dict[str, Any]:
        return self.push(start_xyz, goal_xyz, yaw=yaw)

    def pull(self, start_xyz: Any, goal_xyz: Any, yaw: float = 0.0, pitch_deg: float | None = None) -> dict[str, Any]:
        self._tick()
        pitch = None if pitch_deg is None else float(np.deg2rad(float(pitch_deg)))
        held = self._spine.pull(self._clamp(start_xyz), self._clamp(goal_xyz), yaw=float(yaw), pitch=pitch)
        return {"ok": bool(held), "held": bool(held), **self._spine.last_receipt}

    def track(self, target: str, steps: int = 36, z: float = 0.085) -> dict[str, Any]:
        self._tick()
        if not hasattr(self._spine, "track_target"):
            raise RuntimeError("track_unsupported")
        rec = self._spine.track_target(str(target), self._eyes, steps=int(steps), z_hover=float(z))
        self.log(f"track {target} ok={rec.get('ok')} steps={rec.get('steps')}")
        return rec

    def skill(self, name: str, steps: int = 150) -> dict[str, Any]:
        self._tick()
        if not hasattr(self._spine, "run_skill"):
            raise RuntimeError("skill_unsupported")
        rec = self._spine.run_skill(str(name), max_steps=int(steps))
        self.log(f"skill {name} ok={rec.get('ok')} col={rec.get('collision')} steps={rec.get('steps')}")
        return rec

    def state(self) -> dict[str, Any]:
        self._tick()
        tcp = self._spine.current_tcp_xyz() if hasattr(self._spine, "current_tcp_xyz") else self._spine.fk_tcp(self._spine.d_real.qpos[self._spine.qadr])[0]
        jv = float(self._spine.jaw_value())
        held = bool(self._spine.is_holding()) if hasattr(self._spine, "is_holding") else False
        return {"tcp_xyz": [round(float(v), 4) for v in tcp], "jaw_deg": round(jv, 2), "held": held}

    def log(self, msg: Any) -> None:
        if len(self._logs) < 16:
            self._logs.append(_safe_str(msg)[:200])

    def escalate(self, reason: str = "unsure") -> None:
        self._tick()
        self.log(f"escalate:{reason}")
        raise RoboEscalate(reason)


def execute_policy_code(
    code: str, spine: Any, eyes: Any = None, priors: dict[str, Any] | None = None,
    workspace_bounds: Any = None, max_ops: int = 64, init_obbs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compile and run an AST-validated Turn-0 Python policy against `RoboProxy`."""
    tree = ast.fix_missing_locations(_LoopGuard().visit(copy.deepcopy(validate_policy_ast(code))))
    compiled = compile(tree, "<robo_policy>", "exec")
    proxy = RoboProxy(spine, eyes=eyes, priors=priors, workspace_bounds=workspace_bounds, max_ops=max_ops, init_obbs=init_obbs)
    spine.grasp_history.clear()
    safe_builtins = {
        "abs": abs, "min": min, "max": max, "round": round, "len": len, "int": int, "float": float,
        "str": _safe_str, "bool": bool, "list": (lambda *a: _safe_seq(list, *a)),
        "dict": (lambda *a: _safe_seq(dict, *a)), "tuple": (lambda *a: _safe_seq(tuple, *a)),
        "enumerate": enumerate, "zip": zip, "range": (lambda *a: range(*a)[:32]), "sorted": sorted,
        "any": any, "all": all, "sum": _safe_sum, "True": True, "False": False, "None": None, "print": proxy.log,
    }
    ns: dict[str, Any] = {
        "robo": proxy, "math": math, "np_pi": math.pi,
        "_tick": proxy._tick, "_guard_iter": proxy._guard_iter,
        "_safe_add": _safe_add, "_safe_mod": _safe_mod, "_safe_pow": _safe_pow, "_safe_mul": _safe_mul, "_safe_lshift": _safe_lshift, "_safe_fstr": _safe_fstr,
        "__builtins__": safe_builtins,
    }
    escalated, reason = False, ""
    try:
        exec(compiled, ns, ns)
    except RoboEscalate as exc:
        escalated, reason = True, str(exc)
    except Exception as exc:
        escalated, reason = True, f"{type(exc).__name__}: {exc}"
    return {
        "misses": (1 if escalated else 0),
        "escalated": escalated,
        "escalate_reason": reason,
        "logs": list(proxy._logs),
        "grasp_history": list(spine.grasp_history),
        "ep_cam_delta": list(proxy._ep_cam_delta),
    }

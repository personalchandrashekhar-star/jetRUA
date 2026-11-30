"""AST-sandboxed Turn-0 Python `robo.*` policy runtime with op-budget & Turn-1 escalation."""
from __future__ import annotations

import ast
import copy
import math
from typing import Any

import numpy as np

from reflex.spine import Spine

_FORBIDDEN_NODES = (
    ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Lambda,
    ast.AsyncFunctionDef, ast.Await, ast.Yield, ast.YieldFrom, ast.With, ast.AsyncWith, ast.ClassDef,
)
_FORBIDDEN_NAMES = frozenset({
    "eval", "exec", "compile", "open", "__import__", "getattr", "setattr", "delattr",
    "globals", "locals", "vars", "dir", "input", "breakpoint", "type", "_tick",
})


class RoboEscalate(RuntimeError):
    """Raised by `robo.escalate(reason)` to trigger lazy Turn-1 VLM replanning."""


def validate_policy_ast(code: str) -> ast.Module:
    """Parse and statically verify policy code against dangerous AST nodes, dunders, and builtins."""
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_NODES):
            raise ValueError(f"forbidden_ast:{type(node).__name__}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError(f"forbidden_attr:{node.attr}")
        if isinstance(node, ast.Name) and (node.id in _FORBIDDEN_NAMES or node.id.startswith("__")):
            raise ValueError(f"forbidden_name:{node.id}")
    return tree


class _LoopGuard(ast.NodeTransformer):
    def _wrap(self, node: Any) -> Any:
        self.generic_visit(node)
        tick = ast.Expr(value=ast.Call(func=ast.Name(id="_tick", ctx=ast.Load()), args=[], keywords=[]))
        node.body = [tick, *node.body]
        return node

    visit_While = visit_For = visit_FunctionDef = _wrap


class RoboProxy:
    """Workspace-clamped, op-budgeted robot proxy exposed as `robo` inside Turn-0 Python policies."""

    def __init__(
        self, spine: Spine, eyes: Any = None, priors: dict[str, Any] | None = None,
        workspace_bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
        max_ops: int = 64,
    ) -> None:
        self.spine, self.eyes, self.priors = spine, eyes, priors or {}
        self.ws_lo, self.ws_hi = workspace_bounds or ((0.08, -0.22, 0.008), (0.36, 0.22, 0.22))
        self.max_ops, self._ops, self.logs = int(max_ops), 0, []

    def _tick(self) -> None:
        self._ops += 1
        if self._ops > self.max_ops:
            raise RuntimeError("max_ops_exceeded")

    def _clamp(self, xyz: Any) -> np.ndarray:
        arr = np.asarray(xyz, dtype=np.float64)
        if arr.shape != (3,):
            raise ValueError(f"expected_3d_xyz:{arr.shape}")
        return np.clip(arr, self.ws_lo, self.ws_hi)

    def _find_obb(self, hint: str | None = None) -> dict[str, Any] | None:
        if self.eyes is None:
            return None
        obbs = self.eyes.extract_top_obbs(self.spine.env.observe()["top_rgb"])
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

    def _resolve_target(self, target_or_xyz: Any, for_pick: bool) -> tuple[np.ndarray, float, str | None, bool]:
        if isinstance(target_or_xyz, str):
            obb = self._find_obb(target_or_xyz)
            if obb is None:
                raise ValueError(f"target_not_found:{target_or_xyz}")
            return self._resolve_target(obb, for_pick=for_pick)
        if isinstance(target_or_xyz, dict):
            kind = str(target_or_xyz.get("kind") or target_or_xyz.get("k") or "")
            hint = "bin" if kind == "bin" else (target_or_xyz.get("color") or target_or_xyz.get("c"))
            if for_pick and hint == "bin":
                raw = target_or_xyz.get("rim_xyz") or target_or_xyz.get("rim") or [target_or_xyz["xyz"][0], target_or_xyz["xyz"][1] - 0.050, 0.020]
                yaw = float(target_or_xyz.get("rim_yaw", target_or_xyz.get("ry", 1.571)))
                return self._clamp(raw), yaw, "bin", True, False
            yaw = float(target_or_xyz.get("yaw", target_or_xyz.get("y", 0.0)))
            w90 = bool(target_or_xyz.get("wrap_mod90", target_or_xyz.get("w90", kind == "cube")))
            return self._clamp(target_or_xyz["xyz"]), yaw, (str(hint) if hint else None), (hint == "bin"), w90
        return self._clamp(target_or_xyz), 0.0, None, False, True

    def obbs(self) -> list[dict[str, Any]]:
        self._tick()
        return self.eyes.extract_top_obbs(self.spine.env.observe()["top_rgb"]) if self.eyes is not None else []

    def find(self, hint: str | None = None) -> dict[str, Any] | None:
        self._tick()
        return self._find_obb(hint)

    def pose(self, xyz: Any, yaw: float = 0.0, pitch_deg: float | None = None, jaw: float | None = None, speed: float | None = None, wrap_mod90: bool = False) -> dict[str, Any]:
        self._tick()
        p = self._clamp(xyz)
        rec = self.spine.move_pose(p, yaw=float(yaw), pitch_deg=pitch_deg, jaw=jaw, speed=speed, wrap_mod90=bool(wrap_mod90))
        self.log(f"pose {np.round(p, 3).tolist()} ok={rec['ok']} col={rec['collision']} err={rec['ik_err_mm']}mm")
        return rec

    def grasp(self, thin_rim: bool = False) -> dict[str, Any]:
        self._tick()
        _, stalled = self.spine.grasp_until_stall()
        stall_req = (0.0004 if self.spine.cfg.is_linear_jaw else 0.08) if thin_rim else self.spine.cfg.stall_delta
        held = bool(stalled > self.spine.cfg.jaw_min + stall_req)
        rec = {"held": held, "jaw_deg": round(float(stalled), 2)}
        self.log(f"grasp held={held} jaw={rec['jaw_deg']}")
        return rec

    def open_jaw(self, deg: float | None = None) -> dict[str, Any]:
        self._tick()
        q_arm = self.spine.d_real.qpos[self.spine.qadr[: self.spine.n_arm]].copy()
        return self.spine.move_to_joints(q_arm, self.spine.cfg.jaw_max if deg is None else float(deg))

    def pick(self, target_or_xyz: Any, yaw: float = 0.0, pitch_deg: float | None = None, parallax: bool = True, wrap_mod90: bool | None = None) -> dict[str, Any]:
        self._tick()
        xyz, obb_yaw, hint, is_bin, obb_w90 = self._resolve_target(target_or_xyz, for_pick=True)
        use_yaw = obb_yaw if (isinstance(target_or_xyz, (dict, str)) and yaw == 0.0) else float(yaw)
        use_parallax = False if is_bin else bool(parallax)
        use_wrap = False if is_bin else (obb_w90 if wrap_mod90 is None else bool(wrap_mod90))
        pitch = None if pitch_deg is None else float(np.deg2rad(float(pitch_deg)))
        held, ref_xyz = self.spine.pick(
            xyz, use_yaw, eyes=self.eyes, target_hint=hint, parallax=use_parallax,
            parallax_mode=str(self.priors.get("parallax_mode", "two_stop")), pitch=pitch, wrap_mod90=use_wrap,
        )
        res = {"ok": bool(held), "held": bool(held), "xyz": [round(float(v), 4) for v in ref_xyz], "jaw_deg": round(float(self.spine.jaw_value()), 2)}
        self.log(f"pick {hint or 'xyz'} held={res['held']}")
        return res

    def place(self, target_or_xyz: Any, yaw: float = 0.0, pitch_deg: float | None = None, stack_align: bool = False) -> dict[str, Any]:
        self._tick()
        xyz, obb_yaw, hint, is_bin, _ = self._resolve_target(target_or_xyz, for_pick=False)
        if is_bin or hint == "bin":
            xyz[2] = max(float(xyz[2]), 0.036)
        if stack_align:
            xyz[2] = max(float(xyz[2]), 0.052)
        use_yaw = obb_yaw if (isinstance(target_or_xyz, (dict, str)) and yaw == 0.0) else float(yaw)
        pitch = None if pitch_deg is None else float(np.deg2rad(float(pitch_deg)))
        self.spine.place(xyz, use_yaw, eyes=self.eyes, stack_align=bool(stack_align), target_hint=(hint or "blue"), pitch=pitch)
        self.log(f"place {hint or 'xyz'} ok={self.spine.last_receipt.get('ok', True)}")
        return dict(self.spine.last_receipt)

    def push(self, start_xyz: Any, goal_xyz: Any, yaw: float = 0.0) -> dict[str, Any]:
        self._tick()
        self.spine.push(self._clamp(start_xyz), self._clamp(goal_xyz), yaw=float(yaw))
        return dict(self.spine.last_receipt)

    def pull(self, start_xyz: Any, goal_xyz: Any, yaw: float = 0.0, pitch_deg: float | None = None) -> dict[str, Any]:
        self._tick()
        pitch = None if pitch_deg is None else float(np.deg2rad(float(pitch_deg)))
        held = self.spine.pull(self._clamp(start_xyz), self._clamp(goal_xyz), yaw=float(yaw), pitch=pitch)
        return {"ok": bool(held), "held": bool(held), **self.spine.last_receipt}

    def state(self) -> dict[str, Any]:
        self._tick()
        tcp = self.spine.fk_tcp(self.spine.d_real.qpos[self.spine.qadr])[0]
        jv = float(self.spine.jaw_value())
        return {"tcp_xyz": [round(float(v), 4) for v in tcp], "jaw_deg": round(jv, 2), "held": bool(jv > self.spine.cfg.jaw_min + 0.08)}

    def log(self, msg: str) -> None:
        if len(self.logs) < 16:
            self.logs.append(str(msg)[:200])

    def escalate(self, reason: str = "unsure") -> None:
        self._tick()
        self.log(f"escalate:{reason}")
        raise RoboEscalate(reason)


def execute_policy_code(
    code: str, spine: Spine, eyes: Any = None, priors: dict[str, Any] | None = None,
    workspace_bounds: Any = None, max_ops: int = 64,
) -> dict[str, Any]:
    """Compile and run an AST-validated Turn-0 Python policy against `RoboProxy`."""
    tree = ast.fix_missing_locations(_LoopGuard().visit(copy.deepcopy(validate_policy_ast(code))))
    compiled = compile(tree, "<robo_policy>", "exec")
    proxy = RoboProxy(spine, eyes=eyes, priors=priors, workspace_bounds=workspace_bounds, max_ops=max_ops)
    spine.grasp_history.clear()
    safe_builtins = {
        "abs": abs, "min": min, "max": max, "round": round, "len": len, "int": int, "float": float,
        "str": str, "bool": bool, "list": list, "dict": dict, "tuple": tuple, "enumerate": enumerate,
        "zip": zip, "range": (lambda *a: range(*a)[:32]), "sorted": sorted, "any": any, "all": all,
        "sum": sum, "True": True, "False": False, "None": None, "print": proxy.log,
    }
    ns: dict[str, Any] = {"robo": proxy, "math": math, "np_pi": math.pi, "_tick": proxy._tick, "__builtins__": safe_builtins}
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
        "logs": list(proxy.logs),
        "grasp_history": list(spine.grasp_history),
        "ep_cam_delta": [0.0, 0.0],
    }

#!/usr/bin/env python3
"""Offline LIBERO HUD compositor & MP4/GIF/PNG video exporter."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _hud_font(size: int, bold: bool = False) -> Any:
    from PIL import ImageFont

    for p in (
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/HelveticaNeue.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size, index=(1 if bold and p.endswith(".ttc") else 0))
            except Exception:
                return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _compose_libero_frame(
    agent_cv: np.ndarray,
    wrist_cv: np.ndarray,
    *,
    suite: str,
    task_txt: str,
    phase_txt: str,
    sim_steps: int,
    dt_s: float,
    mj_ver: str,
) -> np.ndarray:
    """Compose a 960x540 MuJoCo Simulate telemetry HUD frame from LIBERO RGB cameras."""
    from PIL import Image, ImageDraw

    W, H, SB = 960, 540, 184
    canvas = Image.new("RGBA", (W, H), (22, 26, 34, 255))
    vp = Image.fromarray(agent_cv).resize((W - SB, H), Image.Resampling.LANCZOS).convert("RGBA")
    canvas.paste(vp, (SB, 0))

    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    f_h, f_b, f_s, f_xs = _hud_font(13, True), _hud_font(12, True), _hud_font(12, False), _hud_font(11, False)

    d.line([(SB - 1, 0), (SB - 1, H)], fill=(45, 53, 68, 255), width=1)
    d.rectangle([0, 0, SB - 2, 34], fill=(28, 33, 43, 255))
    d.text((10, 9), f"MuJoCo {mj_ver} · LIBERO", fill=(241, 245, 249, 255), font=f_h)
    d.rounded_rectangle([12, 44, SB - 12, 68], radius=6, fill=(22, 101, 52, 210))
    d.text((22, 49), "State: Run (1.00x)", fill=(220, 252, 231, 255), font=f_b)

    y = 84
    rows = [("Suite", suite), ("Time", f"{sim_steps * dt_s:05.2f}s"), ("Step", f"{sim_steps}"), ("Controller", "OSC_POSE")]
    d.text((12, y), "SIMULATION", fill=(100, 116, 139, 255), font=f_xs)
    y += 16
    d.line([(12, y), (SB - 12, y)], fill=(42, 49, 64, 255), width=1)
    y += 8
    for k, v in rows:
        d.text((12, y), k, fill=(148, 163, 184, 255), font=f_s)
        d.text((SB - 12 - d.textlength(v, font=f_s), y), v, fill=(241, 245, 249, 255), font=f_s)
        y += 22
    y += 12

    d.text((12, y), "ACTIVE PHASE", fill=(100, 116, 139, 255), font=f_xs)
    y += 16
    d.line([(12, y), (SB - 12, y)], fill=(42, 49, 64, 255), width=1)
    y += 10
    lines, cur = [], ""
    for w in phase_txt.split():
        if len(cur + " " + w) <= 22:
            cur = (cur + " " + w).strip()
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    for ln in lines[:3]:
        d.text((12, y), ln, fill=(96, 165, 250, 255), font=f_b)
        y += 18

    pw, img_h, hdr_h = 164, 164, 18
    x0, y0, ph = W - pw - 12, 12, img_h + hdr_h
    d.rounded_rectangle([x0 - 1, y0 - 1, x0 + pw + 1, y0 + ph + 1], radius=6, fill=(15, 20, 28, 235), outline=(51, 65, 85, 255))
    ov.paste(Image.fromarray(wrist_cv).resize((pw, img_h), Image.Resampling.LANCZOS).convert("RGBA"), (x0, y0 + hdr_h))
    d.rectangle([x0, y0, x0 + pw, y0 + hdr_h], fill=(22, 27, 36, 235))
    d.text((x0 + 7, y0 + 2), "robot0_eye_in_hand", fill=(226, 232, 240, 255), font=f_xs)

    d.rounded_rectangle([SB + 12, H - 38, W - 12, H - 10], radius=8, fill=(15, 20, 28, 215))
    d.text((SB + 22, H - 31), f"Task: {task_txt}", fill=(241, 245, 249, 255), font=f_s)
    r_lbl = "jetRUA · LIBERO"
    d.text((W - 22 - d.textlength(r_lbl, font=f_xs), H - 30), r_lbl, fill=(148, 163, 184, 255), font=f_xs)

    return np.asarray(Image.alpha_composite(canvas, ov).convert("RGB"))


def _find_ffmpeg() -> str:
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise FileNotFoundError("ffmpeg binary not found on PATH and imageio_ffmpeg unavailable.") from exc


def _export_recording(
    frames: list[np.ndarray],
    *,
    fps: int,
    mp4_path: Path | None,
    gif_path: Path | None,
    shot_path: Path | None,
) -> None:
    if not frames:
        return
    if shot_path is not None:
        from PIL import Image

        shot_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frames[min(len(frames) - 1, int(len(frames) * 0.60))]).save(shot_path)

    if mp4_path is None and gif_path is None:
        return

    ff = _find_ffmpeg()
    H, W = frames[0].shape[:2]
    tmp_mp4: tempfile.NamedTemporaryFile | None = None
    target_mp4 = mp4_path
    if target_mp4 is None:
        tmp_mp4 = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        tmp_mp4.close()
        target_mp4 = Path(tmp_mp4.name)

    try:
        target_mp4.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(
            [
                ff, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{W}x{H}",
                "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", str(target_mp4),
            ],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        assert proc.stdin is not None
        for fr in frames:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        if (rc := proc.wait(timeout=120)) != 0:
            raise RuntimeError(f"ffmpeg MP4 encoding failed with exit code {rc}")

        if gif_path is not None:
            gif_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(suffix=".png") as pal:
                subprocess.run(
                    [ff, "-y", "-i", str(target_mp4), "-vf", "fps=18,scale=800:-1:flags=lanczos,palettegen=stats_mode=diff", pal.name],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
                )
                subprocess.run(
                    [
                        ff, "-y", "-i", str(target_mp4), "-i", pal.name,
                        "-lavfi", "fps=18,scale=800:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=sierra2_4a", str(gif_path),
                    ],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
                )
    finally:
        if tmp_mp4 is not None:
            Path(tmp_mp4.name).unlink(missing_ok=True)


class _RecordingEnvProxy:
    """Transparent env wrapper invoking a per-step HUD frame hook without altering control flow."""

    def __init__(self, inner: Any, on_step: Any) -> None:
        self._inner, self._on_step = inner, on_step

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def step(self, action: Any) -> Any:
        res = self._inner.step(action)
        self._on_step(res[0])
        return res


class LiberoRecorder:
    """Stateful HUD frame collector for `run_libero_episode`."""

    def __init__(self, suite: str, task_txt: str, dt_s: float) -> None:
        self.suite, self.task_txt, self.dt_s = suite, task_txt, dt_s
        self.phase_txt, self.steps, self.frames = "Turn-0 visual select", 0, []
        try:
            import mujoco  # type: ignore

            self.mj_ver = str(mujoco.__version__)
        except Exception:
            self.mj_ver = "3.2.7"

    def set_phase(self, txt: str) -> None:
        self.phase_txt = txt

    def capture(self, obs: dict[str, Any], force: bool = False) -> None:
        if not force and (self.steps % 2 != 0):
            return
        self.frames.append(
            _compose_libero_frame(
                obs["agentview_image"][::-1].copy(), obs["robot0_eye_in_hand_image"][::-1].copy(),
                suite=self.suite, task_txt=self.task_txt, phase_txt=self.phase_txt,
                sim_steps=self.steps, dt_s=self.dt_s, mj_ver=self.mj_ver,
            )
        )

    def wrap(self, raw_env: Any) -> _RecordingEnvProxy:
        def _on_step(obs: dict[str, Any]) -> None:
            self.steps += 1
            self.capture(obs)

        return _RecordingEnvProxy(raw_env, _on_step)

    def finish(
        self, obs: dict[str, Any], success: bool,
        record_mp4: str | None, record_gif: str | None, record_shot: str | None,
        suite: str, task_id: int, seed: int,
    ) -> None:
        self.phase_txt = "Task verified · done" if success else "Episode finished"
        for _ in range(14):
            self.capture(obs, force=True)
        _export_recording(
            self.frames, fps=20,
            mp4_path=Path(record_mp4) if record_mp4 else None,
            gif_path=Path(record_gif) if record_gif else None,
            shot_path=Path(record_shot) if record_shot else None,
        )
        assert success, f"LIBERO episode failed for {suite}:{task_id} seed={seed}"


def main() -> int:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from jetrua.libero_runner import run_libero_episode

    ap = argparse.ArgumentParser(description="Render LIBERO HUD demo video/screenshot.")
    ap.add_argument("--suite", default="libero_object")
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mp4", default=str(ROOT / "docs" / "demos" / "libero_object.mp4"))
    ap.add_argument("--gif", default=str(ROOT / "docs" / "assets" / "demo_libero.gif"))
    ap.add_argument("--shot", default=str(ROOT / "docs" / "assets" / "shot_libero.png"))
    args = ap.parse_args()
    print(run_libero_episode(
        suite=args.suite, task_id=args.task_id, seed=args.seed,
        record_mp4=args.mp4, record_gif=args.gif, record_shot=args.shot,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

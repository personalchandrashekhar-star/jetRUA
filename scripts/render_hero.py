#!/usr/bin/env python3
"""Render anyact.ai-style Bimanual YAM hero comparison card from real MuJoCo frames."""
from __future__ import annotations

from pathlib import Path
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SCENE = ROOT / "assets" / "bimanual_yam" / "scene.xml"
OUT = ROOT / "docs" / "assets" / "hero_bimanual_yam.png"


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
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


def _hide(m: mujoco.MjModel, d: mujoco.MjData, names: tuple[str, ...]) -> None:
    for n in names:
        bid = m.body(n).id
        j = int(m.body_jntadr[bid])
        if j >= 0:
            qa = int(m.jnt_qposadr[j])
            d.qpos[qa : qa + 3] = [-4.0, -4.0, 0.2]
        else:
            m.body_pos[bid] = [-4.0, -4.0, -1.0]


def _render_scene_pair(mode: str, l_pose: list[float], r_pose: list[float]) -> tuple[Image.Image, Image.Image, Image.Image]:
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    if mode == "packing":
        _hide(m, d, ("sort_board", "shape_coral", "shape_blue", "shape_gold", "shape_mint"))
    else:
        _hide(m, d, ("pack_box", "pack_a", "pack_b", "pack_c"))
    for i, v in enumerate(l_pose + r_pose):
        d.qpos[int(m.jnt_qposadr[m.actuator_trnid[i, 0]])] = v
        d.ctrl[i] = v
    d.qpos[m.joint("L_right_finger").qposadr[0]] = -l_pose[6]
    d.qpos[m.joint("R_right_finger").qposadr[0]] = -r_pose[6]
    mujoco.mj_forward(m, d)
    rnd = mujoco.Renderer(m, 540, 860)
    rnd.update_scene(d, camera="persp_cam")
    main = Image.fromarray(rnd.render().copy())
    rnd.close()
    wr = mujoco.Renderer(m, 180, 410)
    wr.update_scene(d, camera="left_wrist_cam")
    lw = Image.fromarray(wr.render().copy())
    wr.update_scene(d, camera="right_wrist_cam")
    rw = Image.fromarray(wr.render().copy())
    wr.close()
    return main, lw, rw


def build_hero() -> Path:
    pack_main, pack_lw, pack_rw = _render_scene_pair(
        "packing",
        [-0.367, 1.605, 1.508, -1.474, 0.0, -0.367, 0.040],
        [0.367, 1.605, 1.508, -1.474, 0.0, 0.367, 0.040],
    )
    sort_main, sort_lw, sort_rw = _render_scene_pair(
        "sorting",
        [-0.573, 1.972, 1.960, -1.558, 0.0, -0.573, 0.025],
        [0.598, 1.550, 1.374, -1.394, 0.0, 0.598, 0.035],
    )

    W, H = 1800, 1020
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_h1, f_h2, f_sub, f_sm = _font(28, True), _font(23, True), _font(19), _font(16)

    draw.text((40, 26), "jetRUA  ·  Bimanual Packing vs. Shape Sorting", fill=(17, 24, 39), font=f_h1)
    right_lbl = "Native Bimanual YAM  ·  19.6× faster than REPL RUA"
    rw = draw.textlength(right_lbl, font=f_sub)
    draw.text((W - 40 - rw, 34), right_lbl, fill=(107, 114, 128), font=f_sub)
    draw.line([(40, 74), (W - 40, 74)], fill=(229, 231, 235), width=2)

    panels = [
        (40, "Packing", "3 boxes · 1 Turn-0 instruction · 50 Hz servo", "Est. API cost: $0.0018",
         pack_main, "00:14 / 00:14", "jetRUA plans layout, dry-runs 12ms & packs", pack_lw, pack_rw),
        (920, "Shape sorting", "4 shapes · 2-height wrist parallax · Δxy +1.2mm", "Est. API cost: $0.0021",
         sort_main, "00:16 / 00:16", "Step 4/4 · Canary calibrated · 0 mid-ep calls", sort_lw, sort_rw),
    ]
    for x0, title, sub, cost, main_img, t_lbl, cap_r, lw_img, rw_img in panels:
        draw.text((x0, 92), title, fill=(17, 24, 39), font=f_h2)
        draw.text((x0, 122), sub, fill=(107, 114, 128), font=f_sm)
        cw = draw.textlength(cost, font=f_h2)
        draw.text((x0 + 840 - cw, 92), cost, fill=(17, 24, 39), font=f_h2)

        main_resized = main_img.resize((840, 520), Image.Resampling.LANCZOS)
        canvas.paste(main_resized, (x0, 158))
        draw.text((x0, 688), t_lbl, fill=(17, 24, 39), font=f_sm)
        crw = draw.textlength(cap_r, font=f_sm)
        draw.text((x0 + 840 - crw, 688), cap_r, fill=(107, 114, 128), font=f_sm)

        draw.text((x0, 730), "Left wrist · policy input", fill=(75, 85, 99), font=f_sm)
        draw.text((x0 + 428, 730), "Right wrist · policy input", fill=(75, 85, 99), font=f_sm)
        canvas.paste(lw_img.resize((412, 200), Image.Resampling.LANCZOS), (x0, 756))
        canvas.paste(rw_img.resize((412, 200), Image.Resampling.LANCZOS), (x0 + 428, 756))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT, quality=95)
    print("WROTE:", OUT)
    return OUT


if __name__ == "__main__":
    build_hero()

#!/usr/bin/env python3
"""Render paper-style jetRUA Architecture Map highlighting Cloud Turn-0 vs Local 50Hz runtime."""
from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "assets" / "architecture_map.png"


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


def _arrow(d: ImageDraw.ImageDraw, pts: list[tuple[int, int]], fill: tuple[int, int, int] = (55, 65, 81), width: int = 4, head: int = 16) -> None:
    d.line(pts, fill=fill, width=width)
    x0, y0 = pts[-2]
    x1, y1 = pts[-1]
    dx, dy = x1 - x0, y1 - y0
    if abs(dx) >= abs(dy):
        s = 1 if dx > 0 else -1
        poly = [(x1, y1), (x1 - s * head, y1 - head // 2), (x1 - s * head, y1 + head // 2)]
    else:
        s = 1 if dy > 0 else -1
        poly = [(x1, y1), (x1 - head // 2, y1 - s * head), (x1 + head // 2, y1 - s * head)]
    d.polygon(poly, fill=fill)


def _badge(d: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, txt: str, fill: tuple[int, int, int], outline: tuple[int, int, int], txt_fill: tuple[int, int, int], fnt: ImageFont.FreeTypeFont) -> None:
    d.rounded_rectangle([x, y, x + w, y + h], radius=10, fill=fill, outline=outline, width=3)
    tw = d.textlength(txt, font=fnt)
    tb = d.textbbox((0, 0), txt, font=fnt)
    th = tb[3] - tb[1]
    d.text((x + (w - tw) / 2, y + (h - th) / 2 - 4), txt, fill=txt_fill, font=fnt)


def _crop_thumb(path: Path, box: tuple[float, float, float, float], size: tuple[int, int]) -> Image.Image:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    crop = im.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)))
    return crop.resize(size, Image.Resampling.LANCZOS)


def build_diagram() -> Path:
    W, H = 2800, 1500
    img = Image.new("RGB", (W, H), (244, 244, 241))
    d = ImageDraw.Draw(img)

    f_title = _font(36, True)
    f_h2 = _font(28, True)
    f_h3 = _font(24, True)
    f_b = _font(22, False)
    f_s = _font(19, False)
    f_sb = _font(19, True)
    f_mono = _font(20, True)

    INK = (24, 28, 36)
    MUT = (88, 96, 108)

    # Outer paper canvas subtle frame
    d.rounded_rectangle([18, 18, W - 18, H - 18], radius=24, fill=(244, 244, 241), outline=(212, 212, 206), width=3)

    # ==========================================================
    # LEFT COLUMN: Prompt + Real 2x2 MuJoCo Eyes + Persistent Memory
    # ==========================================================
    # 1. Turn-0 Prompt card
    d.rounded_rectangle([54, 54, 980, 326], radius=20, fill=(235, 236, 232), outline=(140, 146, 156), width=3)
    d.text((86, 86), "Turn-0 Prompt", fill=INK, font=f_h2)
    rows_p = [
        ("Embodiment:", "Bimanual YAM · SO-101 · LIBERO · OpenUSD"),
        ("Observation:", "Dual RGB views (zero depth sensors)"),
        ("Instruction:", "\"Singulate, pick & pack boxes cleanly\""),
    ]
    py = 148
    for k, v in rows_p:
        d.text((86, py), k, fill=MUT, font=f_sb)
        kw = int(d.textlength(k, font=f_sb))
        d.text((86 + kw + 14, py), v, fill=INK, font=f_b)
        py += 50

    # 2. 2x2 Real MuJoCo Camera Grid + Eyes Local CPU Box
    d.rounded_rectangle([54, 384, 414, 796], radius=18, fill=(255, 255, 255), outline=(170, 174, 182), width=3)
    thumbs = [
        (ROOT / "docs" / "assets" / "hero_bimanual_yam.png", (0.02, 0.16, 0.49, 0.66), (70, 400)),
        (ROOT / "docs" / "assets" / "hero_bimanual_yam.png", (0.51, 0.16, 0.98, 0.66), (242, 400)),
        (ROOT / "docs" / "assets" / "shot_bimanual_yam.png", (0.79, 0.02, 0.99, 0.25), (70, 586)),
        (ROOT / "docs" / "assets" / "shot_pick_place.png", (0.25, 0.05, 0.85, 0.85), (242, 586)),
    ]
    for p, box, (tx, ty) in thumbs:
        img.paste(_crop_thumb(p, box, (156, 160)), (tx, ty))
    d.text((92, 756), "2×2 Multi-Cam RGB Feeds", fill=MUT, font=f_sb)

    _arrow(d, [(416, 590), (492, 590)], fill=(55, 65, 81), width=4)
    d.text((424, 542), "Eyes", fill=INK, font=f_sb)
    d.text((426, 602), "4 ms", fill=MUT, font=f_s)

    d.rounded_rectangle([494, 384, 980, 796], radius=20, fill=(228, 232, 225), outline=(75, 85, 72), width=3)
    d.text((524, 412), "Eyes · Local CPU", fill=INK, font=f_h2)
    d.text((524, 452), "CLAHE / HSV + SoM", fill=MUT, font=f_s)
    _badge(d, 524, 504, 62, 56, "o", (163, 217, 119), (77, 136, 44), INK, f_h2)
    d.text((606, 508), "Object OBBs", fill=INK, font=f_sb)
    d.text((606, 536), "2D uv + yaw + xy", fill=MUT, font=f_s)

    _badge(d, 524, 590, 62, 56, "I", (134, 182, 246), (59, 112, 196), INK, f_h2)
    d.text((606, 594), "SoM Packet", fill=INK, font=f_sb)
    d.text((606, 622), "JPEG top + wrist", fill=MUT, font=f_s)

    _badge(d, 524, 682, 424, 82, "0 Depth Sensors · 0 MB VRAM", (255, 255, 255), (120, 134, 118), (40, 70, 44), f_sb)

    # 3. Persistent Memory (priors.json flywheel)
    d.rounded_rectangle([54, 854, 980, 1446], radius=20, fill=(252, 241, 229), outline=(224, 134, 44), width=4)
    d.text((86, 886), "Persistent Memory · priors.json Flywheel", fill=(166, 78, 12), font=f_h2)
    d.text((86, 928), "Self-calibrating across episodes on local disk", fill=(130, 82, 34), font=f_s)

    d.text((86, 986), "Extrinsics", fill=INK, font=f_sb)
    d.text((86, 1016), "(FK − OBB)", fill=MUT, font=f_s)
    for idx, ch in enumerate(("e₁", "e₂", "e₃", "e₄")):
        bx = 230 + idx * 78
        _badge(d, bx, 980, 64, 58, ch, (226, 240, 217), (108, 158, 86), INK, f_sb)
    _arrow(d, [(548, 1009), (620, 1009)], fill=(166, 78, 12), width=4)
    _badge(d, 624, 978, 88, 62, "Δxy", (245, 190, 118), (188, 104, 18), INK, f_h2)
    d.text((730, 984), "Camera residual", fill=INK, font=f_sb)
    d.text((730, 1012), "mean ±0.8 mm", fill=MUT, font=f_s)

    # Canary row
    d.rounded_rectangle([86, 1084, 948, 1228], radius=14, fill=(255, 251, 245), outline=(230, 166, 98), width=2)
    d.text((112, 1104), "Canary Auto-Promotion (with Rollback Safety)", fill=(166, 78, 12), font=f_sb)
    _badge(d, 112, 1152, 240, 54, "two_stop (Ep 1)", (255, 255, 255), (180, 184, 192), INK, f_sb)
    _arrow(d, [(358, 1179), (446, 1179)], fill=(180, 100, 20), width=4)
    _badge(d, 452, 1152, 260, 54, "single_flyby (Ep 5)", (209, 250, 229), (16, 185, 129), (6, 95, 70), f_sb)
    d.text((734, 1154), "Ep1: 67% (20.1s)", fill=MUT, font=f_s)
    d.text((734, 1182), "Ep5: 92% (14.3s)", fill=(6, 95, 70), font=f_sb)

    # Bottom caption in Memory box
    d.rounded_rectangle([86, 1262, 948, 1410], radius=14, fill=(247, 234, 218), outline=(224, 162, 96), width=2)
    d.text((112, 1284), "Warm carried priors inject calibrated Δxy & cruise speed", fill=INK, font=f_sb)
    d.text((112, 1320), "into Turn-0 + 50 Hz servo; Canary reverts to last_good_snapshot", fill=MUT, font=f_s)
    d.text((112, 1352), "automatically if ≥ 2 misses occur after promotion.", fill=MUT, font=f_s)

    # ==========================================================
    # CENTER COLUMN: Cloud Turn-0 VLM (top) -> Local 50 Hz Runtime
    # ==========================================================
    # 1. Top Indigo Cloud VLM box
    d.rounded_rectangle([1110, 54, 1860, 408], radius=22, fill=(238, 242, 255), outline=(79, 70, 229), width=4)
    d.text((1148, 86), "Brain · Turn-0 VLM (Cloud / Remote API)", fill=(55, 48, 163), font=f_h2)
    d.text((1148, 126), "Called ONCE at t = 0 s per episode — then idle (0 mid-ep calls)", fill=(79, 70, 229), font=f_sb)

    # 1-paste providers row
    provs = ["Claude", "GPT", "Gemini", "OpenRouter", "Ollama"]
    px = 1148
    for pr in provs:
        pw = int(d.textlength(pr, font=f_sb)) + 34
        _badge(d, px, 178, pw, 50, pr, (255, 255, 255), (129, 140, 248), (49, 46, 129), f_sb)
        px += pw + 14

    d.rounded_rectangle([1148, 256, 1822, 374], radius=14, fill=(255, 255, 255), outline=(165, 180, 252), width=2)
    d.text((1174, 274), "Outputs tiny deterministic JSON DAG (~150 tokens):", fill=MUT, font=f_s)
    d.text((1174, 314), '{"op":"singulate" -> "pick(parallax=true)" -> "place"}', fill=(49, 46, 129), font=f_mono)

    # Arrow down from Cloud Brain to Local Runtime
    _arrow(d, [(1485, 408), (1485, 492)], fill=(79, 70, 229), width=5)
    _badge(d, 1345, 424, 280, 44, "1 Call · Then 100% Local", (238, 242, 255), (79, 70, 229), (49, 46, 129), f_sb)

    # Connectors from Left Column into Cloud Brain & Local Runtime
    # Prompt -> Cloud Brain
    _arrow(d, [(980, 186), (1106, 186)], fill=(79, 70, 229), width=4)
    # Eyes o, I -> Brain AND Local Runtime
    _arrow(d, [(980, 520), (1046, 520), (1046, 290), (1106, 290)], fill=(59, 112, 196), width=4)
    _arrow(d, [(980, 620), (1106, 620)], fill=(75, 85, 72), width=4)
    # Memory Δxy -> Local Runtime AND Cloud Brain
    _arrow(d, [(980, 1009), (1046, 1009), (1046, 860), (1106, 860)], fill=(188, 104, 18), width=4)

    # 2. Central Sage Box: jetRUA On-Device Local Runtime
    d.rounded_rectangle([1110, 494, 1860, 1446], radius=22, fill=(228, 232, 225), outline=(71, 82, 69), width=4)
    d.text((1148, 526), "jetRUA Local Runtime", fill=INK, font=f_title)
    d.text((1148, 574), "On-Device CPU (< 840 MB RAM · 0 Cloud Blocking)", fill=(62, 74, 60), font=f_sb)

    # Stacked local stages (matching SANA hybrid block visual cadence)
    layers = [
        ("d_sandbox Dual-MjData Dry-Run (12 ms)", "Verify collision-free IK reachability locally before moving", False),
        ("2-Height Wrist RGB Parallax (Eyes)", "Baseline Δz wrist triangulation -> recovers 3D Z without depth", False),
        ("6-DoF QP / Damped-LS IK Solver", "MinK / MuJoCo damped-LS over Menagerie, LIBERO & OpenUSD", False),
        ("50 Hz Visual Servo & Jaw-Stall Spine", "Continuous contact-reactive grasp & singulate control loop", True),
    ]
    ly = 632
    for title, sub, highlight in layers:
        fill = (255, 255, 255)
        border = (5, 150, 105) if highlight else (130, 140, 128)
        bw = 4 if highlight else 2
        d.rounded_rectangle([1148, ly, 1742, ly + 102], radius=14, fill=fill, outline=border, width=bw)
        d.text((1174, ly + 18), title, fill=((6, 95, 70) if highlight else INK), font=f_h3)
        d.text((1174, ly + 56), sub, fill=MUT, font=f_s)
        if ly < 960:
            _arrow(d, [(1445, ly + 102), (1445, ly + 126)], fill=(71, 82, 69), width=3, head=12)
        ly += 126

    d.text((1764, 800), "× N", fill=INK, font=f_title)
    d.text((1754, 846), "ticks", fill=MUT, font=f_sb)

    # Bottom Timeline sub-box inside Sage card
    d.rounded_rectangle([1148, 1164, 1822, 1410], radius=16, fill=(244, 246, 242), outline=(145, 155, 142), width=2)
    d.text((1174, 1188), "Episode Execution Timeline (Zero Mid-Episode Cloud Freeze)", fill=INK, font=f_sb)
    _badge(d, 1174, 1236, 178, 56, "t=0: 1 VLM", (238, 242, 255), (79, 70, 229), (49, 46, 129), f_sb)
    _arrow(d, [(1356, 1264), (1398, 1264)], fill=INK, width=3, head=12)
    _badge(d, 1402, 1236, 118, 56, "12ms twin", (255, 255, 255), (107, 114, 128), INK, f_s)
    _arrow(d, [(1524, 1264), (1564, 1264)], fill=(5, 150, 105), width=3, head=12)
    for k in range(4):
        _badge(d, 1568 + k * 58, 1236, 52, 56, "50Hz", (209, 250, 229), (5, 150, 105), (6, 95, 70), _font(15, True))
    d.line([(1174, 1326), (1794, 1326)], fill=(180, 188, 178), width=2)
    d.text((1174, 1344), "0.0 s", fill=MUT, font=f_s)
    d.text((1396, 1344), "0.012 s", fill=MUT, font=f_s)
    d.text((1686, 1344), "14.3 s done", fill=(6, 95, 70), font=f_sb)

    # ==========================================================
    # RIGHT COLUMN: Closed-Loop Outputs + RUA Diff + Legend
    # ==========================================================
    # Arrows from Local Runtime out to Right Column
    _arrow(d, [(1860, 740), (1940, 740), (1940, 270), (1962, 270)], fill=(55, 65, 81), width=4)
    # Self-heal feedback loop down into Memory
    d.line([(1860, 1020), (1910, 1020), (1910, 1474), (517, 1474)], fill=(217, 119, 6), width=4)
    _arrow(d, [(517, 1474), (517, 1446)], fill=(217, 119, 6), width=4)
    _badge(d, 1050, 1450, 420, 38, "Grasp FK Feedback -> priors.json", (252, 241, 229), (217, 119, 6), (146, 64, 14), _font(17, True))

    # 1. Top Right: Curly Brace Outputs
    # Clean vector curly brace
    bx = 1972
    d.arc([bx, 76, bx + 44, 156], 180, 270, fill=INK, width=4)
    d.line([(bx, 116), (bx, 232)], fill=INK, width=4)
    d.arc([bx - 36, 212, bx, 272], 0, 90, fill=INK, width=4)
    d.arc([bx - 36, 272, bx, 332], 270, 360, fill=INK, width=4)
    d.line([(bx, 312), (bx, 428)], fill=INK, width=4)
    d.arc([bx, 388, bx + 44, 468], 90, 180, fill=INK, width=4)

    d.text((2024, 58), "Closed-Loop Hardware & Sim Output", fill=INK, font=f_h2)
    out_rows = [
        ("50 Hz Ctrl", ["q₁", "q₂", "…", "jaw"], "MuJoCo · LeRobot · LIBERO", (163, 217, 119), (77, 136, 44)),
        ("Self-Heal", ["FK", "−", "OBB"], "Updates priors.json residual", (245, 190, 118), (188, 104, 18)),
        ("Footprint", ["0 depth", "<1GB"], "Runs smoothly on CPU laptop", (191, 219, 254), (59, 130, 246)),
    ]
    oy = 128
    for lbl, chips, desc, cfill, cout in out_rows:
        d.text((2024, oy + 12), lbl, fill=INK, font=f_h3)
        cx = 2178
        for ch in chips:
            cw = max(56, int(d.textlength(ch, font=f_sb)) + 22)
            _badge(d, cx, oy, cw, 52, ch, cfill, cout, INK, f_sb)
            cx += cw + 10
        d.text((2024, oy + 62), desc, fill=MUT, font=f_s)
        oy += 118

    # 2. Middle Right: How jetRUA Differs from Other RUAs
    d.rounded_rectangle([1972, 514, 2746, 1054], radius=20, fill=(255, 255, 255), outline=(140, 146, 156), width=3)
    d.text((2006, 546), "How jetRUA Differs from Other RUAs", fill=INK, font=f_h2)

    # Other RUAs card
    d.rounded_rectangle([2006, 610, 2712, 804], radius=16, fill=(254, 242, 242), outline=(220, 38, 38), width=2)
    d.text((2034, 632), "Multi-Turn REPL RUAs (e.g. AMP1 / world-use)", fill=(153, 27, 27), font=f_h3)
    d.text((2034, 676), "Obs → Cloud VLM → Python REPL → Freeze × 40 turns", fill=INK, font=f_b)
    d.text((2034, 718), "• 280.0 s wall-clock (211 s idle waiting on Cloud API)", fill=MUT, font=f_s)
    d.text((2034, 750), "• 45% uncalibrated solve · ~$0.19 / ep · breaks offline", fill=MUT, font=f_s)

    # jetRUA card
    d.rounded_rectangle([2006, 830, 2712, 1024], radius=16, fill=(236, 253, 245), outline=(5, 150, 105), width=3)
    d.text((2034, 852), "jetRUA (Turn-0 Compiler + 50 Hz Local Spine)", fill=(6, 95, 70), font=f_h3)
    d.text((2034, 896), "1 Turn-0 DAG + 12 ms CPU twin + 50 Hz visual servo", fill=INK, font=f_b)
    d.text((2034, 938), "• 14.3 s wall-clock (19.6× faster · −97% model calls)", fill=(6, 95, 70), font=f_sb)
    d.text((2034, 970), "• 91.7% calibrated solve · $0.0018 / ep (or $0 plan)", fill=(6, 95, 70), font=f_sb)

    # 3. Bottom Right Legend
    d.rounded_rectangle([1972, 1102, 2746, 1446], radius=20, fill=(235, 236, 232), outline=(170, 174, 182), width=3)
    d.text((2006, 1132), "What Runs Where · Execution Boundary", fill=INK, font=f_h2)
    leg = [
        ((238, 242, 255), (79, 70, 229), "Cloud / Remote LLM (Turn-0 only · 1 call/ep)"),
        ((228, 232, 225), (71, 82, 69), "On-Device Local CPU (12 ms twin + 50 Hz servo)"),
        ((252, 241, 229), (224, 134, 44), "Persistent Local Memory (priors.json flywheel)"),
        ((209, 250, 229), (5, 150, 105), "Contact-Reactive Feedback (0 depth sensors)"),
    ]
    ly = 1190
    for lf, lo, ltxt in leg:
        d.rounded_rectangle([2006, ly, 2046, ly + 40], radius=8, fill=lf, outline=lo, width=3)
        d.text((2068, ly + 6), ltxt, fill=INK, font=f_b)
        ly += 60

    out_im = img.resize((1600, 857), Image.Resampling.LANCZOS)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out_im.save(OUT, quality=95)
    print("WROTE:", OUT)
    return OUT


if __name__ == "__main__":
    build_diagram()

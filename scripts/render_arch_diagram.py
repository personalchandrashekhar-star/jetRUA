#!/usr/bin/env python3
"""Render minimal SANA-style jetRUA Architecture Map via headless Chrome."""
from __future__ import annotations

import base64
import io
import subprocess
import tempfile
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "assets" / "architecture_map.png"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def _thumb_b64(rel: str, box: tuple[float, float, float, float], size: tuple[int, int] = (180, 140)) -> str:
    im = Image.open(ROOT / rel).convert("RGB")
    w, h = im.size
    crop = im.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h))).resize(size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    crop.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _build_html() -> str:
    t1 = _thumb_b64("docs/assets/hero_bimanual_yam.png", (0.02, 0.16, 0.49, 0.66))
    t2 = _thumb_b64("docs/assets/hero_bimanual_yam.png", (0.51, 0.16, 0.98, 0.66))
    t3 = _thumb_b64("docs/assets/shot_bimanual_yam.png", (0.79, 0.02, 0.99, 0.25))
    t4 = _thumb_b64("docs/assets/shot_pick_place.png", (0.25, 0.05, 0.85, 0.85))

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: 1560px; height: 720px; overflow: hidden;
    background: #F6F6F2; color: #181C24;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
    padding: 22px 26px;
  }}
  .board {{
    position: relative; width: 100%; height: 100%;
    background: #F6F6F2; border: 1.5px solid #D8D8D0; border-radius: 18px;
    padding: 22px 26px 20px;
    display: flex; flex-direction: column; justify-content: space-between;
  }}
  .flow {{
    position: relative; display: grid;
    grid-template-columns: 274px 258px 544px 248px;
    column-gap: 44px; align-items: center;
    height: 486px; z-index: 2;
  }}
  .col {{ display: flex; flex-direction: column; gap: 11px; height: 100%; justify-content: center; }}
  .card {{
    background: #FFFFFF; border: 1.5px solid #D1D5DB; border-radius: 14px;
    padding: 12px 14px;
  }}
  .h {{ font-size: 15px; font-weight: 700; letter-spacing: -0.01em; }}
  .sub {{ font-size: 12px; color: #6B7280; font-weight: 500; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.5px; font-weight: 600; }}

  /* Inputs */
  .cams {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin: 8px 0 6px; }}
  .cams img {{ width: 100%; height: 70px; object-fit: cover; border-radius: 6px; border: 1px solid #E5E7EB; display: block; }}
  .task-box {{ background: #F1F2EE; border-color: #C7CBC4; }}
  .priors-box {{ background: #FEF5EA; border: 1.5px solid #E2872C; }}
  .priors-box .h {{ color: #9A4A0B; }}
  .pill-row {{ display: flex; flex-wrap: nowrap; gap: 5px; margin-top: 7px; }}
  .pill {{
    display: inline-flex; align-items: center; gap: 4px; white-space: nowrap;
    padding: 3px 7px; border-radius: 7px; font-size: 11px; font-weight: 600;
    background: #FFFFFF; border: 1px solid #D1D5DB; color: #1F2937;
  }}

  /* Indigo Turn-0 Cloud VLM */
  .vlm-box {{
    background: #EEF2FF; border: 2px solid #4F46E5; border-radius: 16px;
    padding: 15px; display: flex; flex-direction: column; gap: 11px;
  }}
  .vlm-top {{ display: flex; justify-content: space-between; align-items: center; }}
  .vlm-box .h {{ color: #312E81; font-size: 15.5px; }}
  .badge-indigo {{
    background: #4F46E5; color: #FFFFFF; font-size: 11px; font-weight: 700;
    padding: 3px 8px; border-radius: 999px; white-space: nowrap;
  }}
  .dag-chip {{
    background: #FFFFFF; border: 1px solid #C7D2FE; border-radius: 9px;
    padding: 8px 10px; color: #312E81;
  }}

  /* Sage Local CPU Runtime */
  .sage-box {{
    background: #E6EBE4; border: 2px solid #4A5848; border-radius: 18px;
    padding: 16px 18px; height: 100%;
    display: flex; flex-direction: column; justify-content: space-between;
  }}
  .sage-hd {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; }}
  .sage-hd .h {{ font-size: 18px; color: #182017; }}
  .sage-pill {{
    background: #FFFFFF; border: 1px solid #6E7E6B; color: #2B3B29;
    padding: 4px 10px; border-radius: 999px; font-size: 11.5px; font-weight: 700;
  }}
  .stages {{ display: flex; flex-direction: column; gap: 7px; }}
  .stage {{
    background: #FFFFFF; border: 1.5px solid #96A394; border-radius: 11px;
    padding: 10px 14px; display: flex; justify-content: space-between; align-items: center;
  }}
  .stage.spine {{ border: 2.5px solid #059669; background: #F5FDF9; }}
  .stage.spine .st-name {{ color: #065F46; }}
  .st-name {{ font-size: 14.5px; font-weight: 700; }}
  .st-tag {{
    font-size: 11.5px; font-weight: 600; color: #4B5563;
    background: #F3F4F6; padding: 3px 9px; border-radius: 6px;
  }}
  .stage.spine .st-tag {{ background: #D1FAE5; color: #065F46; }}
  .stage-arrow {{ text-align: center; font-size: 12px; color: #4A5848; line-height: 0.7; font-weight: 700; }}

  .timeline {{
    display: flex; align-items: center; justify-content: space-between;
    background: #F4F6F3; border: 1px solid #B7C1B5; border-radius: 10px;
    padding: 7px 12px; font-size: 11.5px; font-weight: 700;
  }}
  .tl-step {{ padding: 3px 8px; border-radius: 6px; }}

  /* Right Outputs */
  .out-card {{ background: #FFFFFF; border: 1.5px solid #9CA3AF; border-radius: 14px; padding: 14px; }}
  .out-row {{ display: flex; align-items: center; justify-content: space-between; padding: 7px 0; }}
  .out-row + .out-row {{ border-top: 1px solid #F3F4F6; margin-top: 4px; padding-top: 10px; }}
  .chip-g {{ background: #DCFCE7; border-color: #16A34A; color: #14532D; }}
  .chip-a {{ background: #FFEDD5; border-color: #EA580C; color: #7C2D12; }}
  .chip-b {{ background: #DBEAFE; border-color: #2563EB; color: #1E3A8A; }}

  /* Feedback lane */
  .fb-lane {{
    position: relative; height: 34px; display: flex; align-items: center; justify-content: center;
    z-index: 4;
  }}
  .fb-badge {{
    background: #FEF5EA; border: 1.5px solid #D97706; color: #9A4A0B;
    padding: 3px 14px; border-radius: 999px; font-size: 12px; font-weight: 700;
  }}

  /* Bottom contrast bar */
  .contrast {{
    display: grid; grid-template-columns: 1fr 1.25fr; gap: 16px; height: 74px; z-index: 2;
  }}
  .cbar {{
    border-radius: 12px; padding: 10px 18px;
    display: flex; align-items: center; justify-content: space-between;
  }}
  .cbar.repl {{ background: #FEF2F2; border: 1.5px solid #DC2626; }}
  .cbar.jet {{ background: #ECFDF5; border: 2px solid #059669; }}
  .cbar .ttl {{ font-size: 14px; font-weight: 700; }}
  .cbar.repl .ttl {{ color: #991B1B; }}
  .cbar.jet .ttl {{ color: #065F46; }}
  .metrics {{ display: flex; gap: 10px; align-items: baseline; }}
  .m-big {{ font-size: 21px; font-weight: 800; letter-spacing: -0.02em; }}
  .cbar.repl .m-big {{ color: #B91C1C; }}
  .cbar.jet .m-big {{ color: #047857; }}
  .m-sub {{ font-size: 12px; font-weight: 600; color: #4B5563; }}

  svg.arrows {{
    position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; z-index: 3;
  }}
</style></head>
<body>
<div class="board" id="board">
  <svg class="arrows" id="arrows">
    <defs>
      <marker id="arr-ind" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
        <path d="M0 1 L9 5 L0 9 z" fill="#4F46E5"/>
      </marker>
      <marker id="arr-sage" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
        <path d="M0 1 L9 5 L0 9 z" fill="#4A5848"/>
      </marker>
      <marker id="arr-amb" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
        <path d="M0 1 L9 5 L0 9 z" fill="#D97706"/>
      </marker>
    </defs>
  </svg>

  <div class="flow">
    <!-- Col 1: Inputs -->
    <div class="col">
      <div class="card" id="in-rgb">
        <div class="h">2×2 MuJoCo RGB</div>
        <div class="cams">
          <img src="{t1}"><img src="{t2}">
          <img src="{t3}"><img src="{t4}">
        </div>
        <div class="sub">SO-101 · YAM · LIBERO · OpenUSD</div>
      </div>
      <div class="card task-box" id="in-task">
        <div class="h">Task Instruction</div>
        <div class="sub" style="margin-top:3px">"Singulate, pick &amp; pack"</div>
      </div>
      <div class="card priors-box" id="in-priors">
        <div class="h">priors.json · Δxy</div>
        <div class="pill-row">
          <span class="pill chip-a">FK − OBB</span>
          <span class="pill">Canary flyby</span>
        </div>
      </div>
    </div>

    <!-- Col 2: Turn-0 VLM (Cloud or <8GB Local) -->
    <div class="col">
      <div class="vlm-box" id="vlm-box">
        <div class="vlm-top">
          <div class="h" style="font-size:14.5px">Turn-0 VLM</div>
          <span class="badge-indigo">1 call/ep</span>
        </div>
        <div class="pill-row" style="flex-wrap:wrap;gap:4px">
          <span class="pill" style="font-size:10.5px;padding:2px 6px">qwen2.5-vl:3b</span>
          <span class="pill" style="font-size:10.5px;padding:2px 6px">Molmo</span>
          <span class="pill" style="font-size:10.5px;padding:2px 6px">Moondream</span>
          <span class="pill" style="font-size:10.5px;padding:2px 6px">Cloud (&lt;8GB local)</span>
        </div>
        <div class="dag-chip mono">{{"op":"pick","parallax":true}}</div>
        <div class="sub" style="color:#4338CA">AxisGuide + Pointing · 0 mid-ep calls</div>
      </div>
    </div>

    <!-- Col 3: Local CPU Runtime -->
    <div class="sage-box" id="sage-box">
      <div class="sage-hd">
        <div class="h">Local CPU Runtime</div>
        <span class="sage-pill">50 Hz · 0 MB VRAM · 0 Depth</span>
      </div>
      <div class="stages">
        <div class="stage">
          <span class="st-name">AxisGuide + Epipolar Pointing</span>
          <span class="st-tag">2-view Δz &lt;2mm</span>
        </div>
        <div class="stage-arrow">↓</div>
        <div class="stage">
          <span class="st-name">d_sandbox · mj_step</span>
          <span class="st-tag">12 ms collision twin</span>
        </div>
        <div class="stage-arrow">↓</div>
        <div class="stage">
          <span class="st-name">mink / DLS IK</span>
          <span class="st-tag">6-DoF QP solver</span>
        </div>
        <div class="stage-arrow">↓</div>
        <div class="stage spine">
          <span class="st-name">50 Hz Spine + EventSync Verifier</span>
          <span class="st-tag">1-shot CPU recover</span>
        </div>
      </div>
      <div class="timeline">
        <span class="tl-step" style="background:#EEF2FF;color:#312E81">t=0 VLM</span>
        <span>→</span>
        <span class="tl-step" style="background:#FFFFFF;border:1px solid #9CA3AF">mj_step twin</span>
        <span>→</span>
        <span class="tl-step" style="background:#D1FAE5;color:#065F46">50 Hz + EventSync</span>
        <span style="color:#065F46">95.0% T0</span>
      </div>
    </div>

    <!-- Col 4: Outputs + Feedback -->
    <div class="col">
      <div class="out-card" id="out-card">
        <div class="h" style="margin-bottom:8px">Closed-Loop Output</div>
        <div class="out-row">
          <span class="sub" style="color:#181C24;font-weight:700">Joint Ctrl</span>
          <span class="pill chip-g mono">q + jaw @ 50 Hz</span>
        </div>
        <div class="out-row">
          <span class="sub" style="color:#181C24;font-weight:700">Self-Heal</span>
          <span class="pill chip-a mono">q → FK − OBB</span>
        </div>
        <div class="out-row">
          <span class="sub" style="color:#181C24;font-weight:700">Targets</span>
          <span class="pill chip-b">Sim &amp; Real</span>
        </div>
      </div>
    </div>
  </div>

  <div class="fb-lane" id="fb-lane">
    <div class="fb-badge">q + FK − OBB Residual Feedback → priors.json</div>
  </div>

  <div class="contrast">
    <div class="cbar repl">
      <div>
        <div class="ttl">Multi-Turn REPL (Same VLM)</div>
        <div class="sub">5.67 cloud calls/ep · 17,452 tok</div>
      </div>
      <div class="metrics">
        <span class="m-big">8.3%</span>
        <span class="m-sub">/ 43.0 s</span>
      </div>
    </div>
    <div class="cbar jet">
      <div>
        <div class="ttl">jetRUA (Turn-0 + EventSync + mink)</div>
        <div class="sub">95.0% Tier-0 (76/80) · 14/16 Red-Team · 95% YAM · 96.7% LIBERO</div>
      </div>
      <div class="metrics">
        <span class="m-big">83.3%</span>
        <span class="m-sub">/ 21.1 s</span>
      </div>
    </div>
  </div>
</div>
<script>
(function() {{
  const board = document.getElementById('board');
  const svg = document.getElementById('arrows');
  const br = board.getBoundingClientRect();
  svg.setAttribute('viewBox', `0 0 ${{br.width}} ${{br.height}}`);
  const box = (id) => {{
    const r = document.getElementById(id).getBoundingClientRect();
    return {{ l: r.left - br.left, r: r.right - br.left, t: r.top - br.top, b: r.bottom - br.top, cx: (r.left + r.right) / 2 - br.left, cy: (r.top + r.bottom) / 2 - br.top }};
  }};
  const addPath = (d, stroke, marker, dash) => {{
    const p = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    p.setAttribute('d', d);
    p.setAttribute('stroke', stroke);
    p.setAttribute('stroke-width', '2.5');
    p.setAttribute('fill', 'none');
    p.setAttribute('marker-end', `url(#${{marker}})`);
    if (dash) p.setAttribute('stroke-dasharray', dash);
    svg.appendChild(p);
  }};
  const rgb = box('in-rgb'), task = box('in-task'), pri = box('in-priors');
  const vlm = box('vlm-box'), sage = box('sage-box'), out = box('out-card'), fb = box('fb-lane');
  const laneY = fb.cy;

  // Inputs (Task/RGB) -> Turn-0 Cloud VLM
  addPath(`M ${{task.r + 2}} ${{vlm.cy}} L ${{vlm.l - 5}} ${{vlm.cy}}`, '#4F46E5', 'arr-ind');
  // Turn-0 Cloud VLM -> Local CPU Runtime
  addPath(`M ${{vlm.r + 2}} ${{vlm.cy}} L ${{sage.l - 5}} ${{vlm.cy}}`, '#4F46E5', 'arr-ind');
  // Local CPU Runtime -> Outputs
  addPath(`M ${{sage.r + 2}} ${{out.cy}} L ${{out.l - 5}} ${{out.cy}}`, '#4A5848', 'arr-sage');
  // Closed-Loop Output -> Feedback lane -> priors.json
  addPath(`M ${{out.cx}} ${{out.b + 2}} L ${{out.cx}} ${{laneY}} L ${{pri.cx}} ${{laneY}} L ${{pri.cx}} ${{pri.b + 5}}`, '#D97706', 'arr-amb', '6 4');
}})();
</script>
</body></html>"""


def build_diagram() -> Path:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="jetrua_arch_") as tmp:
        html_path = Path(tmp) / "arch.html"
        raw_png = Path(tmp) / "raw.png"
        html_path.write_text(_build_html())
        subprocess.run(
            [
                CHROME,
                "--headless=new",
                "--disable-gpu",
                "--window-size=1560,720",
                "--force-device-scale-factor=2",
                f"--screenshot={raw_png}",
                html_path.as_uri(),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        im = Image.open(raw_png).convert("RGB")
        pad = 16
        w, h = im.size
        cropped = im.crop((pad, pad, w - pad, h - pad))
        cropped.save(OUT, optimize=True)
    print("WROTE:", OUT, cropped.size)
    return OUT


if __name__ == "__main__":
    build_diagram()

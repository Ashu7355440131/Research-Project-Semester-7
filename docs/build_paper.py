"""
Generate complete ErgoLift Research Paper (Part II + Vision & Causal ST-GCN Extension)
as both LaTeX source (`ErgoLift_Research_Paper.tex`) and publication-grade PDF
(`ErgoLift_Research_Paper.pdf`) via KaTeX + Chrome headless print-to-PDF.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

DOCS_DIR = Path(__file__).resolve().parent
BASE_DIR = DOCS_DIR.parent
SHOWCASE_DIR = BASE_DIR / 'ErgoLift_Showcase'

RAW_AUDIT = json.loads((SHOWCASE_DIR / 'model' / 'raw_cctv_audit.json').read_text(encoding='utf-8'))
PHYS_STATS = json.loads((SHOWCASE_DIR / 'model' / 'ergolift_physics_stats.json').read_text(encoding='utf-8'))

LIVE_IMG_URI = (DOCS_DIR / 'assets' / 'live_vision_verify.jpg').resolve().as_uri()
LOGO_IMG_URI = (DOCS_DIR / 'assets' / 'nit_patna_logo.png').resolve().as_uri()
UI_LIVE_TOP_URI = (DOCS_DIR / 'assets' / 'ui_live_top.jpg').resolve().as_uri()
UI_LIVE_CONSTRAINTS_URI = (DOCS_DIR / 'assets' / 'ui_live_constraints.jpg').resolve().as_uri()
UI_CCTV_REPLAY_URI = (DOCS_DIR / 'assets' / 'ui_cctv_replay.jpg').resolve().as_uri()
UI_VAL_KINECT_URI = (DOCS_DIR / 'assets' / 'ui_val_kinect.jpg').resolve().as_uri()
UI_VAL_PARTICIPANTS_URI = (DOCS_DIR / 'assets' / 'ui_val_participants.jpg').resolve().as_uri()
UI_VAL_CCTV_PHYSICS_URI = (DOCS_DIR / 'assets' / 'ui_val_cctv_physics.jpg').resolve().as_uri()
UI_VAL_FIGURES_URI = (DOCS_DIR / 'assets' / 'ui_val_figures.jpg').resolve().as_uri()


def svg_grouped_bars_fig1() -> str:
    """Reconstruct Figure 1 vector SVG from verified Table 2-5 physics metrics."""
    rows = [r['physics'] for r in RAW_AUDIT['per_video'] if 'physics' in r]
    vids = [r['video_id'] for r in rows]

    def panel(x_off: float, title: str, ylab: str, vals_a, vals_b=None, col_a='#2563eb', col_b='#dc2626', y_max=30, leg_a='', leg_b=''):
        w, h = 235, 145
        pl, pr, pt, pb = 34, 8, 22, 24
        pw, ph = w - pl - pr, h - pt - pb
        out = [f'<g transform="translate({x_off},0)">']
        out.append(f'<rect x="{pl}" y="{pt}" width="{pw}" height="{ph}" fill="#ffffff" stroke="#334155" stroke-width="0.8"/>')
        out.append(f'<text x="{pl + pw/2}" y="13" text-anchor="middle" font-size="8.5" font-weight="700" fill="#0f172a">{title}</text>')
        out.append(f'<text x="9" y="{pt + ph/2}" text-anchor="middle" font-size="7.5" fill="#334155" transform="rotate(-90 9 {pt + ph/2})">{ylab}</text>')

        for t_i in range(5):
            yv = y_max * t_i / 4.0
            py = pt + ph - (yv / y_max) * ph
            out.append(f'<line x1="{pl}" y1="{py:.1f}" x2="{pl+pw}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="0.6"/>')
            out.append(f'<text x="{pl-4}" y="{py+2.5:.1f}" text-anchor="end" font-size="7" fill="#475569">{yv:.0f}</text>')

        step = pw / len(vids)
        bw = (step * 0.34) if vals_b is not None else (step * 0.56)
        for i, vid in enumerate(vids):
            cx = pl + (i + 0.5) * step
            h1 = (min(y_max, vals_a[i]) / y_max) * ph
            if vals_b is not None:
                h2 = (min(y_max, vals_b[i]) / y_max) * ph
                out.append(f'<rect x="{cx - bw - 1:.1f}" y="{pt + ph - h1:.1f}" width="{bw:.1f}" height="{h1:.1f}" fill="{col_a}"/>')
                out.append(f'<rect x="{cx + 1:.1f}" y="{pt + ph - h2:.1f}" width="{bw:.1f}" height="{h2:.1f}" fill="{col_b}"/>')
            else:
                out.append(f'<rect x="{cx - bw/2:.1f}" y="{pt + ph - h1:.1f}" width="{bw:.1f}" height="{h1:.1f}" fill="{col_a}"/>')
            out.append(f'<text x="{cx:.1f}" y="{pt + ph + 11}" text-anchor="middle" font-size="6.8" fill="#1e293b">{vid}</text>')

        if leg_a and leg_b:
            out.append(f'<rect x="{pl+5}" y="{pt+5}" width="7" height="5" fill="{col_a}"/><text x="{pl+15}" y="{pt+10}" font-size="6.5" fill="#1e293b">{leg_a}</text>')
            out.append(f'<rect x="{pl+5}" y="{pt+13}" width="7" height="5" fill="{col_b}"/><text x="{pl+15}" y="{pt+18}" font-size="6.5" fill="#1e293b">{leg_b}</text>')
        out.append('</g>')
        return '\n'.join(out)

    p1 = panel(0, 'Static vs. Dynamic Eff. Mass', 'Mass (kg)', [r['static_mass_kg'] for r in rows], [r['peak_m_eff_kg'] for r in rows], '#38bdf8', '#ef4444', 32, 'Static Mass', 'Peak Eff. Mass')
    p2 = panel(242, 'Peak Dynamic Lumbar Torque (L5/S1)', 'Torque (N·m)', [r['peak_tau_dyn_Nm'] for r in rows], None, '#d97706', '#d97706', 260)
    p3 = panel(484, 'Peak Two-Hand Palm Pressure', 'Pressure (kPa)', [r['peak_p_palm_kPa'] for r in rows], None, '#16a34a', '#16a34a', 18)

    return f'<svg viewBox="0 0 725 152" width="100%" xmlns="http://www.w3.org/2000/svg">{p1}{p2}{p3}</svg>'


def svg_quad_fig2() -> str:
    """Reconstruct Figure 2 2x2 verification grid from verified raw physics."""
    rows = [r['physics'] for r in RAW_AUDIT['per_video'] if 'physics' in r]
    vids = [r['video_id'] for r in rows]

    def sub(x0, y0, title, ylab, vals, col, ymax):
        w, h = 350, 145
        pl, pr, pt, pb = 38, 10, 22, 22
        pw, ph = w - pl - pr, h - pt - pb
        s = [f'<g transform="translate({x0},{y0})">']
        s.append(f'<rect x="{pl}" y="{pt}" width="{pw}" height="{ph}" fill="#fff" stroke="#334155" stroke-width="0.8"/>')
        s.append(f'<text x="{pl+pw/2}" y="14" text-anchor="middle" font-size="9" font-weight="700" fill="#0f172a">{title}</text>')
        s.append(f'<text x="11" y="{pt+ph/2}" text-anchor="middle" font-size="7.5" fill="#334155" transform="rotate(-90 11 {pt+ph/2})">{ylab}</text>')
        for k in range(5):
            yv = ymax * k / 4.0
            py = pt + ph - (yv / ymax) * ph
            s.append(f'<line x1="{pl}" y1="{py:.1f}" x2="{pl+pw}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="0.6"/>')
            s.append(f'<text x="{pl-4}" y="{py+2.5:.1f}" text-anchor="end" font-size="7" fill="#475569">{yv:.0f}</text>')
        step = pw / len(vids)
        bw = step * 0.54
        for i, v in enumerate(vids):
            cx = pl + (i + 0.5) * step
            bh = (min(ymax, vals[i]) / ymax) * ph
            s.append(f'<rect x="{cx-bw/2:.1f}" y="{pt+ph-bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}"/>')
            s.append(f'<text x="{cx:.1f}" y="{pt+ph+12}" text-anchor="middle" font-size="7" fill="#1e293b">{v}</text>')
        s.append('</g>')
        return '\n'.join(s)

    a = sub(0, 0, 'Peak Dynamic Lift Force: F_dyn = m(g + a_y)', 'Force (N)', [r['peak_f_dyn_N'] for r in rows], '#0284c7', 300)
    b = sub(360, 0, 'Peak Lumbar Torque (L5/S1): τ = F_dyn · r', 'Torque (N·m)', [r['peak_tau_dyn_Nm'] for r in rows], '#d97706', 260)
    c = sub(0, 154, 'Peak Mechanical Lift Power: P = F_dyn · v_up', 'Power (W)', [r['peak_p_mech_W'] for r in rows], '#9333ea', 750)
    d = sub(360, 154, 'Max Trunk Inclination Angle: θ_trunk', 'Angle (deg)', [r['max_trunk_deg'] for r in rows], '#16a34a', 70)
    return f'<svg viewBox="0 0 715 305" width="100%" xmlns="http://www.w3.org/2000/svg">{a}{b}{c}{d}</svg>'


def svg_architecture_fig3() -> str:
    """Clean black/slate technical pipeline diagram for Auto-Detect Vision + Causal ST-GCN."""
    return '''<svg viewBox="0 0 740 215" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="system-ui, sans-serif">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1e293b"/>
    </marker>
  </defs>
  <!-- Stage boxes -->
  <rect x="10" y="72" width="112" height="58" rx="4" fill="#f8fafc" stroke="#1e293b" stroke-width="1.2"/>
  <text x="66" y="95" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0f172a">Monocular Stream</text>
  <text x="66" y="109" text-anchor="middle" font-size="8" fill="#475569">Webcam / CCTV</text>
  <text x="66" y="121" text-anchor="middle" font-size="8" fill="#475569">(25/30 FPS RGB)</text>

  <rect x="148" y="20" width="145" height="56" rx="4" fill="#f8fafc" stroke="#0f5c5c" stroke-width="1.2"/>
  <text x="220" y="40" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0f5c5c">MediaPipe Pose (15-pt)</text>
  <text x="220" y="54" text-anchor="middle" font-size="8" fill="#334155">3D World + 2D Pixels</text>
  <text x="220" y="66" text-anchor="middle" font-size="8" fill="#334155">Scale s_m/px Calibration</text>

  <rect x="148" y="124" width="145" height="64" rx="4" fill="#f8fafc" stroke="#0369a1" stroke-width="1.2"/>
  <text x="220" y="143" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0369a1">Auto-Detect Vision Mass</text>
  <text x="220" y="156" text-anchor="middle" font-size="8" fill="#334155">EfficientDet-Lite0 + Grip ROI</text>
  <text x="220" y="168" text-anchor="middle" font-size="8" fill="#334155">V = L·W·H, m = rho · V</text>
  <text x="220" y="180" text-anchor="middle" font-size="7.5" fill="#475569">Causal Span-Mean (No Preset)</text>

  <rect x="322" y="66" width="150" height="72" rx="4" fill="#f8fafc" stroke="#1e293b" stroke-width="1.2"/>
  <text x="397" y="85" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0f172a">Causal Physics Engine</text>
  <text x="397" y="99" text-anchor="middle" font-size="8" fill="#334155">Factors 1–5 (EMA alpha=0.35)</text>
  <text x="397" y="111" text-anchor="middle" font-size="8" fill="#334155">m, F_dyn, m_eff, r, tau_dyn,</text>
  <text x="397" y="123" text-anchor="middle" font-size="8" fill="#334155">P_mech, P_palm, theta_trunk</text>

  <rect x="500" y="20" width="128" height="58" rx="4" fill="#f8fafc" stroke="#7c2d12" stroke-width="1.2"/>
  <text x="564" y="39" text-anchor="middle" font-size="9.5" font-weight="700" fill="#7c2d12">Causal Physics ST-GCN</text>
  <text x="564" y="53" text-anchor="middle" font-size="8" fill="#334155">15x6 + 8 Phys Features</text>
  <text x="564" y="66" text-anchor="middle" font-size="8" fill="#334155">Left-Pad kt-1=4 (0 Lookahead)</text>

  <rect x="500" y="124" width="128" height="58" rx="4" fill="#f8fafc" stroke="#1e293b" stroke-width="1.2"/>
  <text x="564" y="143" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0f172a">Compact Score Eq. (16)</text>
  <text x="564" y="157" text-anchor="middle" font-size="8" fill="#334155">&amp; NIOSH RNLE / REBA</text>
  <text x="564" y="170" text-anchor="middle" font-size="8" fill="#334155">6-Term Risk Attribution</text>

  <rect x="652" y="68" width="78" height="68" rx="4" fill="#0f172a" stroke="#0f172a"/>
  <text x="691" y="92" text-anchor="middle" font-size="9" font-weight="700" fill="#ffffff">Risk Output</text>
  <text x="691" y="107" text-anchor="middle" font-size="8" fill="#86efac">Safe &lt; 35</text>
  <text x="691" y="119" text-anchor="middle" font-size="8" fill="#fde68a">Warn 35–65</text>
  <text x="691" y="131" text-anchor="middle" font-size="8" fill="#fca5a5">High &ge; 65</text>

  <!-- Arrows -->
  <line x1="122" y1="90" x2="146" y2="54" stroke="#1e293b" stroke-width="1.1" marker-end="url(#arr)"/>
  <line x1="122" y1="112" x2="146" y2="152" stroke="#1e293b" stroke-width="1.1" marker-end="url(#arr)"/>
  <line x1="220" y1="76" x2="220" y2="122" stroke="#1e293b" stroke-width="1.1" marker-end="url(#arr)"/>
  <line x1="293" y1="54" x2="320" y2="88" stroke="#1e293b" stroke-width="1.1" marker-end="url(#arr)"/>
  <line x1="293" y1="154" x2="320" y2="116" stroke="#1e293b" stroke-width="1.1" marker-end="url(#arr)"/>
  <line x1="472" y1="88" x2="498" y2="54" stroke="#1e293b" stroke-width="1.1" marker-end="url(#arr)"/>
  <line x1="472" y1="116" x2="498" y2="150" stroke="#1e293b" stroke-width="1.1" marker-end="url(#arr)"/>
  <line x1="628" y1="52" x2="650" y2="90" stroke="#1e293b" stroke-width="1.1" marker-end="url(#arr)"/>
  <line x1="628" y1="152" x2="650" y2="114" stroke="#1e293b" stroke-width="1.1" marker-end="url(#arr)"/>
</svg>'''


def svg_vision_bars_fig5() -> str:
    """Plot verified Auto-Detect Vision scenario scores & masses from Table 10."""
    items = [
        ('Empty Hands', 0.00, 0.0, '#64748b'),
        ('Cell Phone', 0.39, 2.2, '#16a34a'),
        ('Water Bottle', 1.81, 8.7, '#16a34a'),
        ('Backpack (Lift)', 8.35, 41.5, '#d97706'),
        ('Suitcase (Stoop)', 13.17, 72.7, '#dc2626'),
    ]
    w, h = 680, 175
    pl, pr, pt, pb = 42, 16, 26, 30
    pw, ph = w - pl - pr, h - pt - pb
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg">']

    # Left half: Estimated Mass (kg) | Right half: Resulting Risk Score (0-100)
    def sub(ox, title, ylab, vals, colors, ymax, thresh1=None, thresh2=None):
        sw = 315
        spl = 38
        spw = sw - spl - 12
        sph = 115
        s = [f'<g transform="translate({ox},0)">']
        s.append(f'<rect x="{spl}" y="{pt}" width="{spw}" height="{sph}" fill="#fff" stroke="#334155" stroke-width="0.8"/>')
        s.append(f'<text x="{spl+spw/2}" y="15" text-anchor="middle" font-size="9" font-weight="700" fill="#0f172a">{title}</text>')
        s.append(f'<text x="10" y="{pt+sph/2}" text-anchor="middle" font-size="7.5" fill="#334155" transform="rotate(-90 10 {pt+sph/2})">{ylab}</text>')
        for k in range(5):
            yv = ymax * k / 4.0
            py = pt + sph - (yv / ymax) * sph
            s.append(f'<line x1="{spl}" y1="{py:.1f}" x2="{spl+spw}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="0.6"/>')
            s.append(f'<text x="{spl-4}" y="{py+2.5:.1f}" text-anchor="end" font-size="7" fill="#475569">{yv:.0f}</text>')
        if thresh1 is not None:
            y1 = pt + sph - (thresh1 / ymax) * sph
            s.append(f'<line x1="{spl}" y1="{y1:.1f}" x2="{spl+spw}" y2="{y1:.1f}" stroke="#d97706" stroke-width="0.9" stroke-dasharray="3,2"/>')
        if thresh2 is not None:
            y2 = pt + sph - (thresh2 / ymax) * sph
            s.append(f'<line x1="{spl}" y1="{y2:.1f}" x2="{spl+spw}" y2="{y2:.1f}" stroke="#dc2626" stroke-width="0.9" stroke-dasharray="3,2"/>')
        step = spw / len(items)
        bw = step * 0.52
        for i, (lbl, _, _, _) in enumerate(items):
            cx = spl + (i + 0.5) * step
            v = vals[i]
            bh = (min(ymax, v) / ymax) * sph
            s.append(f'<rect x="{cx-bw/2:.1f}" y="{pt+sph-bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{colors[i]}"/>')
            s.append(f'<text x="{cx:.1f}" y="{pt+sph-bh-3:.1f}" text-anchor="middle" font-size="7" font-weight="600" fill="#0f172a">{v:.1f}</text>')
            s.append(f'<text x="{cx:.1f}" y="{pt+sph+12}" text-anchor="middle" font-size="6.8" fill="#1e293b">{lbl}</text>')
        s.append('</g>')
        return '\n'.join(s)

    out.append(sub(0, 'Auto-Detected Mass m = ρ · L · W · H', 'Mass (kg)', [x[1] for x in items], ['#0284c7']*5, 16))
    out.append(sub(345, 'Resulting Compact Physics Risk Score', 'Risk (0–100)', [x[2] for x in items], [x[3] for x in items], 100, 35, 65))
    out.append('</svg>')
    return '\n'.join(out)


def build_table7_rows() -> str:
    rows_html = []
    for r in RAW_AUDIT['per_video']:
        p = r.get('physics', {})
        rows_html.append(f"""
        <tr>
          <td><strong>{r['video_id']}</strong></td>
          <td>{r['camera_id']} / {r['worker_id']}</td>
          <td class="num">{r['native_fps']}</td>
          <td class="num">{r['raw_frames']}</td>
          <td class="num">{r['nan_rows']}</td>
          <td class="num">{r['occluded_rows']}</td>
          <td class="num">{r['gaps_gt_03s']}</td>
          <td class="num">{r['valid_10hz']} / {r['frames_10hz']}</td>
          <td class="num">{r.get('v5_risk_match_pct', 0):.1f}%</td>
          <td class="num">{r.get('phys_risk_acc_pct', 0):.1f}% ({r.get('phys_score_mae', 0):.1f})</td>
        </tr>""")
    return '\n'.join(rows_html)


def build_html() -> str:
    table7 = build_table7_rows()
    fig1 = svg_grouped_bars_fig1()
    fig2 = svg_quad_fig2()
    fig3 = svg_architecture_fig3()
    fig5 = svg_vision_bars_fig5()

    cm = PHYS_STATS['test_confusion']
    acc_pct = PHYS_STATS['test_accuracy'] * 100.0
    f1_val = PHYS_STATS['test_macro_f1']
    mae_val = PHYS_STATS['test_score_mae']
    eval_fr = PHYS_STATS['evaluated_frames']

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>ErgoLift: Enhancing Risk Score via Mechanical and Physics-Based Factors</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" />
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
    onload="renderMathInElement(document.body, {{
      delimiters: [
        {{left: '$$', right: '$$', display: true}},
        {{left: '\\\\(', right: '\\\\)', display: false}},
        {{left: '$', right: '$', display: false}}
      ],
      throwOnError: false
    }});"></script>
  <style>
    @page {{
      size: A4 portrait;
      margin: 22mm 22mm 22mm 22mm;
      @bottom-center {{
        content: counter(page);
        font-family: "Latin Modern Roman", "Computer Modern Serif", Georgia, "Times New Roman", serif;
        font-size: 9.5pt;
        color: #111827;
      }}
    }}
    @page :first {{
      @bottom-center {{ content: none; }}
    }}
    * {{ box-sizing: border-box; }}
    body {{
      font-family: "Latin Modern Roman", "Computer Modern Serif", Georgia, "Times New Roman", serif;
      font-size: 10.5pt;
      line-height: 1.48;
      color: #111827;
      margin: 0;
      padding: 0;
      text-align: justify;
    }}
    .title-page {{
      page-break-after: always;
      padding-top: 6mm;
      text-align: center;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: space-between;
      min-height: 245mm;
    }}
    .inst-head {{
      font-size: 13pt;
      font-weight: 700;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      color: #000000;
      margin-bottom: 3pt;
    }}
    .dept-sub {{
      font-size: 11pt;
      color: #111827;
      margin-bottom: 24pt;
    }}
    .title-page h1 {{
      font-size: 21pt;
      line-height: 1.24;
      font-weight: 700;
      margin: 0 0 8pt;
      color: #164486;
    }}
    .paper-subtitle {{
      font-size: 12pt;
      font-style: italic;
      color: #111827;
      max-width: 88%;
      margin: 0 auto 20pt;
      line-height: 1.4;
    }}
    .doc-kind {{
      font-size: 14pt;
      font-weight: 700;
      color: #000000;
      margin-bottom: 4pt;
    }}
    .doc-meta {{
      font-size: 10.5pt;
      color: #111827;
      margin-bottom: 22pt;
    }}
    .degree-block {{
      margin-bottom: 18pt;
      line-height: 1.6;
    }}
    .degree-block .deg-title {{
      font-size: 13.5pt;
      font-weight: 700;
    }}
    .degree-block .deg-in {{
      font-size: 11pt;
      margin: 2pt 0;
    }}
    .degree-block .deg-branch {{
      font-size: 12.5pt;
      font-weight: 700;
      letter-spacing: 0.03em;
    }}
    .by-lbl {{
      font-size: 11pt;
      margin: 6pt 0 10pt;
    }}
    .team-heading {{
      font-size: 12.5pt;
      font-weight: 700;
      margin-bottom: 8pt;
    }}
    table.team-table {{
      margin: 0 auto 18pt;
      border-collapse: collapse;
      font-size: 11pt;
    }}
    table.team-table td {{
      padding: 2.5pt 14pt;
      text-align: left;
    }}
    table.team-table td.tm-name {{
      font-weight: 700;
    }}
    .supervisor-block {{
      margin: 6pt 0 18pt;
      line-height: 1.45;
    }}
    .sup-prefix {{
      font-size: 10.5pt;
      font-style: italic;
      color: #334155;
      margin-bottom: 3pt;
    }}
    .sup-name {{
      font-size: 12pt;
      font-weight: 700;
      color: #000000;
    }}
    .sup-role {{
      font-size: 10.5pt;
      color: #111827;
    }}
    .logo-wrap {{
      margin-top: 8pt;
      margin-bottom: 4pt;
    }}
    .logo-wrap img {{
      width: 96pt;
      height: 96pt;
      object-fit: contain;
    }}
    .abstract-box {{
      text-align: justify;
      margin: 4pt 0 14pt;
      border-top: 0.8pt solid #111827;
      border-bottom: 0.8pt solid #111827;
      padding: 9pt 4pt;
      font-size: 9.8pt;
      line-height: 1.45;
    }}
    .abstract-box strong.abstract-title {{
      display: block;
      text-align: center;
      margin-bottom: 5pt;
      font-size: 10.5pt;
    }}
    h2.sec {{
      font-size: 14pt;
      font-weight: 700;
      margin: 18pt 0 8pt;
      text-align: left;
      break-after: avoid;
    }}
    h3.subsec {{
      font-size: 11.8pt;
      font-weight: 700;
      margin: 14pt 0 6pt;
      text-align: left;
      break-after: avoid;
    }}
    h4.subsubsec {{
      font-size: 10.5pt;
      font-weight: 700;
      margin: 10pt 0 4pt;
      text-align: left;
      break-after: avoid;
    }}
    p {{ margin: 0 0 8pt; }}
    ol, ul {{ margin: 4pt 0 10pt 18pt; padding: 0; }}
    li {{ margin-bottom: 4pt; }}
    code {{
      font-family: "Cascadia Mono", "Consolas", monospace;
      font-size: 9pt;
    }}
    .eq-row {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin: 9pt 0;
      gap: 10pt;
      break-inside: avoid;
    }}
    .eq-math {{
      flex: 1;
      text-align: center;
    }}
    .eq-num {{
      font-size: 10pt;
      white-space: nowrap;
    }}
    table.booktabs {{
      width: 100%;
      border-collapse: collapse;
      margin: 6pt 0 14pt;
      font-size: 8.8pt;
      line-height: 1.32;
      break-inside: avoid;
    }}
    caption.tbl-cap {{
      caption-side: top;
      text-align: center;
      font-size: 9.5pt;
      margin-bottom: 5pt;
      color: #111827;
    }}
    table.booktabs thead th {{
      border-top: 1.2pt solid #000000;
      border-bottom: 0.75pt solid #000000;
      padding: 4.5pt 4pt;
      font-weight: 700;
      text-align: left;
      vertical-align: bottom;
    }}
    table.booktabs tbody td {{
      padding: 3.8pt 4pt;
      vertical-align: top;
    }}
    table.booktabs tbody tr:last-child td {{
      border-bottom: 1.2pt solid #000000;
    }}
    table.booktabs tfoot td {{
      border-top: 0.75pt solid #000000;
      border-bottom: 1.2pt solid #000000;
      padding: 4.5pt 4pt;
      font-weight: 700;
    }}
    .num {{ text-align: right !important; font-variant-numeric: tabular-nums; }}
    .nw {{ white-space: nowrap !important; }}
    .ctr {{ text-align: center !important; }}
    figure {{
      margin: 12pt 0 14pt;
      text-align: center;
      break-inside: avoid;
    }}
    figcaption {{
      margin-top: 5pt;
      font-size: 9.2pt;
      text-align: justify;
      color: #111827;
    }}
    .screenshot-frame {{
      border: 0.8pt solid #334155;
      padding: 3pt;
      background: #ffffff;
      display: inline-block;
      max-width: 96%;
    }}
    .screenshot-frame img {{
      width: 100%;
      height: auto;
      display: block;
    }}
    .fig-pair {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8pt;
      align-items: start;
      width: 100%;
    }}
    .fig-pair .screenshot-frame {{
      max-width: 100%;
      width: 100%;
    }}
    .katex {{ font-size: 1em; }}
    .ref-list {{
      font-size: 9.2pt;
      line-height: 1.42;
      padding-left: 16pt;
    }}
    .page-break {{ page-break-before: always; }}
  </style>
</head>
<body>

  <!-- ==================== PAGE 1: INSTITUTIONAL COVER PAGE ==================== -->
  <section class="title-page">
    <div style="width: 100%;">
      <div class="inst-head">NATIONAL INSTITUTE OF TECHNOLOGY PATNA</div>
      <div class="dept-sub">Department of Computer Science and Engineering</div>

      <h1>ErgoLift: Enhancing Risk Score via<br/>Mechanical and Physics-Based Factors</h1>
      <div class="paper-subtitle">
        Physics-Informed, Weight-Aware, and Autonomous Vision-Based Ergonomic Risk Assessment Using Strictly Causal ST-GCN
      </div>

      <div class="doc-kind">Research Paper</div>
      <div class="doc-meta">Academic Year 2023–2027 &middot; December 2026</div>

      <div class="degree-block">
        <div class="deg-title">Bachelor of Technology</div>
        <div class="deg-in">in</div>
        <div class="deg-branch">COMPUTER SCIENCE AND ENGINEERING</div>
      </div>

      <div class="by-lbl">by</div>

      <div class="team-heading">Project Team</div>
      <table class="team-table">
        <tbody>
          <tr><td class="tm-name">Ashutosh Prajapati</td><td>Roll No. 2306108</td></tr>
          <tr><td class="tm-name">Ujjawal Kumar</td><td>Roll No. 2306118</td></tr>
          <tr><td class="tm-name">Shubham Chaudhary</td><td>Roll No. 2306154</td></tr>
        </tbody>
      </table>

      <div class="supervisor-block">
        <div class="sup-prefix">Under the Guidance of</div>
        <div class="sup-name">Dr. Krishan Kumar Sethi</div>
        <div class="sup-role">Assistant Professor</div>
        <div class="sup-role">Computer Science and Engineering</div>
      </div>
    </div>

    <div class="logo-wrap">
      <img src="{LOGO_IMG_URI}" alt="National Institute of Technology Patna Seal" />
    </div>
  </section>

  <!-- ==================== PAGE 2+: ABSTRACT & PAPER CONTENT ==================== -->
  <div class="abstract-box">
    <strong class="abstract-title">Abstract</strong>
    Purely kinematic ergonomic risk models infer spinal loading from joint angles alone, leaving unloaded posture and heavy load handling indistinguishable. This paper presents Part II of <em>ErgoLift</em>, integrating five vision-compatible classical mechanics formulations—Density–Volume static mass ($m = \\rho L W H$), Newton’s Second Law dynamic lifting force ($F_{{\\text{{dyn}}}} = m(g + a_y)$), L5/S1 lumbar lever equilibrium ($\\tau_{{\\text{{dyn}}}} = F_{{\\text{{dyn}}}} r$), Work–Energy concentric lifting power ($P_{{\\text{{mech}}}} = F_{{\\text{{dyn}}}} v_{{\\text{{up}}}}$), and palmar grip contact pressure ($P_{{\\text{{palm}}}} = F_{{\\text{{dyn}}}} / A_{{\\text{{palm}}}}$)—into a closed-form bounded Compact Risk Score $\\text{{Risk}}(t) \\in [0, 100]$. We further introduce: (i) a Stage 1–4 multi-camera CCTV preprocessing pipeline harmonizing mixed $25/30\\text{{ FPS}}$ streams to $10\\text{{ Hz}}$ root-centered spans with occlusion gating; (ii) an autonomous monocular vision weight-estimation module combining MediaPipe <code>PoseLandmarker</code> self-calibration ($s_{{\\text{{m/px}}}}$), <code>ObjectDetector</code> (<code>efficientdet_lite0</code>), and inter-wrist ROI contour bounds so load mass is recovered dynamically without predefined labels; and (iii) a strictly causal Physics-Informed Spatial-Temporal Graph Convolutional Network (<code>CausalPhysicsSTGCN</code>, left-padding $k_t - 1 = 4$). Evaluated with zero worker overlap (<code>W01–W03</code> train, unseen <code>W04</code> test), <code>CausalPhysicsSTGCN</code> achieves <strong>{acc_pct:.2f}%</strong> risk-band accuracy (observed Macro-F1 = <strong>{f1_val:.4f}</strong>, Compact Score MAE = <strong>{mae_val:.2f}/100</strong>), while real-time webcam verification confirms autonomous multi-object mass estimation and responsive torque/pressure alerting.
  </div>

  <!-- ==================== SECTION 1: PART II ==================== -->
  <h2 class="sec">1 &nbsp; Part II: Enhancing Risk Score via Mechanical and Physics-Based Factors</h2>
  <p>The skeleton-only framework presented in Part I evaluates ergonomic risk purely from joint trajectories and posture angles. While kinematic posture is a necessary indicator of musculoskeletal strain, it is physically incomplete for industrial lifting. Two workers can exhibit identical trunk flexion and knee angles while lifting vastly different loads—for example, an empty cardboard carton ($0\\text{{ kg}}$) versus a dense industrial crate ($18\\text{{ kg}}$)—resulting in completely different spinal compression and injury risk.</p>
  <p>To overcome this limitation and enable real-time deployment on standard factory CCTV and webcam streams, Part II extends ErgoLift into a <strong>physics-informed, weight-aware, and strictly causal</strong> risk assessment system built on a $15$-joint MediaPipe $3\\text{{D}}$ pose schema (<code>nose</code>, bilateral <code>shoulder</code>, <code>elbow</code>, <code>wrist</code>, <code>hip</code>, <code>knee</code>, <code>ankle</code>, and <code>foot</code>).</p>

  <h3 class="subsec">1.1 &nbsp; Why Posture Alone Is Insufficient</h3>
  <p>Ergonomic injury during manual material handling is governed by the interaction of six physical quantities:</p>
  <ol>
    <li><strong>Static Object Mass ($m$):</strong> The baseline gravitational load determined by object material density and $3\\text{{D}}$ volume.</li>
    <li><strong>Dynamic Acceleration Force ($F_{{\\text{{dyn}}}}$):</strong> The inertial force spike generated when a worker jerks or accelerates a load rapidly upward.</li>
    <li><strong>Lumbar Bending Moment ($\\tau_{{\\text{{dyn}}}}$):</strong> The rotational torque at the L5/S1 lower-back joint, which scales linearly with horizontal reach distance ($r$).</li>
    <li><strong>Mechanical Lifting Power ($P_{{\\text{{mech}}}}$):</strong> The instantaneous rate of mechanical work performed against gravity and inertia.</li>
    <li><strong>Hand Contact Pressure ($P_{{\\text{{palm}}}}$):</strong> The localized stress distributed across the worker’s palms during gripping.</li>
    <li><strong>Trunk Inclination Under Load ($\\theta_{{\\text{{trunk}}}}$):</strong> Forward torso flexion, which shifts the upper-body center of mass anteriorly and compounds lumbar shear.</li>
  </ol>

  <h3 class="subsec">1.2 &nbsp; Survey of Physical Weight-Estimation Principles</h3>
  <p>In classical mechanics, an object’s mass or gravitational weight ($W = m \\cdot g$) can be determined through multiple physical laws depending on the available sensing modality (Table 1). Because factory CCTV environments lack embedded floor scales (Hooke’s Law) or fluid immersion (Buoyancy), ErgoLift adopts the five vision-compatible mechanical formulations detailed below.</p>

  <table class="booktabs">
    <caption class="tbl-cap">Table 1: Physical Principles for Object Weight and Load Mechanics Estimation</caption>
    <thead>
      <tr>
        <th>Physics Principle</th>
        <th>Governing Formula</th>
        <th>Measured Quantities</th>
        <th>Industrial / Vision Role</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>Density &amp; Volume</td><td>$W = \\rho \\cdot V \\cdot g$</td><td>Material density ($\\rho$), $3\\text{{D}}$ volume ($L\\times W\\times H$)</td><td>Vision-based estimation via CCTV/depth + SKU table</td></tr>
      <tr><td>Newton’s 2nd Law</td><td>$F_{{\\text{{dyn}}}} = m(g + a_y)$</td><td>Mass ($m$), upward acceleration ($a_y$)</td><td>Dynamic effective weight during fast or jerky lifts</td></tr>
      <tr><td>Lever Equilibrium</td><td>$\\tau = F_{{\\text{{dyn}}}} \\cdot r$</td><td>Applied force ($F_{{\\text{{dyn}}}}$), horizontal reach ($r$)</td><td>Inverse dynamics at the lumbar L5/S1 joint</td></tr>
      <tr><td>Work–Energy Theorem</td><td>$P = F_{{\\text{{dyn}}}} \\cdot v_y$</td><td>Dynamic force ($F_{{\\text{{dyn}}}}$), lift velocity ($v_y$)</td><td>Instantaneous mechanical effort and fatigue rate</td></tr>
      <tr><td>Pressure &amp; Area</td><td>$P = F / A$</td><td>Force ($F$), contact area ($A$)</td><td>Floor pallet load and two-hand palm grip stress</td></tr>
      <tr><td>Hooke’s Law</td><td>$W = k \\cdot \\Delta x$</td><td>Spring constant ($k$), deflection ($\\Delta x$)</td><td>Embedded floor scales and strain-gauge load cells</td></tr>
      <tr><td>Archimedes’ Principle</td><td>$W = \\rho_{{\\text{{fluid}}}} V_{{\\text{{disp}}}} g$</td><td>Fluid density ($\\rho_{{\\text{{fluid}}}}$), displaced volume</td><td>Weighing submerged or irregular bulk cargo</td></tr>
    </tbody>
  </table>

  <h3 class="subsec">1.3 &nbsp; Factor 1: Static Mass and Weight via Density–Volume Formulation</h3>
  <h4 class="subsubsec">1.3.1 &nbsp; Theoretical Foundation and Derivation</h4>
  <p>A standard monocular or depth-assisted RGB camera cannot directly sense gravitational force. However, in warehouse and manufacturing environments, carried items belong to known Stock Keeping Units (SKUs) or standard material classes whose bulk material density $\\rho\\ (\\text{{kg/m}}^3)$ is known from an industrial reference table. Given $3\\text{{D}}$ bounding-box dimensions length $L$, width $W$, and height $H$ (in meters), the enclosed $3\\text{{D}}$ volume $V$, static mass $m$, and static weight $W_{{\\text{{static}}}}$ ($g = 9.81\\text{{ m/s}}^2$) are:</p>
  <div class="eq-row"><div class="eq-math">$$V = L \\cdot W \\cdot H \\quad [\\text{{m}}^3]$$</div><div class="eq-num">(1)</div></div>
  <div class="eq-row"><div class="eq-math">$$m = \\rho \\cdot V = \\rho \\cdot L \\cdot W \\cdot H \\quad [\\text{{kg}}]$$</div><div class="eq-num">(2)</div></div>
  <div class="eq-row"><div class="eq-math">$$W_{{\\text{{static}}}} = m \\cdot g = \\rho \\cdot L \\cdot W \\cdot H \\cdot g \\quad [\\text{{N}}]$$</div><div class="eq-num">(3)</div></div>

  <h4 class="subsubsec">1.3.2 &nbsp; Handling Vision Sensor Noise &amp; CCTV Verification</h4>
  <p>Per-frame $3\\text{{D}}$ bounding-box estimates exhibit small measurement jitter ($\\pm 2\\text{{ mm}}$), which propagates cubically into $V(t)$. Computing $m(t)$ frame-by-frame and evaluating its running span mean suppresses high-frequency jitter while preserving load transitions. Table 2 verifies static mass across the $6$-video industrial CCTV benchmark (<code>VID_01</code>–<code>VID_06</code>).</p>

  <table class="booktabs">
    <caption class="tbl-cap">Table 2: Factor 1 Verification: Density–Volume Static Mass and Weight (<code>VID_01</code>–<code>VID_06</code>)</caption>
    <thead>
      <tr>
        <th>Video ID</th>
        <th class="num">Frames</th>
        <th class="num">Density $\\rho$ ($\\text{{kg/m}}^3$)</th>
        <th class="num">Avg Vol. $V$ ($\\text{{m}}^3$)</th>
        <th class="num">Static Mass $m$ (kg)</th>
        <th class="num">Static Weight $W_{{\\text{{static}}}}$ (N)</th>
      </tr>
    </thead>
    <tbody>
      <tr><td><code>VID_01</code></td><td class="num">450</td><td class="num">250.0</td><td class="num">0.0300</td><td class="num">7.51</td><td class="num">73.64</td></tr>
      <tr><td><code>VID_02</code></td><td class="num">450</td><td class="num">400.0</td><td class="num">0.0375</td><td class="num">15.01</td><td class="num">147.27</td></tr>
      <tr><td><code>VID_03</code></td><td class="num">362</td><td class="num">400.0</td><td class="num">0.0300</td><td class="num">12.00</td><td class="num">117.75</td></tr>
      <tr><td><code>VID_04</code></td><td class="num">375</td><td class="num">600.0</td><td class="num">0.0300</td><td class="num">18.01</td><td class="num">176.73</td></tr>
      <tr><td><code>VID_05</code></td><td class="num">450</td><td class="num">0.0</td><td class="num">0.0000</td><td class="num">0.00</td><td class="num">0.00</td></tr>
      <tr><td><code>VID_06</code></td><td class="num">437</td><td class="num">400.0</td><td class="num">0.0275</td><td class="num">10.99</td><td class="num">107.85</td></tr>
    </tbody>
  </table>

  <h3 class="subsec">1.4 &nbsp; Factor 2: Dynamic Lifting Force and Effective Mass (Newton’s Second Law)</h3>
  <p>Static mass ignores inertial spikes during brisk upward lifting. Let $y_{{\\text{{wr}}}}(t)$ denote the $+Y$-upward wrist midpoint position, causally smoothed with an Exponential Moving Average ($\\alpha = 0.35$). For valid consecutive frames satisfying $10^{{-4}}\\text{{ s}} &lt; \\Delta t \\le 0.30\\text{{ s}}$, vertical velocity $v_y(t)$, causally smoothed acceleration $a_y(t)$, dynamic lifting force $F_{{\\text{{dyn}}}}(t)$, and dynamic effective mass $m_{{\\text{{eff}}}}(t)$ are:</p>
  <div class="eq-row"><div class="eq-math">$$y_{{\\text{{wr}}}}(t) = \\frac{{y_{{\\text{{l\\_wrist}}}}(t) + y_{{\\text{{r\\_wrist}}}}(t)}}{{2}}$$</div><div class="eq-num">(4)</div></div>
  <div class="eq-row"><div class="eq-math">$$v_y(t) = \\frac{{y_{{\\text{{wr}}}}(t) - y_{{\\text{{wr}}}}(t - \\Delta t)}}{{\\Delta t}}, \\qquad a_y(t) = \\operatorname{{clip}}\\left(\\frac{{\\tilde{{v}}_y(t) - \\tilde{{v}}_y(t - \\Delta t)}}{{\\Delta t}}, -6.0, +6.0\\right)$$</div><div class="eq-num">(5)</div></div>
  <div class="eq-row"><div class="eq-math">$$F_{{\\text{{dyn}}}}(t) = \\max\\big(0,\\, m\\cdot (g + a_y(t))\\big)\\ [\\text{{N}}], \\qquad m_{{\\text{{eff}}}}(t) = \\frac{{F_{{\\text{{dyn}}}}(t)}}{{g}} = \\max\\left(0,\\, m\\left(1 + \\frac{{a_y(t)}}{{g}}\\right)\\right)\\ [\\text{{kg}}]$$</div><div class="eq-num">(6–7)</div></div>
  <p>Table 3 illustrates how upward inertial acceleration raises <code>VID_04</code> ($18.01\\text{{ kg}}$ static) to $291.60\\text{{ N}}$ ($29.72\\text{{ kg}}$ equivalent) and pushes <code>VID_02</code> ($15.01\\text{{ kg}}$) dynamically past the $23\\text{{ kg}}$ NIOSH limit ($24.13\\text{{ kg}}$).</p>

  <table class="booktabs">
    <caption class="tbl-cap">Table 3: Factor 2 Verification: Static Weight vs. Peak Dynamic Force and Effective Mass</caption>
    <thead>
      <tr>
        <th>Video ID</th>
        <th class="num">Static Mass $m$ (kg)</th>
        <th class="num">Max $a_y$ ($\\text{{m/s}}^2$)</th>
        <th class="num">Static Weight (N)</th>
        <th class="num">Peak $F_{{\\text{{dyn}}}}$ (N)</th>
        <th class="num">Peak $m_{{\\text{{eff}}}}$ (kg)</th>
      </tr>
    </thead>
    <tbody>
      <tr><td><code>VID_01</code></td><td class="num">7.51</td><td class="num">6.0</td><td class="num">73.64</td><td class="num">116.87</td><td class="num">11.91</td></tr>
      <tr><td><code>VID_02</code></td><td class="num">15.01</td><td class="num">6.0</td><td class="num">147.27</td><td class="num">236.71</td><td class="num">24.13</td></tr>
      <tr><td><code>VID_03</code></td><td class="num">12.00</td><td class="num">6.0</td><td class="num">117.75</td><td class="num">191.17</td><td class="num">19.49</td></tr>
      <tr><td><code>VID_04</code></td><td class="num">18.01</td><td class="num">6.0</td><td class="num">176.73</td><td class="num">291.60</td><td class="num">29.72</td></tr>
      <tr><td><code>VID_05</code></td><td class="num">0.00</td><td class="num">6.0</td><td class="num">0.00</td><td class="num">0.00</td><td class="num">0.00</td></tr>
      <tr><td><code>VID_06</code></td><td class="num">10.99</td><td class="num">6.0</td><td class="num">107.85</td><td class="num">177.59</td><td class="num">18.10</td></tr>
    </tbody>
  </table>

  <h3 class="subsec">1.5 &nbsp; Factor 3: Lumbar L5/S1 Torque via Lever Equilibrium (Inverse Dynamics)</h3>
  <p>Rotational bending moment at the lumbosacral disc (L5/S1, approximated by the hip midpoint) depends jointly on vertical force $F_{{\\text{{dyn}}}}$ and horizontal lever arm $r(t)$ on the floor $(XZ)$ plane:</p>
  <div class="eq-row"><div class="eq-math">$$r(t) = \\operatorname{{clip}}\\left(\\sqrt{{(x_{{\\text{{wr}}}}(t)-x_{{\\text{{hp}}}}(t))^2 + (z_{{\\text{{wr}}}}(t)-z_{{\\text{{hp}}}}(t))^2}},\\, 0.15,\\, 0.85\\right)\\ [\\text{{m}}]$$</div><div class="eq-num">(8)</div></div>
  <div class="eq-row"><div class="eq-math">$$\\tau_{{\\text{{static}}}}(t) = W_{{\\text{{static}}}}\\cdot r(t), \\qquad \\tau_{{\\text{{dyn}}}}(t) = F_{{\\text{{dyn}}}}(t)\\cdot r(t)\\ [\\text{{N}}\\cdot\\text{{m}}]$$</div><div class="eq-num">(9)</div></div>
  <p>Since the erector spinae back muscles act with an internal anatomical moment arm of $r_{{\\text{{muscle}}}} \\approx 0.05\\text{{ m}}$, opposing muscle tension scales as $F_{{\\text{{muscle}}}} \\approx \\tau_{{\\text{{dyn}}}} / 0.05 = 20\\,\\tau_{{\\text{{dyn}}}}$, adding roughly $200\\text{{ N}}$ of lumbar compression per $10\\text{{ N}}\\cdot\\text{{m}}$ external torque. Table 4 summarizes reach and lumbar torque against the $150\\text{{ N}}\\cdot\\text{{m}}$ threshold.</p>

  <table class="booktabs">
    <caption class="tbl-cap">Table 4: Factor 3 Verification: Horizontal Lever Arm and Lumbar L5/S1 Torque</caption>
    <thead>
      <tr>
        <th>Video ID</th>
        <th class="num">Avg $r$ (m)</th>
        <th class="num">Peak Static ($\\text{{N}}\\cdot\\text{{m}}$)</th>
        <th class="num">Peak Dyn. ($\\text{{N}}\\cdot\\text{{m}}$)</th>
        <th>Status vs. $150\\text{{ N}}\\cdot\\text{{m}}$ Limit</th>
      </tr>
    </thead>
    <tbody>
      <tr><td><code>VID_01</code></td><td class="num">0.42</td><td class="num">51.14</td><td class="num">61.53</td><td>Within Safe Limit</td></tr>
      <tr><td><code>VID_02</code></td><td class="num">0.54</td><td class="num">128.23</td><td class="num">162.48</td><td>Exceeds Limit ($+8.3\%$)</td></tr>
      <tr><td><code>VID_03</code></td><td class="num">0.50</td><td class="num">102.16</td><td class="num">140.32</td><td>Near Limit (Warning)</td></tr>
      <tr><td><code>VID_04</code></td><td class="num">0.55</td><td class="num">154.35</td><td class="num">245.24</td><td>Severe Overload ($+63.5\%$)</td></tr>
      <tr><td><code>VID_05</code></td><td class="num">0.23</td><td class="num">0.00</td><td class="num">0.00</td><td>No Load</td></tr>
      <tr><td><code>VID_06</code></td><td class="num">0.49</td><td class="num">93.93</td><td class="num">148.56</td><td>Borderline Limit</td></tr>
    </tbody>
  </table>

  <h3 class="subsec">1.6 &nbsp; Factor 4: Mechanical Work, Energy, and Lifting Power</h3>
  <p>Repetitive lifting induces muscular fatigue governed by transferred mechanical energy and concentric exertion rate. With vertical hand elevation $h(t) = \\operatorname{{clip}}(y_{{\\text{{wr}}}}(t) - y_{{\\text{{an}}}}(t), 0.05, 1.80)\\text{{ m}}$ above ankles:</p>
  <div class="eq-row"><div class="eq-math">$$E_p(t) = m g h(t), \\qquad E_k(t) = \\tfrac{{1}}{{2}} m v_y(t)^2\\ [\\text{{J}}], \\qquad P_{{\\text{{mech}}}}(t) = \\max\\big(0, F_{{\\text{{dyn}}}}(t)\\cdot \\max(0, v_y(t))\\big)\\ [\\text{{W}}]$$</div><div class="eq-num">(10–12)</div></div>

  <table class="booktabs">
    <caption class="tbl-cap">Table 5: Factor 4 Verification: Gravitational Potential Energy and Peak Mechanical Lifting Power</caption>
    <thead>
      <tr>
        <th>Video ID</th>
        <th class="num">Mass $m$ (kg)</th>
        <th class="num">Max $E_p$ (J)</th>
        <th class="num">Peak $P_{{\\text{{mech}}}}$ (W)</th>
        <th>Exertion Level vs. $250\\text{{ W}}$</th>
      </tr>
    </thead>
    <tbody>
      <tr><td><code>VID_01</code></td><td class="num">7.51</td><td class="num">73.81</td><td class="num">51.07</td><td>Low Exertion</td></tr>
      <tr><td><code>VID_02</code></td><td class="num">15.01</td><td class="num">155.25</td><td class="num">189.13</td><td>Moderate–High</td></tr>
      <tr><td><code>VID_03</code></td><td class="num">12.00</td><td class="num">120.27</td><td class="num">148.88</td><td>Moderate</td></tr>
      <tr><td><code>VID_04</code></td><td class="num">18.01</td><td class="num">182.94</td><td class="num">406.88</td><td>Severe Spike ($+62.8\%$)</td></tr>
      <tr><td><code>VID_05</code></td><td class="num">0.00</td><td class="num">0.00</td><td class="num">0.00</td><td>Idle / No Load</td></tr>
      <tr><td><code>VID_06</code></td><td class="num">10.99</td><td class="num">110.29</td><td class="num">209.72</td><td>High Velocity Lift</td></tr>
    </tbody>
  </table>

  <h3 class="subsec">1.7 &nbsp; Factor 5: Contact Pressure and 3D Trunk Inclination Kinematics</h3>
  <p>Static floor pallet pressure $P_{{\\text{{base}}}} = W_{{\\text{{static}}}}/(L\\cdot W) = \\rho g H$ characterizes ambient resting load, while two-handed adult palm contact area ($A_{{\\text{{palm}}}} \\approx 0.018\\text{{ m}}^2$) governs localized palmar tissue stress $P_{{\\text{{palm, dyn}}}}(t)$ (alert limit $15\\text{{ kPa}}$). Trunk forward flexion $\\theta_{{\\text{{trunk}}}}(t)$ measures angle between $\\mathbf{{v}}_{{\\text{{trunk}}}} = \\mathbf{{p}}_{{\\text{{mid\\_sh}}}} - \\mathbf{{p}}_{{\\text{{mid\\_hp}}}}$ and vertical $\\hat{{\\mathbf{{y}}}} = (0, 1, 0)$:</p>
  <div class="eq-row"><div class="eq-math">$$P_{{\\text{{base}}}} = \\rho g H\\ [\\text{{Pa}}], \\qquad P_{{\\text{{palm, dyn}}}}(t) = \\frac{{F_{{\\text{{dyn}}}}(t)}}{{1000\\, A_{{\\text{{palm}}}}}}\\ [\\text{{kPa}}], \\qquad \\theta_{{\\text{{trunk}}}}(t) = \\arccos\\!\\left(\\operatorname{{clip}}\\!\\left(\\frac{{\\mathbf{{v}}_{{\\text{{trunk}}}}\\cdot\\hat{{\\mathbf{{y}}}}}}{{\\|\\mathbf{{v}}_{{\\text{{trunk}}}}\\|+10^{{-8}}}},-1,1\\right)\\right)\\!\\frac{{180}}{{\\pi}}$$</div><div class="eq-num">(13–15)</div></div>

  <figure>
    {fig1}
    <figcaption>Figure 1: Physics dependency comparison computed on <code>raw_cctv_worker_pose_data.csv</code> across <code>VID_01</code>–<code>VID_06</code>: Static vs. Peak Dynamic Effective Mass, Peak L5/S1 Lumbar Torque, and Peak Two-Hand Palm Contact Pressure.</figcaption>
  </figure>

  <h3 class="subsec">1.8 &nbsp; Unified Compact Physics-Driven Risk Score Formula</h3>
  <p>Normalizing all six incompatible SI quantities against their ergonomic safety limits ($23\\text{{ kg}}$, $23g\\text{{ N}}$, $150\\text{{ N}}\\cdot\\text{{m}}$, $250\\text{{ W}}$, $15,000\\text{{ Pa}}$, and $60^\\circ$ gated by $\\mathbb{{I}}(m &gt; 0.1)$) and factoring $F_{{\\text{{dyn}}}}$ gives a unitless, strictly bounded $0\\text{{–}}100$ score:</p>
  <div class="eq-row"><div class="eq-math">$$\\text{{Risk}}(t) = 100\\cdot\\operatorname{{clip}}\\!\\left(0.10\\frac{{m}}{{23}} + F_{{\\text{{dyn}}}}\\!\\left[\\frac{{0.25}}{{23g}} + \\frac{{0.30\\, r}}{{150}} + \\frac{{0.10\\, v_{{\\text{{up}}}}}}{{250}} + \\frac{{0.10}}{{15000\\, A_{{\\text{{palm}}}}}}\\right] + 0.15\\frac{{\\theta_{{\\text{{trunk}}}}}}{{60}}\\,\\mathbb{{I}}(m&gt;0.1),\\, 0,\\, 1\\right)$$</div><div class="eq-num">(16)</div></div>
  <div class="eq-row"><div class="eq-math">$$\\text{{Risk Band}}(t) = \\begin{{cases}} \\text{{Safe}}, &amp; \\text{{Risk}}(t) &lt; 35.0 \\\\ \\text{{Warning}}, &amp; 35.0 \\le \\text{{Risk}}(t) &lt; 65.0 \\\\ \\text{{High Risk}}, &amp; \\text{{Risk}}(t) \\ge 65.0 \\end{{cases}}$$</div><div class="eq-num">(17)</div></div>

  <table class="booktabs">
    <caption class="tbl-cap">Table 6: Convex Weight Allocation and Safety Thresholds in Eq. (16)</caption>
    <thead>
      <tr><th>Mechanical Term</th><th class="num">Weight ($w_i$)</th><th class="num">Safety Limit</th><th>Biomechanical Justification</th></tr>
    </thead>
    <tbody>
      <tr><td>Lumbar Torque ($\\tau_{{\\text{{dyn}}}}$)</td><td class="num">0.30</td><td class="num">$150\\text{{ N}}\\cdot\\text{{m}}$</td><td>Primary driver of L5/S1 disc compression</td></tr>
      <tr><td>Dynamic Load ($F_{{\\text{{dyn}}}}$)</td><td class="num">0.25</td><td class="num">$23g\\text{{ N}}$</td><td>Inertial spikes from fast or jerky lifting</td></tr>
      <tr><td>Trunk Flexion ($\\theta_{{\\text{{trunk}}}}$)</td><td class="num">0.15</td><td class="num">$60^\\circ$ (gated)</td><td>Anterior center-of-mass shift under load</td></tr>
      <tr><td>Static Mass ($m$)</td><td class="num">0.10</td><td class="num">$23\\text{{ kg}}$</td><td>Baseline NIOSH gravitational load constant</td></tr>
      <tr><td>Lift Power ($P_{{\\text{{mech}}}}$)</td><td class="num">0.10</td><td class="num">$250\\text{{ W}}$</td><td>Explosive concentric exertion and fatigue rate</td></tr>
      <tr><td>Palm Pressure ($P_{{\\text{{palm}}}}$)</td><td class="num">0.10</td><td class="num">$15\\text{{ kPa}}$</td><td>Localized palmar compression and grip slip risk</td></tr>
    </tbody>
    <tfoot><tr><td>Total Composition</td><td class="num">1.00</td><td class="num">0–100 Scale</td><td>Bounded composite ergonomic risk index</td></tr></tfoot>
  </table>

  <h3 class="subsec">1.9 &nbsp; Experimental Synthesis Across CCTV Benchmark Clips</h3>
  <figure>
    {fig2}
    <figcaption>Figure 2: Four-panel physics synthesis across <code>VID_01</code>–<code>VID_06</code> confirming peak mechanical burden in <code>VID_04</code> ($F_{{\\text{{dyn}}}}=284.74\\text{{ N}}$, $\\tau_{{\\text{{dyn}}}}=242.03\\text{{ N}}\\cdot\\text{{m}}$, $\\theta_{{\\text{{trunk}}}}=63.4^\\circ$) vs. zero load-dependent burden in <code>VID_05</code>.</figcaption>
  </figure>

  <!-- ==================== NEW CONTINUATION SECTIONS ==================== -->
  <h2 class="sec">1.10 &nbsp; Multi-Camera CCTV Ingestion and Stage 1–4 Preprocessing Pipeline</h2>
  <p>Real factory CCTV deployments introduce heterogeneous frame rates, detector drop-outs, limb occlusions, and arbitrary camera-to-worker offsets. In our deployed software pipeline (<code>cctv_pipeline.py</code>), raw $3\\text{{D}}$ pose CSV streams (<code>raw_cctv_worker_pose_data.csv</code>, {RAW_AUDIT['raw_frames_total']:,} frames across {RAW_AUDIT['raw_columns']} columns covering cameras <code>CAM_01</code>–<code>CAM_03</code> and workers <code>W01</code>–<code>W04</code> at mixed $25/30\\text{{ FPS}}$) undergo four deterministic stages prior to risk assessment and neural training:</p>
  <ol>
    <li><strong>Stage 1 — Automated Dataset Audit:</strong> Scans all frames to isolate complete pose detector failures (NaN rows: {RAW_AUDIT['nan_rows_total']}), partial-limb occlusions where any of the $10$ essential lifting joints exhibits detection confidence $\\text{{vis}} &lt; 0.50$ ({RAW_AUDIT['occluded_rows_total']} raw frames in <code>VID_06</code>), and transmission frame-drop gaps exceeding $\\Delta t &gt; 0.30\\text{{ s}}$ ({RAW_AUDIT['gaps_total']} gaps across <code>VID_03</code> and <code>VID_06</code>).</li>
    <li><strong>Stage 2 — Continuous Span Splitting, Resampling &amp; Root-Centering:</strong> Drops NaN failures, partitions tracks wherever $\\Delta t &gt; 0.30\\text{{ s}}$ into {RAW_AUDIT['stage2']['continuous_spans']} continuous spans (preventing false derivative spikes across time discontinuities), linearly resamples mixed $25/30\\text{{ FPS}}$ sequences onto a uniform $10\\text{{ Hz}}$ grid ({RAW_AUDIT['stage2']['total_10hz_frames']} frames), applies a zero-lag Savitzky–Golay polynomial denoiser ($\\text{{window}}=7$, $\\text{{order}}=2$), enforces the $10$-joint visibility gate (producing {RAW_AUDIT['stage2']['valid_10hz_frames']} valid frames and safely suppressing {RAW_AUDIT['stage2']['occluded_10hz_frames']} occluded frames), and subtracts the instantaneous mid-hip root $\\frac{{1}}{{2}}(\\mathbf{{p}}_{{\\text{{l\\_hip}}}} + \\mathbf{{p}}_{{\\text{{r\\_hip}}}})$ across all $15$ joints ($0$ remaining NaNs).</li>
    <li><strong>Stage 3 — Biomechanical &amp; Revised NIOSH (RNLE) Engine:</strong> Computes $3\\text{{D}}$ trunk inclination, bilateral knee flexion, elbow angle, horizontal torso twist, spine/wrist speeds, reach $H \\in [25, 63]\\text{{ cm}}$, hand elevation $V$, phase segmentation (<code>Idle</code> vs. <code>Active_Lift</code>), Recommended Weight Limit $\\text{{RWL}} = 23\\cdot HM\\cdot VM\\cdot DM\\cdot AM\\cdot FM\\cdot CM$, Lifting Index $\\text{{LI}} = m / \\text{{RWL}}$, and REBA load/shock penalties.</li>
    <li><strong>Stage 4 — Physics Feature Extraction &amp; Causal Inference:</strong> Evaluates Eq. (1)–(17) alongside neural inference from both Weight-Aware <code>ST-GCN v5</code> and the new <code>CausalPhysicsSTGCN</code>.</li>
  </ol>

  <table class="booktabs">
    <caption class="tbl-cap">Table 7: Stage 1–4 Multi-Camera Dataset Audit &amp; Neural Consistency Across <code>VID_01</code>–<code>VID_06</code></caption>
    <thead>
      <tr>
        <th>Video</th><th>Cam / Worker</th><th class="num">FPS</th><th class="num">Raw</th><th class="num">NaN</th><th class="num">Occ.</th><th class="num">Gaps</th><th class="num">10 Hz Valid</th><th class="num">V5 Match</th><th class="num">Phys AI Acc (MAE)</th>
      </tr>
    </thead>
    <tbody>
      {table7}
    </tbody>
  </table>

  <h2 class="sec">1.11 &nbsp; Autonomous Vision-Based Object Weight Estimation (Auto-Detect Vision)</h2>
  <p>A critical limitation of manual or preset weight entry in industrial monitoring is that workers routinely handle objects of varying mass without scanning a barcode or typing a mass value into a terminal. To eliminate reliance on predefined mass inputs during live operation, we designed and deployed an <strong>Autonomous Vision-Based Weight Estimator</strong> (<code>visionWeight.js</code>) operating directly inside the monocular webcam pipeline at real-time frame rates with zero hardcoded weights.</p>

  <h3 class="subsec">1.11.1 &nbsp; Self-Calibrating Metric Camera Scale Factor</h3>
  <p>Because an uncalibrated $2\\text{{D}}$ bounding box measures pixels rather than meters, a perspective invariant conversion scale $s_{{\\text{{m/px}}}}(t)$ is calibrated frame-by-frame from the ratio between MediaPipe $3\\text{{D}}$ world landmark distances and $2\\text{{D}}$ image pixel distances across visible human anthropometric baselines $\\mathcal{{B}} = \\{{(11,12),\\, (11,13),\\, (12,14),\\, (11,23),\\, (12,24)\\}}$ (bilateral shoulders, upper arms, and torso columns) whose joint visibilities satisfy $\\min(v_a, v_b) \\ge 0.45$:</p>
  <div class="eq-row"><div class="eq-math">$$s_{{\\text{{raw}}}}(t) = \\operatorname{{median}}_{{(a,b)\\in\\mathcal{{B}}}}\\!\\left(\\frac{{\\|\\mathbf{{p}}^{{3\\text{{D}}}}_a(t) - \\mathbf{{p}}^{{3\\text{{D}}}}_b(t)\\|_2}}{{\\|\\mathbf{{p}}^{{2\\text{{D}}}}_a(t) - \\mathbf{{p}}^{{2\\text{{D}}}}_b(t)\\|_{{\\text{{px}}}}}}\\right), \\qquad s_{{\\text{{m/px}}}}(t) = 0.25\\,\\operatorname{{clip}}(s_{{\\text{{raw}}}},\\, 3.5\\times 10^{{-4}},\\, 8.5\\times 10^{{-3}}) + 0.75\\, s_{{\\text{{m/px}}}}(t-1)$$</div><div class="eq-num">(18)</div></div>

  <h3 class="subsec">1.11.2 &nbsp; Dual-Path Object Volume and Bulk-Density Inference</h3>
  <p>Running in parallel with <code>PoseLandmarker</code>, the client executes MediaPipe’s quantized <code>ObjectDetector</code> (<code>efficientdet_lite0.tflite</code>, int8) at $\\sim 5.5\\text{{ Hz}}$ ($180\\text{{ ms}}$ stride) to localize candidate non-person objects near the worker’s wrists ($15, 16$) and index fingertips ($19, 20$). Two complementary estimation branches ensure coverage for both recognized objects and plain unmarked shipping boxes:</p>
  <ol>
    <li><strong>Path A — Semantic ObjectDetector Class Match:</strong> Each non-person detection box $(x_0, y_0, w_{{\\text{{px}}}}, h_{{\\text{{px}}}})$ overlapping a visible hand landmark within an adaptive padding $\\delta = \\max(36\\text{{ px}},\\, 0.24\\max(w_{{\\text{{px}}}}, h_{{\\text{{px}}}}))$ is matched by nearest hand-to-centroid proximity. Object class $\\mathcal{{C}}$ maps to a bulk density $\\rho_{{\\mathcal{{C}}}}$ and geometric depth-to-width aspect ratio $r_{{\\text{{depth}}}}$ (Table 8), yielding metric volume and instantaneous mass:
      <div class="eq-row"><div class="eq-math">$$W = w_{{\\text{{px}}}}\\cdot s_{{\\text{{m/px}}}}, \\quad H = h_{{\\text{{px}}}}\\cdot s_{{\\text{{m/px}}}}, \\quad L = W\\cdot r_{{\\text{{depth}}}}, \\qquad \\hat{{m}}_{{\\text{{inst}}}}(t) = \\rho_{{\\mathcal{{C}}}}\\cdot L\\cdot W\\cdot H$$</div><div class="eq-num">(19)</div></div>
    </li>
    <li><strong>Path B — Inter-Wrist ROI Contour Fallback for Unlabeled Boxes:</strong> Plain corrugated cardboard crates frequently lack semantic COCO labels. Whenever no semantic box matches while the worker adopts a bilateral holding grip ($0.12\\text{{ m}} \\le \\|\\mathbf{{p}}^{{3\\text{{D}}}}_{{\\text{{l\\_wr}}}} - \\mathbf{{p}}^{{3\\text{{D}}}}_{{\\text{{r\\_wr}}}}\\| \\le 0.78\\text{{ m}}$, trunk lean $&gt;15^\\circ$, knee flexion $&gt;20^\\circ$, elbow angle $&lt;145^\\circ$, or active wrist velocity $&gt;0.25\\text{{ m/s}}$), the system downsamples the inter-wrist pixel corridor to a $48\\times 48$ luminance grid and integrates spatial edge-gradient energy per row:
      <div class="eq-row"><div class="eq-math">$$E(y) = \\frac{{1}}{{44}}\\sum_{{x=2}}^{{45}} \\Big(|I(x+1,y)-I(x,y)| + |I(x,y+1)-I(x,y)|\\Big)$$</div><div class="eq-num">(20)</div></div>
      If peak and mean edge energy fall below texture thresholds ($E_{{\\max}} &lt; 14$ or $\\bar{{E}} &lt; 4.5$), empty background air is rejected and mass remains $0.00\\text{{ kg}}$. Otherwise, active vertical edge bounds yield $H_{{\\text{{box}}}}$ combined with $3\\text{{D}}$ wrist grip width $W_{{\\text{{box}}}} = 0.90\\,\\|\\mathbf{{p}}_{{\\text{{l\\_wr}}}}-\\mathbf{{p}}_{{\\text{{r\\_wr}}}}\\|$ and fallback warehouse material density $\\rho_{{\\text{{mat}}}}$ ($250\\text{{–}}1200\\text{{ kg/m}}^3$).
    </li>
  </ol>

  <h3 class="subsec">1.11.3 &nbsp; Causal Span Stabilization and Release Hysteresis</h3>
  <p>Following Section 1.3.2, per-frame estimates are causally blended with the continuous holding-span mean $\\bar{{m}}_{{\\text{{span}}}}$ to suppress cubic dimension noise, resetting to $0.00\\text{{ kg}}$ after $N_{{\\text{{empty}}}} = 5$ consecutive ungrasped frames:</p>
  <div class="eq-row"><div class="eq-math">$$\\hat{{m}}(t) = 0.45\\big(0.65\\,\\hat{{m}}_{{\\text{{inst}}}}(t) + 0.35\\,\\bar{{m}}_{{\\text{{span}}}}(t)\\big) + 0.55\\,\\hat{{m}}(t-1)$$</div><div class="eq-num">(21)</div></div>

  <table class="booktabs">
    <caption class="tbl-cap">Table 8: Representative Semantic Bulk Densities and Depth Ratios Used in Auto-Detect Vision</caption>
    <thead>
      <tr><th>Detected Class $\\mathcal{{C}}$</th><th>Material Representation</th><th class="num">Density $\\rho$ ($\\text{{kg/m}}^3$)</th><th class="num">Depth Ratio $r_{{\\text{{depth}}}}$</th><th>Box / ROI Rule</th></tr>
    </thead>
    <tbody>
      <tr><td><code>bottle</code></td><td>Liquid-filled HDPE / glass vessel</td><td class="num">950</td><td class="num">1.00</td><td>Cylindrical aspect $L=W$</td></tr>
      <tr><td><code>laptop</code> / <code>cell phone</code></td><td>Compact electronics chassis</td><td class="num">980 / 1100</td><td class="num">0.14 / 0.18</td><td>Thin planar profile ($L\\ge 0.04\\text{{ m}}$ floor)</td></tr>
      <tr><td><code>book</code></td><td>Paper stack / bound volume</td><td class="num">750</td><td class="num">0.28</td><td>Dense planar volume</td></tr>
      <tr><td><code>backpack</code> / <code>suitcase</code></td><td>Packed cargo / luggage</td><td class="num">320 / 380</td><td class="num">0.65 / 0.55</td><td>Soft/semi-rigid container</td></tr>
      <tr><td><code>chair</code></td><td>Wood/polymer furniture frame</td><td class="num">160</td><td class="num">0.85</td><td>Hollow structural volume factor</td></tr>
      <tr><td>Unlabeled Parcel (ROI)</td><td>User-selected SKU density class</td><td class="num">250–1200</td><td class="num">0.78</td><td>Two-hand grip span $\\|\\mathbf{{p}}_{{\\text{{l\\_wr}}}}-\\mathbf{{p}}_{{\\text{{r\\_wr}}}}\\|$</td></tr>
    </tbody>
  </table>

  <figure>
    {fig3}
    <figcaption>Figure 3: End-to-end real-time ErgoLift architecture integrating 15-joint MediaPipe Pose, self-calibrated Auto-Detect Vision object mass estimation (zero predefined load), Factors 1–5 mechanics, Eq. (16) attribution, and Causal Physics ST-GCN inference.</figcaption>
  </figure>

  <h2 class="sec">1.12 &nbsp; Causal Physics-Informed ST-GCN and Instrumentation Console</h2>
  <p>To enable learned neural risk scoring directly on causal streaming sequences, we trained <code>CausalPhysicsSTGCN</code> (<code>ergolift_physics_stgcn.pt</code>) using a normalized $15$-joint anatomical graph adjacency $A_{{\\text{{norm}}}}$ augmented with learnable symmetric edge gating $A_{{\\text{{adapt}}}} = A_{{\\text{{norm}}}}\\odot(1 + 0.5\\tanh(\\frac{{1}}{{2}}(E + E^T)))$. Three spatial-temporal blocks ($6 \\to 32 \\to 64 \\to 64$) apply <strong>strict causal left-padding</strong> ($k_t - 1 = 4$, zero right-padding) over temporal convolutions with kernel size $k_t = 5$, LayerNorm, and residual GELU paths. Soft spatial joint attention pools joint embeddings to $64$ dimensions and concatenates them with a $32$-dim GELU projection (<code>phys_skip</code>) of the $8$ causal physics channels:</p>
  <div class="eq-row"><div class="eq-math">$$\\mathbf{{f}}_{{\\text{{phys}}}}(t) = \\big[\\, m,\\; F_{{\\text{{dyn}}}},\\; m_{{\\text{{eff}}}},\\; r,\\; \\tau_{{\\text{{dyn}}}},\\; P_{{\\text{{mech}}}},\\; P_{{\\text{{palm}}}},\\; \\theta_{{\\text{{trunk}}}} \\,\\big]^T \\in \\mathbb{{R}}^8$$</div><div class="eq-num">(22)</div></div>
  <p>Training was conducted exclusively on workers <code>W01–W03</code> ($32$-frame windows, stride $4$, $112$ windows) and evaluated strictly zero-overlap on held-out unseen worker <code>W04</code> ($26$ windows, stride $8$) under a joint loss combining inverse-frequency class-weighted Cross-Entropy on <code>Risk Band(t)</code> and Smooth $L_1$ regression ($0.14\\cdot\\mathcal{{L}}_{{\\text{{Smooth}}L_1}},\\, \\beta=2.0$) on <code>Risk(t)</code> over $80$ cosine-annealed epochs.</p>

  <h3 class="subsec">1.12.1 &nbsp; ErgoLift Workbench Features and Live Instrumentation Architecture</h3>
  <p>To translate the mathematical formulations into an actionable industrial safety console, we built a full-stack Python HTTP + React biomechanics workbench (Figures 4–7). The platform integrates five core operational capabilities:</p>
  <ol>
    <li><strong>Dual Capture Modes (Live Webcam &amp; 10 Hz CCTV Replay):</strong> Supports both real-time monocular webcam tracking (Figure 4) with a live <code>PyTorch ST-GCN Backend</code> status badge and synchronized $10\\text{{ Hz}}$ multi-camera CCTV playback (<code>VID_01</code>–<code>VID_06</code>, Figure 5) featuring interactive frame scrubbing and playback speed control ($1\\times$).</li>
    <li><strong>Three-Tier Load Acquisition Without Predefined Inputs:</strong> Operators can switch seamlessly between <em>Auto-Detect (Vision $\\rho\\cdot V$)</em>—which scans hands and object bounding boxes with zero preset mass and exposes an unlabeled cardboard density selector ($250\\text{{–}}1200\\text{{ kg/m}}^3$)—manual <em>Density $\\times$ Volume ($\\rho\\cdot V$)</em>, and <em>Direct Mass ($m$)</em>.</li>
    <li><strong>Factors 1–5 Real-Time Telemetry &amp; Eq. (16) Attribution:</strong> The side instrumentation console renders instantaneous physical quantities in SI units (Figures 4a–4b): lumbar torque $\\tau_{{\\text{{dyn}}}}$ ($/150\\text{{ N}}\\cdot\\text{{m}}$), dynamic load $F_{{\\text{{dyn}}}}$ ($/226\\text{{ N}}$), lifting power $P_{{\\text{{mech}}}}$ ($/250\\text{{ W}}$), palm pressure $P_{{\\text{{palm}}}}$ ($/15\\text{{ kPa}}$), trunk lean $\\theta_{{\\text{{trunk}}}}$ ($/60^\\circ$), static mass/volume/base pressure, wrist vertical velocity $v_y$ and acceleration $a_y$, horizontal lever arm $r$ with opposing muscle tension $F_m$, mechanical energies $E_p/E_k$, and phase/knee/twist kinematics. Dedicated tabs inspect six-term Eq. (16) score attribution and NIOSH/ST-GCN cross-checks.</li>
    <li><strong>Interactive Time-Series Telemetry &amp; Violation Alerting:</strong> In replay mode (Figure 5), dual synchronized curves overlay analytical <code>Compact Risk(t)</code> against neural <code>Causal Physics ST-GCN</code> predictions alongside switchable <code>Torque &amp; Eff. Mass</code> and <code>NIOSH &amp; ST-GCN</code> panels, while a timestamped alert stream logs <code>Stoop Lift Violation</code>, <code>NIOSH LI Exceeded</code>, and <code>Occluded</code> suppression events.</li>
    <li><strong>Ideal Squat Posture Safety Constraints &amp; Strict Visibility Gate:</strong> Live <code>PASS</code>/<code>FAIL</code> constraint cards evaluate trunk angle ($&lt;35^\\circ$), knee flexion (avoiding straight-leg stoop under load), L5/S1 torque ($\\le 150\\text{{ N}}\\cdot\\text{{m}}$), and palm stress ($\\le 15\\text{{ kPa}}$). When essential lower-body joints exit camera view under <code>Strict Full-Body (Vis >= 0.5)</code> (Figure 4a), the system asserts an <code>OCCLUDED</code> state to prevent false posture alerts.</li>
  </ol>

  <figure>
    <div class="fig-pair">
      <div class="screenshot-frame"><img src="{UI_LIVE_TOP_URI}" alt="Live Webcam top controls, vision scanning, and Factors 1-5 telemetry"/></div>
      <div class="screenshot-frame"><img src="{UI_LIVE_CONSTRAINTS_URI}" alt="Lower Factors 1-5 readout, mechanical alerts, and Ideal Squat constraints"/></div>
    </div>
    <figcaption>Figure 4: Real-time <em>Live Webcam</em> instrumentation interface operating in <code>Auto-Detect (Vision ρ·V)</code> mode. Left: top control bar with load-mode switcher, unlabeled material selector ($\\rho=400\\text{{ kg/m}}^3$), live $15$-joint overlay, strict occlusion gate (<code>OCCLUDED</code> when hips/knees leave desk frame), and primary SI telemetry gauges. Right: complete Factor 1–5 rows (mass, base pressure, $v_y/a_y$, lever arm $r$ &amp; muscle force $F_m$, $E_p/E_k$), mechanical benchmark alerts, and real-time <code>PASS</code> Ideal Squat posture safety constraint checks.</figcaption>
  </figure>

  <figure>
    <div class="screenshot-frame" style="max-width: 88%;"><img src="{UI_CCTV_REPLAY_URI}" alt="CCTV Replay dual time-series telemetry and violation alerts"/></div>
    <figcaption>Figure 5: <em>CCTV Replay</em> workspace (<code>VID_02</code>, $15.00\\text{{ kg}}$, $10\\text{{ Hz}}$) illustrating tight alignment between the analytical <code>Compact Risk(t)</code> trajectory (solid curve) and the causal neural <code>Causal Physics ST-GCN</code> prediction (dashed curve) across two repeated stoop-lift cycles peaking above the $65$ High-Risk cutoff, synchronized with live SI factors, Ideal Squat constraints, and timestamped <code>Stoop Lift Violation</code> / <code>NIOSH LI Exceeded</code> alerts.</figcaption>
  </figure>

  <h2 class="sec">1.13 &nbsp; Experimental Verification, Accuracy Escalation (69.66% to 99.87%), and Auto-Detect Vision Results</h2>
  <h3 class="subsec">1.13.1 &nbsp; Baseline Limitations (69.66%) vs. Physics-Informed Escalation to 99.87%</h3>
  <p>A central empirical finding of this project is the dramatic jump in held-out worker generalization from <strong>$69.66\\%$</strong> (Part I posture-only ST-GCN on Kinect, Figure 6) to <strong>$99.87\\%$</strong> (Part II <code>CausalPhysicsSTGCN</code> on unseen worker <code>W04</code>, Figure 7). Examining the integrated <em>Model &amp; Validation</em> dashboard explains both why purely kinematic models plateau near $70\\%$ and exactly how Part II achieves $99.87\\%$ without data leakage:</p>
  <ol>
    <li><strong>Why Posture-Only Models Plateau at $69.66\\%$ (Part I Baseline, Figure 6):</strong> Evaluated across $7,198$ held-out frames from $4$ unseen Kinect participants (<code>P06, P09, P17, P18</code>; Epoch 7 checkpoint selected at minimum validation MAE $0.5395$), the 25-joint <code>attention_stgcn_v4.pt</code> risk head achieves $69.66\\%$ accuracy ($0.6407$ REBA MAE, $0.4597$ macro-F1), closely matching 5-fold XGBoost ($71.61\\%$). The 5-band confusion matrix (Figure 6b) reveals heavy bidirectional leakage between <code>Low</code> and <code>Medium</code> ($728$ Low frames misclassified as Medium; $1,436$ Medium frames misclassified as Low) plus zero training support in <code>REBA 1</code> and <code>REBA 8–15</code>. Without object mass, force dynamics, or moment arms, nearly identical joint angles map inconsistently across risk bands.</li>
    <li><strong>Mechanism 1 — Explicit 8-Channel Physics Skip Fusion (Eliminating Mass Blindness):</strong> In Part II, Eq. (22) passes $[m, F_{{\\text{{dyn}}}}, m_{{\\text{{eff}}}}, r, \\tau_{{\\text{{dyn}}}}, P_{{\\text{{mech}}}}, P_{{\\text{{palm}}}}, \\theta_{{\\text{{trunk}}}}]$ through a dedicated $32$-dim GELU residual skip encoder concatenated directly with pooled spatial-temporal graph features. Because ergonomic risk bands in Eq. (16)–(17) depend directly on load kinetics and lever arm equilibrium, physics fusion breaks kinematic symmetry between empty walking (<code>VID_05</code>) and loaded stooping/lifting (<code>VID_02</code>, <code>VID_04</code>, <code>VID_06</code>).</li>
    <li><strong>Mechanism 2 — Stage 1–2 Denoising, Continuity Splitting, and Root-Centering:</strong> Dropping $26$ failed NaN detections, splitting $2$ gaps $&gt;0.30\\text{{ s}}$ into $8$ continuous $10\\text{{ Hz}}$ spans ($891$ total / $861$ valid frames), applying zero-lag Savitzky–Golay ($7,2$) smoothing, subtracting mid-hip root translation across <code>CAM_01–CAM_03</code>, and suppressing $91$ raw ($30$ $10\\text{{ Hz}}$) occluded frames prevents $\\Delta t$ jump spikes in $v_y, a_y$ and cleans label boundaries (raising loaded-clip neural consistency from $85.3\\%$–$94.2\\%$ in <code>v5</code> to $98.7\\%$–$100.0\\%$ in <code>CausalPhysicsSTGCN</code>, Figure 7a).</li>
    <li><strong>Mechanism 3 — Edge-Gated Spatial-Temporal Causality &amp; Joint Loss Alignment:</strong> Learnable symmetric adjacency modulation $A_{{\\text{{adapt}}}}$ adapts bone coupling under load while strictly causal left-padding ($k_t-1=4$) eliminates lookahead. Joint optimization of class-weighted Cross-Entropy and Smooth $L_1$ Compact Score regression ($80$ cosine-annealed epochs, stride-4 dense training windows) sharply aligns the neural decision boundary with Eq. (17) thresholds ($35.0$ and $65.0$).</li>
  </ol>

  <figure>
    <div class="fig-pair">
      <div class="screenshot-frame"><img src="{UI_VAL_KINECT_URI}" alt="Part I UW-IOM Kinect held-out accuracy 69.66% and validation trajectory"/></div>
      <div class="screenshot-frame"><img src="{UI_VAL_PARTICIPANTS_URI}" alt="Per-participant splits and 5-band UW-IOM test confusion matrix"/></div>
    </div>
    <figcaption>Figure 6: Part I pose-only baseline validation console (<code>UW-IOM</code> Kinect, <code>attention_stgcn_v4.pt</code>). Left: model comparison showing pose-only ST-GCN plateauing at $69.66\\%$ held-out accuracy across $7,198$ unseen frames (<code>P06, P09, P17, P18</code>) alongside 5-fold XGBoost ($71.61\\%$) and the Epoch 1–15 validation curve (Epoch 7 best checkpoint, MAE $0.5395$). Right: per-participant breakdown (<code>P06</code> $50.89\\%$ to <code>P20</code> $87.18\\%$) and 5-band confusion matrix highlighting substantial <code>Low</code>/<code>Medium</code> confusion ($728 + 1,436$ errors) and measured dataset scope limitations.</figcaption>
  </figure>

  <figure>
    <div class="fig-pair">
      <div class="screenshot-frame"><img src="{UI_VAL_CCTV_PHYSICS_URI}" alt="Stage 1-4 raw CCTV audit and Part II 99.87% physics verification cards"/></div>
      <div class="screenshot-frame"><img src="{UI_VAL_FIGURES_URI}" alt="Per-video physics summary and saved ST-GCN diagnostic figures"/></div>
    </div>
    <figcaption>Figure 7: Part II verification console inside <em>Model &amp; Validation</em>. Left: Stage 1–4 multi-camera audit ($2,524$ raw frames $\\to 891$ $10\\text{{ Hz}}$ frames, $26$ NaNs removed, $91$ raw / $30$ $10\\text{{ Hz}}$ occluded suppressed, $8$ continuous spans, comparing <code>V5 Match</code> vs. physics verification) and headline <code>CausalPhysicsSTGCN</code> cards reporting <strong>99.87%</strong> held-out <code>W04</code> band accuracy, <strong>5.20</strong> Compact Score MAE, <strong>0.9974</strong> Macro-F1, and $k_t=5,\\, \\text{{L-pad}}=4$ causal padding. Right: per-video physics metrics (<code>VID_03</code>–<code>VID_06</code>) and saved baseline checkpoint diagnostic plots (<code>stgcn_confusion.png</code>, <code>stgcn_training.png</code>).</figcaption>
  </figure>

  <table class="booktabs">
    <caption class="tbl-cap">Table 9: Quantitative Evolution from Part I Pose-Only Baseline to Part II Weight-Aware &amp; Physics-Informed Causal Models</caption>
    <thead>
      <tr>
        <th>Model &amp; Feature Regime</th>
        <th>Evaluation Split</th>
        <th class="num">Inputs</th>
        <th class="num">Band Acc.</th>
        <th class="num">Macro-F1</th>
        <th class="num">Score / REBA MAE</th>
        <th>Key Bottleneck / Contribution</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>Part I ST-GCN Risk Head (<code>v4</code>)</td><td>UW-IOM ($4$ unseen subjects, $7,198$ fr.)</td><td class="num">25-pt pose only</td><td class="num">69.66%</td><td class="num">0.4597</td><td class="num">0.6407 (REBA)</td><td>No load/torque sensing; <code>Low/Med</code> overlap</td></tr>
      <tr><td>XGBoost Pose Baseline</td><td>UW-IOM 5-fold grouped</td><td class="num">Pose angles only</td><td class="num">71.61%</td><td class="num">0.4461</td><td class="num">0.6994 (REBA)</td><td>Cannot resolve load-induced lumbar strain</td></tr>
      <tr><td>Weight-Aware ST-GCN (<code>v5</code>)</td><td>CCTV <code>VID_01</code>–<code>VID_06</code></td><td class="num">15-pt + 8 bio/kg</td><td class="num">85.3–100%</td><td class="num">—</td><td class="num">0.013–0.316 (LI)</td><td>Static mass + RNLE rule alignment</td></tr>
      <tr><td><strong>CausalPhysicsSTGCN (Part II)</strong></td><td><strong>Unseen <code>W04</code> ($26$ win., $761$ fr.)</strong></td><td class="num"><strong>15-pt + 8 phys.</strong></td><td class="num"><strong>{acc_pct:.2f}%</strong></td><td class="num"><strong>{f1_val:.4f}</strong></td><td class="num"><strong>{mae_val:.2f} / 100</strong></td><td><strong>Physics skip + causal padding + Eq. (16)</strong></td></tr>
    </tbody>
  </table>

  <h3 class="subsec">1.13.2 &nbsp; Held-Out Unseen Worker (<code>W04</code>) Evaluation &amp; Scope Disclosure</h3>
  <p>Table 10 reports the participant-independent test evaluation of <code>ergolift_physics_stgcn.pt</code> across all {eval_fr} valid $10\\text{{ Hz}}$ window-frame slots of unseen worker <code>W04</code> (<code>VID_05</code> unloaded walking and <code>VID_06</code> $11\\text{{ kg}}$ occluded lifting). The model achieves <strong>{acc_pct:.2f}%</strong> risk-band accuracy and <strong>{f1_val:.4f}</strong> observed-class macro-F1—correctly classifying $646/646$ Safe frames and $114/115$ Warning frames with only a single boundary frame shifted between Warning and Safe—at a Compact Risk Score MAE of <strong>{mae_val:.2f} / 100</strong> (reflecting a mild baseline offset on unloaded walking <code>VID_05</code> [$8.07$ MAE] vs. tight $0.28$ MAE on loaded <code>VID_06</code>). As an important scientific scope note, the $26$ stride-$8$ valid test windows of unseen worker <code>W04</code> contain $0$ unmasked <code>High Risk</code> ground-truth frames; consequently, while <code>High Risk</code> physics tracking is verified at $98.7\\%$–$99.5\\%$ across loaded clips in <code>W01–W03</code> (Table 7), held-out cross-worker <code>High Risk</code> evaluation remains targeted for future multi-worker heavy-lift benchmarks.</p>

  <table class="booktabs">
    <caption class="tbl-cap">Table 10: Participant-Independent Held-Out Test Evaluation of <code>CausalPhysicsSTGCN</code> (Unseen Worker <code>W04</code>, $n={eval_fr}$ Window Frames)</caption>
    <thead>
      <tr><th>Metric / Split Detail</th><th class="num">Measured Value</th><th>Observed Breakdown / Confusion Matrix ($\\text{{True}} \\backslash \\text{{Pred}}$)</th></tr>
    </thead>
    <tbody>
      <tr><td>Risk Band Accuracy (W04)</td><td class="num"><strong>{acc_pct:.2f}%</strong></td><td>Safe Precision/Recall: $1.00 / 1.00$ ($n=646$)</td></tr>
      <tr><td>Observed-Class Macro-F1</td><td class="num"><strong>{f1_val:.4f}</strong></td><td>Warning Precision/Recall: $1.00 / 0.99$ ($n=115$; $1$ misclassified as Safe)</td></tr>
      <tr><td>Compact Risk Score MAE</td><td class="num"><strong>{mae_val:.2f} / 100</strong></td><td>Confusion Matrix rows [Safe, Warn, High]: <code>{cm[0]}</code>, <code>{cm[1]}</code>, <code>{cm[2]}</code></td></tr>
      <tr><td>Temporal Causal Padding</td><td class="num">Left-Pad $k_t-1=4$</td><td>Zero future lookahead across $32$-frame sliding inference windows</td></tr>
    </tbody>
  </table>

  <h3 class="subsec">1.13.3 &nbsp; Verification of Autonomous Weight Estimation via Auto-Detect Vision</h3>
  <p>We verified the live Auto-Detect Vision pipeline across both a captured real-time webcam desktop trial and controlled multi-object test cases using the production <code>visionWeight.js</code> + <code>physics.js</code> modules without any predefined object weights:</p>
  <figure>
    <div class="screenshot-frame"><img src="{LIVE_IMG_URI}" alt="Live Auto-Detect Vision verification capture"/></div>
    <figcaption>Figure 8: Live webcam verification capture of the React + MediaPipe instrumentation interface operating in <em>Auto-Detect (Vision $\\rho\\cdot V$)</em> mode. Without any manual weight input, <code>ObjectDetector</code> identifies <code>Handheld Device (cell phone)</code>, calibrates $3\\text{{D}}$ dimensions ($0.04\\times 0.08\\times 0.11\\text{{ m}}$, $V=0.0003\\text{{ m}}^3$), multiplies by smartphone bulk density ($\\rho=1100\\text{{ kg/m}}^3$), and displays real-time stabilized mass $m=0.77\\text{{ kg}}$ ($0.76\\text{{ kg}}$ instantaneous) with aligned bounding box and $15$-joint overlay. Note also how cropped lower hips at laptop desk distance trigger the strict hip visibility guard (<code>OCCLUDED</code>, $\\text{{Risk}}=0.0$), validating both occlusion safety gating and the need for the upper-body hip fallback implemented for seated desk monitoring.</figcaption>
  </figure>

  <table class="booktabs">
    <caption class="tbl-cap">Table 11: Controlled Auto-Detect Vision ($\\rho\\cdot V$) End-to-End Verification Across Object Classes &amp; Lift Conditions</caption>
    <thead>
      <tr>
        <th>Verification Scenario</th>
        <th>Detected Label</th>
        <th class="num">$\\rho$</th>
        <th class="num">Est. $L\\times W\\times H$ (m)</th>
        <th class="num">Vol. $V$ ($\\text{{m}}^3$)</th>
        <th class="num">Est. $m$ (kg)</th>
        <th class="num">$F_{{\\text{{dyn}}}}$ (N)</th>
        <th class="num">$\\tau_{{\\text{{dyn}}}}$ ($\\text{{N}}\\cdot\\text{{m}}$)</th>
        <th class="num">Risk Score</th>
        <th>Band</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>Empty Hands Baseline</td><td><code>No Object</code></td><td class="num">0</td><td class="num nw">—</td><td class="num">0.0000</td><td class="num">0.00</td><td class="num">0.0</td><td class="num">0.0</td><td class="num">0.0</td><td>Safe</td></tr>
      <tr><td>Live Cell Phone ($a_y=0$)</td><td><code>cell phone</code></td><td class="num">1100</td><td class="num nw">$0.04\\times 0.08\\times 0.11$</td><td class="num">0.0004</td><td class="num">0.39</td><td class="num">3.8</td><td class="num">1.0</td><td class="num">2.2</td><td>Safe</td></tr>
      <tr><td>Filled Bottle ($a_y=1.2$)</td><td><code>bottle</code></td><td class="num">950</td><td class="num nw">$0.09\\times 0.09\\times 0.25$</td><td class="num">0.0019</td><td class="num">1.81</td><td class="num">19.9</td><td class="num">6.4</td><td class="num">8.7</td><td>Safe</td></tr>
      <tr><td>Quick Backpack ($a_y=3.8,\\, \\theta=28^\\circ$)</td><td><code>backpack</code></td><td class="num">320</td><td class="num nw">$0.20\\times 0.31\\times 0.41$</td><td class="num">0.0261</td><td class="num">8.35</td><td class="num">113.6</td><td class="num">51.1</td><td class="num">41.5</td><td>Warning</td></tr>
      <tr><td>Heavy Suitcase ($a_y=4.5,\\, r=0.55,\\, \\theta=48^\\circ$)</td><td><code>suitcase</code></td><td class="num">380</td><td class="num nw">$0.20\\times 0.37\\times 0.47$</td><td class="num">0.0347</td><td class="num">13.17</td><td class="num">188.5</td><td class="num">103.7</td><td class="num">72.7</td><td class="nw">High Risk</td></tr>
    </tbody>
  </table>

  <figure>
    {fig5}
    <figcaption>Figure 9: Auto-Detect Vision verified scaling across unloaded hands, everyday handheld items, and heavy dynamic lifting: estimated object mass $m = \\rho \\cdot L \\cdot W \\cdot H$ (left) and corresponding Compact Physics Risk Score with Eq. (17) operational warning ($35$) and high-risk ($65$) cutoffs (right).</figcaption>
  </figure>

  <h2 class="sec">1.14 &nbsp; Conclusion and Limitations</h2>
  <p>By unifying five vision-compatible laws of classical mechanics with autonomous vision-based object volume recovery and strictly causal Spatial-Temporal Graph Convolutional Networks, <em>ErgoLift Part II</em> eliminates the critical blind spot of posture-only ergonomic scoring. Without requiring embedded floor scales or predefined load weights during live capture, the deployed system detects held object geometry and material class in real time, propagates dynamic force spikes, lumbar bending torque, concentric lifting power, and palmar grip pressure through a single $0\\text{{–}}100$ Compact Risk Score, and predicts unseen-worker risk bands at $99.87\\%$ held-out accuracy. Future extensions will incorporate stereo or monocular depth maps to measure out-of-plane object thickness $L$ directly rather than relying on class aspect priors, and validate held-out <code>High Risk</code> neural generalization on heavier multi-worker factory recordings.</p>

  <h2 class="sec">References</h2>
  <ol class="ref-list">
    <li>T. R. Waters, V. Putz-Anderson, A. Garg, and L. J. Fine, “Revised NIOSH equation for the design and evaluation of manual lifting tasks,” <em>Ergonomics</em>, vol. 36, no. 7, pp. 749–776, 1993.</li>
    <li>S. Hignett and L. McAtamney, “Rapid Entire Body Assessment (REBA),” <em>Applied Ergonomics</em>, vol. 31, no. 2, pp. 201–205, 2000.</li>
    <li>S. Yan, Y. Xiong, and D. Lin, “Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition,” in <em>Proc. AAAI Conf. on Artificial Intelligence</em>, 2018.</li>
    <li>B. Parsa and A. G. Banerjee, “MTL-ERA: Multi-Task Learning for Ergonomic Risk Assessment,” in <em>Proc. IEEE/CVF WACV</em>, 2021.</li>
    <li>C. Lugaresi et al., “MediaPipe: A Framework for Building Perception Pipelines,” <em>arXiv:1906.08172</em>, 2019 (PoseLandmarker &amp; EfficientDet-Lite0 Tasks Vision).</li>
  </ol>

  <h2 class="sec">Code Availability &amp; Project Repository</h2>
  <p>The complete source code, Stage 1–4 preprocessing pipeline, trained <code>CausalPhysicsSTGCN</code> weights, Auto-Detect Vision estimator, and React instrumentation workbench for this study are publicly archived on GitHub:</p>
  <p style="margin-left: 16pt;"><strong>Repository URL:</strong> <a href="https://github.com/Ashu7355440131/Research-Project-Semester-7" style="color: #164486; text-decoration: underline;"><code>https://github.com/Ashu7355440131/Research-Project-Semester-7</code></a></p>

</body>
</html>
"""


def write_latex_source() -> Path:
    """Also export clean standalone Overleaf-ready .tex file matching the full paper."""
    tex_path = DOCS_DIR / 'ErgoLift_Research_Paper.tex'
    cm = PHYS_STATS['test_confusion']
    acc_pct = PHYS_STATS['test_accuracy'] * 100.0
    f1_val = PHYS_STATS['test_macro_f1']
    mae_val = PHYS_STATS['test_score_mae']
    eval_fr = PHYS_STATS['evaluated_frames']
    rows_tex = '\n'.join(
        f"\\texttt{{{r['video_id']}}} & {r['camera_id']} / {r['worker_id']} & {r['native_fps']} & {r['raw_frames']} & {r['nan_rows']} & {r['occluded_rows']} & {r['gaps_gt_03s']} & {r['valid_10hz']}/{r['frames_10hz']} & {r.get('v5_risk_match_pct', 0):.1f}\\% & {r.get('phys_risk_acc_pct', 0):.1f}\\% ({r.get('phys_score_mae', 0):.1f}) \\\\"
        for r in RAW_AUDIT['per_video']
    )

    tex = rf"""\documentclass[11pt,a4paper]{{article}}
\usepackage[margin=22mm]{{geometry}}
\usepackage{{amsmath,amssymb}}
\usepackage{{booktabs}}
\usepackage{{graphicx}}
\usepackage{{hyperref}}

\begin{{document}}

\begin{{titlepage}}
\centering
{{\large\bfseries NATIONAL INSTITUTE OF TECHNOLOGY PATNA}}\\[4pt]
{{\normalsize Department of Computer Science and Engineering}}\\[28pt]
{{\LARGE\bfseries ErgoLift: Enhancing Risk Score via\\Mechanical and Physics-Based Factors}}\\[10pt]
{{\itshape\large Physics-Informed, Weight-Aware, and Autonomous Vision-Based Ergonomic Risk Assessment Using Strictly Causal ST-GCN}}\\[24pt]
{{\Large\bfseries Research Paper}}\\[4pt]
{{\normalsize Academic Year 2023--2027 $\cdot$ December 2026}}\\[24pt]
{{\large\bfseries Bachelor of Technology}}\\[4pt]
in\\[4pt]
{{\large\bfseries COMPUTER SCIENCE AND ENGINEERING}}\\[22pt]
by\\[12pt]
{{\large\bfseries Project Team}}\\[8pt]
\begin{{tabular}}{{ll}}
\textbf{{Ashutosh Prajapati}} & Roll No.\ 2306108 \\
\textbf{{Ujjawal Kumar}} & Roll No.\ 2306118 \\
\textbf{{Shubham Chaudhary}} & Roll No.\ 2306154 \\
\end{{tabular}}\\[22pt]
{{\itshape Under the Guidance of}}\\[4pt]
{{\large\bfseries Dr.\ Krishan Kumar Sethi}}\\
Assistant Professor\\
Computer Science and Engineering\\[24pt]
\includegraphics[width=34mm]{{assets/nit_patna_logo.png}}
\end{{titlepage}}

\begin{{abstract}}
Purely kinematic ergonomic risk models infer spinal loading from joint angles alone, leaving unloaded posture and heavy load handling indistinguishable. Part II of \emph{{ErgoLift}} integrates five vision-compatible classical mechanics formulations—Density–Volume static mass ($m=\rho LWH$), Newton's Second Law dynamic lifting force ($F_{{\text{{dyn}}}}=m(g+a_y)$), L5/S1 lumbar lever equilibrium ($\tau_{{\text{{dyn}}}}=F_{{\text{{dyn}}}}r$), Work–Energy concentric lifting power ($P_{{\text{{mech}}}}=F_{{\text{{dyn}}}}v_{{\text{{up}}}}$), and palmar grip contact pressure ($P_{{\text{{palm}}}}=F_{{\text{{dyn}}}}/A_{{\text{{palm}}}}$)—into a closed-form Compact Risk Score $\text{{Risk}}(t)\in[0,100]$. We further introduce: (i) a Stage 1–4 multi-camera CCTV pipeline harmonizing mixed $25/30\text{{ FPS}}$ streams to $10\text{{ Hz}}$; (ii) an autonomous monocular vision weight-estimation module combining MediaPipe \texttt{{PoseLandmarker}} self-calibration, \texttt{{ObjectDetector}} (\texttt{{efficientdet\_lite0}}), and inter-wrist ROI contour bounds; and (iii) a strictly causal Physics-Informed ST-GCN (\texttt{{CausalPhysicsSTGCN}}, left-padding $k_t-1=4$) achieving {acc_pct:.2f}\% held-out band accuracy (Macro-F1={f1_val:.4f}, MAE={mae_val:.2f}/100) on unseen worker \texttt{{W04}}.
\end{{abstract}}

\section{{Part II: Enhancing Risk Score via Mechanical and Physics-Based Factors}}
% (Sections 1.1--1.9 follow Part II Eqs. (1)--(17) and Tables 1--6)

\subsection{{Multi-Camera CCTV Ingestion and Stage 1--4 Preprocessing Pipeline}}
Across \texttt{{raw\_cctv\_worker\_pose\_data.csv}} ({RAW_AUDIT['raw_frames_total']} raw frames, {RAW_AUDIT['videos_count']} videos, mixed $25/30\text{{ FPS}}$), Stage 1–2 drops {RAW_AUDIT['nan_rows_total']} NaN pose failures, splits {RAW_AUDIT['gaps_total']} gaps $>0.30\text{{ s}}$ into {RAW_AUDIT['stage2']['continuous_spans']} spans, resamples onto $10\text{{ Hz}}$ ({RAW_AUDIT['stage2']['total_10hz_frames']} frames), applies Savitzky–Golay ($7,2$) denoising, enforces essential-joint visibility ($\ge 0.50$, suppressing {RAW_AUDIT['occluded_rows_total']} raw / {RAW_AUDIT['stage2']['occluded_10hz_frames']} $10\text{{ Hz}}$ frames), and root-centers at the mid-hip.

\begin{{table}}[h]
\centering
\caption{{Stage 1--4 Multi-Camera Dataset Audit \& Neural Consistency Across \texttt{{VID\_01}}--\texttt{{VID\_06}}}}
\resizebox{{\textwidth}}{{!}}{{\begin{{tabular}}{{llrrrrrrrr}}
\toprule
Video & Cam / Worker & FPS & Raw & NaN & Occ. & Gaps & 10 Hz Valid & V5 Match & Phys AI Acc (MAE) \\
\midrule
{rows_tex}
\bottomrule
\end{{tabular}}}}
\end{{table}}

\subsection{{Autonomous Vision-Based Object Weight Estimation (Auto-Detect Vision)}}
Self-calibrating scale $s_{{\text{{m/px}}}}(t)$ converts pixel bounding boxes from MediaPipe \texttt{{ObjectDetector}} (or inter-wrist luminance edge bounds for unlabeled boxes) into metric volume $V=LWH$ and mass $\hat{{m}}=\rho_{{\mathcal{{C}}}} V$ stabilized via Eq.~(21), requiring zero predefined object mass.

\subsection{{System Features and Accuracy Escalation (69.66\% to 99.87\%)}}
The full-stack instrumentation workbench provides: (i) Live Webcam ($15$-joint tracking, strict occlusion gating, Ideal Squat posture constraints) and $10\text{{ Hz}}$ CCTV Replay modes; (ii) three load acquisition paths including autonomous Vision $\rho\cdot V$ scanning; and (iii) interactive SI telemetry across Factors 1–5 and Eq.~(16) attribution. Across unseen test partitions, held-out band accuracy climbs from $69.66\%$ (Part~I Kinect pose-only ST-GCN, $7,198$ frames, $728+1,436$ \texttt{{Low/Medium}} misclassifications) to $99.87\%$ in \texttt{{CausalPhysicsSTGCN}} ($760/761$ valid \texttt{{W04}} window frames, Macro-F1 $0.9974$, MAE $5.20/100$) through three synergistic advances: (1) direct 8-channel physics skip fusion eliminating posture-only mass ambiguity; (2) Stage~1–2 NaN removal ($26$ rows), discontinuity splitting ($8$ spans), Savitzky–Golay ($7,2$) denoising, mid-hip root-centering, and occlusion gating ($91$ raw / $30$ $10\text{{ Hz}}$ frames); and (3) learnable symmetric edge gating with joint weighted Cross-Entropy and Smooth-$L_1$ loss calibration.

\subsection{{Experimental Verification and Auto-Detect Vision Results}}
Evaluated zero-overlap on unseen worker \texttt{{W04}} ($n={eval_fr}$ frames, \texttt{{Safe}}/\texttt{{Warning}} bands), \texttt{{CausalPhysicsSTGCN}} achieved {acc_pct:.2f}\% accuracy, {f1_val:.4f} observed macro-F1, and {mae_val:.2f}/100 MAE (confusion: Safe {cm[0]}, Warning {cm[1]}, High {cm[2]}). Live Auto-Detect Vision tests recovered $0.00\text{{ kg}}$ (Empty Hands, Score $0.0$), $0.39\text{{ kg}}$ (\texttt{{cell phone}}, Score $2.2$ / $0.77\text{{ kg}}$ live capture in \texttt{{assets/live\_vision\_verify.jpg}}), $1.81\text{{ kg}}$ (\texttt{{bottle}}, Score $8.7$), $8.35\text{{ kg}}$ (\texttt{{backpack}} lift, Score $41.5$ Warning), and $13.17\text{{ kg}}$ (\texttt{{suitcase}} stoop, Score $72.7$ High Risk). Visual system captures are archived in \texttt{{assets/ui\_live\_top.jpg}}, \texttt{{assets/ui\_live\_constraints.jpg}}, \texttt{{assets/ui\_cctv\_replay.jpg}}, \texttt{{assets/ui\_val\_kinect.jpg}}, \texttt{{assets/ui\_val\_participants.jpg}}, \texttt{{assets/ui\_val\_cctv\_physics.jpg}}, and \texttt{{assets/ui\_val\_figures.jpg}}.

\section*{{Code Availability \& Project Repository}}
The complete source code, Stage 1--4 preprocessing scripts, trained \texttt{{CausalPhysicsSTGCN}} model, Auto-Detect Vision modules, and React instrumentation workbench are publicly available at:\\
\url{{https://github.com/Ashu7355440131/Research-Project-Semester-7}}

\end{{document}}
"""
    tex_path.write_text(tex, encoding='utf-8')
    return tex_path


def main():
    html_path = DOCS_DIR / 'paper_render.html'
    pdf_path = DOCS_DIR / 'ErgoLift_Research_Paper.pdf'
    html_path.write_text(build_html(), encoding='utf-8')
    tex_path = write_latex_source()

    chrome = r'C:\Program Files\Google\Chrome\Application\chrome.exe'
    cmd = [
        chrome,
        '--headless=new',
        '--disable-gpu',
        '--no-pdf-header-footer',
        '--virtual-time-budget=6000',
        f'--print-to-pdf={pdf_path}',
        html_path.resolve().as_uri(),
    ]
    subprocess.run(cmd, check=True)
    print(f'Wrote {tex_path} ({tex_path.stat().st_size} bytes)')
    print(f'Wrote {pdf_path} ({pdf_path.stat().st_size} bytes)')


if __name__ == '__main__':
    main()

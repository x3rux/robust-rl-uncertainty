"""
Build a self-contained End-Semester HTML presentation (endsem_slides.html)
in a soothing warm-linen / forest-sage / terracotta palette (zero blue, no harsh pure white)
with Base64-embedded Mid-Sem and End-Sem figures plus inline SVG diagrams.

Usage:
    python -m src.build_endsem_slides
"""

from __future__ import annotations

import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG_MID = ROOT / "report" / "figures"
FIG_END = ROOT / "report" / "endsem_figures"
OUT = ROOT / "endsem_slides.html"


def b64_img(folder: Path, name: str) -> str:
    path = folder / name
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def build():
    imgs = {
        "mid_lc": b64_img(FIG_MID, "learning_curves.png"),
        "mid_deg": b64_img(FIG_MID, "degradation_all.png"),
        "mid_rva": b64_img(FIG_MID, "random_vs_adversarial.png"),
        "hm1": b64_img(FIG_END, "transfer_heatmap_1p0x.png"),
        "hm15": b64_img(FIG_END, "transfer_heatmap_1p5x.png"),
        "smooth": b64_img(FIG_END, "smoothness_vs_latency.png"),
        "pareto": b64_img(FIG_END, "pareto_clean_vs_worst.png"),
        "curves": b64_img(FIG_END, "robust_learning_curves.png"),
        "weights": b64_img(FIG_END, "mcsa_channel_weights.png"),
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>End-Semester Presentation — Robust RL under Uncertainty &amp; Adversarial Disturbances</title>
<style>
  :root {{
    /* Soothing Warm Linen / Sage / Terracotta palette — NO blue, NO harsh #fff */
    --backdrop: #e6e0d6;
    --surface: #faf7f2;
    --surface-alt: #f3eee5;
    --ink: #27231e;
    --body: #474139;
    --muted: #6f675d;
    --sage: #2d5f4c;
    --sage-soft: #e6efe9;
    --sage-border: #b8d0c2;
    --terra: #a8452c;
    --terra-soft: #f7e9e4;
    --terra-border: #dfb8ac;
    --ochre: #96631c;
    --ochre-soft: #f6efe1;
    --ochre-border: #dfd0b0;
    --stone-border: #ddd5c8;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background: var(--backdrop);
    color: var(--ink);
    height: 100vh;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }}
  .progress {{
    position: fixed;
    top: 0; left: 0; height: 4px;
    background: var(--sage);
    transition: width 0.25s ease;
    z-index: 20;
  }}
  .deck {{
    flex: 1;
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 18px 26px 54px;
  }}
  .slide {{
    display: none;
    width: 100%;
    max-width: 1260px;
    height: 100%;
    max-height: 750px;
    background: var(--surface);
    border: 1px solid var(--stone-border);
    border-radius: 14px;
    box-shadow: 0 18px 46px rgba(45, 38, 28, 0.14);
    padding: 32px 44px;
    flex-direction: column;
    overflow: hidden;
  }}
  .slide.active {{ display: flex; }}

  /* Warm light title slide with deep forest-sage left accent bar (no dark glare, no blue) */
  .slide.title-slide {{
    background: linear-gradient(135deg, #faf7f2 0%, #f1ebe0 65%, #e8efe9 100%);
    border-left: 12px solid var(--sage);
    justify-content: center;
    padding: 52px 66px;
  }}
  .eyebrow {{
    font-size: 12.5px;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--sage);
    margin-bottom: 5px;
  }}
  h1 {{ font-size: 40px; line-height: 1.15; font-weight: 800; color: var(--ink); margin-bottom: 16px; max-width: 960px; }}
  h2 {{ font-size: 25.5px; line-height: 1.2; font-weight: 800; color: var(--ink); margin-bottom: 13px; }}
  h3 {{ font-size: 15.5px; font-weight: 700; margin-bottom: 5px; color: var(--ink); }}
  p, li {{ font-size: 14.8px; line-height: 1.46; color: var(--body); }}
  ul {{ padding-left: 18px; }}
  li {{ margin-bottom: 5px; }}
  code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.9em;
    background: #ece5d8;
    color: #3a3228;
    padding: 1px 5px;
    border-radius: 4px;
  }}
  .subtitle {{ font-size: 19px; color: var(--body); max-width: 860px; line-height: 1.48; margin-bottom: 30px; }}
  .meta-row {{
    display: flex; gap: 28px; flex-wrap: wrap;
    font-size: 14.5px; color: var(--muted);
    border-top: 1px solid var(--stone-border);
    padding-top: 18px;
  }}
  .meta-row strong {{ color: var(--ink); }}

  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; flex: 1; min-height: 0; }}
  .grid-2-wide {{ display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 18px; flex: 1; min-height: 0; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px; flex: 1; }}

  .card {{
    background: var(--surface-alt);
    border: 1px solid var(--stone-border);
    border-radius: 10px;
    padding: 14px 16px;
  }}
  .card.sage {{ background: var(--sage-soft); border-color: var(--sage-border); }}
  .card.terra {{ background: var(--terra-soft); border-color: var(--terra-border); }}
  .card.ochre {{ background: var(--ochre-soft); border-color: var(--ochre-border); }}

  .badge {{
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 700;
    margin-bottom: 6px;
  }}
  .b-sage {{ background: var(--sage-soft); color: var(--sage); border: 1px solid var(--sage-border); }}
  .b-terra {{ background: var(--terra-soft); color: var(--terra); border: 1px solid var(--terra-border); }}
  .b-ochre {{ background: var(--ochre-soft); color: var(--ochre); border: 1px solid var(--ochre-border); }}

  .fig-wrap {{
    flex: 1;
    min-height: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    margin: 4px 0 8px;
    background: #fcfaf6;
    border: 1px solid var(--stone-border);
    border-radius: 8px;
    padding: 6px;
  }}
  .fig-wrap img {{
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
    border-radius: 4px;
  }}

  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 4px; }}
  th, td {{ padding: 7px 9px; text-align: center; border-bottom: 1px solid var(--stone-border); }}
  th {{ background: #eee8dc; font-weight: 700; color: var(--ink); }}
  td:first-child, th:first-child {{ text-align: left; }}

  .eq {{
    font-family: "Cambria Math", "Times New Roman", Georgia, serif;
    font-size: 15px;
    background: var(--surface);
    border-left: 3px solid var(--sage);
    padding: 7px 11px;
    border-radius: 4px;
    margin: 7px 0;
    color: var(--ink);
  }}
  .takeaway-bar {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-top: auto;
  }}
  .takeaway-bar .card {{ padding: 9px 12px; }}
  .takeaway-bar p {{ font-size: 13px; line-height: 1.38; }}

  .nav {{
    position: fixed;
    bottom: 0; left: 0; right: 0;
    height: 44px;
    background: #dfd8cb;
    border-top: 1px solid #cbc2b2;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 28px;
    color: var(--body);
    font-size: 13px;
  }}
  .nav button {{
    background: var(--surface);
    color: var(--ink);
    border: 1px solid #c4baa8;
    padding: 5px 14px;
    border-radius: 6px;
    cursor: pointer;
    font-weight: 600;
  }}
  .nav button:hover {{ background: var(--sage-soft); border-color: var(--sage); color: var(--sage); }}

  @media print {{
    body {{ height: auto; overflow: visible; background: white; }}
    .nav, .progress {{ display: none; }}
    .deck {{ display: block; padding: 0; }}
    .slide {{ display: flex !important; page-break-after: always; max-height: none; height: 95vh; box-shadow: none; margin: 0 auto 12px; }}
  }}
</style>
</head>
<body>
<div class="progress" id="progress"></div>
<div class="deck">

  <!-- SLIDE 1: TITLE -->
  <section class="slide title-slide active">
    <div style="display:grid; grid-template-columns: 1.35fr 0.65fr; gap: 36px; align-items: center; height: 100%;">
      <div>
        <div class="eyebrow">End-Semester Project Presentation</div>
        <h1 style="margin-bottom: 28px;">Robust Reinforcement Learning under Environmental Uncertainty &amp; Adversarial Disturbances</h1>
        <div class="meta-row" style="padding-top: 20px; font-size: 17px;">
          <div><strong>Ayush Chauhan</strong></div>
          <div>2023B5A71089P</div>
        </div>
      </div>
      <div style="display:flex; align-items:center; justify-content:center;">
        <svg viewBox="0 0 280 280" style="width: 100%; max-width: 270px; height: auto;">
          <!-- Outer soft uncertainty rings -->
          <circle cx="140" cy="140" r="118" fill="none" stroke="#d5ccc0" stroke-width="1.5" stroke-dasharray="6 6"/>
          <circle cx="140" cy="140" r="88" fill="#e6efe9" fill-opacity="0.6" stroke="#b8d0c2" stroke-width="1.8"/>
          <circle cx="140" cy="140" r="52" fill="#faf7f2" stroke="#2d5f4c" stroke-width="2.5"/>
          <!-- Perturbation channel nodes -->
          <circle cx="140" cy="22" r="11" fill="#a8452c"/>
          <circle cx="242" cy="198" r="11" fill="#96631c"/>
          <circle cx="38" cy="198" r="11" fill="#2d5f4c"/>
          <!-- Subtle connecting arcs -->
          <line x1="140" y1="33" x2="140" y2="88" stroke="#a8452c" stroke-width="2" stroke-dasharray="4 3"/>
          <line x1="232" y1="192" x2="185" y2="166" stroke="#96631c" stroke-width="2" stroke-dasharray="4 3"/>
          <line x1="48" y1="192" x2="95" y2="166" stroke="#2d5f4c" stroke-width="2" stroke-dasharray="4 3"/>
          <!-- Center policy emblem -->
          <text x="140" y="148" text-anchor="middle" font-size="28" font-weight="700" font-family="Georgia, serif" fill="#2d5f4c">&pi;*</text>
        </svg>
      </div>
    </div>
  </section>

  <!-- SLIDE 2: ABOUT THE PROJECT -->
  <section class="slide">
    <div class="eyebrow">1. Project Overview &amp; Motivation</div>
    <h2>What Is This Project About? Why Do RL Agents Fail in Deployment?</h2>
    <div class="grid-2-wide">
      <div style="display:flex; flex-direction:column; gap:12px;">
        <div class="card">
          <h3>The Sim-to-Real Robustness Gap</h3>
          <p>Standard deep RL trains and evaluates in identical, noise-free MDPs (M<sub>test</sub> = M<sub>train</sub>). Real robots face <strong>noisy/spoofed sensors</strong>, <strong>communication latency</strong>, and <strong>shifted mass or slippery terrain</strong>.</p>
        </div>
        <!-- Clean SVG diagram of 3 disturbance channels -->
        <div class="card sage" style="padding:12px 14px;">
          <h3>Three Disturbance Channels in the Agent&ndash;Environment Loop</h3>
          <svg viewBox="0 0 560 148" style="width:100%; height:auto; margin-top:4px;">
            <rect x="12" y="44" width="128" height="58" rx="9" fill="#faf7f2" stroke="#2d5f4c" stroke-width="2"/>
            <text x="76" y="69" text-anchor="middle" font-size="13" font-weight="700" fill="#27231e">SAC Policy</text>
            <text x="76" y="87" text-anchor="middle" font-size="11" fill="#6f675d">&pi;(s&#770;) &rarr; a</text>

            <rect x="408" y="44" width="140" height="58" rx="9" fill="#faf7f2" stroke="#96631c" stroke-width="2"/>
            <text x="478" y="69" text-anchor="middle" font-size="13" font-weight="700" fill="#27231e">MuJoCo Physics</text>
            <text x="478" y="87" text-anchor="middle" font-size="11" fill="#6f675d">Mass &amp; Friction</text>

            <!-- Top arrow: Action Delay -->
            <line x1="140" y1="58" x2="402" y2="58" stroke="#a8452c" stroke-width="2.2"/>
            <polygon points="402,53 410,58 402,63" fill="#a8452c"/>
            <rect x="196" y="14" width="154" height="34" rx="6" fill="#f7e9e4" stroke="#dfb8ac"/>
            <text x="273" y="29" text-anchor="middle" font-size="11.5" font-weight="700" fill="#a8452c">Actuator Channel</text>
            <text x="273" y="43" text-anchor="middle" font-size="10.5" fill="#474139">Action Delay (k steps)</text>

            <!-- Bottom arrow: Sensor Noise / PGD -->
            <line x1="408" y1="88" x2="146" y2="88" stroke="#2d5f4c" stroke-width="2.2"/>
            <polygon points="146,83 138,88 146,93" fill="#2d5f4c"/>
            <rect x="176" y="100" width="194" height="36" rx="6" fill="#e6efe9" stroke="#b8d0c2"/>
            <text x="273" y="116" text-anchor="middle" font-size="11.5" font-weight="700" fill="#2d5f4c">Sensor Channel</text>
            <text x="273" y="130" text-anchor="middle" font-size="10.5" fill="#474139">Gaussian Noise &amp; 10-Step PGD</text>

            <!-- Physics badge -->
            <rect x="415" y="6" width="126" height="28" rx="6" fill="#f6efe1" stroke="#dfd0b0"/>
            <text x="478" y="24" text-anchor="middle" font-size="11" font-weight="700" fill="#96631c">Physics Channel</text>
          </svg>
        </div>
        <div class="card ochre">
          <h3>Two Contrasting Benchmarks (Identical Dim: &Ropf;<sup>17</sup> &rarr; [&minus;1,1]<sup>6</sup>)</h3>
          <p><strong>Walker2d-v5</strong> (&Delta;t = 8 ms, terminates on falls) vs. <strong>HalfCheetah-v5</strong> (&Delta;t = 50 ms, stable planar runner, never terminates early).</p>
        </div>
      </div>
      <div style="display:flex; flex-direction:column;">
        <h3>Baseline Clean SAC Training (300k Steps, 3 Seeds)</h3>
        <div class="fig-wrap"><img src="{imgs['mid_lc']}" alt="Mid-Sem Clean Learning Curves" /></div>
        <div class="card" style="padding:10px 14px;">
          <p style="font-size:13.5px;">Clean SAC converges reliably on both tasks: <strong>Walker2d-v5 = 3788.3 &plusmn; 287.6</strong> (6.7% falls) and <strong>HalfCheetah-v5 = 8245.5 &plusmn; 765.0</strong> (0% falls).</p>
        </div>
      </div>
    </div>
  </section>

  <!-- SLIDE 3: MID-SEMESTER RECAP (1 SLIDE) -->
  <section class="slide">
    <div class="eyebrow">2. Mid-Semester Recap (Phase I Complete)</div>
    <h2>What We Did &amp; Found in Mid-Sem: Baseline Fragility Diagnosis</h2>
    <div class="fig-wrap"><img src="{imgs['mid_deg']}" alt="Mid-Sem Degradation Curves" /></div>
    <div class="takeaway-bar">
      <div class="card terra"><p><strong>Action Delay Is Most Destructive:</strong> 1-step lag drops return <strong>31%</strong> (Walker2d) &amp; <strong>70%</strong> (HalfCheetah, 50 ms step &mdash; <em>Control-Frequency Paradox</em>); 2 steps collapses both.</p></div>
      <div class="card ochre"><p><strong>Adversarial PGD Is 2.4&ndash;3.2&times; Deadlier:</strong> 10-step Critic-PGD breaks policies at <strong>0.13&ndash;0.16 &sigma;<sub>s</sub></strong> vs. <strong>0.40&ndash;0.41 &sigma;<sub>s</sub></strong> for random Gaussian noise.</p></div>
      <div class="card sage"><p><strong>Asymmetric Physics Shifts:</strong> Heavy mass saturates torques (&epsilon;<sub>50</sub> = 1.31&times; / 1.67&times;), while lighter bodies never fail. Walker2d slips on ice (0.22&times;); HalfCheetah keeps 62%.</p></div>
    </div>
  </section>

  <!-- SLIDE 4: MID-SEM FEEDBACK & END-SEM GOALS -->
  <section class="slide">
    <div class="eyebrow">3. Addressing Mid-Semester Feedback</div>
    <h2>Midsem Feedback</h2>
    <div class="card terra" style="margin-bottom: 16px;">
      <h3>Mid-Semester Viva Feedback Received</h3>
      <p style="font-size:16px;"><em>&ldquo;Everyone already knows standard SAC breaks under noise, delay, and physics shifts &mdash; stress-testing alone lacks novelty. What new scientific discovery or algorithmic contribution will you make?&rdquo;</em></p>
    </div>
    <div class="grid-3" style="flex: 1;">
      <div class="card ochre">
        <div class="badge b-ochre">Goal 1 &bull; Calibration</div>
        <h3>Turn &epsilon;<sub>50</sub> into a Unified Unit</h3>
        <p>Use our Mid-Sem 50%-loss breaking points (&epsilon;<sub>50</sub>) to map incompatible physical scales (&sigma;<sub>s</sub>, integer steps, multipliers) onto one comparable difficulty scale (0.5&times;, 1.0&times;, 1.5&times; &epsilon;<sub>50</sub>).</p>
      </div>
      <div class="card terra">
        <div class="badge b-terra">Goal 2 &bull; RQ2 Scientific Discovery</div>
        <h3>Cross-Channel Transfer &amp; Interference</h3>
        <p>Train 4 specialized single-channel robust SAC defenses and evaluate <strong>every defense against all 5 channels</strong> to discover when defending one channel <em>actively hurts</em> another (Negative Transfer).</p>
      </div>
      <div class="card sage">
        <div class="badge b-sage">Goal 3 &bull; RQ3 Novel Algorithm</div>
        <h3>&epsilon;<sub>50</sub>-Calibrated MC-SA</h3>
        <p>Extend ATSA (ICML 2025) from single-channel MARL to <strong>multi-channel continuous control</strong> using &epsilon;<sub>50</sub> curriculum scaling + an adaptive max-entropy channel bandit, plus an uncalibrated ablation.</p>
      </div>
    </div>
  </section>

  <!-- SLIDE 5: LITERATURE REVIEW -->
  <section class="slide">
    <div class="eyebrow">4. Literature Review &amp; Theoretical Grounding</div>
    <h2>Key Papers Studied &amp; Their Direct Role in Our Implementation</h2>
    <div class="grid-4">
      <div class="card sage">
        <div class="badge b-sage">ICML 2024 &bull; Dynamics Robustness</div>
        <h3>Single-Trajectory Distributionally Robust RL</h3>
        <p style="font-size:13px; color:var(--muted); margin-bottom:5px;"><em>Liang, Ma, Blanchet, Yang, Zhang &amp; Zhou (2024)</em></p>
        <p>Introduces <strong>DRQ</strong>, solving dual <em>f</em>-divergence robust Bellman backups from a single online trajectory without a generative simulator.</p>
        <p style="margin-top:6px;"><strong>Our Role:</strong> Motivates our <code>DRQ-SAC</code> fixed-&beta; KL-dual entropic-risk critic modification.</p>
      </div>
      <div class="card ochre">
        <div class="badge b-ochre">ICML 2024 &bull; Corruption Robustness</div>
        <h3>Towards Robust Model-Based RL Against Adversarial Corruption</h3>
        <p style="font-size:13px; color:var(--muted); margin-bottom:5px;"><em>Ye, He, Gu &amp; Zhang (2024)</em></p>
        <p>Proposes TV information-ratio weighted MLE achieving optimal additive regret &Otilde;(&radic;T + C) under adversarial transition/reward corruption.</p>
        <p style="margin-top:6px;"><strong>Our Role:</strong> Clarifies training-time data poisoning vs. our deployment-time shift focus (orthogonal future extension).</p>
      </div>
      <div class="card terra">
        <div class="badge b-terra">ICLR 2025 &bull; Unified Benchmark</div>
        <h3>Robust Gymnasium: A Unified Modular Benchmark for Robust RL</h3>
        <p style="font-size:13px; color:var(--muted); margin-bottom:5px;"><em>Gu, Shi, Wen, Jin, Mazumdar, Chi, Wierman &amp; Spanos (2025)</em></p>
        <p>Organizes RL disruptions into Observation, Action, Reward, and Environment channels; shows no single existing method excels across all channels.</p>
        <p style="margin-top:6px;"><strong>Our Role:</strong> Directly provides our 5-disturbance taxonomy and motivates our RQ2 Cross-Channel Transfer Matrix.</p>
      </div>
      <div class="card sage">
        <div class="badge b-sage">ICML 2025 &bull; Stochastic Adversary</div>
        <h3>Robust Multi-Agent RL with Stochastic Adversary (ATSA)</h3>
        <p style="font-size:13px; color:var(--muted); margin-bottom:5px;"><em>Zhou, Liu, Zhou &amp; Guo (2025)</em></p>
        <p>Shows deterministic worst-case adversaries overfit to narrow directions; introduces a maximum-entropy stochastic adversary for better generalization.</p>
        <p style="margin-top:6px;"><strong>Our Role:</strong> Directly extended into our novel single-agent, multi-channel <strong><code>MC-SA</code></strong> adaptive curriculum.</p>
      </div>
    </div>
    <p style="font-size:12.5px; color:var(--muted); margin-top:8px;"><strong>Foundational Baselines Also Referenced:</strong> Soft Actor-Critic (Haarnoja et al., ICML 2018) &bull; State-Adversarial MDP &amp; Policy Smoothing (Zhang et al., NeurIPS 2020; ICLR 2021) &bull; RARL (Pinto et al., ICML 2017).</p>
  </section>

  <!-- SLIDE 6: ISO-FRAGILITY CALIBRATION -->
  <section class="slide">
    <div class="eyebrow">5. Experimental Foundation &bull; Equalizing Incompatible Units</div>
    <h2>Iso-Fragility Calibration (&epsilon;<sub>50</sub>): Bridging Mid-Sem to End-Sem</h2>
    <div class="grid-2-wide">
      <div style="display:flex; flex-direction:column; gap:10px;">
        <table>
          <thead>
            <tr><th>Disturbance</th><th>Walker2d &epsilon;<sub>50</sub></th><th>HalfCheetah &epsilon;<sub>50</sub></th><th>1.0&times; Clean (W/HC)</th><th>Uncal. Abl.</th></tr>
          </thead>
          <tbody>
            <tr><td><code>obs_noise</code></td><td><strong>0.40 &sigma;<sub>s</sub></strong></td><td><strong>0.41 &sigma;<sub>s</sub></strong></td><td>42.4% / 48.4%</td><td>0.50 &sigma;<sub>s</sub></td></tr>
            <tr><td><code>obs_adv</code> (PGD)</td><td><strong>0.16 &sigma;<sub>s</sub></strong></td><td><strong>0.13 &sigma;<sub>s</sub></strong></td><td>55.8% / 43.6%</td><td>0.50 &sigma;<sub>s</sub></td></tr>
            <tr><td><code>act_delay</code></td><td><strong>1.28 steps</strong></td><td><strong>0.72 steps</strong></td><td>69.2% / 30.2%</td><td>4 steps</td></tr>
            <tr><td><code>mass</code> (&uarr;)</td><td><strong>1.31&times;</strong></td><td><strong>1.67&times;</strong></td><td>58.7% / 48.6%</td><td>2.50&times;</td></tr>
            <tr><td><code>friction</code> (&darr;)</td><td><strong>0.22&times;</strong></td><td><strong>0.20&times;*</strong></td><td>49.3% / 82.3%*</td><td>0.10&times;</td></tr>
          </tbody>
        </table>
        <div class="card sage">
          <p style="font-size:13.5px;"><strong>Empirical Check:</strong> At 1.0&times; &epsilon;<sub>50</sub>, Clean SAC averages <strong>55.1%</strong> (Walker2d) and <strong>50.6%</strong> (HalfCheetah)&mdash;approximately equalized on average (per-channel 0.30&ndash;0.82 due to discrete delay steps &amp; HalfCheetah&rsquo;s friction floor).</p>
        </div>
        <p style="font-size:12.5px; color:var(--muted);">*HalfCheetah friction uses its &epsilon;<sub>80</sub> onset (0.20&times;). Discrete <code>act_delay</code> evaluates 1 step at 0.5&times;/1.0&times; and 2 steps at 1.5&times; on both environments.</p>
      </div>
      <div style="display:flex; flex-direction:column;">
        <h3>Why Sensor Budgets Needed Separate Calibration</h3>
        <div class="fig-wrap"><img src="{imgs['mid_rva']}" alt="Random vs Adversarial Sensor Attacks" /></div>
        <p style="font-size:13px; color:var(--muted);">10-step Critic-PGD collapses Clean SAC at 2.4&ndash;3.2&times; smaller &epsilon; than random Gaussian noise.</p>
      </div>
    </div>
  </section>

  <!-- SLIDE 7: HOW WE MODIFIED STANDARD SAC -->
  <section class="slide">
    <div class="eyebrow">6. Algorithmic Modifications &bull; Common SAC Backbone (256&times;256 MLP, 300k Steps, 3 Seeds)</div>
    <h2>How We Modified Standard SAC for Each Robustness Channel</h2>
    <div class="grid-4">
      <div class="card terra">
        <div class="badge b-terra">Modifies Actor Loss in SAC.train()</div>
        <h3>1. SA-SAC (Sensor Defense)</h3>
        <p>Subclasses SB3 <code>SAC.train()</code>: adds Gaussian rollout noise (&sigma; = 0.10) + a <strong>Lipschitz policy smoothness penalty</strong> on perturbed states s&#771; = s + &delta;:</p>
        <div class="eq">L<sub>actor</sub> = L<sub>SAC</sub> + &lambda; E[ ||&mu;<sub>&theta;</sub>(s + &delta;) &minus; &mu;<sub>&theta;</sub>(s)||<sub>2</sub><sup>2</sup> ], &nbsp; &lambda; = 10</div>
      </div>
      <div class="card sage">
        <div class="badge b-sage">Modifies Critic Backup in SAC.train()</div>
        <h3>2. DRQ-SAC (DRQ-Inspired Critic)</h3>
        <p>Subclasses <code>SAC.train()</code> (motivated by Liang et al., 2024): replaces empirical target V(s&prime;) with a <strong>fixed-&beta; KL-dual soft-min</strong> over M = 8 local next-observation samples:</p>
        <div class="eq">V<sub>DR</sub>(s&prime;) = &minus;(1/&beta;) log( (1/M) &Sigma; exp(&minus;&beta; V(s&prime; + &delta;<sub>m</sub>)) ), &nbsp; &beta; = 0.1</div>
      </div>
      <div class="card ochre">
        <div class="badge b-ochre">Modifies Observation Space + Env Wrapper</div>
        <h3>3. Delay-SAC (Actuator Defense)</h3>
        <p>Standard SAC update, wrapped with random episode delay k &isin; {{0, 1, 2}} and <strong>action-history augmentation</strong> to restore the Markov property:</p>
        <div class="eq">s&#770;<sub>t</sub> = [ s<sub>t</sub>, a<sub>t&minus;2</sub>, a<sub>t&minus;1</sub> ] &isin; &Ropf;<sup>17</sup> &rarr; &Ropf;<sup>29</sup></div>
      </div>
      <div class="card">
        <div class="badge b-sage">Modifies Physics Wrapper Only</div>
        <h3>4. DR-SAC (Physics Defense)</h3>
        <p>Standard SAC update, wrapped with episode-level <strong>Domain Randomization</strong> resampled from nominal MuJoCo model parameters at every reset:</p>
        <div class="eq">m ~ U[0.6, 1.8], &nbsp;&nbsp; f ~ U[0.2, 2.5]</div>
      </div>
    </div>
  </section>

  <!-- SLIDE 8: NOVEL MC-SA ALGORITHM -->
  <section class="slide">
    <div class="eyebrow">7. Our Novel Unified Algorithm (RQ3)</div>
    <h2>&epsilon;<sub>50</sub>-Calibrated Multi-Channel Stochastic Adversary (MC-SA)</h2>
    <!-- Clean SVG architecture diagram of MC-SA -->
    <div class="card" style="padding:10px 14px; margin-bottom:12px;">
      <svg viewBox="0 0 1120 124" style="width:100%; height:auto;">
        <rect x="8" y="20" width="235" height="84" rx="10" fill="#f6efe1" stroke="#96631c" stroke-width="2"/>
        <text x="125" y="47" text-anchor="middle" font-size="14" font-weight="700" fill="#27231e">1. Adaptive Channel Bandit</text>
        <text x="125" y="68" text-anchor="middle" font-size="12" fill="#474139">p(k) &prop; exp(&eta;(1 &minus; J&#772;k)) + pmin</text>
        <text x="125" y="88" text-anchor="middle" font-size="11" fill="#6f675d">Targets weakest channel (&eta;=3, pmin=0.08)</text>

        <line x1="243" y1="62" x2="290" y2="62" stroke="#2d5f4c" stroke-width="2.5"/>
        <polygon points="290,56 300,62 290,68" fill="#2d5f4c"/>

        <rect x="300" y="20" width="248" height="84" rx="10" fill="#e6efe9" stroke="#2d5f4c" stroke-width="2"/>
        <text x="424" y="47" text-anchor="middle" font-size="14" font-weight="700" fill="#27231e">2. &epsilon;50 Curriculum Scaling</text>
        <text x="424" y="68" text-anchor="middle" font-size="12" fill="#474139">&beta;(t) = min(1, 0.2 + 0.8&middot;t/100k)</text>
        <text x="424" y="88" text-anchor="middle" font-size="11" fill="#6f675d">5 channels: clean, L&infin; obs, delay, mass, fric</text>

        <line x1="548" y1="62" x2="595" y2="62" stroke="#2d5f4c" stroke-width="2.5"/>
        <polygon points="595,56 605,62 595,68" fill="#2d5f4c"/>

        <rect x="605" y="20" width="252" height="84" rx="10" fill="#f7e9e4" stroke="#a8452c" stroke-width="2"/>
        <text x="731" y="47" text-anchor="middle" font-size="14" font-weight="700" fill="#27231e">3. Unified Smooth-History SAC</text>
        <text x="731" y="68" text-anchor="middle" font-size="12" fill="#474139">State: [st, at&minus;2, at&minus;1] &isin; &Ropf;29</text>
        <text x="731" y="88" text-anchor="middle" font-size="11" fill="#6f675d">Mild SmoothSAC (&lambda;=3, sensor dims only)</text>

        <line x1="857" y1="62" x2="904" y2="62" stroke="#2d5f4c" stroke-width="2.5"/>
        <polygon points="904,56 914,62 904,68" fill="#2d5f4c"/>

        <rect x="914" y="20" width="198" height="84" rx="10" fill="#faf7f2" stroke="#6f675d" stroke-width="2"/>
        <text x="1013" y="47" text-anchor="middle" font-size="14" font-weight="700" fill="#27231e">Episode Feedback</text>
        <text x="1013" y="68" text-anchor="middle" font-size="12" fill="#474139">Update EMA J&#772;k &amp; log p(k)</text>
        <text x="1013" y="88" text-anchor="middle" font-size="11" fill="#6f675d">Feeds back to Step 1</text>
      </svg>
    </div>
    <div class="grid-3" style="flex:1;">
      <div class="card sage">
        <h3>Why Adaptive Bandit?</h3>
        <p>Maintains EMA normalized return J&#772;<sub>k</sub> per channel so training budget automatically shifts toward whichever physical channel lags behind clean performance.</p>
      </div>
      <div class="card ochre">
        <h3>Zero-Padded Smoothness</h3>
        <p>Sets &sigma;<sub>aug</sub> = [&sigma;<sub>s</sub> &isin; &Ropf;<sup>17</sup>, 0 &isin; &Ropf;<sup>12</sup>] so mild Lipschitz regularization (&lambda;=3) protects sensor inputs without corrupting remembered action history.</p>
      </div>
      <div class="card terra">
        <h3>Uncalibrated-Severe Ablation</h3>
        <p><code>MC-SA Uncal.</code> runs the same architecture with raw severe levels, no ramp, 0.5&sigma; smoothing, and 4-step delay&mdash;testing what happens under naive severe multi-channel training.</p>
      </div>
    </div>
  </section>

  <!-- SLIDE 9: TRANSFER HEATMAP 1.0x -->
  <section class="slide">
    <div class="eyebrow">8. RQ2 Results &bull; Breaking-Point Regime (1.0&times; &epsilon;<sub>50</sub>, 6,720 Episodes)</div>
    <h2>Cross-Channel Transfer Matrix Exposes Single-Channel Trade-offs</h2>
    <div class="fig-wrap"><img src="{imgs['hm1']}" alt="Transfer Heatmap 1.0x" /></div>
    <div class="takeaway-bar">
      <div class="card terra"><p><strong>Single-Channel Negative Transfer:</strong> <code>Delay-SAC</code> gains <strong>+22.7 pp</strong> on HalfCheetah delay, but drops <strong>&minus;31.1 pp</strong> on friction &amp; <strong>&minus;27.6 pp</strong> on Walker2d PGD.</p></div>
      <div class="card ochre"><p><strong>DRQ-SAC Clean Retention:</strong> Keeps highest clean return (<strong>96.8% / 81.0%</strong>) &amp; boosts Walker2d noise (+18.9 pp), but stays vulnerable on HalfCheetah delay.</p></div>
      <div class="card sage"><p><strong>MC-SA (Ours) Balance:</strong> Eliminates severe blind spots, gaining <strong>+24.3 pp</strong> on HalfCheetah delay while staying competitive across all other channels.</p></div>
    </div>
  </section>

  <!-- SLIDE 10: TRANSFER HEATMAP 1.5x -->
  <section class="slide">
    <div class="eyebrow">9. RQ2 &amp; RQ3 Results &bull; Severe Regime (1.5&times; &epsilon;<sub>50</sub>)</div>
    <h2>Severe Shift Regime: MC-SA Ranks #1 in Mean Robust &amp; Worst-Case on Both Envs</h2>
    <div class="fig-wrap"><img src="{imgs['hm15']}" alt="Transfer Heatmap 1.5x" /></div>
    <div class="takeaway-bar">
      <div class="card sage"><p><strong>Walker2d-v5 (#1 Mean &amp; Worst):</strong> Clean SAC collapses to <strong>9.3%</strong> mean / <strong>0%</strong> worst. <strong>MC-SA reaches 30.6% (3.3&times; Clean)</strong> with green gains across all 5 channels!</p></div>
      <div class="card sage"><p><strong>HalfCheetah-v5 (#1 Mean &amp; Worst):</strong> Under 2-step delay, Clean SAC crashes to <strong>1.5%</strong> while <strong>MC-SA holds 32.0% worst-case (21&times; Clean)</strong> &amp; <strong>35.6% mean</strong>.</p></div>
      <div class="card ochre"><p><strong>Hypothesis B Rejected:</strong> At 1.5&times; Walker2d, asymmetry ran <em>opposite</em> to our prediction: <code>Delay-SAC</code> gained +34.3 pp on heavy mass while <code>DR-SAC</code> gained only +5.8 pp on delay.</p></div>
    </div>
  </section>

  <!-- SLIDE 11: SMOOTHNESS VS LATENCY -->
  <section class="slide">
    <div class="eyebrow">10. RQ2 Deep Dive &bull; Controlling for Clean-Return Confounders</div>
    <h2>Smoothness vs. Latency Trade-off (Self-Normalized Retention Analysis)</h2>
    <div class="fig-wrap"><img src="{imgs['smooth']}" alt="Smoothness vs Latency Trade-off" /></div>
    <div class="takeaway-bar">
      <div class="card ochre"><p><strong>Hypothesis A (Ice/Mass) Rejected:</strong> After normalizing each method by its own clean return, <code>SA-SAC</code> matches/beats Clean SAC on ice &amp; mass (Walker2d raw falls were clean under-training).</p></div>
      <div class="card terra"><p><strong>Confounder-Free Negative Transfer:</strong> On HalfCheetah, <code>SA-SAC</code> keeps <strong>71.0%</strong> on PGD (vs. 43.6% Clean), yet plunges to <strong>14.3%</strong> on delay (vs. 30.2%); Walker2d: <strong>58.5% vs 69.2%</strong>.</p></div>
      <div class="card sage"><p><strong>MC-SA Breaks the Trade-off:</strong> Mild smoothing (&lambda;=3) + action-history reaches <strong>76.0% / 94.5%</strong> self-retention under 1.0&times; delay &amp; <strong>+27.6 pp</strong> on severe Walker2d PGD.</p></div>
    </div>
  </section>

  <!-- SLIDE 12: PARETO FRONTIER & PER-SEED STATS -->
  <section class="slide">
    <div class="eyebrow">11. RQ3 Evaluation &bull; Clean vs. Worst-Case Frontier (n = 3 Seeds)</div>
    <h2>MC-SA Dominates HalfCheetah Worst-Case &amp; Ties Within Noise on Walker2d 1.0&times;</h2>
    <div class="fig-wrap"><img src="{imgs['pareto']}" alt="Clean vs Worst Case Pareto" /></div>
    <div class="takeaway-bar">
      <div class="card sage"><p><strong>HalfCheetah (Statistically Clear #1):</strong> MC-SA hits <strong>43.9%</strong> agg. / <strong>40.2% &plusmn; 2.9%</strong> per-seed worst-case (vs. Clean <strong>28.9% &plusmn; 2.9%</strong>) &amp; <strong>24&times; smaller clean std</strong>.</p></div>
      <div class="card ochre"><p><strong>Walker2d 1.0&times; (Tied in Noise):</strong> MC-SA is 45.6% agg. / <strong>38.3% &plusmn; 23.1%</strong> per-seed (tied with DR-SAC 42.8% &plusmn; 25.7% &amp; Clean 38.9% &plusmn; 23.9%; unconverged at 300k).</p></div>
      <div class="card sage"><p><strong>Zero Added Falls Under Delay:</strong> Though robust Walker2d policies fall 37&ndash;60% clean, 1-step delay adds <strong>0 extra falls</strong> for MC-SA (43.3% vs 50.0% clean) vs <strong>+43.3 pp</strong> for Clean SAC.</p></div>
    </div>
  </section>

  <!-- SLIDE 13: LEARNING CURVES & ADAPTIVE WEIGHTS -->
  <section class="slide">
    <div class="eyebrow">12. RQ3 Ablation &amp; Internal Mechanism</div>
    <h2>Naive Severe Collapse vs. MC-SA Adaptive Channel Discovery</h2>
    <div class="grid-2">
      <div style="display:flex; flex-direction:column; min-height:0;">
        <h3>Clean Learning Curves (300k Steps, Mean &plusmn; Std)</h3>
        <div class="fig-wrap"><img src="{imgs['curves']}" alt="Robust Learning Curves" /></div>
        <div class="card terra" style="padding:9px 12px;">
          <p style="font-size:13px;"><strong>Naive Severe Collapse:</strong> <code>MC-SA Uncal.</code> (raw severe levels, no ramp, 0.5&sigma; smoothing, 4-step delay) flatlines near zero (<strong>&minus;90.7% / &minus;83.2%</strong> clean).</p>
        </div>
      </div>
      <div style="display:flex; flex-direction:column; min-height:0;">
        <h3>MC-SA Adaptive Channel Probabilities p(k)</h3>
        <div class="fig-wrap"><img src="{imgs['weights']}" alt="MC-SA Adaptive Weights" /></div>
        <div class="card sage" style="padding:9px 12px;">
          <p style="font-size:13px;"><strong>Autonomous Bottleneck Detection:</strong> Right after the 100k ramp on HalfCheetah, the bandit boosts <strong>Act Delay</strong> to <strong>39%</strong>, then smoothly relaxes toward 29% as the agent adapts.</p>
        </div>
      </div>
    </div>
  </section>

  <!-- SLIDE 14: CONCLUSIONS & Q&A -->
  <section class="slide">
    <div class="eyebrow">13. Summary, Limitations &amp; Future Work</div>
    <h2>Key Takeaways &amp; Honest Limitations</h2>
    <div class="grid-2" style="margin-top:6px;">
      <div class="card sage">
        <h3>1. Mid-Sem Diagnosis &rarr; End-Sem Calibration</h3>
        <p>Converted empirical &epsilon;<sub>50</sub> breaking points into an approximately equalized cross-channel scale (55.1% / 50.6% mean Clean SAC retention at 1.0&times;).</p>
      </div>
      <div class="card terra">
        <h3>2. Rigorous Hypothesis Testing (RQ2)</h3>
        <p>Controlling for clean performance rejected our initial ice/mass &amp; mass-to-delay hypotheses while proving consistent <strong>Smoothness &rarr; Latency</strong> negative transfer on both environments.</p>
      </div>
      <div class="card sage">
        <h3>3. Unified Multi-Channel Defense (RQ3)</h3>
        <p><strong>MC-SA</strong> ranks #1 worst-case on HalfCheetah across all tiers (21&times; Clean at 1.5&times;) and #1 mean robust at 1.5&times; on both benchmarks (3.3&times; Clean on Walker2d).</p>
      </div>
      <div class="card ochre">
        <h3>4. Limitations &amp; Next Steps</h3>
        <p>300k steps left Walker2d unconverged (37&ndash;60% clean falls, high seed variance). Next steps: 1M-step training, single-factor &epsilon;<sub>50</sub> ablation, and combining with Ye et al. (2024) reward-corruption defenses.</p>
      </div>
    </div>
    <div class="card" style="margin-top:14px; text-align:center; background:var(--sage); border-color:var(--sage);">
      <p style="color:#faf7f2; font-size:16px;"><strong>Thank You! &nbsp;&bull;&nbsp; Questions &amp; Discussion</strong> &nbsp;&bull;&nbsp; Code, 42 Checkpoints &amp; Report: <code style="background:rgba(255,255,255,0.16); color:#faf7f2;">github.com/x3rux/robust-rl-uncertainty</code></p>
    </div>
  </section>

</div>

<div class="nav">
  <div>Robust RL End-Semester Presentation &mdash; Ayush Chauhan (2023B5A71089P)</div>
  <div style="display:flex; align-items:center; gap:10px;">
    <button onclick="go(-1)">&larr; Prev</button>
    <span id="counter" style="min-width:54px; text-align:center; font-weight:600;">1 / 14</span>
    <button onclick="go(1)">Next &rarr;</button>
  </div>
</div>

<script>
  const slides = Array.from(document.querySelectorAll('.slide'));
  let idx = 0;
  function show(n) {{
    idx = (n + slides.length) % slides.length;
    slides.forEach((s, i) => s.classList.toggle('active', i === idx));
    document.getElementById('counter').textContent = `${{idx + 1}} / ${{slides.length}}`;
    document.getElementById('progress').style.width = `${{((idx + 1) / slides.length) * 100}}%`;
  }}
  function go(d) {{ show(idx + d); }}
  document.addEventListener('keydown', e => {{
    if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') go(1);
    if (e.key === 'ArrowLeft' || e.key === 'PageUp') go(-1);
    if (e.key === 'f' || e.key === 'F') {{
      if (!document.fullscreenElement) document.documentElement.requestFullscreen();
      else document.exitFullscreen();
    }}
  }});
  show(0);
</script>
</body>
</html>
"""
    OUT.write_text(html, encoding="utf-8")
    print(f"[done] Wrote warm-linen 14-slide presentation to {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build()

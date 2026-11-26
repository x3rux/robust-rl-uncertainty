"""
Build a self-contained End-Semester HTML presentation (endsem_slides.html)
with Base64-embedded publication figures from report/endsem_figures/.

Usage:
    python -m src.build_endsem_slides
"""

from __future__ import annotations

import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "endsem_figures"
OUT = ROOT / "endsem_slides.html"


def b64_img(name: str) -> str:
    path = FIG / name
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def build():
    imgs = {
        "hm1": b64_img("transfer_heatmap_1p0x.png"),
        "hm15": b64_img("transfer_heatmap_1p5x.png"),
        "smooth": b64_img("smoothness_vs_latency.png"),
        "pareto": b64_img("pareto_clean_vs_worst.png"),
        "curves": b64_img("robust_learning_curves.png"),
        "weights": b64_img("mcsa_channel_weights.png"),
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>End-Semester Presentation — Robust RL under Uncertainty & Adversarial Disturbances</title>
<style>
  :root {{
    --bg: #0f172a;
    --card: #1e293b;
    --surface: #ffffff;
    --ink: #0f172a;
    --muted: #475569;
    --accent: #1d4ed8;
    --accent-soft: #dbeafe;
    --green: #15803d;
    --green-soft: #dcfce7;
    --red: #b91c1c;
    --red-soft: #fee2e2;
    --amber: #b45309;
    --amber-soft: #fef3c7;
    --border: #e2e8f0;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background: var(--bg);
    color: var(--ink);
    height: 100vh;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }}
  .deck {{
    flex: 1;
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 20px 28px 54px;
  }}
  .slide {{
    display: none;
    width: 100%;
    max-width: 1240px;
    height: 100%;
    max-height: 740px;
    background: var(--surface);
    border-radius: 14px;
    box-shadow: 0 25px 60px rgba(0, 0, 0, 0.45);
    padding: 36px 46px;
    flex-direction: column;
    overflow: hidden;
  }}
  .slide.active {{ display: flex; }}
  .slide.title-slide {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #1d4ed8 100%);
    color: #f8fafc;
    justify-content: center;
    padding: 56px 68px;
  }}
  .eyebrow {{
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 6px;
  }}
  .title-slide .eyebrow {{ color: #93c5fd; margin-bottom: 14px; }}
  h1 {{ font-size: 40px; line-height: 1.15; font-weight: 800; margin-bottom: 18px; }}
  h2 {{ font-size: 27px; line-height: 1.2; font-weight: 800; color: #0f172a; margin-bottom: 16px; }}
  h3 {{ font-size: 16px; font-weight: 700; margin-bottom: 6px; color: #0f172a; }}
  p, li {{ font-size: 15.5px; line-height: 1.48; color: #334155; }}
  ul {{ padding-left: 20px; }}
  li {{ margin-bottom: 6px; }}
  .subtitle {{ font-size: 20px; color: #cbd5e1; max-width: 820px; line-height: 1.45; margin-bottom: 34px; }}
  .meta-row {{ display: flex; gap: 28px; flex-wrap: wrap; font-size: 15px; color: #e2e8f0; border-top: 1px solid rgba(255,255,255,0.2); padding-top: 20px; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; flex: 1; min-height: 0; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 16px; flex: 1; }}
  .card {{
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 18px;
  }}
  .card.blue {{ background: #eff6ff; border-color: #bfdbfe; }}
  .card.green {{ background: var(--green-soft); border-color: #86efac; }}
  .card.red {{ background: var(--red-soft); border-color: #fca5a5; }}
  .card.amber {{ background: var(--amber-soft); border-color: #fcd34d; }}
  .fig-wrap {{
    flex: 1;
    min-height: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    margin: 6px 0 10px;
  }}
  .fig-wrap img {{
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
    border-radius: 6px;
    border: 1px solid var(--border);
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; margin-top: 6px; }}
  th, td {{ padding: 8px 10px; text-align: center; border-bottom: 1px solid var(--border); }}
  th {{ background: #f1f5f9; font-weight: 700; color: #0f172a; }}
  td:first-child, th:first-child {{ text-align: left; }}
  .badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
  }}
  .b-green {{ background: var(--green-soft); color: var(--green); }}
  .b-red {{ background: var(--red-soft); color: var(--red); }}
  .b-blue {{ background: var(--accent-soft); color: var(--accent); }}
  .eq {{
    font-family: "Cambria Math", "Times New Roman", serif;
    font-size: 16px;
    background: #ffffff;
    border-left: 3px solid var(--accent);
    padding: 8px 12px;
    border-radius: 4px;
    margin: 8px 0;
    color: #0f172a;
  }}
  .takeaway-bar {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-top: auto;
  }}
  .takeaway-bar .card {{ padding: 10px 13px; }}
  .takeaway-bar p {{ font-size: 13.5px; line-height: 1.38; }}
  .nav {{
    position: fixed;
    bottom: 0; left: 0; right: 0;
    height: 46px;
    background: rgba(15, 23, 42, 0.96);
    border-top: 1px solid rgba(255,255,255,0.1);
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 28px;
    color: #cbd5e1;
    font-size: 13px;
  }}
  .nav button {{
    background: #1e293b;
    color: #f8fafc;
    border: 1px solid #334155;
    padding: 6px 14px;
    border-radius: 6px;
    cursor: pointer;
    font-weight: 600;
  }}
  .nav button:hover {{ background: #334155; }}
  .progress {{
    position: fixed;
    top: 0; left: 0; height: 4px;
    background: #3b82f6;
    transition: width 0.25s ease;
  }}
</style>
</head>
<body>
<div class="progress" id="progress"></div>
<div class="deck">

  <!-- SLIDE 1: TITLE -->
  <section class="slide title-slide active">
    <div class="eyebrow">End-Semester Project Defense</div>
    <h1>Robust Reinforcement Learning under Environmental Uncertainty &amp; Adversarial Disturbances</h1>
    <p class="subtitle">
      From Empirical Iso-Fragility Calibration (&epsilon;<sub>50</sub>) to Discovering Cross-Channel Negative Transfer
      and a Unified Multi-Channel Stochastic Adversary (MC-SA)
    </p>
    <div class="meta-row">
      <div><strong>Author:</strong> Ayush Chauhan (2023B5A71089P)</div>
      <div><strong>Department:</strong> Computer Science</div>
      <div><strong>Benchmarks:</strong> Walker2d-v5 &amp; HalfCheetah-v5 (42 Policies, 6,720 Transfer Episodes)</div>
    </div>
  </section>

  <!-- SLIDE 2: FEEDBACK & NOVELTY PILLARS -->
  <section class="slide">
    <div class="eyebrow">Addressing Mid-Semester Viva Feedback</div>
    <h2>Moving Beyond Stress-Testing: Three Pillars of Novelty</h2>
    <div class="card amber" style="margin-bottom: 18px;">
      <h3>Mid-Sem Critique Addressed</h3>
      <p><em>&ldquo;Simply stress-testing standard SAC under noise, delay, and physics shifts lacks standalone novelty&mdash;what new scientific discovery or algorithmic contribution will you make?&rdquo;</em></p>
    </div>
    <div class="grid-3" style="flex: 1;">
      <div class="card blue">
        <div class="badge b-blue" style="margin-bottom:8px;">Pillar 1 &bull; Calibration</div>
        <h3>Iso-Fragility Unit (&epsilon;<sub>50</sub>)</h3>
        <p>Turns our Mid-Sem breaking points into a unified equal-difficulty unit across incompatible physical scales (sensor &sigma;<sub>s</sub>, discrete control steps, mass/friction multipliers).</p>
      </div>
      <div class="card red">
        <div class="badge b-red" style="margin-bottom:8px;">Pillar 2 &bull; RQ2 Discovery</div>
        <h3>Cross-Channel Negative Transfer</h3>
        <p>Trains 4 specialized single-channel SAC defenses and tests each across <strong>all 5 channels</strong>&mdash;uncovering consistent <strong>Smoothness vs. Latency</strong> negative transfer after self-normalization.</p>
      </div>
      <div class="card green">
        <div class="badge b-green" style="margin-bottom:8px;">Pillar 3 &bull; RQ3 Algorithm</div>
        <h3>&epsilon;<sub>50</sub>-Calibrated MC-SA</h3>
        <p>Adaptive multi-channel stochastic curriculum extending ATSA (ICML 2025). Achieves <strong>#1 worst-case on HalfCheetah (all tiers)</strong> &amp; <strong>#1 severe mean robust on both envs</strong>.</p>
      </div>
    </div>
  </section>

  <!-- SLIDE 3: PHASE I CALIBRATION RECAP -->
  <section class="slide">
    <div class="eyebrow">Phase I Foundation (RQ1)</div>
    <h2>Iso-Fragility Calibration (&epsilon;<sub>50</sub>): Equalizing Incompatible Units</h2>
    <p style="margin-bottom:10px;">Using Mid-Sem Clean SAC breaking points (<code>Walker2d-v5</code>: 3788.3 &plusmn; 287.6; <code>HalfCheetah-v5</code>: 8245.5 &plusmn; 765.0), every channel is scaled by a common difficulty multiplier <em>c</em> &isin; {{0.5&times;, 1.0&times;, 1.5&times;}}.</p>
    <table>
      <thead>
        <tr>
          <th>Channel</th><th>Disturbance</th><th>Walker2d (&epsilon;<sub>80</sub> / &epsilon;<sub>50</sub>)</th><th>HalfCheetah (&epsilon;<sub>80</sub> / &epsilon;<sub>50</sub>)</th><th>Clean SAC @ 1.0&times; (W / HC)</th><th>Uncalibrated Ablation</th>
        </tr>
      </thead>
      <tbody>
        <tr><td>Sensor</td><td>Random Noise (<code>obs_noise</code>)</td><td>0.24 / <strong>0.40 &sigma;<sub>s</sub></strong></td><td>0.16 / <strong>0.41 &sigma;<sub>s</sub></strong></td><td>42.4% / 48.4%</td><td>0.50 &sigma;<sub>s</sub></td></tr>
        <tr><td>Sensor</td><td>10-Step Critic-PGD (<code>obs_adv</code>)</td><td>0.09 / <strong>0.16 &sigma;<sub>s</sub></strong></td><td>0.04 / <strong>0.13 &sigma;<sub>s</sub></strong></td><td>55.8% / 43.6%</td><td>0.50 &sigma;<sub>s</sub></td></tr>
        <tr><td>Actuator</td><td>Action Delay (<code>act_delay</code>)</td><td>0.65 / <strong>1.28 steps</strong></td><td>0.29 / <strong>0.72 steps</strong></td><td>69.2% / 30.2%</td><td>4 steps</td></tr>
        <tr><td>Physics</td><td>Heavy Mass (<code>mass</code> &uarr;)</td><td>1.09&times; / <strong>1.31&times;</strong></td><td>1.22&times; / <strong>1.67&times;</strong></td><td>58.7% / 48.6%</td><td>2.50&times;</td></tr>
        <tr><td>Physics</td><td>Ice Friction (<code>friction</code> &darr;)</td><td>0.39&times; / <strong>0.22&times;</strong></td><td>0.21&times; / <strong>0.20&times;*</strong></td><td>49.3% / 82.3%*</td><td>0.10&times;</td></tr>
      </tbody>
    </table>
    <div class="card green" style="margin-top: 16px;">
      <p><strong>Empirical Calibration Check:</strong> At 1.0&times; &epsilon;<sub>50</sub>, Clean SAC averages <strong>55.1%</strong> (Walker2d) and <strong>50.6%</strong> (HalfCheetah)&mdash;approximately equalized on average (per-channel range 0.30&ndash;0.82 due to discrete delay steps and HalfCheetah's friction floor).</p>
    </div>
  </section>

  <!-- SLIDE 4: PHASE I/II DEFENSES -->
  <section class="slide">
    <div class="eyebrow">Methodology &bull; Common SAC Backbone (256&times;256 MLP, 300k Steps, 3 Seeds)</div>
    <h2>Four Specialized Single-Channel Defenses Implemented</h2>
    <div class="grid-4">
      <div class="card">
        <div class="badge b-red" style="margin-bottom:6px;">Sensor Channel</div>
        <h3>SA-SAC (Lipschitz Smoothness)</h3>
        <p>Subclasses <code>SAC.train()</code> with Gaussian rollout noise (&sigma; = 0.10) + actor smoothness penalty:</p>
        <div class="eq">L<sub>actor</sub> = L<sub>SAC</sub> + &lambda; E[ ||&mu;<sub>&theta;</sub>(s + &delta;) &minus; &mu;<sub>&theta;</sub>(s)||<sub>2</sub><sup>2</sup> ], &nbsp; &lambda; = 10</div>
      </div>
      <div class="card">
        <div class="badge b-blue" style="margin-bottom:6px;">Actuator Channel</div>
        <h3>Delay-SAC (Action-History)</h3>
        <p>Randomizes episode delay <em>k</em> &isin; {{0, 1, 2}} and augments state with the last 2 actions to restore the Markov property:</p>
        <div class="eq">s&#770;<sub>t</sub> = [ s<sub>t</sub>, a<sub>t&minus;2</sub>, a<sub>t&minus;1</sub> ] &isin; &Ropf;<sup>17</sup> &rarr; &Ropf;<sup>29</sup></div>
      </div>
      <div class="card">
        <div class="badge b-green" style="margin-bottom:6px;">Physics Channel</div>
        <h3>DR-SAC (Domain Randomization)</h3>
        <p>Resamples nominal MuJoCo body mass/inertia and sliding friction at every episode reset:</p>
        <div class="eq">m ~ U[0.6, 1.8], &nbsp;&nbsp; f ~ U[0.2, 2.5]</div>
      </div>
      <div class="card">
        <div class="badge b-blue" style="margin-bottom:6px;">Motivated by Liang et al., ICML 2024</div>
        <h3>DRQ-SAC (DRQ-Inspired Entropic-Risk Critic)</h3>
        <p>Subclasses <code>SAC.train()</code> with a fixed-&beta; KL-dual pessimistic backup over <em>M</em> = 8 local next-observation perturbations (fixed temperature, not full dual optimization):</p>
        <div class="eq">V<sub>DR</sub>(s') = &minus;(1/&beta;) log( (1/M) &Sigma; exp(&minus;&beta; V(s' + &delta;<sub>m</sub>)) )</div>
      </div>
    </div>
  </section>

  <!-- SLIDE 5: TRANSFER HEATMAP 1.0x -->
  <section class="slide">
    <div class="eyebrow">RQ2 Results &bull; Breaking-Point Regime (1.0&times; &epsilon;<sub>50</sub>)</div>
    <h2>Cross-Channel Transfer Matrix Reveals Widespread Negative Transfer</h2>
    <div class="fig-wrap"><img src="{imgs['hm1']}" alt="Transfer Heatmap 1.0x" /></div>
    <div class="takeaway-bar">
      <div class="card red"><p><strong>Delay-SAC Trade-off:</strong> Gains <strong>+22.7 pp</strong> on HalfCheetah delay, but causes <strong>&minus;31.1 pp</strong> negative transfer on friction &amp; <strong>&minus;27.6 pp</strong> on Walker2d PGD.</p></div>
      <div class="card blue"><p><strong>DRQ-SAC Clean Retention:</strong> Keeps highest clean score (<strong>96.8% / 81.0%</strong>) &amp; boosts Walker2d noise (+18.9 pp), but stays weak on HalfCheetah delay.</p></div>
      <div class="card green"><p><strong>MC-SA (Ours) Balance:</strong> Eliminates catastrophic single-channel blind spots, achieving the <strong>#1 worst-case return</strong> on both environments.</p></div>
    </div>
  </section>

  <!-- SLIDE 6: TRANSFER HEATMAP 1.5x -->
  <section class="slide">
    <div class="eyebrow">RQ2 &amp; RQ3 Results &bull; Severe Regime (1.5&times; &epsilon;<sub>50</sub>)</div>
    <h2>Severe Shift Regime: MC-SA Achieves Positive Transfer Across All 5 Channels</h2>
    <div class="fig-wrap"><img src="{imgs['hm15']}" alt="Transfer Heatmap 1.5x" /></div>
    <div class="takeaway-bar">
      <div class="card green"><p><strong>Walker2d-v5 (#1 Mean &amp; Worst):</strong> Clean SAC collapses to <strong>9.3%</strong> mean / <strong>0%</strong> worst. <strong>MC-SA reaches 30.6% (3.3&times; Clean)</strong> &amp; cuts 2-step delay falls from 100% to <strong>66.7% (#1)</strong>!</p></div>
      <div class="card green"><p><strong>HalfCheetah-v5 (#1 Mean &amp; Worst):</strong> Under 2-step delay, Clean SAC crashes to <strong>1.5%</strong> while <strong>MC-SA holds 32.0% worst-case (21&times; Clean)</strong> &amp; <strong>35.6% mean (#1)</strong>.</p></div>
      <div class="card red"><p><strong>Uncalibrated Collapse:</strong> Without &epsilon;<sub>50</sub> scaling, <code>MC-SA (Uncal.)</code> drops to <strong>12.2% / 13.7%</strong> mean robust return.</p></div>
    </div>
  </section>

  <!-- SLIDE 7: SMOOTHNESS VS LATENCY -->
  <section class="slide">
    <div class="eyebrow">RQ2 Hypothesis Testing &bull; Self-Normalized Retention Analysis</div>
    <h2>Smoothness vs. Latency Trade-off (Confounder-Free Negative Transfer)</h2>
    <div class="fig-wrap"><img src="{imgs['smooth']}" alt="Smoothness vs Latency" /></div>
    <div class="takeaway-bar">
      <div class="card amber"><p><strong>Hypothesis A (Ice/Mass) Rejected:</strong> After self-normalization, <code>SA-SAC</code> matches/beats Clean SAC on ice &amp; mass (Walker2d raw 100% falls were clean under-training).</p></div>
      <div class="card red"><p><strong>True Negative Transfer (Latency):</strong> On HalfCheetah, <code>SA-SAC</code> keeps <strong>71.0%</strong> on PGD (vs. 43.6% Clean), yet plunges to <strong>14.3%</strong> on delay (vs. 30.2% Clean); Walker2d: <strong>58.5% vs 69.2%</strong>.</p></div>
      <div class="card green"><p><strong>MC-SA Breaks the Trade-off:</strong> Mild smoothing (&lambda;=3) + action-history achieves <strong>76.0% / 94.5%</strong> self-retention on 1.0&times; delay &amp; <strong>+27.6 pp</strong> on severe Walker2d PGD.</p></div>
    </div>
  </section>

  <!-- SLIDE 8: MC-SA ALGORITHM -->
  <section class="slide">
    <div class="eyebrow">RQ3 Algorithmic Contribution &bull; Extending ATSA (Zhou et al., ICML 2025)</div>
    <h2>&epsilon;<sub>50</sub>-Calibrated Multi-Channel Stochastic Adversary (MC-SA)</h2>
    <div class="grid-3" style="flex: 1; margin-top: 8px;">
      <div class="card blue">
        <h3>1. Iso-Fragility Curriculum</h3>
        <p>Scales every channel <em>k</em> &isin; {{clean, obs_adv (L<sub>&infin;</sub> box), act_delay, mass, friction}} by its empirical &epsilon;<sub>50</sub><sup>(k)</sup> and a linear ramp over 100k steps:</p>
        <div class="eq">&beta;(t) = min(1.0, 0.2 + 0.8 &middot; t / 100k)</div>
        <p style="margin-top:8px;">Prevents destructive channels (delay, PGD) from killing early locomotion gradients.</p>
      </div>
      <div class="card green">
        <h3>2. Adaptive Max-Entropy Bandit</h3>
        <p>Tracks EMA normalized return J&#772;<sub>k</sub> per channel and samples the next episode's disturbance from:</p>
        <div class="eq">p(k) = (1 &minus; Kp<sub>min</sub>) softmax(&eta;(1 &minus; J&#772;<sub>k</sub>)) + p<sub>min</sub></div>
        <p style="margin-top:8px;">(&eta; = 3.0, p<sub>min</sub> = 0.08). Automatically focuses budget on the agent's weakest channel while preserving entropy.</p>
      </div>
      <div class="card">
        <h3>3. Unified Markov + Mild Smoothness</h3>
        <p>Combines <em>k</em> = 2 action-history conditioning (&Ropf;<sup>29</sup>) with mild <code>SmoothSAC</code> (&lambda; = 3.0, &epsilon; = &epsilon;<sub>50</sub><sup>adv</sup>).</p>
        <div class="eq">&sigma;<sub>aug</sub> = [ &sigma;<sub>s</sub> &isin; &Ropf;<sup>17</sup>, &nbsp; 0 &isin; &Ropf;<sup>12</sup> ]</div>
        <p style="margin-top:8px;">Zero-padding ensures smoothness regularization never perturbs the agent's own remembered action history.</p>
      </div>
    </div>
  </section>

  <!-- SLIDE 9: PARETO FRONTIER -->
  <section class="slide">
    <div class="eyebrow">RQ3 Evaluation &bull; Clean vs. Worst-Case Trade-off (n = 3 Seeds)</div>
    <h2>MC-SA Leads Worst-Case on HalfCheetah &amp; Ties Within Noise on Walker2d 1.0&times;</h2>
    <div class="fig-wrap"><img src="{imgs['pareto']}" alt="Pareto Clean vs Worst Case" /></div>
    <div class="takeaway-bar">
      <div class="card green"><p><strong>HalfCheetah-v5 (Statistically Clear #1):</strong> MC-SA hits <strong>43.9%</strong> agg. / <strong>40.2% &plusmn; 2.9%</strong> per-seed worst-case (vs. Clean <strong>28.9% &plusmn; 2.9%</strong>) with <strong>24&times; lower clean std</strong>.</p></div>
      <div class="card blue"><p><strong>Walker2d-v5 1.0&times; (Tied in Noise):</strong> MC-SA is 45.6% agg. / <strong>38.3% &plusmn; 23.1%</strong> per-seed (tied with DR-SAC 42.8% &plusmn; 25.7% &amp; Clean 38.9% &plusmn; 23.9%; still unconverged at 300k).</p></div>
      <div class="card red"><p><strong>Naive Severe Ablation:</strong> Bundled uncalibrated severe training (<code>Uncal.</code>) collapses to the bottom-left corner (9.1% / 12.5% worst-case).</p></div>
    </div>
  </section>

  <!-- SLIDE 10: ABLATION & ADAPTIVE WEIGHTS -->
  <section class="slide">
    <div class="eyebrow">RQ3 Ablation &amp; Mechanism Analysis</div>
    <h2>Naive Severe Collapse vs. Adaptive Multi-Channel Curriculum</h2>
    <div class="grid-2" style="align-items: center;">
      <div style="display:flex; flex-direction:column; height:100%;">
        <h3>Learning Curves: Calibrated vs. Naive Severe</h3>
        <div class="fig-wrap"><img src="{imgs['curves']}" alt="Robust Learning Curves" /></div>
        <p style="font-size:13.5px;">Naive severe multi-channel training (dashed red: raw severe levels, no ramp, 0.5&sigma; smoothing, 4-step delay) flatlines near zero (<strong>&minus;90.7% / &minus;83.2%</strong> clean).</p>
      </div>
      <div style="display:flex; flex-direction:column; height:100%;">
        <h3>Adaptive Channel Sampling Probabilities p(k)</h3>
        <div class="fig-wrap"><img src="{imgs['weights']}" alt="MC-SA Channel Weights" /></div>
        <p style="font-size:13.5px;">On HalfCheetah, MC-SA autonomously detects <strong>Act Delay</strong> as the bottleneck (~<strong>39%</strong> weight) after the 100k ramp, then relaxes as the policy masters it.</p>
      </div>
    </div>
  </section>

  <!-- SLIDE 11: CONCLUSION -->
  <section class="slide">
    <div class="eyebrow">Summary &amp; Takeaways</div>
    <h2>Key Contributions &amp; End-Semester Conclusions</h2>
    <div class="grid-2" style="margin-top: 8px;">
      <div class="card blue">
        <h3>1. Iso-Fragility Calibration (&epsilon;<sub>50</sub>)</h3>
        <p>Approximately equalized 5 incompatible disturbances on average (Clean SAC averages 55.1% / 50.6% at 1.0&times;, per-channel 0.30&ndash;0.82).</p>
      </div>
      <div class="card red">
        <h3>2. Negative Transfer &amp; Rejected Hypotheses</h3>
        <p>Ice/mass Hypothesis A &amp; mass-to-delay Hypothesis B were <strong>not supported</strong>; self-normalized analysis uncovered consistent <strong>Smoothness vs. Latency</strong> negative transfer on both envs.</p>
      </div>
      <div class="card green">
        <h3>3. Unified MC-SA Leads Worst-Case &amp; Severe</h3>
        <p>Ranks <strong>#1 Worst-Case on HalfCheetah</strong> across all tiers (21&times; Clean at 1.5&times;) and <strong>#1 Mean Robust at 1.5&times;</strong> on both envs (3.3&times; Clean on Walker2d), with zero added falls under 1-step delay.</p>
      </div>
      <div class="card amber">
        <h3>4. Honest Limitations &amp; Next Steps</h3>
        <p>Single-factor &epsilon;<sub>50</sub> ablations (isolating calibration from ramp/smoothing) and 1M-step Walker2d training (to close 37&ndash;60% clean fall tax) are clear next steps.</p>
      </div>
    </div>
    <div class="card" style="margin-top: 16px; text-align:center; background:#0f172a; color:#f8fafc;">
      <p style="color:#e2e8f0; font-size:16px;"><strong>Thank You!</strong> &nbsp;&bull;&nbsp; Ready for Questions &nbsp;&bull;&nbsp; Code, Models &amp; Reproducible Pipeline in <code>robust-rl-uncertainty</code></p>
    </div>
  </section>

</div>

<div class="nav">
  <div>Robust RL End-Semester Defense &mdash; Ayush Chauhan (2023B5A71089P)</div>
  <div style="display:flex; align-items:center; gap:12px;">
    <button onclick="go(-1)">&larr; Prev</button>
    <span id="counter">1 / 11</span>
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
  }});
  show(0);
</script>
</body>
</html>
"""
    OUT.write_text(html, encoding="utf-8")
    print(f"[done] Wrote self-contained End-Sem presentation to {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build()

# Robust RL under Environmental Uncertainty and Adversarial Disturbances

**Author:** Ayush Chauhan (`2023B5A71089P`) — Department of Computer Science

> **Final End-Semester Deliverables:**
> * **[End-Semester Report PDF (`endsem_report.pdf`)](endsem_report.pdf)** | [LaTeX Source (`report/endsem_report/main.tex`)](report/endsem_report/main.tex)
> * **[End-Semester Presentation (`endsem_slides.html`)](endsem_slides.html)** *(11 self-contained slides, Base64-embedded figures)*
> * **[Mid-Semester Report (`midsem_report.pdf`)](midsem_report.pdf)** | [Mid-Semester Slides (`presentation/slides.md`)](presentation/slides.md)

---

## Project Overview & Research Questions

Standard Deep Reinforcement Learning agents are trained and evaluated in stationary, noise-free environments ($\mathcal{M}_{\mathrm{test}} = \mathcal{M}_{\mathrm{train}}$). Across two contrasting MuJoCo locomotion benchmarks—**`Walker2d-v5`** (an unstable biped vulnerable to falling, $\Delta t = 8\text{ ms}$) and **`HalfCheetah-v5`** (a mechanically stable planar runner, $\Delta t = 50\text{ ms}$)—this project investigates three core questions:

1. **RQ1 — Diagnosis & Iso-Fragility Calibration ($\epsilon_{50}$):** Quantify exact $50\%$ return-loss breaking points ($\epsilon_{50}$) of Clean SAC across 5 disturbances with incompatible physical units (`obs_noise`, 10-step Critic-PGD `obs_adv`, `act_delay`, `mass`, `friction`) to establish a unified equal-difficulty unit.
2. **RQ2 — Cross-Channel Interference & Negative Transfer:** Train 4 specialized single-channel SAC defenses (`SA-SAC`, `Delay-SAC`, `DR-SAC`, single-trajectory `DRQ-SAC`) and evaluate every defense across *all 5 channels* (`6,720` transfer episodes) to measure cross-channel transfer $\Delta(d, k')$ and test the **Smoothness vs. Reflex Trade-off**.
3. **RQ3 — Unified Defense (`MC-SA`):** Introduce the **$\epsilon_{50}$-Calibrated Multi-Channel Stochastic Adversary (`MC-SA`)**, combining $\epsilon_{50}$-scaled curriculum perturbations, adaptive max-entropy channel sampling $p(k) \propto \exp(\eta(1 - \bar{J}_k))$, action-history conditioning, and mild Lipschitz smoothing—benchmarked against an **Uncalibrated Ablation (`MC-SA Uncal.`)**.

---

## Headline Results

![Cross-Channel Transfer Heatmap (1.5x Severe)](report/endsem_figures/transfer_heatmap_1p5x.png)

| Key Finding | Empirical Evidence |
| :--- | :--- |
| **Worst-Case Robustness (`MC-SA`)** | Ranks **#1 in Worst-Case Return** on `HalfCheetah-v5` across all tiers (`0.5x`: `54.5%`, `1.0x`: `43.9%` / per-seed `40.2% ± 2.9%`, `1.5x`: `32.0%` — **$21\times$ Clean SAC** under 2-step delay) and **#1 in Mean Robust** at `1.5x` on both envs (`Walker2d`: `30.6% ± 16.8%` vs. `9.3% ± 1.0%`, **$3.3\times$ Clean SAC**). On `Walker2d 1.0x`, `MC-SA` is statistically tied with `DR-SAC`, `DRQ-SAC`, and `Clean SAC` ($n=3$). |
| **Naive Severe Multi-Channel Collapse** | Training with uncalibrated severe levels, no curriculum ramp, $0.5\,\sigma_s$ smoothing, and 4-step delay (`MC-SA Uncal.`) collapses (**$-90.7\%$** clean on `Walker2d`, **$-83.2\%$** on `HalfCheetah`), whereas calibrated `MC-SA` learns smoothly and achieves **$24\times$ lower clean standard deviation** on `HalfCheetah` (`5910.7 ± 26.3`, $n=3$). |
| **Smoothness vs. Latency Negative Transfer** | After controlling for clean return via Self-Normalized Retention, Hypothesis A (smoothing hurts ice/mass) is **not supported**, whereas smoothing causes consistent **negative transfer to actuation delay** on both envs (`HalfCheetah`: **14.3%** vs. `30.2%` Clean; `Walker2d`: **58.5%** vs. `69.2%` Clean) despite `SA-SAC` retaining **71.0%** on `HalfCheetah` PGD. |
| **Zero Added Falls Under Delay (`Walker2d`)** | While all robust `Walker2d` policies pay a clean-ground fall-rate tax (`37%–60%` vs. `6.7%` Clean at 300k steps), 1-step delay adds **no extra falls** for `MC-SA` (`43.3%` vs. `50.0%` clean) compared to **+43.3 pp** for `Clean SAC`, and 2-step delay yields `66.7%` falls vs. `100%` for `Clean SAC`. |

---

## Repository Structure

```text
├── endsem_report.pdf              # Compiled End-Semester LaTeX Report (PDF)
├── endsem_slides.html             # Self-contained End-Semester HTML Presentation
├── midsem_report.pdf              # Mid-Semester Report (PDF)
├── src/
│   ├── train.py                   # Phase I: Clean SAC baseline training
│   ├── perturbations.py           # 5-channel perturbation suite (incl. 10-step Critic-PGD)
│   ├── evaluate.py / analyze.py   # Phase I stress-testing & breaking-point analysis
│   ├── robust_utils.py            # Iso-Fragility calibration, wrappers, SmoothSAC, DRQSAC
│   ├── train_robust.py            # Phase II: SA-SAC, Delay-SAC, DR-SAC, DRQ-SAC
│   ├── train_mcsa.py              # Phase III: MC-SA & Uncalibrated Ablation
│   ├── evaluate_transfer.py       # Calibrated 0.5x / 1.0x / 1.5x cross-channel evaluator
│   ├── analyze_endsem.py          # Transfer matrices, self-retention & publication figures
│   └── build_endsem_slides.py     # Self-contained HTML deck generator
├── scripts/
│   ├── run_all.sh                 # Mid-Semester baseline pipeline
│   ├── run_phase1.sh              # Single-channel robust SAC batch launcher
│   └── run_overnight.sh           # Crash-safe full End-Semester pipeline (train -> eval -> plots)
├── report/
│   ├── endsem_report/             # End-Sem LaTeX source (main.tex, main.sty, references.bib)
│   ├── endsem_figures/            # High-res End-Sem plots (heatmaps, Pareto, weights, curves)
│   └── endsem_tables/             # Transfer matrices, deltas, self-retention & per-seed CSVs
└── results/transfer/              # Raw per-episode calibrated transfer evaluation CSVs (6,720 eps)
```

---

## Setup & Reproduction

```bash
uv venv ~/rlenv --python 3.11
source ~/rlenv/bin/activate
uv pip install -r requirements.txt

# 1) Mid-Sem Clean SAC baselines & breaking points
bash scripts/run_all.sh

# 2) Full End-Sem pipeline (all 6 robust defenses x 2 envs x 3 seeds -> transfer eval -> figures)
bash scripts/run_overnight.sh

# 3) Rebuild self-contained presentation & LaTeX report
python -m src.build_endsem_slides
cd report/endsem_report && tectonic main.tex && cp main.pdf ../../endsem_report.pdf
```

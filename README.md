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
| **#1 Worst-Case Robustness (`MC-SA`)** | Ranks **#1 in Worst-Case Return** on both environments at $1.0\times$ (`45.6%` / `43.9%`) and $1.5\times\,\epsilon_{50}$ (`16.5%` / `32.0%`, **$21\times$ Clean SAC** on `HalfCheetah` 2-step delay), and **#1 in Mean Robust** at $1.5\times$ (**$3.3\times$ Clean SAC** on `Walker2d`: `30.6%` vs. `9.3%`). |
| **$\epsilon_{50}$ Calibration Prevents Collapse** | Removing $\epsilon_{50}$ calibration (`MC-SA Uncal.`) causes total training collapse (**$-90.7\%$** clean on `Walker2d`, **$-83.2\%$** on `HalfCheetah`), whereas calibrated `MC-SA` learns smoothly and cuts `HalfCheetah` seed variance by **$24\times$** (`5910.7 ± 26.3`). |
| **Smoothness vs. Reflex Negative Transfer** | Over-smoothed `SA-SAC` ($\lambda=10$) achieves **71.0%** self-normalized PGD retention on `HalfCheetah` (vs. `43.6%` Clean), yet plunges to **14.3%** on `act_delay` (vs. `30.2%` Clean) and suffers **100%** fall rates on `Walker2d` ice. |
| **Lowest Bipedal Fall Rates** | On `Walker2d-v5`, `MC-SA` achieves the lowest fall rate of all 7 methods under `1.0x` delay (**43.3%**), `1.5x` 2-step delay (**66.7%** vs. `100%` Clean / `93.3%` `Delay-SAC`), and `1.5x` PGD (**80.0%**). |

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

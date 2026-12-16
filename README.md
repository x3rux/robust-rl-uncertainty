# Robust Reinforcement Learning under Environmental Uncertainty & Adversarial Disturbances

**Author:** Ayush Chauhan &nbsp;|&nbsp; **[Read the Technical Paper (`paper.pdf`)](paper.pdf)**

An empirical and algorithmic study of continuous-control reinforcement learning under multi-channel deployment shifts—spanning **white-box adversarial sensor attacks (PGD)**, **Gaussian sensor noise**, **actuation latency**, and **rigid-body physics shifts (mass & friction)**—on MuJoCo locomotion (`Walker2d-v5` and `HalfCheetah-v5`).

---

## Highlights & Key Contributions

1. **Iso-Fragility Calibration ($\epsilon_{50}$):** Empirically maps five disturbances with incompatible physical units (state standard deviations $\sigma_s$, integer control steps, dimensionless mass/friction multipliers) onto a common difficulty scale ($0.5\times, 1.0\times, 1.5\times\,\epsilon_{50}$) anchored to Clean SAC's $50\%$ return-loss breaking points.
2. **Cross-Channel Transfer & Negative Transfer Benchmark:** Evaluates **42 trained SAC policies** across **6,720 transfer episodes**, separating clean-performance tax from cross-channel interference via *Self-Normalized Retention*. Uncovers consistent **Smoothness-to-Latency Negative Transfer** across both benchmarks (`SA-SAC` retains `71.0%` under 10-step PGD on `HalfCheetah-v5`, yet drops to `14.3%` under 1-step delay vs. `30.2%` for Clean SAC).
3. **$\epsilon_{50}$-Calibrated Multi-Channel Stochastic Adversary (`MC-SA`):** Combines an adaptive maximum-entropy channel bandit $p(k) \propto \exp(\eta(1 - \bar{J}_k)) + p_{\min}$, an $\epsilon_{50}$-scaled curriculum ramp, Markov action-history conditioning ($\mathbb{R}^{17} \to \mathbb{R}^{29}$), and zero-padded sensor-only Lipschitz smoothing (`SmoothSAC`).

---

## Main Results

### 1. Cross-Channel Transfer Matrix (Severe $1.5\times\,\epsilon_{50}$ Regime)
![Cross-Channel Transfer Heatmap (1.5x Severe)](report/transfer_figures/transfer_heatmap_1p5x.png)

| Quantitative Finding | Empirical Result (`3` Seeds, `300k` Steps) |
| :--- | :--- |
| **Worst-Case Robustness (`MC-SA`)** | Ranks **#1 in Worst-Case Return** on `HalfCheetah-v5` across all severity tiers (`0.5x`: `54.5%`, `1.0x`: per-seed `40.2% ± 2.9%` vs. `28.9% ± 2.9%` Clean SAC, `1.5x`: `32.0%` vs. `1.5%` Clean SAC under 2-step delay) and **#1 in Mean Robust Return** at `1.5x` on both benchmarks (`Walker2d-v5`: `30.6% ± 16.8%` vs. `9.3% ± 1.0%`, **$3.3\times$ Clean SAC**). |
| **Smoothness vs. Latency Trade-off** | Aggressive Lipschitz smoothing (`SA-SAC`, $\lambda=10$) hurts delayed-actuation retention on both `HalfCheetah-v5` (**14.3%** vs. `30.2%` Clean) and `Walker2d-v5` (**58.5%** vs. `69.2%` Clean); `MC-SA` ($\lambda=3$ + action history) restores latency retention to **76.0%** and **94.5%**. |
| **Adaptive Bottleneck Discovery** | Without manual channel weights, `MC-SA`'s bandit autonomously identifies `Act Delay` as `HalfCheetah-v5`'s primary bottleneck ($50\text{ ms}$ control interval), allocating up to **39%** episode probability before relaxing as delayed control improves. |
| **Naive Multi-Channel Collapse** | Bundled uncalibrated-severe multi-channel training (`MC-SA Uncal.`) collapses on both tasks (**$-90.7\%$** and **$-83.2\%$** clean return), whereas calibrated `MC-SA` trains smoothly with **$24\times$ smaller clean seed std** on `HalfCheetah-v5` (`5910.7 ± 26.3`). |

### 2. Smoothness vs. Latency & Worst-Case Pareto Frontier
| Smoothness vs. Latency (Self-Normalized) | Clean vs. Worst-Case Frontier ($1.0\times\,\epsilon_{50}$) |
| :---: | :---: |
| ![Smoothness vs Latency](report/transfer_figures/smoothness_vs_latency.png) | ![Pareto Frontier](report/transfer_figures/pareto_clean_vs_worst.png) |

### 3. Adaptive Channel Bandit Weights & Learning Curves
| `MC-SA` Adaptive Channel Probabilities $p(k)$ | Clean Evaluation Learning Curves |
| :---: | :---: |
| ![MC-SA Weights](report/transfer_figures/mcsa_channel_weights.png) | ![Learning Curves](report/transfer_figures/robust_learning_curves.png) |

---

## Implemented Algorithms (PyTorch / Stable-Baselines3 SAC Backbone)

All methods share the identical `256×256` MLP Soft Actor-Critic backbone (`lr = 3e-4`, `gamma = 0.99`, `tau = 0.005`, auto-tuned entropy, `300,000` environment steps):

| Method | Targeted Channel | Architectural / Objective Modification |
| :--- | :--- | :--- |
| **`Clean SAC`** | Nominal | Standard SAC trained on unperturbed MuJoCo dynamics. |
| **`SA-SAC`** | Sensor (`obs_noise`, `obs_adv`) | Subclasses `SAC.train()` (`SmoothSAC`) adding $\lambda \|\mu_\theta(s+\delta) - \mu_\theta(s)\|_2^2$ ($\lambda=10$) + rollout Gaussian noise. |
| **`DRQ-SAC`** | Dynamics Critic | Subclasses `SAC.train()` (`DRQSAC`) with a fixed-$\beta$ KL-dual entropic-risk soft-min over $M=8$ local next-state perturbations (inspired by Liang et al., ICML 2024). |
| **`Delay-SAC`** | Actuator (`act_delay`) | Augments observations with $k=2$ past actions ($[s_t, a_{t-2}, a_{t-1}] \in \mathbb{R}^{29}$) under randomized delay $k \in \{0,1,2\}$. |
| **`DR-SAC`** | Physics (`mass`, `friction`) | Episode-level Domain Randomization over body mass $\mathcal{U}[0.6, 1.8]$ and sliding friction $\mathcal{U}[0.2, 2.5]$. |
| **`MC-SA` (Ours)** | **Unified (All Channels)** | Adaptive max-entropy channel bandit + $\epsilon_{50}$ curriculum ramp + $\mathbb{R}^{29}$ action-history + zero-padded sensor-only `SmoothSAC` ($\lambda=3$). |

---

## Repository Structure

```text
├── paper.pdf                      # Compiled Technical Paper (LaTeX PDF)
├── paper/                         # LaTeX source (main.tex, main.sty, references.bib)
├── src/
│   ├── train.py                   # Clean SAC baseline training
│   ├── perturbations.py           # 5-channel perturbation wrappers & 10-step Critic-PGD attack
│   ├── evaluate.py / analyze.py   # Baseline fragility sweeps & eps_50 breaking-point interpolation
│   ├── robust_utils.py            # Iso-Fragility calibration, wrappers, SmoothSAC & DRQSAC
│   ├── train_robust.py            # Single-channel defenses (SA-SAC, Delay-SAC, DR-SAC, DRQ-SAC)
│   ├── train_mcsa.py              # MC-SA & Uncalibrated-Severe ablation
│   ├── evaluate_transfer.py       # Calibrated 0.5x / 1.0x / 1.5x cross-channel transfer evaluator
│   └── analyze_transfer.py        # Transfer matrices, self-retention, per-seed stats & figures
├── scripts/
│   ├── run_all.sh                 # Baseline training & fragility calibration pipeline
│   ├── run_phase1.sh              # Single-channel robust SAC batch launcher
│   └── run_overnight.sh           # Crash-safe full multi-channel training & evaluation pipeline
├── runs/ & runs_robust/           # All 42 trained model checkpoints (final_model.zip) & training logs
├── results/                       # Per-episode evaluation CSVs (eval/ & transfer/)
└── report/                        # Generated publication figures & summary CSV tables
```

---

## Quickstart & Reproduction

```bash
python -m venv rlenv && source rlenv/bin/activate
pip install -r requirements.txt

# Regenerate all transfer tables and figures directly from saved evaluation logs
python -m src.analyze_transfer
python -m src.analyze

# Evaluate any saved checkpoint across all 5 calibrated disturbance channels
python -m src.evaluate_transfer --defense mc_sa --env HalfCheetah-v5 --seed 0 --episodes 10

# Train from scratch (1) clean baselines + breaking points, (2) all robust defenses + MC-SA
bash scripts/run_all.sh
bash scripts/run_overnight.sh
```

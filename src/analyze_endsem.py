"""
Phase 4: End-Semester Cross-Channel Transfer & MC-SA Analysis.

Reads evaluation CSVs from results/transfer/*.csv and training logs from runs/ & runs_robust/,
and generates publication-ready tables (report/endsem_tables/) and figures (report/endsem_figures/):
  1. Cross-Channel Transfer Delta Heatmap (RQ2: Negative & Asymmetric Transfer)
  2. Smoothness vs. Reflex Trade-off Diagnostic (RQ2 Hypothesis A)
  3. Clean vs. Worst-Case Pareto Frontier (RQ3: MC-SA vs. Baselines & Uncalibrated Ablation)
  4. MC-SA Adaptive Channel Probability Evolution p_t(k)
  5. Robust Learning Curves across all defenses

Usage:
    python -m src.analyze_endsem
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "endsem_figures"
TAB = ROOT / "report" / "endsem_tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)

ENV_ORDER = ["Walker2d-v5", "HalfCheetah-v5"]
DEFENSE_ORDER = ["clean", "sa_sac", "delay_sac", "dr_sac", "drq_sac", "mc_sa", "mc_sa_uncal"]
DEFENSE_LABELS = {
    "clean": "Clean SAC",
    "sa_sac": "SA-SAC (Sensor)",
    "delay_sac": "Delay-SAC (Actuator)",
    "dr_sac": "DR-SAC (Physics)",
    "drq_sac": "DRQ-SAC (Critic)",
    "mc_sa": "MC-SA (Ours)",
    "mc_sa_uncal": "MC-SA (Uncal. Abl.)",
}
DEFENSE_SHORT = {
    "clean": "Clean",
    "sa_sac": "SA-SAC",
    "delay_sac": "Delay-SAC",
    "dr_sac": "DR-SAC",
    "drq_sac": "DRQ-SAC",
    "mc_sa": "MC-SA",
    "mc_sa_uncal": "Uncal.",
}
DEFENSE_COLORS = {
    "clean": "#4c566a",
    "sa_sac": "#e07a5f",
    "delay_sac": "#3d405b",
    "dr_sac": "#81b29a",
    "drq_sac": "#f2cc8f",
    "mc_sa": "#1d3557",
    "mc_sa_uncal": "#d62828",
}
PTYPE_ORDER = ["clean", "obs_noise", "obs_adv", "act_delay", "mass", "friction"]
PTYPE_LABELS = {
    "clean": "Clean",
    "obs_noise": "Obs Noise",
    "obs_adv": "Obs PGD",
    "act_delay": "Act Delay",
    "mass": "Heavy Mass",
    "friction": "Ice Friction",
}


def load_transfer(transfer_dir: Path | None = None) -> pd.DataFrame:
    tdir = transfer_dir or (ROOT / "results" / "transfer")
    files = sorted(tdir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No transfer CSVs found in {tdir}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    # Normalize all returns by the Clean SAC agent's clean return per environment
    clean_base = (
        df[(df.defense == "clean") & (df.ptype == "clean")]
        .groupby("env")
        .ret.mean()
        .rename("clean_ref")
    )
    df = df.join(clean_base, on="env")
    df["norm_ret"] = df.ret / df.clean_ref
    return df


def per_seed_agg(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["defense", "env", "seed", "ptype", "tier"])
        .agg(
            ret=("ret", "mean"),
            norm_ret=("norm_ret", "mean"),
            fall=("terminated", "mean"),
            length=("length", "mean"),
            action_dev=("action_dev", "mean"),
        )
        .reset_index()
    )


def build_transfer_tables(ps: pd.DataFrame, tier: str = "1.0x") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (mean_norm_table, delta_vs_clean_table) for the specified tier + clean."""
    sub = ps[(ps.ptype == "clean") | (ps.tier == tier)]
    mean_df = sub.groupby(["env", "defense", "ptype"]).norm_ret.mean().unstack("ptype")
    cols = [c for c in PTYPE_ORDER if c in mean_df.columns]
    mean_df = mean_df[cols]

    robust_cols = [c for c in cols if c != "clean"]
    if robust_cols:
        mean_df["mean_robust"] = mean_df[robust_cols].mean(axis=1)
        mean_df["worst_case"] = mean_df[robust_cols].min(axis=1)

    # Transfer Delta relative to Clean SAC
    deltas = []
    for env in ENV_ORDER:
        if env not in mean_df.index.get_level_values(0):
            continue
        env_block = mean_df.loc[env]
        if "clean" not in env_block.index:
            continue
        base = env_block.loc["clean"]
        d_block = env_block.sub(base, axis=1)
        d_block["env"] = env
        d_block = d_block.reset_index().set_index(["env", "defense"])
        deltas.append(d_block)
    delta_df = pd.concat(deltas) if deltas else pd.DataFrame()
    return mean_df, delta_df


def fig_transfer_heatmap(delta_df: pd.DataFrame, tier: str = "1.0x"):
    if delta_df.empty:
        return
    envs = [e for e in ENV_ORDER if e in delta_df.index.get_level_values(0)]
    fig, axes = plt.subplots(1, len(envs), figsize=(7.2 * len(envs), 4.8), squeeze=False)

    for ax, env in zip(axes[0], envs):
        block = delta_df.loc[env]
        defs = [d for d in DEFENSE_ORDER if d in block.index and d != "clean"]
        if not defs:
            ax.set_visible(False)
            continue
        cols = [c for c in PTYPE_ORDER if c in block.columns]
        M = block.loc[defs, cols] * 100.0  # percentage points of Clean SAC return
        M.index = [DEFENSE_LABELS.get(d, d) for d in defs]
        M.columns = [PTYPE_LABELS.get(c, c) for c in cols]

        sns.heatmap(
            M,
            annot=True,
            fmt="+.1f",
            cmap="RdYlGn",
            center=0.0,
            vmin=-50,
            vmax=50,
            linewidths=0.5,
            ax=ax,
            cbar_kws=dict(label="Transfer Delta (% of Clean SAC)"),
        )
        ax.set_title(f"{env} — Transfer Delta at {tier} $\\epsilon_{{50}}$")
        ax.set_xlabel("Test Disturbance Channel")
        ax.set_ylabel("Training Defense")

    fig.suptitle(
        f"Cross-Channel Transfer Matrix ($\\Delta$ vs. Clean SAC at {tier} $\\epsilon_{{50}}$; "
        "Red = Negative Transfer, Green = Positive Transfer)",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(FIG / f"transfer_heatmap_{tier.replace('.', 'p')}.png", dpi=180)
    plt.close(fig)


def fig_smoothness_vs_latency(ps: pd.DataFrame):
    """RQ2: Policy sensitivity under 1.0x PGD vs. Self-Normalized Retention under 1.0x act_delay.
    Avoids clean-return confounding by normalizing each defense by its own clean return.
    """
    envs = [e for e in ENV_ORDER if e in ps.env.unique()]
    fig, axes = plt.subplots(1, len(envs), figsize=(6.2 * len(envs), 4.6), squeeze=False)

    for ax, env in zip(axes[0], envs):
        sub = ps[ps.env == env]
        clean_ret = sub[sub.ptype == "clean"].groupby("defense").norm_ret.mean()
        sens = sub[(sub.ptype == "obs_adv") & (sub.tier == "1.0x")].groupby("defense").action_dev.mean()
        delay_ret = sub[(sub.ptype == "act_delay") & (sub.tier == "1.0x")].groupby("defense").norm_ret.mean()
        self_delay = (delay_ret / clean_ret) * 100.0

        defs = [d for d in DEFENSE_ORDER if d in sens.index and d in self_delay.index and d != "mc_sa_uncal"]
        for d in defs:
            c = DEFENSE_COLORS.get(d, "#333333")
            lbl = DEFENSE_LABELS.get(d, d)
            short = DEFENSE_SHORT.get(d, d)
            marker = "*" if d == "mc_sa" else ("s" if d == "delay_sac" else "o")
            size = 240 if d == "mc_sa" else 120
            ax.scatter(sens[d], self_delay[d], s=size, marker=marker, color=c, label=lbl, zorder=4)
            dx, dy = (7, 4)
            if env == "HalfCheetah-v5" and d == "drq_sac":
                dx, dy = (-52, -13)
            elif env == "HalfCheetah-v5" and d == "clean":
                dx, dy = (-42, 6)
            elif env == "Walker2d-v5" and d == "drq_sac":
                dx, dy = (-55, 6)
            elif env == "Walker2d-v5" and d == "clean":
                dx, dy = (-42, -12)
            elif env == "Walker2d-v5" and d == "dr_sac":
                dx, dy = (-48, 6)
            ax.annotate(short, (sens[d], self_delay[d]),
                        textcoords="offset points", xytext=(dx, dy), fontsize=9)

        if "clean" in self_delay.index:
            ax.axhline(self_delay["clean"], color="grey", ls=":", lw=1.0, label="Clean SAC retention")
        ax.set_xlabel("Policy Sensitivity $\\|\\pi(\\tilde s) - \\pi(s)\\|_2$ under 1.0x PGD")
        ax.set_ylabel("Self-Normalized Retention under 1.0x Delay (%)")
        ax.set_title(f"{env}: Smoothness vs. Latency Retention")
        ax.legend(fontsize=8, loc="best")

    fig.suptitle(
        "Smoothness vs. Latency Trade-off (Self-Normalized Retention; Uncal. omitted due to collapse)",
        fontsize=12.5,
    )
    fig.tight_layout()
    fig.savefig(FIG / "smoothness_vs_latency.png", dpi=180)
    plt.close(fig)


def export_per_seed_summary(ps: pd.DataFrame):
    """Export per-seed mean ± std for Mean Robust and Per-Seed Worst-Case (min over channels per seed)."""
    rows = []
    for tier in ("1.0x", "1.5x"):
        sub = ps[ps.tier == tier]
        mr = sub.groupby(["env", "defense", "seed"]).norm_ret.mean().groupby(["env", "defense"]).agg(["mean", "std"])
        wc = sub.groupby(["env", "defense", "seed"]).norm_ret.min().groupby(["env", "defense"]).agg(["mean", "std"])
        joined = mr.rename(columns={"mean": "mean_robust_mean", "std": "mean_robust_std"}).join(
            wc.rename(columns={"mean": "per_seed_wc_mean", "std": "per_seed_wc_std"})
        )
        joined["tier"] = tier
        rows.append(joined.reset_index())
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(TAB / "per_seed_robust_stats.csv", index=False)


def fig_pareto_clean_vs_worst(mean_df: pd.DataFrame):
    if mean_df.empty or "clean" not in mean_df.columns or "worst_case" not in mean_df.columns:
        return
    envs = [e for e in ENV_ORDER if e in mean_df.index.get_level_values(0)]
    fig, axes = plt.subplots(1, len(envs), figsize=(6.2 * len(envs), 4.6), squeeze=False)

    for ax, env in zip(axes[0], envs):
        block = mean_df.loc[env]
        for d in [x for x in DEFENSE_ORDER if x in block.index]:
            x = block.loc[d, "clean"] * 100.0
            y = block.loc[d, "worst_case"] * 100.0
            marker = "*" if d == "mc_sa" else ("X" if d == "mc_sa_uncal" else "o")
            size = 240 if d == "mc_sa" else 115
            ax.scatter(x, y, s=size, marker=marker, color=DEFENSE_COLORS.get(d, "#333"),
                       label=DEFENSE_LABELS.get(d, d), zorder=4)
            dx, dy = (-42, 6) if x > 92 else (7, 4)
            if d == "drq_sac" and env == "HalfCheetah-v5":
                dx, dy = (-52, -13)
            ax.annotate(DEFENSE_SHORT.get(d, d), (x, y),
                        textcoords="offset points", xytext=(dx, dy), fontsize=9)
        ax.axvline(100.0, color="grey", ls=":", lw=0.9)
        ax.set_xlim(2, 110)
        ax.set_xlabel("Clean Return (% of Clean SAC)")
        ax.set_ylabel("Worst-Case Channel Return at 1.0x $\\epsilon_{50}$ (%)")
        ax.set_title(f"{env} — Clean vs. Worst-Case Frontier")
        ax.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG / "pareto_clean_vs_worst.png", dpi=180)
    plt.close(fig)


def fig_mcsa_channel_weights():
    envs = [e for e in ENV_ORDER if list((ROOT / "runs_robust" / "mc_sa" / e).glob("seed*/channel_history.csv"))]
    if not envs:
        return
    channels = ["clean", "obs_adv", "act_delay", "mass", "friction"]
    fig, axes = plt.subplots(1, len(envs), figsize=(6.2 * len(envs), 4.0), squeeze=False)

    for ax, env in zip(axes[0], envs):
        dfs = [pd.read_csv(f) for f in sorted((ROOT / "runs_robust" / "mc_sa" / env).glob("seed*/channel_history.csv"))]
        grid = np.linspace(0, 300_000, 150)
        for ch in channels:
            interp_curves = []
            for d in dfs:
                if len(d) < 2:
                    continue
                interp_curves.append(np.interp(grid, d["step"].values, d[f"p_{ch}"].values))
            if interp_curves:
                Y = np.stack(interp_curves)
                ax.plot(grid / 1000.0, Y.mean(0), lw=2, label=PTYPE_LABELS.get(ch, ch))
                ax.fill_between(grid / 1000.0, Y.mean(0) - Y.std(0), Y.mean(0) + Y.std(0), alpha=0.15)
        ax.set_title(f"{env} — MC-SA Adaptive Channel Weights")
        ax.set_xlabel("Training Steps (thousands)")
        ax.set_ylabel("Adversary Sampling Probability $p(k)$")
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG / "mcsa_channel_weights.png", dpi=180)
    plt.close(fig)


def fig_robust_learning_curves():
    fig, axes = plt.subplots(1, len(ENV_ORDER), figsize=(6.0 * len(ENV_ORDER), 4.2), squeeze=False)
    for ax, env in zip(axes[0], ENV_ORDER):
        plotted = False
        for d in DEFENSE_ORDER:
            base = (ROOT / "runs" / env) if d == "clean" else (ROOT / "runs_robust" / d / env)
            files = sorted(base.glob("seed*/evaluations.npz"))
            if not files:
                continue
            curves = [(np.load(f)["timesteps"], np.load(f)["results"].mean(axis=1)) for f in files]
            n = min(len(c[0]) for c in curves)
            t = curves[0][0][:n]
            Y = np.stack([c[1][:n] for c in curves])
            ls = "--" if d == "mc_sa_uncal" else "-"
            lw = 2.5 if d == "mc_sa" else 1.7
            ax.plot(t / 1000.0, Y.mean(0), ls=ls, lw=lw, color=DEFENSE_COLORS.get(d, "#333"),
                    label=DEFENSE_LABELS.get(d, d))
            ax.fill_between(t / 1000.0, Y.mean(0) - Y.std(0), Y.mean(0) + Y.std(0),
                            color=DEFENSE_COLORS.get(d, "#333"), alpha=0.12)
            plotted = True
        if plotted:
            ax.set_title(f"{env} — Clean Evaluation During Training")
            ax.set_xlabel("Environment Steps (thousands)")
            ax.set_ylabel("Clean Evaluation Return")
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "robust_learning_curves.png", dpi=180)
    plt.close(fig)


def main():
    df = load_transfer()
    ps = per_seed_agg(df)
    ps.to_csv(TAB / "transfer_per_seed.csv", index=False)

    for tier in ("0.5x", "1.0x", "1.5x"):
        mean_df, delta_df = build_transfer_tables(ps, tier=tier)
        tag = tier.replace(".", "p")
        mean_df.to_csv(TAB / f"transfer_matrix_{tag}.csv")
        # Also export Self-Normalized Retention: J(d, k') / J(d, clean)
        if "clean" in mean_df.columns:
            self_ret = mean_df.copy()
            for col in [c for c in PTYPE_ORDER if c in self_ret.columns and c != "clean"]:
                self_ret[col] = self_ret[col] / self_ret["clean"]
            self_ret.to_csv(TAB / f"self_retention_{tag}.csv")
        if not delta_df.empty:
            delta_df.to_csv(TAB / f"transfer_delta_{tag}.csv")
            fig_transfer_heatmap(delta_df, tier=tier)
        if tier == "1.0x":
            print("\n=== Transfer Matrix (1.0x eps_50, normalized to Clean SAC) ===")
            print(mean_df.to_string(float_format=lambda x: f"{x:.3f}"))
            if not delta_df.empty:
                print("\n=== Transfer Delta vs Clean SAC (1.0x eps_50) ===")
                print(delta_df.to_string(float_format=lambda x: f"{x:+.3f}"))
            fig_pareto_clean_vs_worst(mean_df)

    fig_smoothness_vs_latency(ps)
    export_per_seed_summary(ps)
    fig_mcsa_channel_weights()
    fig_robust_learning_curves()
    print(f"\n[done] Figures saved to {FIG}\n       Tables  saved to {TAB}")


if __name__ == "__main__":
    main()

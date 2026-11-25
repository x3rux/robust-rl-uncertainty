"""
Phase 2: Calibrated Cross-Channel Transfer Evaluation (RQ2 & RQ3).

Evaluates Clean SAC and every robust defense against:
  - Clean (unperturbed)
  - All 5 disturbances (obs_noise, obs_adv, act_delay, mass, friction)
    at calibrated Iso-Fragility tiers: 0.5x, 1.0x, 1.5x eps_50.

Correctly handles action-history policies (delay_sac, mc_sa, mc_sa_uncal) by wrapping
the test environment in ActionHistoryWrapper(k) and zero-padding obs_std on the action-history
dimensions so sensor perturbations ONLY corrupt the true 17-dim state observation.

Usage:
    python -m src.evaluate_transfer --defense clean --env Walker2d-v5 --seed 0 --episodes 10
    python -m src.evaluate_transfer --defense sa_sac --env Walker2d-v5 --seed 0 --episodes 10
Output:
    results/transfer/<defense>_<env>_seed<seed>.csv
"""

from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import SAC

from src.evaluate import Policy, run_episode
from src.perturbations import make_obs_perturber, make_perturbed_env
from src.robust_utils import (
    ActionHistoryWrapper,
    calibrated_level,
    load_clean_obs_std,
)

ROOT = Path(__file__).resolve().parents[1]
ALL_DEFENSES = ("clean", "sa_sac", "delay_sac", "dr_sac", "drq_sac", "mc_sa", "mc_sa_uncal")
PTYPES = ("obs_noise", "obs_adv", "act_delay", "mass", "friction")
TIERS = (("0.5x", 0.5), ("1.0x", 1.0), ("1.5x", 1.5))


def resolve_run_dir(defense: str, env_id: str, seed: int, robust_root: str = "runs_robust") -> Path:
    if defense == "clean":
        return ROOT / "runs" / env_id / f"seed{seed}"
    return ROOT / robust_root / defense / env_id / f"seed{seed}"


def evaluate_one(
    defense: str,
    env_id: str,
    seed: int,
    episodes: int = 10,
    robust_root: str = "runs_robust",
    out_dir: Path | None = None,
    skip_existing: bool = False,
) -> Path | None:
    out_dir = out_dir or (ROOT / "results" / "transfer")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{defense}_{env_id}_seed{seed}.csv"

    if skip_existing and out_csv.exists():
        print(f"[skip] {out_csv.name} already exists", flush=True)
        return out_csv

    run_dir = resolve_run_dir(defense, env_id, seed, robust_root=robust_root)
    model_path = run_dir / "final_model.zip"
    if not model_path.exists():
        print(f"[missing] {model_path} not found — skipping", flush=True)
        return None

    meta_path = run_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    action_history_k = int(meta.get("action_history_k", 0))

    model = SAC.load(run_dir / "final_model", device="cpu")
    policy = Policy(model)

    # Common physical sensor std across all defenses for apples-to-apples attacks
    base_obs_std = load_clean_obs_std(env_id)
    if action_history_k > 0:
        act_dim = int(np.prod(model.action_space.shape))
        obs_std = np.concatenate(
            [base_obs_std, np.zeros(action_history_k * act_dim, dtype=np.float32)]
        )
    else:
        obs_std = base_obs_std

    conditions: list[tuple[str, str, float | int]] = [("clean", "0.0x", 0.0)]
    for ptype in PTYPES:
        for tier_name, scale in TIERS:
            conditions.append((ptype, tier_name, calibrated_level(env_id, ptype, scale)))

    rows = []
    for ptype, tier_name, level in conditions:
        t0 = time.time()
        rng = np.random.default_rng(zlib.crc32(f"{seed}-{ptype}-{tier_name}".encode()))
        if ptype == "clean":
            env = gym.make(env_id)
        else:
            env = make_perturbed_env(env_id, ptype, level, rng)

        if action_history_k > 0:
            env = ActionHistoryWrapper(env, history_len=action_history_k)

        perturb_obs = make_obs_perturber(ptype, level, model, obs_std, rng)
        ep_rets = []
        for ep in range(episodes):
            ret, length, fell, dev = run_episode(env, policy, perturb_obs, seed=ep)
            ep_rets.append(ret)
            rows.append(
                dict(
                    defense=defense,
                    env=env_id,
                    seed=seed,
                    ptype=ptype,
                    tier=tier_name,
                    level=level,
                    episode=ep,
                    ret=ret,
                    length=length,
                    terminated=fell,
                    action_dev=dev,
                )
            )
        env.close()
        print(
            f"{defense:11s} {env_id:14s} s{seed} {ptype:9s} {tier_name:4s} "
            f"(lvl={level:<5.2f}) ret={np.mean(ep_rets):8.1f} ({time.time() - t0:4.1f}s)",
            flush=True,
        )

    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"[saved] {out_csv}", flush=True)
    return out_csv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--defense", required=True, choices=ALL_DEFENSES)
    p.add_argument("--env", default="Walker2d-v5")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--robust-root", default="runs_robust")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--skip-existing", action="store_true")
    args = p.parse_args()

    torch.set_num_threads(1)
    evaluate_one(
        defense=args.defense,
        env_id=args.env,
        seed=args.seed,
        episodes=args.episodes,
        robust_root=args.robust_root,
        out_dir=Path(args.out_dir) if args.out_dir else None,
        skip_existing=args.skip_existing,
    )


if __name__ == "__main__":
    main()

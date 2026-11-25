"""
Train specialized single-channel robust SAC defenses (Phase 1).

Supported defenses:
  - sa_sac    : Sensor defense (rollout obs noise + Lipschitz policy smoothness regularizer)
  - delay_sac : Actuator defense (action-history augmentation + random episode delay k in {0,1,2})
  - dr_sac    : Physics defense (Domain Randomization over mass and friction)
  - drq_sac   : Distributionally Robust Critic (single-trajectory KL-dual Bellman backup)

Usage (from project root inside WSL venv):
    python -m src.train_robust --defense sa_sac --env Walker2d-v5 --seed 0 --steps 300000 --device cpu
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

from src.robust_utils import (
    ActionHistoryWrapper,
    DomainRandomizationWrapper,
    DRQSAC,
    RandomActionDelayWrapper,
    SmoothSAC,
    TrainObsNoiseWrapper,
    load_clean_obs_std,
)
from src.train import SAC_KWARGS

ROOT = Path(__file__).resolve().parents[1]
DEFENSES = ("sa_sac", "delay_sac", "dr_sac", "drq_sac")


def build_envs_and_model(args, run_dir: Path, obs_std: np.ndarray):
    """Construct training env, clean eval env, and the appropriate SAC variant."""
    base_env = gym.make(args.env)
    eval_env = gym.make(args.env)

    sac_kwargs = dict(SAC_KWARGS)
    if args.learning_starts is not None:
        sac_kwargs["learning_starts"] = args.learning_starts

    defense_cfg: dict = {}
    action_history_k = 0

    if args.defense == "sa_sac":
        env = TrainObsNoiseWrapper(base_env, sigma=args.rollout_noise, obs_std=obs_std, seed=args.seed)
        defense_cfg = dict(
            rollout_noise=args.rollout_noise,
            smooth_coef=args.smooth_coef,
            smooth_eps=args.smooth_eps,
        )
        model = SmoothSAC(
            "MlpPolicy",
            Monitor(env),
            seed=args.seed,
            device=args.device,
            verbose=0,
            tensorboard_log=str(run_dir / "tb"),
            obs_std=obs_std,
            smooth_coef=args.smooth_coef,
            smooth_eps=args.smooth_eps,
            **sac_kwargs,
        )

    elif args.defense == "delay_sac":
        action_history_k = args.max_delay
        env = RandomActionDelayWrapper(base_env, max_delay=args.max_delay, seed=args.seed)
        env = ActionHistoryWrapper(env, history_len=action_history_k)
        eval_env = ActionHistoryWrapper(eval_env, history_len=action_history_k)
        defense_cfg = dict(max_delay=args.max_delay, action_history_k=action_history_k)
        model = SAC(
            "MlpPolicy",
            Monitor(env),
            seed=args.seed,
            device=args.device,
            verbose=0,
            tensorboard_log=str(run_dir / "tb"),
            **sac_kwargs,
        )

    elif args.defense == "dr_sac":
        mass_range = (args.mass_min, args.mass_max)
        friction_range = (args.friction_min, args.friction_max)
        env = DomainRandomizationWrapper(
            base_env,
            mass_range=mass_range,
            friction_range=friction_range,
            seed=args.seed,
        )
        defense_cfg = dict(mass_range=list(mass_range), friction_range=list(friction_range))
        model = SAC(
            "MlpPolicy",
            Monitor(env),
            seed=args.seed,
            device=args.device,
            verbose=0,
            tensorboard_log=str(run_dir / "tb"),
            **sac_kwargs,
        )

    elif args.defense == "drq_sac":
        defense_cfg = dict(
            dr_beta=args.dr_beta,
            dr_sigma=args.dr_sigma,
            dr_samples=args.dr_samples,
        )
        model = DRQSAC(
            "MlpPolicy",
            Monitor(base_env),
            seed=args.seed,
            device=args.device,
            verbose=0,
            tensorboard_log=str(run_dir / "tb"),
            obs_std=obs_std,
            dr_beta=args.dr_beta,
            dr_sigma=args.dr_sigma,
            dr_samples=args.dr_samples,
            **sac_kwargs,
        )
    else:
        raise ValueError(f"Unknown defense: {args.defense}")

    return model, Monitor(eval_env), defense_cfg, action_history_k, sac_kwargs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--defense", required=True, choices=DEFENSES)
    p.add_argument("--env", default="Walker2d-v5")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=300_000)
    p.add_argument("--eval-freq", type=int, default=10_000)
    p.add_argument("--learning-starts", type=int, default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-root", default="runs_robust")

    # SA-SAC hyperparams
    p.add_argument("--rollout-noise", type=float, default=0.10)
    p.add_argument("--smooth-coef", type=float, default=10.0)
    p.add_argument("--smooth-eps", type=float, default=0.15)

    # Delay-SAC hyperparams
    p.add_argument("--max-delay", type=int, default=2)

    # DR-SAC hyperparams
    p.add_argument("--mass-min", type=float, default=0.6)
    p.add_argument("--mass-max", type=float, default=1.8)
    p.add_argument("--friction-min", type=float, default=0.2)
    p.add_argument("--friction-max", type=float, default=2.5)

    # DRQ-SAC hyperparams
    p.add_argument("--dr-beta", type=float, default=0.1)
    p.add_argument("--dr-sigma", type=float, default=0.05)
    p.add_argument("--dr-samples", type=int, default=8)
    args = p.parse_args()

    torch.set_num_threads(1)
    run_dir = ROOT / args.out_root / args.defense / args.env / f"seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    obs_std = load_clean_obs_std(args.env)
    np.save(run_dir / "obs_std.npy", obs_std)

    model, eval_env, defense_cfg, action_history_k, sac_kwargs = build_envs_and_model(
        args, run_dir, obs_std
    )

    eval_cb = EvalCallback(
        eval_env,
        eval_freq=args.eval_freq,
        n_eval_episodes=5,
        deterministic=True,
        log_path=str(run_dir),
        best_model_save_path=None,
        verbose=0,
    )

    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=eval_cb, progress_bar=False)
    elapsed = time.time() - t0
    model.save(run_dir / "final_model")

    data = np.load(run_dir / "evaluations.npz")
    meta = dict(
        defense=args.defense,
        env=args.env,
        seed=args.seed,
        steps=args.steps,
        train_seconds=elapsed,
        final_eval_mean=float(data["results"][-1].mean()),
        action_history_k=action_history_k,
        defense_cfg=defense_cfg,
        sac_kwargs=sac_kwargs,
    )
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(
        f"[done] {args.defense:9s} {args.env} seed={args.seed} "
        f"final clean return={meta['final_eval_mean']:.1f} in {elapsed / 60:.1f} min",
        flush=True,
    )


if __name__ == "__main__":
    main()

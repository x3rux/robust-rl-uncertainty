"""
Phase 3: Train our novel eps_50-Calibrated Multi-Channel Stochastic Adversary (MC-SA)
and its Uncalibrated Ablation (mc_sa_uncal).

Key innovations (RQ3, extending ATSA, Zhou et al., ICML 2025):
  1. Iso-Fragility Calibration: Every perturbation channel k in
     {clean, obs_adv, act_delay, mass, friction} is normalized by its Mid-Sem eps_50
     breaking point, placing incompatible physical units on a single equal-difficulty scale.
  2. Adaptive Max-Entropy Channel Sampling: Maintains an EMA of relative episode return
     J_bar_k per channel and samples the next episode's channel from:
         p(k) = (1 - K * p_min) * softmax(eta * (1 - J_bar_k)) + p_min
     so the adversary concentrates on the agent's weakest channel while preserving entropy.
  3. Curriculum Ramp + Unified Architecture: Ramps perturbation intensity beta(t) from
     0.2x -> 1.0x eps_50 over the first 100k steps, combined with action-history
     conditioning (k=2) and mild Lipschitz smoothness regularization (SmoothSAC).

Usage (from project root inside WSL venv):
    python -m src.train_mcsa --env Walker2d-v5 --seed 0 --steps 300000 --device cpu
    python -m src.train_mcsa --env Walker2d-v5 --seed 0 --steps 300000 --uncalibrated --device cpu
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

from src.robust_utils import (
    ISO_CALIBRATION,
    UNCALIBRATED_LEVELS,
    ActionHistoryWrapper,
    SmoothSAC,
    calibrated_level,
    load_clean_obs_std,
)
from src.train import SAC_KWARGS

ROOT = Path(__file__).resolve().parents[1]
CHANNELS = ("clean", "obs_adv", "act_delay", "mass", "friction")


class MultiChannelAdversaryWrapper(gym.Wrapper):
    """Episode-level stochastic adversary across sensor, actuator, and physics channels."""

    def __init__(
        self,
        env: gym.Env,
        env_id: str,
        obs_std: np.ndarray,
        eta: float = 3.0,
        p_min: float = 0.08,
        ema_alpha: float = 0.15,
        ramp_steps: int = 100_000,
        beta_start: float = 0.2,
        beta_end: float = 1.0,
        uncalibrated: bool = False,
        seed: int = 0,
        log_path: Path | None = None,
    ):
        super().__init__(env)
        self.env_id = env_id
        self.obs_std = np.asarray(obs_std, dtype=np.float64)
        self.eta = float(eta)
        self.p_min = float(p_min)
        self.ema_alpha = float(ema_alpha)
        self.ramp_steps = int(ramp_steps)
        self.beta_start = float(beta_start)
        self.beta_end = float(beta_end)
        self.uncalibrated = bool(uncalibrated)
        self.rng = np.random.default_rng(seed)

        # Save nominal MuJoCo physics so resets never drift
        model = self.env.unwrapped.model
        self.nom_mass = model.body_mass.copy()
        self.nom_inertia = model.body_inertia.copy()
        self.nom_friction = model.geom_friction[:, 0].copy()

        # Adaptive bandit state
        self.channel_ema = {c: 0.5 for c in CHANNELS}
        self.clean_ref_return = 200.0
        self.current_channel = "clean"
        self.current_delay = 0
        self.current_obs_eps = 0.0
        self.delay_buffer: deque = deque()
        self.total_steps = 0
        self.episode_idx = 0
        self.ep_return = 0.0
        self._has_started = False

        # Optional CSV log of adaptive channel probabilities over training
        self.log_path = log_path
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(
                    ["step", "episode", "channel", "beta", "ep_return"]
                    + [f"p_{c}" for c in CHANNELS]
                )

    def _current_beta(self) -> float:
        if self.uncalibrated or self.ramp_steps <= 0:
            return 1.0
        frac = min(1.0, self.total_steps / float(self.ramp_steps))
        return self.beta_start + frac * (self.beta_end - self.beta_start)

    def _channel_probs(self) -> np.ndarray:
        scores = np.array([1.0 - self.channel_ema[c] for c in CHANNELS], dtype=np.float64)
        logits = self.eta * (scores - scores.max())
        exps = np.exp(logits)
        softmax = exps / exps.sum()
        k = len(CHANNELS)
        return (1.0 - k * self.p_min) * softmax + self.p_min

    def _apply_physics(self, mass_scale: float = 1.0, friction_scale: float = 1.0):
        model = self.env.unwrapped.model
        model.body_mass[:] = self.nom_mass * mass_scale
        model.body_inertia[:] = self.nom_inertia * mass_scale
        model.geom_friction[:, 0] = self.nom_friction * friction_scale

    def _perturb_obs(self, obs: np.ndarray) -> np.ndarray:
        if self.current_obs_eps <= 0.0:
            return obs
        # Uniform L_inf-bounded perturbation within [-eps * obs_std, +eps * obs_std]
        delta = (self.rng.uniform(-1.0, 1.0, size=obs.shape)) * self.current_obs_eps * self.obs_std
        return (obs + delta).astype(obs.dtype)

    def reset(self, **kwargs):
        # Update EMA for the episode that just finished
        if self._has_started:
            if self.current_channel == "clean":
                self.clean_ref_return = max(
                    200.0,
                    (1.0 - self.ema_alpha) * self.clean_ref_return + self.ema_alpha * self.ep_return,
                )
            norm_ret = float(np.clip(self.ep_return / max(self.clean_ref_return, 200.0), 0.0, 1.2))
            self.channel_ema[self.current_channel] = (
                (1.0 - self.ema_alpha) * self.channel_ema[self.current_channel]
                + self.ema_alpha * norm_ret
            )
            if self.log_path is not None:
                probs = self._channel_probs()
                with self.log_path.open("a", newline="") as f:
                    csv.writer(f).writerow(
                        [
                            self.total_steps,
                            self.episode_idx,
                            self.current_channel,
                            f"{self._current_beta():.4f}",
                            f"{self.ep_return:.2f}",
                        ]
                        + [f"{p:.4f}" for p in probs]
                    )

        self._has_started = True
        self.episode_idx += 1
        self.ep_return = 0.0

        # Sample next episode's channel from adaptive max-entropy distribution
        probs = self._channel_probs()
        self.current_channel = str(self.rng.choice(CHANNELS, p=probs))
        beta = self._current_beta()

        # Reset all perturbations to nominal first
        self._apply_physics(1.0, 1.0)
        self.current_delay = 0
        self.current_obs_eps = 0.0

        if self.current_channel == "obs_adv":
            if self.uncalibrated:
                self.current_obs_eps = float(UNCALIBRATED_LEVELS["obs_adv"])
            else:
                self.current_obs_eps = float(calibrated_level(self.env_id, "obs_adv", beta))

        elif self.current_channel == "act_delay":
            if self.uncalibrated:
                self.current_delay = int(UNCALIBRATED_LEVELS["act_delay"])
            else:
                # Calibrated delay up to max 2 steps (matches action_history_k=2)
                self.current_delay = min(2, int(calibrated_level(self.env_id, "act_delay", beta)))

        elif self.current_channel == "mass":
            if self.uncalibrated:
                m_scale = float(UNCALIBRATED_LEVELS["mass"])
            else:
                # Sample uniformly between nominal 1.0 and calibrated heavy mass at beta
                m_hi = float(calibrated_level(self.env_id, "mass", beta))
                m_scale = float(self.rng.uniform(0.85, m_hi))
            self._apply_physics(mass_scale=m_scale, friction_scale=1.0)

        elif self.current_channel == "friction":
            if self.uncalibrated:
                f_scale = float(UNCALIBRATED_LEVELS["friction"])
            else:
                f_lo = float(calibrated_level(self.env_id, "friction", beta))
                f_scale = float(self.rng.uniform(f_lo, 1.25))
            self._apply_physics(mass_scale=1.0, friction_scale=f_scale)

        zero = np.zeros(self.env.action_space.shape, dtype=self.env.action_space.dtype)
        self.delay_buffer = deque([zero.copy() for _ in range(self.current_delay)])

        obs, info = self.env.reset(**kwargs)
        return self._perturb_obs(obs), info

    def step(self, action):
        self.total_steps += 1
        if self.current_delay > 0:
            self.delay_buffer.append(np.asarray(action).copy())
            exec_action = self.delay_buffer.popleft()
        else:
            exec_action = action

        obs, reward, terminated, truncated, info = self.env.step(exec_action)
        self.ep_return += float(reward)
        return self._perturb_obs(obs), reward, terminated, truncated, info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="Walker2d-v5")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=300_000)
    p.add_argument("--eval-freq", type=int, default=10_000)
    p.add_argument("--learning-starts", type=int, default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-root", default="runs_robust")

    # MC-SA hyperparameters
    p.add_argument("--uncalibrated", action="store_true", help="Run uncalibrated ablation (mc_sa_uncal)")
    p.add_argument("--eta", type=float, default=3.0)
    p.add_argument("--p-min", type=float, default=0.08)
    p.add_argument("--ramp-steps", type=int, default=100_000)
    p.add_argument("--action-history-k", type=int, default=2)
    p.add_argument("--smooth-coef", type=float, default=3.0)
    args = p.parse_args()

    torch.set_num_threads(1)
    defense_name = "mc_sa_uncal" if args.uncalibrated else "mc_sa"
    run_dir = ROOT / args.out_root / defense_name / args.env / f"seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    obs_std = load_clean_obs_std(args.env)
    np.save(run_dir / "obs_std.npy", obs_std)

    # Build Multi-Channel Adversary env + ActionHistoryWrapper
    base_env = gym.make(args.env)
    adv_env = MultiChannelAdversaryWrapper(
        base_env,
        env_id=args.env,
        obs_std=obs_std,
        eta=args.eta,
        p_min=args.p_min,
        ramp_steps=0 if args.uncalibrated else args.ramp_steps,
        uncalibrated=args.uncalibrated,
        seed=args.seed,
        log_path=run_dir / "channel_history.csv",
    )
    train_env = ActionHistoryWrapper(adv_env, history_len=args.action_history_k)
    eval_env = ActionHistoryWrapper(gym.make(args.env), history_len=args.action_history_k)

    # Pad obs_std with zeros on the action-history dimensions so SmoothSAC ONLY perturbs
    # the true 17-dim sensor observation (never the agent's own remembered action history)
    act_dim = int(np.prod(base_env.action_space.shape))
    aug_obs_std = np.concatenate(
        [obs_std, np.zeros(args.action_history_k * act_dim, dtype=np.float32)]
    )
    smooth_eps = (
        float(UNCALIBRATED_LEVELS["obs_adv"])
        if args.uncalibrated
        else float(ISO_CALIBRATION[args.env]["obs_adv"])
    )

    sac_kwargs = dict(SAC_KWARGS)
    if args.learning_starts is not None:
        sac_kwargs["learning_starts"] = args.learning_starts

    model = SmoothSAC(
        "MlpPolicy",
        Monitor(train_env),
        seed=args.seed,
        device=args.device,
        verbose=0,
        tensorboard_log=str(run_dir / "tb"),
        obs_std=aug_obs_std,
        smooth_coef=args.smooth_coef,
        smooth_eps=smooth_eps,
        **sac_kwargs,
    )

    eval_cb = EvalCallback(
        Monitor(eval_env),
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
        defense=defense_name,
        env=args.env,
        seed=args.seed,
        steps=args.steps,
        train_seconds=elapsed,
        final_eval_mean=float(data["results"][-1].mean()),
        action_history_k=args.action_history_k,
        defense_cfg=dict(
            uncalibrated=args.uncalibrated,
            eta=args.eta,
            p_min=args.p_min,
            ramp_steps=0 if args.uncalibrated else args.ramp_steps,
            smooth_coef=args.smooth_coef,
            smooth_eps=smooth_eps,
        ),
        sac_kwargs=sac_kwargs,
    )
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(
        f"[done] {defense_name:11s} {args.env} seed={args.seed} "
        f"final clean return={meta['final_eval_mean']:.1f} in {elapsed / 60:.1f} min",
        flush=True,
    )


if __name__ == "__main__":
    main()

"""
Shared wrappers and modified SAC algorithms for continuous-control robustness defenses:
  - SA-SAC    : SmoothSAC (Lipschitz policy smoothness regularizer + rollout obs noise)
  - Delay-SAC : RandomActionDelayWrapper + ActionHistoryWrapper (Markov state augmentation)
  - DR-SAC    : DomainRandomizationWrapper (episode-level mass & friction randomization)
  - DRQ-SAC   : DRQSAC (single-trajectory KL-dual pessimistic Bellman backup, Liang et al. ICML 2024)
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Optional

import gymnasium as gym
import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3 import SAC
from stable_baselines3.common.utils import polyak_update
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]

# ----------------------------------------------------------------------------------------
# Empirical Iso-Fragility Breaking Points (eps_50: 50% return loss of Clean SAC)
# Source: report/tables/breaking_points.csv
# Note: HalfCheetah-v5 friction never drops below 50% (retains 62% at 0.1x); we use 0.20x
# (matching its eps_80 = 0.21x onset) as the calibrated 1.0x reference.
# ----------------------------------------------------------------------------------------
ISO_CALIBRATION = {
    "Walker2d-v5": {
        "clean_return": 3788.3,
        "obs_noise": 0.40,
        "obs_adv": 0.16,
        "act_delay": 1.28,
        "mass": 1.31,
        "friction": 0.22,
    },
    "HalfCheetah-v5": {
        "clean_return": 8245.5,
        "obs_noise": 0.41,
        "obs_adv": 0.13,
        "act_delay": 0.72,
        "mass": 1.67,
        "friction": 0.20,
    },
}

# Raw uncalibrated magnitudes for the MC-SA ablation (severe levels without eps_50 scaling)
UNCALIBRATED_LEVELS = {
    "obs_noise": 0.50,
    "obs_adv": 0.50,
    "act_delay": 4,
    "mass": 2.50,
    "friction": 0.10,
}


def calibrated_level(env_id: str, ptype: str, scale: float) -> float | int:
    """Map an Iso-Fragility multiplier `scale` (e.g. 0.5, 1.0, 1.5) to physical units."""
    cfg = ISO_CALIBRATION[env_id]
    if ptype in ("obs_noise", "obs_adv"):
        return float(scale * cfg[ptype])
    if ptype == "act_delay":
        if scale <= 0:
            return 0
        # Discrete control steps: 1.0x -> 1 step, 1.5x -> 2 steps on both environments
        if scale > 1.0:
            return max(2, int(np.ceil(scale * cfg[ptype])))
        return max(1, int(round(scale * cfg[ptype])))
    if ptype == "mass":
        return float(1.0 + scale * (cfg["mass"] - 1.0))
    if ptype == "friction":
        return float(max(0.10, 1.0 - scale * (1.0 - cfg["friction"])))
    raise ValueError(f"Unknown ptype: {ptype}")


# ----------------------------------------------------------------------------------------
# Shared calibration utilities
# ----------------------------------------------------------------------------------------
def load_clean_obs_std(env_id: str) -> np.ndarray:
    """Average per-dimension observation std across the clean baseline SAC seeds."""
    files = sorted((ROOT / "runs" / env_id).glob("seed*/obs_std.npy"))
    if not files:
        raise FileNotFoundError(
            f"No clean obs_std.npy found under {ROOT / 'runs' / env_id}. "
            "Run baseline evaluation (src.evaluate) first."
        )
    stds = [np.load(f) for f in files]
    return np.mean(stds, axis=0).astype(np.float32)


# ----------------------------------------------------------------------------------------
# Environment wrappers for specialized defenses
# ----------------------------------------------------------------------------------------
class TrainObsNoiseWrapper(gym.ObservationWrapper):
    """Adds Gaussian observation noise during training rollouts."""

    def __init__(self, env: gym.Env, sigma: float, obs_std: np.ndarray, seed: int = 0):
        super().__init__(env)
        self.sigma = float(sigma)
        self.obs_std = np.asarray(obs_std, dtype=np.float64)
        self.rng = np.random.default_rng(seed)

    def observation(self, observation):
        if self.sigma <= 0:
            return observation
        noise = self.sigma * self.obs_std * self.rng.standard_normal(observation.shape)
        return (observation + noise).astype(observation.dtype)


class RandomActionDelayWrapper(gym.Wrapper):
    """Randomizes actuation delay k in {0, ..., max_delay} at every episode reset."""

    def __init__(self, env: gym.Env, max_delay: int = 2, seed: int = 0):
        super().__init__(env)
        self.max_delay = int(max_delay)
        self.rng = np.random.default_rng(seed)
        self.current_delay = 0
        self.buffer: deque = deque()

    def reset(self, **kwargs):
        self.current_delay = int(self.rng.integers(0, self.max_delay + 1))
        zero = np.zeros(self.env.action_space.shape, dtype=self.env.action_space.dtype)
        self.buffer = deque([zero.copy() for _ in range(self.current_delay)])
        return self.env.reset(**kwargs)

    def step(self, action):
        if self.current_delay == 0:
            return self.env.step(action)
        self.buffer.append(np.asarray(action).copy())
        return self.env.step(self.buffer.popleft())


class ActionHistoryWrapper(gym.Wrapper):
    """Augments observations with the last `history_len` actions chosen by the agent:
        s_aug = [s_t, a_{t-k}, ..., a_{t-1}]
    Restores the Markov property under action delays up to `history_len` steps.
    """

    def __init__(self, env: gym.Env, history_len: int = 2):
        super().__init__(env)
        self.history_len = int(history_len)
        assert isinstance(env.observation_space, spaces.Box)
        assert isinstance(env.action_space, spaces.Box)
        self.base_obs_dim = int(np.prod(env.observation_space.shape))
        self.act_dim = int(np.prod(env.action_space.shape))

        low = np.concatenate([
            env.observation_space.low.ravel(),
            np.tile(env.action_space.low.ravel(), self.history_len),
        ]).astype(np.float64)
        high = np.concatenate([
            env.observation_space.high.ravel(),
            np.tile(env.action_space.high.ravel(), self.history_len),
        ]).astype(np.float64)
        self.observation_space = spaces.Box(low=low, high=high, dtype=env.observation_space.dtype)
        self.history: deque = deque(maxlen=self.history_len)

    def _augment(self, obs: np.ndarray) -> np.ndarray:
        if self.history_len == 0:
            return obs
        hist = np.concatenate(list(self.history), axis=0)
        return np.concatenate([np.asarray(obs).ravel(), hist], axis=0).astype(
            self.observation_space.dtype
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        zero = np.zeros(self.act_dim, dtype=self.env.action_space.dtype)
        self.history = deque([zero.copy() for _ in range(self.history_len)], maxlen=self.history_len)
        return self._augment(obs), info

    def step(self, action):
        act_arr = np.asarray(action, dtype=self.env.action_space.dtype).ravel()
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self.history_len > 0:
            self.history.append(act_arr.copy())
        return self._augment(obs), reward, terminated, truncated, info


class DomainRandomizationWrapper(gym.Wrapper):
    """Randomizes MuJoCo body mass/inertia and sliding friction at every episode reset."""

    def __init__(
        self,
        env: gym.Env,
        mass_range: tuple[float, float] = (0.6, 1.8),
        friction_range: tuple[float, float] = (0.2, 2.5),
        seed: int = 0,
    ):
        super().__init__(env)
        self.mass_range = mass_range
        self.friction_range = friction_range
        self.rng = np.random.default_rng(seed)

        model = self.env.unwrapped.model
        self.nom_mass = model.body_mass.copy()
        self.nom_inertia = model.body_inertia.copy()
        self.nom_friction = model.geom_friction[:, 0].copy()

    def reset(self, **kwargs):
        model = self.env.unwrapped.model
        m = float(self.rng.uniform(*self.mass_range))
        f = float(self.rng.uniform(*self.friction_range))
        model.body_mass[:] = self.nom_mass * m
        model.body_inertia[:] = self.nom_inertia * m
        model.geom_friction[:, 0] = self.nom_friction * f
        return self.env.reset(**kwargs)


# ----------------------------------------------------------------------------------------
# Modified SAC Subclasses (compatible with SB3 2.9.0)
# ----------------------------------------------------------------------------------------
class SmoothSAC(SAC):
    """SA-SAC: SAC with Lipschitz policy smoothness regularization on perturbed states.

    Adds to the actor objective:
        L_smooth = smooth_coef * E_{s, delta} [ || mu_theta(s + delta) - mu_theta(s) ||_2^2 ]
    where delta ~ Uniform[-smooth_eps * obs_std, +smooth_eps * obs_std].
    """

    def __init__(
        self,
        *args,
        obs_std: Optional[np.ndarray] = None,
        smooth_coef: float = 10.0,
        smooth_eps: float = 0.15,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.smooth_coef = float(smooth_coef)
        self.smooth_eps = float(smooth_eps)
        if obs_std is None:
            obs_dim = int(np.prod(self.observation_space.shape))
            obs_std = np.ones(obs_dim, dtype=np.float32)
        self._obs_std_np = np.asarray(obs_std, dtype=np.float32)
        self._obs_std_t = th.as_tensor(self._obs_std_np, dtype=th.float32, device=self.device)

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        self.policy.set_training_mode(True)
        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]
        self._update_learning_rate(optimizers)

        ent_coef_losses, ent_coefs = [], []
        actor_losses, critic_losses, smooth_losses = [], [], []
        bound = self.smooth_eps * self._obs_std_t.to(self.device)

        for gradient_step in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = replay_data.discounts if replay_data.discounts is not None else self.gamma

            if self.use_sde:
                self.actor.reset_noise()

            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                ent_coef = th.exp(self.log_ent_coef.detach())
                assert isinstance(self.target_entropy, float)
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor
            ent_coefs.append(ent_coef.item())

            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            with th.no_grad():
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                next_q_values = th.cat(self.critic_target(replay_data.next_observations, next_actions), dim=1)
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q_values

            current_q_values = self.critic(replay_data.observations, replay_data.actions)
            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            critic_losses.append(critic_loss.item())

            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            # Actor loss + Lipschitz policy smoothness penalty
            q_values_pi = th.cat(self.critic(replay_data.observations, actions_pi), dim=1)
            min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)
            base_actor_loss = (ent_coef * log_prob - min_qf_pi).mean()

            if self.smooth_coef > 0 and self.smooth_eps > 0:
                obs = replay_data.observations
                delta = (th.rand_like(obs) * 2.0 - 1.0) * bound
                mu_clean = self.actor(obs, deterministic=True)
                mu_pert = self.actor(obs + delta, deterministic=True)
                # Squared L2 norm across action dimensions, averaged over batch
                smooth_loss = ((mu_pert - mu_clean) ** 2).sum(dim=1).mean()
                actor_loss = base_actor_loss + self.smooth_coef * smooth_loss
                smooth_losses.append(smooth_loss.item())
            else:
                actor_loss = base_actor_loss

            actor_losses.append(actor_loss.item())

            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        if smooth_losses:
            self.logger.record("train/smooth_loss", np.mean(smooth_losses))
        if ent_coef_losses:
            self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))


class DRQSAC(SAC):
    """DRQ-SAC: Single-trajectory Distributionally Robust SAC (Liang et al., ICML 2024).

    Replaces the standard empirical next-state Bellman target V(s') with a pessimistic
    KL-dual worst-case target over local transition perturbations around s':
        V_DR(s') = -(1 / beta) * log( (1 / M) * sum_{m=1}^M exp(-beta * V(s' + delta_m)) )
    where delta_m ~ N(0, (dr_sigma * obs_std)^2), with delta_0 = 0 (nominal next state included).
    """

    def __init__(
        self,
        *args,
        obs_std: Optional[np.ndarray] = None,
        dr_beta: float = 0.1,
        dr_sigma: float = 0.05,
        dr_samples: int = 8,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.dr_beta = float(dr_beta)
        self.dr_sigma = float(dr_sigma)
        self.dr_samples = int(dr_samples)
        if obs_std is None:
            obs_dim = int(np.prod(self.observation_space.shape))
            obs_std = np.ones(obs_dim, dtype=np.float32)
        self._obs_std_np = np.asarray(obs_std, dtype=np.float32)
        self._obs_std_t = th.as_tensor(self._obs_std_np, dtype=th.float32, device=self.device)

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        self.policy.set_training_mode(True)
        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]
        self._update_learning_rate(optimizers)

        ent_coef_losses, ent_coefs = [], []
        actor_losses, critic_losses, dr_penalties = [], [], []
        noise_scale = self.dr_sigma * self._obs_std_t.to(self.device)
        m = max(1, self.dr_samples)
        log_m = float(np.log(m))

        for gradient_step in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = replay_data.discounts if replay_data.discounts is not None else self.gamma

            if self.use_sde:
                self.actor.reset_noise()

            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                ent_coef = th.exp(self.log_ent_coef.detach())
                assert isinstance(self.target_entropy, float)
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor
            ent_coefs.append(ent_coef.item())

            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            with th.no_grad():
                next_obs = replay_data.next_observations  # (B, D)
                bsz, obs_dim = next_obs.shape
                # Build M candidate next states per transition: index 0 is nominal s', 1..M-1 perturbed
                expanded = next_obs.unsqueeze(1).expand(bsz, m, obs_dim).clone()
                if m > 1 and self.dr_sigma > 0:
                    noise = th.randn(bsz, m - 1, obs_dim, device=self.device) * noise_scale
                    expanded[:, 1:, :] = expanded[:, 1:, :] + noise
                flat_next_obs = expanded.reshape(bsz * m, obs_dim)

                next_actions, next_log_prob = self.actor.action_log_prob(flat_next_obs)
                next_q_all = th.cat(self.critic_target(flat_next_obs, next_actions), dim=1)
                next_q_min, _ = th.min(next_q_all, dim=1, keepdim=True)
                v_all = (next_q_min - ent_coef * next_log_prob.reshape(-1, 1)).reshape(bsz, m)

                if self.dr_beta > 0 and m > 1:
                    # KL-dual pessimistic Bellman backup (entropic risk / soft-min)
                    v_dr = -(1.0 / self.dr_beta) * (th.logsumexp(-self.dr_beta * v_all, dim=1) - log_m)
                    v_dr = v_dr.unsqueeze(1)
                    dr_penalties.append((v_all[:, 0].mean() - v_dr.mean()).item())
                else:
                    v_dr = v_all[:, :1]

                target_q_values = replay_data.rewards + (1 - replay_data.dones) * discounts * v_dr

            current_q_values = self.critic(replay_data.observations, replay_data.actions)
            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            critic_losses.append(critic_loss.item())

            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            q_values_pi = th.cat(self.critic(replay_data.observations, actions_pi), dim=1)
            min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)
            actor_loss = (ent_coef * log_prob - min_qf_pi).mean()
            actor_losses.append(actor_loss.item())

            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        if dr_penalties:
            self.logger.record("train/dr_penalty", np.mean(dr_penalties))
        if ent_coef_losses:
            self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))

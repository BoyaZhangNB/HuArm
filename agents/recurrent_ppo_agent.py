"""
recurrent_ppo_agent.py

PPO with a GRU policy (memory) and a feed-forward, optionally privileged,
critic -- the `memory: gru` alternative to framestacking (ErhuEnv's
`n_stack` action_history in the observation), selected via
agents/factory.py.

Memory. The actor reads and writes a GRU hidden state every env step:
`h_t = GRU(h_{t-1}, enc(obs_t))`, action from `h_t`. training_interface's
rollout() carries `h` across steps and iterations, zeroes it when an episode
ends, and records the hidden state each step *started* from
(`extra["carry_in"]`).

Truncated BPTT. update() cuts the (T, E) rollout into non-overlapping
windows of `bptt_len` steps (default 10) per env, and re-runs the GRU over
each window from the recorded hidden state at its first step, under
`stop_gradient`. So no gradient path is longer than `bptt_len` steps --
the limit that keeps vanishing/exploding gradients through the recurrence
in check -- while the forward pass still sees the full history through the
stored state. Episode boundaries inside a window zero `h` exactly as
rollout() did, so the replayed log-probs match the collected ones.

Being on-policy is what makes this clean: the stored hidden states were
produced by the very params update() starts from (only drifting slightly
across PPO's epochs), unlike an off-policy replay buffer's stale ones.

Asymmetric critic. The value function only exists at training time, so it
needn't be recurrent: with `privileged_critic=True` it reads the policy obs
plus `state.info["privileged_obs"]` (ErhuEnv's noise-free pose/contact/DR
state, see `ErhuEnv._privileged_obs`). Only the actor has to infer that
state from history. Values are computed in update() from the stored critic
obs with the same params rollout ran under, so act() never needs them.

Checkpoints: `train_state["params"] = {"actor": ..., "critic": ...}` -- same
"params" key as PPOAgent, so train.py/inference.py's save/restore path is
unchanged.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import jax
import jax.numpy as jp
import optax
from flax import linen as nn

from training_interface import Agent, Transition
from agents.obs_normalizer import init_running_norm, normalize_obs, update_running_norm
from agents.ppo_agent import _compute_gae, _squashed_gaussian_log_prob


class _GRUActor(nn.Module):
    """One step of the recurrent policy: (h, obs) -> (h', pre-tanh mean,
    log_std). `log_std` is state-independent, as in PPOAgent's _PolicyNet."""

    action_size: int
    hidden: int = 256
    gru_hidden: int = 128

    @nn.compact
    def __call__(self, h, obs):
        x = nn.tanh(nn.Dense(self.hidden)(obs))
        h, _ = nn.GRUCell(features=self.gru_hidden)(h, x)
        y = nn.tanh(nn.Dense(self.hidden)(h))
        mean = nn.Dense(
            self.action_size, kernel_init=nn.initializers.variance_scaling(0.01, "fan_in", "uniform")
        )(y)
        log_std = self.param("log_std", nn.initializers.zeros, (self.action_size,))
        return h, mean, log_std


class _Critic(nn.Module):
    hidden: int = 256

    @nn.compact
    def __call__(self, x):
        x = nn.tanh(nn.Dense(self.hidden)(x))
        x = nn.tanh(nn.Dense(self.hidden)(x))
        return jp.squeeze(nn.Dense(1)(x), axis=-1)


class RecurrentPPOAgent(Agent):
    """PPO with a GRU actor, truncated BPTT over `bptt_len`-step windows,
    and a feed-forward (optionally privileged) critic. See module docstring."""

    recurrent = True

    def __init__(
        self,
        obs_size: int,
        action_size: int,
        privileged_obs_size: int = 0,
        privileged_critic: bool = True,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        num_epochs: int = 4,
        num_minibatches: int = 8,
        max_grad_norm: float = 0.5,
        bptt_len: int = 10,
        gru_hidden: int = 128,
        hidden: int = 256,
    ):
        if bptt_len < 1:
            raise ValueError(f"bptt_len must be >= 1, got {bptt_len}")
        if privileged_critic and privileged_obs_size <= 0:
            raise ValueError(
                "privileged_critic=True needs an env that provides "
                "state.info['privileged_obs'] (privileged_obs_size > 0); "
                "set privileged_critic: false otherwise."
            )
        self.obs_size = obs_size
        self.action_size = action_size
        self.privileged_critic = privileged_critic
        self.uses_privileged_obs = privileged_critic
        self.privileged_obs_size = privileged_obs_size if privileged_critic else 0
        self.actor = _GRUActor(action_size=action_size, hidden=hidden, gru_hidden=gru_hidden)
        self.critic = _Critic(hidden=hidden)
        self.gru_hidden = gru_hidden
        self.bptt_len = bptt_len
        self.optimizer = optax.chain(optax.clip_by_global_norm(max_grad_norm), optax.adam(lr))
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.num_epochs = num_epochs
        self.num_minibatches = num_minibatches

    # ------------------------------------------------------------------
    def init(self, rng: jax.Array) -> Any:
        rng, actor_rng, critic_rng = jax.random.split(rng, 3)
        params = {
            "actor": self.actor.init(
                actor_rng, jp.zeros((self.gru_hidden,)), jp.zeros((self.obs_size,))
            ),
            "critic": self.critic.init(
                critic_rng, jp.zeros((self.obs_size + self.privileged_obs_size,))
            ),
        }
        state = {
            "params": params,
            "opt_state": self.optimizer.init(params),
            "rng": rng,
            "obs_norm": init_running_norm(self.obs_size),
        }
        if self.privileged_critic:
            state["critic_obs_norm"] = init_running_norm(self.privileged_obs_size)
        return state

    def init_carry(self, num_envs: int) -> jax.Array:
        return jp.zeros((num_envs, self.gru_hidden), dtype=jp.float32)

    # ------------------------------------------------------------------
    def act(
        self,
        train_state: Any,
        obs: jax.Array,
        rng: jax.Array,
        deterministic: bool = False,
        carry: jax.Array = None,
    ) -> Tuple[jax.Array, Dict[str, jax.Array]]:
        """One GRU step. `carry` is the hidden state from the previous step
        (zeros at an episode start; shape obs.shape[:-1] + (gru_hidden,)).
        Returns the new one in `extra["carry"]`."""
        if carry is None:
            carry = jp.zeros(obs.shape[:-1] + (self.gru_hidden,), dtype=jp.float32)
        obs = normalize_obs(train_state["obs_norm"], obs)
        h, mean, log_std = self.actor.apply(train_state["params"]["actor"], carry, obs)
        if deterministic:
            action = jp.tanh(mean)
        else:
            noise = jax.random.normal(rng, mean.shape)
            action = jp.tanh(mean + noise * jp.exp(log_std))
        log_prob = _squashed_gaussian_log_prob(action, mean, log_std)
        return action, {"log_prob": log_prob, "carry": h}

    # ------------------------------------------------------------------
    def _critic_input(self, train_state, obs, critic_obs):
        x = normalize_obs(train_state["obs_norm"], obs)
        if self.privileged_critic:
            x = jp.concatenate(
                [x, normalize_obs(train_state["critic_obs_norm"], critic_obs)], axis=-1
            )
        return x

    def unroll(self, actor_params, h0, obs_seq, reset_seq):
        """Re-run the GRU over windows. obs_seq (B, k, D) normalized,
        reset_seq (B, k) 1. where h must be zeroed *before* that step,
        h0 (B, H). Returns the pre-tanh means (B, k, A) and log_std.

        `h0` enters under stop_gradient: gradients through the recurrence
        are truncated to the window (truncated BPTT)."""

        def step(h, xs):
            o, r = xs
            h = jp.where(r[:, None] > 0, jp.zeros_like(h), h)
            h, mean, _ = self.actor.apply(actor_params, h, o)
            return h, mean

        _, means = jax.lax.scan(
            step,
            jax.lax.stop_gradient(h0),
            (jp.swapaxes(obs_seq, 0, 1), jp.swapaxes(reset_seq, 0, 1)),
        )
        return jp.swapaxes(means, 0, 1), actor_params["params"]["log_std"]

    def update(
        self, train_state: Any, batch: Transition
    ) -> Tuple[Any, Dict[str, jax.Array]]:
        params = train_state["params"]
        opt_state = train_state["opt_state"]
        rng = train_state["rng"]
        k = self.bptt_len

        num_steps, num_envs = batch.reward.shape
        if num_steps % k:
            raise ValueError(
                f"steps_per_iteration ({num_steps}) must be a multiple of bptt_len ({k}): "
                "update() cuts each env's rollout into non-overlapping bptt_len windows."
            )
        num_seqs = (num_steps // k) * num_envs
        if num_seqs % self.num_minibatches:
            raise ValueError(
                f"(steps_per_iteration / bptt_len) * num_envs = {num_seqs} sequences is not "
                f"divisible by num_minibatches ({self.num_minibatches})."
            )
        mb_seqs = num_seqs // self.num_minibatches

        # --- values / GAE, on the (T, E) layout ---
        # Same normalization stats act() used during this rollout; folded in
        # only after the loss below (as in PPOAgent).
        critic_obs = batch.extra.get("critic_obs")
        critic_x = self._critic_input(train_state, batch.obs, critic_obs)
        values = self.critic.apply(params["critic"], critic_x)
        boot_x = self._critic_input(
            train_state, batch.next_obs[-1], batch.extra.get("bootstrap_critic_obs")
        )
        bootstrap_value = self.critic.apply(params["critic"], boot_x)

        truncation = batch.truncation
        termination = batch.done * (1.0 - truncation)
        advantages, value_targets = _compute_gae(
            rewards=batch.reward,
            values=values,
            bootstrap_value=bootstrap_value,
            termination=termination,
            truncation=truncation,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
        )
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # --- cut into (num_seqs, k, ...) windows ---
        def to_seq(x):
            x = x.reshape((num_steps // k, k, num_envs) + x.shape[2:])
            x = jp.swapaxes(x, 1, 2)  # (T/k, E, k, ...)
            return x.reshape((num_seqs, k) + x.shape[3:])

        # h must be zeroed before step t wherever the previous transition
        # ended an episode -- exactly the reset rollout() applied. Not at a
        # window's first step: `carry_in` there was recorded after it.
        prev_done = jp.concatenate([jp.zeros_like(batch.done[:1]), batch.done[:-1]], axis=0)
        seq_reset = to_seq(prev_done).at[:, 0].set(0.0)
        seq_h0 = to_seq(batch.extra["carry_in"])[:, 0]
        seq_obs = to_seq(normalize_obs(train_state["obs_norm"], batch.obs))
        seq_action = to_seq(batch.action)
        seq_old_log_prob = to_seq(batch.extra["log_prob"])
        seq_adv = to_seq(advantages)
        seq_target = to_seq(value_targets)
        seq_critic_x = to_seq(critic_x)

        def loss_fn(p, mb):
            obs, action, old_log_prob, adv, target, cx, h0, reset = mb
            mean, log_std = self.unroll(p["actor"], h0, obs, reset)
            log_prob = _squashed_gaussian_log_prob(action, mean, log_std)

            ratio = jp.exp(log_prob - old_log_prob)
            unclipped = ratio * adv
            clipped = jp.clip(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv
            policy_loss = -jp.mean(jp.minimum(unclipped, clipped))

            value = self.critic.apply(p["critic"], cx)
            value_loss = jp.mean((value - target) ** 2)

            entropy = jp.sum(log_std + 0.5 * jp.log(2 * jp.pi * jp.e))

            loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
            approx_kl = jp.mean(old_log_prob - log_prob)
            return loss, (policy_loss, value_loss, entropy, approx_kl)

        data = (seq_obs, seq_action, seq_old_log_prob, seq_adv, seq_target,
                seq_critic_x, seq_h0, seq_reset)

        def minibatch_step(carry, idx):
            params, opt_state = carry
            mb = jax.tree_util.tree_map(lambda x: x[idx], data)
            (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, mb)
            updates, opt_state = self.optimizer.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)
            return (params, opt_state), (loss, *aux)

        def epoch_step(carry, epoch_rng):
            perm = jax.random.permutation(epoch_rng, num_seqs)
            mb_indices = perm.reshape(self.num_minibatches, mb_seqs)
            return jax.lax.scan(minibatch_step, carry, mb_indices)

        rng, epochs_rng = jax.random.split(rng)
        epoch_rngs = jax.random.split(epochs_rng, self.num_epochs)
        (params, opt_state), (loss, policy_loss, value_loss, entropy, approx_kl) = jax.lax.scan(
            epoch_step, (params, opt_state), epoch_rngs
        )

        # Fold this iteration's raw observations in *after* use, so the next
        # iteration's act()/update() see them -- as in PPOAgent.
        flat = lambda x: x.reshape((num_steps * num_envs,) + x.shape[2:])
        new_state = {
            "params": params,
            "opt_state": opt_state,
            "rng": rng,
            "obs_norm": update_running_norm(train_state["obs_norm"], flat(batch.obs)),
        }
        if self.privileged_critic:
            new_state["critic_obs_norm"] = update_running_norm(
                train_state["critic_obs_norm"], flat(critic_obs)
            )

        param_leaves = jax.tree_util.tree_leaves(params)
        obs_norm = new_state["obs_norm"]
        metrics = {
            "loss": jp.mean(loss),
            "policy_loss": jp.mean(policy_loss),
            "value_loss": jp.mean(value_loss),
            "entropy": jp.mean(entropy),
            "approx_kl": jp.mean(approx_kl),
            "param_norm": optax.global_norm(params),
            "params_isnan": jp.any(jp.array([jp.isnan(l).any() for l in param_leaves])),
            "obs_norm": {"mean": obs_norm.mean, "var": obs_norm.var, "count": obs_norm.count},
        }
        return new_state, metrics

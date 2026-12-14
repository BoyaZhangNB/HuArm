"""
training_interface.py

Defines the contract between an MjxEnv and ANY training algorithm, so you
can swap in PPO, SAC, evolutionary strategies, or a hand-written controller
without touching the environment code.

The contract is intentionally tiny:

    class Agent(Protocol):
        def init(self, rng) -> params
        def act(self, params, obs, rng) -> action, extra   # extra = e.g. log_prob, value
        def update(self, params, opt_state, batch) -> params, opt_state, metrics

A `Transition` is the standard unit of data passed from env -> agent.
`rollout()` collects a batch of Transitions from a (possibly vmapped) env
using jax.lax.scan -- this part never needs to change per-algorithm.
`train()` is a thin loop that alternates rollout() and agent.update();
swapping algorithms means swapping the `agent` object, nothing else.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Protocol, Tuple

import jax
import jax.numpy as jp
from flax import struct
from tqdm import tqdm
import time

from envs.mjx_env import MjxEnv, State


@struct.dataclass
class Transition:
    obs: jax.Array
    action: jax.Array
    reward: jax.Array
    done: jax.Array
    next_obs: jax.Array
    # 1./0. flag: was `done` caused by hitting the episode-length limit
    # (EpisodeWrapper) rather than true termination? Needed to avoid treating
    # the post-autoreset `next_obs` as a real terminal observation.
    truncation: jax.Array
    extra: Dict[str, jax.Array] = struct.field(default_factory=dict)


class Agent(Protocol):
    """Minimal interface any RL algorithm must satisfy to train on an
    MjxEnv. Implement this once per algorithm (PPO, SAC, ...) -- the env
    and rollout code never need to know which one is plugged in."""

    def init(self, rng: jax.Array) -> Any:
        """Return initial (params, opt_state) or similar training state."""
        ...

    def act(
        self,
        train_state: Any,
        obs: jax.Array,
        rng: jax.Array,
        deterministic: bool = False,
    ) -> Tuple[jax.Array, Dict[str, jax.Array]]:
        """Return (action, extra_info) given a batch of observations.
        `deterministic=True` should return the policy's greedy/mean action
        (no exploration noise), for evaluation."""
        ...

    def update(
        self, train_state: Any, batch: Transition
    ) -> Tuple[Any, Dict[str, jax.Array]]:
        """Consume a batch of Transitions, return (new_train_state, metrics)."""
        ...


# Optional extensions to the protocol above. Agents that don't opt in (plain
# feed-forward PPOAgent/SACAgent) are driven exactly as before.
#
#   recurrent = True
#       The agent carries memory across steps. It must provide
#       `init_carry(num_envs) -> carry` (a pytree of zeros, leading dim
#       num_envs) and accept `act(..., carry=carry)`, returning the updated
#       carry in `extra["carry"]`. rollout()/eval() zero each env's carry when
#       its episode ends, and rollout() records the carry each step *started*
#       from in `extra["carry_in"]`, so update() can replay sequences from it.
#
#   uses_privileged_obs = True
#       The agent's critic reads `state.info["privileged_obs"]` (noise-free
#       sim state the policy never sees). rollout() records it per step in
#       `extra["critic_obs"]`, and the final state's in
#       `extra["bootstrap_critic_obs"]` (shape (num_envs, P), no time axis)
#       for the GAE bootstrap value.

def _is_recurrent(agent) -> bool:
    return bool(getattr(agent, "recurrent", False))


def _uses_privileged_obs(agent) -> bool:
    return bool(getattr(agent, "uses_privileged_obs", False))


def _reset_carry(carry, done: jax.Array):
    """Zero each env's carry wherever `done` is set. Under AutoResetWrapper a
    set `done` means `state.obs` is already the first obs of a new episode,
    so the memory of the finished one must not leak into it."""
    def mask(h):
        d = jp.reshape(done, done.shape + (1,) * (h.ndim - done.ndim)) > 0
        return jp.where(d, jp.zeros_like(h), h)
    return jax.tree_util.tree_map(mask, carry)


def init_carry(agent, num_envs: int):
    """`agent.init_carry(num_envs)` for recurrent agents, else None."""
    return agent.init_carry(num_envs) if _is_recurrent(agent) else None


def rollout(
    env: MjxEnv,
    agent: Agent,
    train_state: Any,
    state: State,
    rng: jax.Array,
    n_steps: int,
    carry: Any = None,
) -> Tuple[State, Transition, jax.Array, Any]:
    """Collect `n_steps` of (vectorized) transitions by alternating
    agent.act() and env.step(). Works for any env/agent satisfying the
    interfaces above. `carry` is a recurrent agent's memory (None
    otherwise); the updated one is returned last."""
    recurrent = _is_recurrent(agent)
    privileged = _uses_privileged_obs(agent)

    def scan_fn(scan_carry, _):
        state, rng, carry = scan_carry
        rng, act_rng = jax.random.split(rng)
        if recurrent:
            carry = _reset_carry(carry, state.done)
            action, extra = agent.act(train_state, state.obs, act_rng, carry=carry)
            extra = dict(extra)
            new_carry = extra.pop("carry")
            extra["carry_in"] = carry
        else:
            action, extra = agent.act(train_state, state.obs, act_rng)
            new_carry = carry
        if privileged:
            extra = {**extra, "critic_obs": state.info["privileged_obs"]}
        next_state = env.step(state, action)
        transition = Transition(
            obs=state.obs,
            action=action,
            reward=next_state.reward,
            done=next_state.done,
            next_obs=next_state.obs,
            truncation=next_state.truncation,
            extra=extra,
        )
        return (next_state, rng, new_carry), transition

    (state, rng, carry), transitions = jax.lax.scan(
        scan_fn, (state, rng, carry), None, length=n_steps
    )
    if privileged:
        transitions = transitions.replace(extra={
            **transitions.extra, "bootstrap_critic_obs": state.info["privileged_obs"],
        })
    return state, transitions, rng, carry

def eval(env, agent, train_state, rng, n_episodes, max_steps=2000):
    """Evaluate the agent on a vectorized, autoresetting env until at least
    `n_episodes` episodes have completed (across all parallel envs combined),
    and return the mean episode return, along with the mean per-episode
    reward terms (env-specific breakdown from state.metrics["reward_terms"],
    e.g. velocity/pressure/contact_duration/...), as
    {"reward": scalar, "reward_terms": {name: scalar, ...}}.

    Only episodes that actually finish (done==1) are counted; any episode
    still in progress when `max_steps` is hit is dropped so it can't bias
    the average with a truncated, partial return.

    `max_steps` is a hard cap on env steps, so it -- not `n_episodes` -- is
    what actually decides how many episodes get averaged: at num_envs=1 and
    512-step episodes, the 2000 default finishes ~3 of them however many
    were asked for, and a 3-episode mean is noisy enough to hide a real
    trend in `eval_reward`. `train()` sizes this from
    `eval_episodes * episode_length` instead of relying on the default.
    """

    rng, reset_rng = jax.random.split(rng)
    state = env.reset(reset_rng)
    num_envs = state.done.shape[0]

    zero_terms = jax.tree_util.tree_map(jp.zeros_like, state.metrics["reward_terms"])

    ep_return = jp.zeros(num_envs, dtype=jp.float32)
    ep_reward_terms = zero_terms
    ep_len = jp.zeros(num_envs, dtype=jp.int32)
    return_sum = jp.zeros((), dtype=jp.float32)
    reward_terms_sum = jax.tree_util.tree_map(lambda _: jp.zeros((), dtype=jp.float32), zero_terms)
    length_sum = jp.zeros((), dtype=jp.int32)
    episode_count = jp.zeros((), dtype=jp.int32)
    step = jp.zeros((), dtype=jp.int32)
    recurrent = _is_recurrent(agent)
    # None for feed-forward agents -- an empty pytree in the loop carry.
    mem = init_carry(agent, num_envs)

    def cond_fn(carry):
        *_, episode_count, step, _mem = carry
        return jp.logical_and(episode_count < n_episodes, step < max_steps)

    def body_fn(carry):
        (state, rng, ep_return, ep_reward_terms, ep_len, return_sum, reward_terms_sum,
         length_sum, episode_count, step, mem) = carry

        rng, act_rng = jax.random.split(rng)
        if recurrent:
            mem = _reset_carry(mem, state.done)
            action, extra = agent.act(train_state, state.obs, act_rng, deterministic=True, carry=mem)
            mem = extra["carry"]
        else:
            action, _ = agent.act(train_state, state.obs, act_rng, deterministic=True)
        state = env.step(state, action)

        ep_return = ep_return + state.reward
        ep_reward_terms = jax.tree_util.tree_map(
            lambda acc, term: acc + term, ep_reward_terms, state.metrics["reward_terms"]
        )
        ep_len = ep_len + 1
        done = state.done > 0

        return_sum = return_sum + jp.sum(jp.where(done, ep_return, 0.0))
        reward_terms_sum = jax.tree_util.tree_map(
            lambda acc, ep_term: acc + jp.sum(jp.where(done, ep_term, 0.0)),
            reward_terms_sum, ep_reward_terms,
        )
        length_sum = length_sum + jp.sum(jp.where(done, ep_len, 0), dtype=jp.int32)
        episode_count = episode_count + jp.sum(done, dtype=jp.int32)
        ep_return = jp.where(done, 0.0, ep_return)
        ep_reward_terms = jax.tree_util.tree_map(lambda t: jp.where(done, 0.0, t), ep_reward_terms)
        ep_len = jp.where(done, 0, ep_len)

        return (state, rng, ep_return, ep_reward_terms, ep_len, return_sum, reward_terms_sum,
                length_sum, episode_count, step + 1, mem)

    (state, rng, ep_return, ep_reward_terms, ep_len, return_sum, reward_terms_sum,
     length_sum, episode_count, step, mem) = jax.lax.while_loop(
        cond_fn,
        body_fn,
        (state, rng, ep_return, ep_reward_terms, ep_len, return_sum, reward_terms_sum,
         length_sum, episode_count, step, mem),
    )

    denom = jp.maximum(episode_count, 1)
    mean_reward_terms = jax.tree_util.tree_map(lambda s: s / denom, reward_terms_sum)
    return {
        "reward": return_sum / denom,
        "reward_terms": mean_reward_terms,
        "episode_length": length_sum / denom,
    }

def train(
    env: MjxEnv,
    agent: Agent,
    rng: jax.Array,
    num_iterations: int,
    steps_per_iteration: int,
    eval_interval: int,
    eval_episodes: int,
    log_fn: Callable[[int, Dict[str, jax.Array]], None] = lambda i, m: None,
    init_train_state_overrides: Dict[str, Any] = None,
    eval_rng: jax.Array = None,
    eval_max_steps: int = None,
    checkpoint_fn: Callable[[int, Any, Dict[str, jax.Array]], None] = None,
    init_train_state: Any = None,
    start_iteration: int = 0,
    save_fn: Callable[[int, Any, jax.Array], None] = None,
    save_interval: int = None,
) -> Any:
    """Generic train loop: rollout -> update -> repeat. Swap `agent` to
    swap the entire learning algorithm; nothing else here changes.

    `init_train_state_overrides`, if given, is shallow-merged onto
    `agent.init()`'s train_state before the first rollout -- e.g. {"params":
    ...} / {"actor_params": ...} plus {"obs_norm": ...} to warm-start from a
    bc/train_bc.py checkpoint (see train.py's `--bc-checkpoint`). Kept
    agent-agnostic here (no "params" vs "actor_params" branching) since the
    caller already knows which key its agent uses.

    `eval_rng` is held *fixed* across every eval in the run (rather than
    threading the training rng through, which made consecutive evals differ
    by their sampled trajectories as much as by the policy): eval then
    varies only with the policy being evaluated. `eval_max_steps` likewise
    has to be big enough for `eval_episodes` episodes to actually finish --
    see `eval`'s `max_steps`, whose default silently truncates a
    16-episode request to whatever fits in 2000 steps.

    `checkpoint_fn`, if given, is called as `checkpoint_fn(it, train_state,
    eval_metrics)` right after every eval (so on the same cadence as
    `eval_interval`, not every iteration) -- e.g. to save a checkpoint only
    when `eval_metrics["reward"]` beats the best seen so far. Left as a
    caller-supplied hook (rather than baking in a save path/format here)
    since only the caller knows which key its agent's train_state stores
    params under and where checkpoints should go.

    Resuming: `init_train_state`, if given, is used as the starting
    train_state *as-is* (params, optimizer state, obs_norm, replay buffer...
    -- whatever the agent keeps), instead of `agent.init()` +
    `init_train_state_overrides`; `rng` should then be the training rng
    saved alongside it and `start_iteration` the next iteration to run, so
    the loop continues at `range(start_iteration, num_iterations)`. The env
    is reset fresh (and a recurrent agent's carry zeroed) on resume: env
    state isn't checkpointed, which just costs one episode boundary.

    `save_fn`, if given, is called as `save_fn(next_iteration, train_state,
    rng)` every `save_interval` iterations and once more when training ends
    (normally or via Ctrl-C), with exactly the values a later call
    `train(init_train_state=train_state, rng=rng,
    start_iteration=next_iteration)` needs to pick up where this one left
    off.
    """

    rng, init_rng, reset_rng = jax.random.split(rng, 3)
    if init_train_state is not None:
        train_state = init_train_state
    else:
        train_state = agent.init(init_rng)
        if init_train_state_overrides:
            train_state = {**train_state, **init_train_state_overrides}
    state = env.reset(reset_rng)
    # Recurrent agents' memory, carried alongside the env state across
    # iterations (episodes span rollouts); None for feed-forward agents.
    carry = init_carry(agent, state.done.shape[0])

    def _train_step(train_state, state, rng, carry):
        state, batch, rng, carry = rollout(
                    env, agent, train_state, state, rng, steps_per_iteration, carry
                )
        train_state, metrics = agent.update(train_state, batch)
        return train_state, state, rng, carry, metrics

    _train_step = jax.jit(_train_step)

    if eval_rng is None:
        rng, eval_rng = jax.random.split(rng)

    def _eval_fn(train_state, rng):
        if eval_max_steps is None:
            return eval(env, agent, train_state, rng, n_episodes=eval_episodes)
        return eval(
            env, agent, train_state, rng,
            n_episodes=eval_episodes, max_steps=eval_max_steps,
        )

    _eval = jax.jit(_eval_fn)

    # Iteration the loop would run next -- advanced right after each
    # _train_step, so (train_state, rng, next_it) always stay consistent for
    # save_fn even if Ctrl-C lands mid-eval/log.
    next_it = start_iteration
    last_saved_it = None

    def _save():
        nonlocal last_saved_it
        if save_fn is not None and last_saved_it != next_it:
            save_fn(next_it, train_state, rng)
            last_saved_it = next_it

    try:
        for it in tqdm(
            range(start_iteration, num_iterations),
            desc="Training", unit="iter",
            initial=start_iteration, total=num_iterations,
        ):
            train_state, state, rng, carry, metrics = _train_step(train_state, state, rng, carry)
            next_it = it + 1

            if it % eval_interval == 0:
                eval_metrics = _eval(train_state, eval_rng)
                metrics["eval_reward"] = eval_metrics["reward"]
                metrics["eval_episode_length"] = eval_metrics["episode_length"]
                for name, val in eval_metrics["reward_terms"].items():
                    metrics[f"eval_reward_terms/{name}"] = val
                if checkpoint_fn is not None:
                    checkpoint_fn(it, train_state, eval_metrics)

            log_fn(it, metrics)

            if save_interval and next_it % save_interval == 0:
                _save()
    except KeyboardInterrupt:
        print("\n[WARNING] Training interrupted by user.")

    _save()
    return train_state
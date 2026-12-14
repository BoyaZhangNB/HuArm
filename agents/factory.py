"""
factory.py

One place that maps a training config's `algo` + `agent.memory` onto an
Agent class, shared by train.py and inference.py so the two can't disagree.

    memory: framestack (default)  -- feed-forward policy; memory, if any, is
                                     ErhuEnv's `n_stack` action_history in
                                     the observation. PPOAgent / SACAgent.
    memory: gru                   -- recurrent policy with truncated BPTT.
                                     RecurrentPPOAgent (ppo only).
"""

from __future__ import annotations

from typing import Any, Tuple

from agents.ppo_agent import PPOAgent
from agents.recurrent_ppo_agent import RecurrentPPOAgent
from agents.sac_agent import SACAgent

MEMORY_TYPES = ("framestack", "gru")

# train_state key the policy params live under (what checkpoints hold).
PARAM_KEYS = {"ppo": "params", "sac": "actor_params"}


def build_agent(
    algo: str,
    obs_size: int,
    action_size: int,
    agent_cfg: dict | None = None,
    privileged_obs_size: int = 0,
    inference: bool = False,
) -> Tuple[Any, str]:
    """Build the agent for `algo` and `agent_cfg["memory"]`; returns
    `(agent, param_key)`. `agent_cfg` is the config's `agent:` section (not
    mutated). `inference=True` skips training-only allocations (SAC's replay
    buffer)."""
    kwargs = dict(agent_cfg or {})
    memory = kwargs.pop("memory", "framestack")
    if memory not in MEMORY_TYPES:
        raise ValueError(f"agent.memory must be one of {MEMORY_TYPES}, got {memory!r}")
    if algo not in PARAM_KEYS:
        raise ValueError(f"Unknown algo {algo!r} (expected one of {list(PARAM_KEYS)})")

    if memory == "gru":
        if algo != "ppo":
            raise ValueError(
                f"agent.memory: gru is only supported with algo: ppo (got {algo!r}); "
                "use memory: framestack for SAC."
            )
        agent = RecurrentPPOAgent(
            obs_size=obs_size, action_size=action_size,
            privileged_obs_size=privileged_obs_size, **kwargs,
        )
    elif algo == "ppo":
        agent = PPOAgent(obs_size=obs_size, action_size=action_size, **kwargs)
    else:
        if inference:
            # Inference never calls SACAgent.update(), so the (obs_size *
            # buffer_capacity)-sized replay buffer agent.init() would
            # otherwise allocate is pure waste here.
            kwargs["buffer_capacity"] = 1
        agent = SACAgent(obs_size=obs_size, action_size=action_size, **kwargs)
    return agent, PARAM_KEYS[algo]

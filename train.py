"""python3 -m train --config configs/train_sac_cpu.yaml --demo-dir

Resuming a run:
    python train.py --config configs/train_ppo_gru.yaml --resume checkpoints/ppo_gru

Besides the params-only checkpoint at `train.checkpoint_path` (what
inference.py loads), training keeps a full resume checkpoint next to it at
"<checkpoint_path>_resume/": the whole agent train_state (params, optimizer
state, obs-normalization stats, SAC's replay buffer...), the training rng,
the next iteration to run, the best eval reward so far and the logged
metrics. It's rewritten every `train.save_interval` iterations (default:
`eval_interval`) and when training ends, Ctrl-C included.

`--resume PATH` accepts either that "_resume" dir or the checkpoint_path it
belongs to, and continues from where it left off, up to `num_iterations`
total (raise it with `--num-iterations`). Given a params-only checkpoint
with no resume state (e.g. one saved before this existed), it instead
loads the params + "_obs_norm.npz" sidecar and starts a fresh optimizer at
iteration 0.
"""

import argparse
import json
import shutil
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import orbax.checkpoint as ocp
import yaml

from training_interface import train
from agents.obs_normalizer import RunningNorm
from agents.factory import build_agent
from demonstrations.demo_buffer import load_demo_transitions
from envs.erhu_env import ErhuEnv
from utils import MetricsLogger, print_jp_dict, make_env

DEFAULT_CONFIG_PATH = "configs/train.yaml"


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


RESUME_SUFFIX = "_resume"
RESUME_META = "resume.json"


def resume_dir_for(checkpoint_path: Path) -> Path:
    return checkpoint_path.with_name(checkpoint_path.name + RESUME_SUFFIX)


def find_resume_dir(path: Path) -> Path | None:
    """`path` itself if it's a full resume checkpoint, else
    "<path>_resume" if that one is, else None (params-only checkpoint)."""
    for cand in (path, resume_dir_for(path)):
        if (cand / RESUME_META).exists():
            return cand
    return None


def save_resume_checkpoint(resume_dir, checkpointer, next_iteration, train_state, rng, extra_meta):
    """Write everything `train()` needs to continue: the full train_state and
    rng (orbax, under resume_dir/state), then resume.json. The json goes last,
    once the state is fully on disk, so it never points at a partial save.
    Top-level zero-size arrays (SAC's empty `off_*` demo buffer when there
    are no demos) are left out -- orbax refuses to write them -- and
    load_resume_checkpoint rebuilds them from the template."""
    resume_dir.mkdir(parents=True, exist_ok=True)
    to_save = {
        k: v for k, v in train_state.items()
        if not (isinstance(v, jax.Array) and v.size == 0)
    }
    checkpointer.save(resume_dir / "state", {"train_state": to_save, "rng": rng}, force=True)
    checkpointer.wait_until_finished()
    meta = {"next_iteration": int(next_iteration), **extra_meta}
    tmp = resume_dir / (RESUME_META + ".tmp")
    tmp.write_text(json.dumps(meta, indent=2))
    tmp.replace(resume_dir / RESUME_META)


def load_resume_checkpoint(resume_dir, template_train_state, rng_template):
    """Restore what save_resume_checkpoint wrote, structured like
    `template_train_state` (a fresh agent.init(), so optax/RunningNorm types
    come back as-is). Top-level arrays whose size depends on data rather than
    on the config -- SAC's offline demo buffer `off_*` -- take their shape
    from the checkpoint instead of the template."""
    state_dir = resume_dir / "state"
    checkpointer = ocp.StandardCheckpointer()
    stored = checkpointer.metadata(state_dir).item_metadata
    stored = getattr(stored, "tree", stored)["train_state"]

    template = dict(template_train_state)
    # Arrays saved as empty were left out of the checkpoint; take them from
    # the template (zero-size, so there is no data to restore).
    empty = {
        k: v for k, v in template.items()
        if isinstance(v, jax.Array) and v.size == 0 and k not in stored
    }
    for k in empty:
        del template[k]
    for k, v in template.items():
        if isinstance(v, jax.Array) and k in stored and hasattr(stored[k], "shape"):
            if tuple(stored[k].shape) != v.shape:
                template[k] = jax.ShapeDtypeStruct(tuple(stored[k].shape), v.dtype)
    abstract = jax.tree_util.tree_map(
        lambda x: jax.ShapeDtypeStruct(jp.shape(x), jp.result_type(x)),
        {"train_state": template, "rng": rng_template},
    )
    restored = checkpointer.restore(state_dir, abstract)
    meta = json.loads((resume_dir / RESUME_META).read_text())
    return {**restored["train_state"], **empty}, restored["rng"], meta


def load_params_checkpoint(agent, param_key, path: Path, seed: int) -> dict:
    """train_state overrides for a params-only checkpoint (train.py's
    checkpoint_path or a bc/train_bc.py one): its params, plus its
    "_obs_norm.npz" sidecar if present."""
    dummy_state = agent.init(jax.random.PRNGKey(seed))
    restored_params = ocp.StandardCheckpointer().restore(path, dummy_state[param_key])
    overrides = {param_key: restored_params}

    obs_norm_path = path.with_name(path.name + "_obs_norm.npz")
    if obs_norm_path.exists():
        npz = np.load(obs_norm_path)
        overrides["obs_norm"] = RunningNorm(
            mean=jp.asarray(npz["mean"]), var=jp.asarray(npz["var"]), count=jp.asarray(npz["count"])
        )
    else:
        print(f"[WARNING] {obs_norm_path} not found; keeping untrained obs-normalization stats.")
    return overrides


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default=DEFAULT_CONFIG_PATH, help="Path to training YAML config."
    )
    parser.add_argument(
        "--bc-checkpoint", default=None,
        help="Path to a bc/train_bc.py checkpoint (e.g. bc/checkpoints/bc_sac_latest) to "
             "warm-start the policy from, instead of agent.init()'s random weights. Must "
             "have been trained with --algo matching this config's `algo` (param shapes are "
             "restored structurally against a freshly-init'd agent of that type).",
    )
    parser.add_argument(
        "--demo-dir", nargs="?", const="demonstrations", default=None,
        help="Load teleop.py demonstrations (demo_*.npz files under this directory, default "
             "'demonstrations' if flag given with no value) into SACAgent's offline dataset "
             "before training starts, instead of/alongside --bc-checkpoint's supervised "
             "warm start: this is RL *with* prior data rather than imitation -- every gradient "
             "step then mixes a minibatch from these demo (obs, action, reward, next_obs, done) "
             "transitions with one from the online replay buffer (RLPD symmetric sampling, see "
             "agents/sac_agent.py's `seed_buffer_overrides`). Only valid with `algo: sac`.",
    )
    parser.add_argument(
        "--resume", default=None,
        help="Continue training from a checkpoint: either a full resume checkpoint "
             "('<checkpoint_path>_resume', or the checkpoint_path it sits next to) -- restores "
             "params, optimizer state, obs-norm, rng, iteration, best eval reward and metrics "
             "history -- or a params-only checkpoint (params + obs-norm only, fresh optimizer, "
             "iteration 0). Pass the same --config (algo/agent sizes must match).",
    )
    parser.add_argument(
        "--num-iterations", type=int, default=None,
        help="Override train.num_iterations: the *total* iteration count, so with --resume "
             "it's how far to continue to, not how many more to run.",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.num_iterations is not None:
        cfg["train"]["num_iterations"] = args.num_iterations

    env_cfg = dict(cfg["env"])
    num_envs = env_cfg.pop("num_envs")
    episode_length = env_cfg.pop("episode_length")
    agent_cfg = cfg["agent"]
    train_cfg = cfg["train"]

    # 1. Build the env: task-specific model wrapped with reusable infra.
    #    Remaining env_cfg keys are forwarded as ErhuEnv kwargs.
    env = make_env(
        ErhuEnv, ep_len=episode_length, num_envs=num_envs, **env_cfg
    )

    # 2. Build any agent satisfying the Agent protocol -- fully decoupled
    #    from the env/model above. `algo` selects which one (PPO stays the
    #    default so existing configs are unaffected), and `agent.memory`
    #    (framestack | gru) whether the policy is feed-forward or recurrent
    #    -- see agents/factory.py.
    algo = cfg.get("algo", "ppo")
    agent, param_key = build_agent(
        algo, env.observation_size, env.action_size, agent_cfg,
        privileged_obs_size=env.privileged_obs_size,
    )
    recurrent = getattr(agent, "recurrent", False)

    # 2b. Optionally warm-start the policy from a bc/train_bc.py checkpoint
    # (imitation-learned from teleop.py demonstrations) instead of
    # agent.init()'s random weights -- see training_interface.train()'s
    # `init_train_state_overrides`.
    init_overrides = None
    if args.bc_checkpoint and recurrent:
        raise ValueError(
            "--bc-checkpoint holds a feed-forward bc/train_bc.py policy and can't warm-start "
            "the GRU policy (agent.memory: gru); drop the flag or use memory: framestack."
        )
    if args.bc_checkpoint and args.resume:
        raise ValueError("--bc-checkpoint and --resume both set the starting params; pass one.")
    if args.bc_checkpoint:
        bc_path = Path(args.bc_checkpoint).resolve()
        init_overrides = load_params_checkpoint(agent, param_key, bc_path, cfg["seed"])
        print(f"Warm-starting {algo} policy from BC checkpoint: {bc_path}")

    # 2a'. --resume: a full resume checkpoint restores the entire train_state
    # (handled after the demo step below, since it supersedes it); a
    # params-only one warm-starts exactly like --bc-checkpoint.
    resume_dir = None
    if args.resume:
        resume_path = Path(args.resume).resolve()
        resume_dir = find_resume_dir(resume_path)
        if resume_dir is None:
            print(
                f"[WARNING] {resume_path} has no resume state ({RESUME_META}); loading its "
                "params + obs-norm only -- optimizer state is fresh and training starts at "
                "iteration 0."
            )
            init_overrides = load_params_checkpoint(agent, param_key, resume_path, cfg["seed"])

    # 2c. Optionally load teleop.py demonstrations into SACAgent's offline
    # dataset, so off-policy training uses RLPD's symmetric sampling: every
    # gradient step mixes minibatches from these demos with minibatches from
    # the online replay buffer the (still randomly-initialized, unless
    # --bc-checkpoint above was also given) policy fills as it collects its
    # own rollouts -- see agents/sac_agent.py's `seed_buffer_overrides`
    # module-level docstring for why this is RL with prior data rather than
    # a second flavor of BC.
    if args.demo_dir and resume_dir is not None:
        print("[NOTE] --demo-dir ignored: the resumed train_state already holds its offline demo buffer.")
    elif args.demo_dir:
        if algo != "sac":
            raise ValueError(
                f"--demo-dir seeds SACAgent's offline dataset and doesn't apply to algo={algo!r} "
                "(no replay buffer to seed); drop --demo-dir or switch to `algo: sac`."
            )
        demo = load_demo_transitions(args.demo_dir)
        assert demo.obs.shape[-1] == env.observation_size, (
            f"demo obs dim {demo.obs.shape[-1]} != ErhuEnv.observation_size "
            f"{env.observation_size} -- demos under {args.demo_dir} were recorded against a "
            "different obs layout than the current ErhuEnv."
        )
        assert demo.action.shape[-1] == env.action_size, (
            f"demo action dim {demo.action.shape[-1]} != ErhuEnv.action_size {env.action_size}."
        )
        demo_overrides = agent.seed_buffer_overrides(
            demo.obs, demo.action, demo.reward, demo.next_obs, demo.done,
            obs_norm=(init_overrides or {}).get("obs_norm"),
        )
        init_overrides = {**(init_overrides or {}), **demo_overrides}
        print(
            f"Loaded {demo.obs.shape[0]} demo transitions from {args.demo_dir} into "
            "SAC's offline dataset"
        )

    # 3. Train. Swapping `agent` swaps the whole algorithm; swapping the
    #    env class swaps the whole task/robot. Neither affects the other.
    logger = MetricsLogger(live=False)
    # `agent.update()` carries the running observation-normalization
    # constants through its metrics dict every iteration (see
    # agents/obs_normalizer.py); stash the latest one here so it's still
    # available below however training ends (full run or Ctrl-C -- `train()`
    # catches KeyboardInterrupt internally and returns normally either way).
    last_metrics: dict = {}

    # Track the best eval reward seen so far and, whenever an eval beats it,
    # save the corresponding params to a dedicated "_best" checkpoint --
    # separate from the final-iteration checkpoint saved below, so a run
    # that overfits/collapses late still leaves behind its best policy.
    best_eval_reward = float("-inf")
    best_checkpointer = ocp.StandardCheckpointer()
    best_checkpoint_path = Path(train_cfg["checkpoint_path"]).resolve()
    best_checkpoint_path = best_checkpoint_path.with_name(best_checkpoint_path.name + "_best")

    # Full resume: train_state/rng/iteration/best-so-far/metrics from the
    # resume checkpoint. Otherwise start from agent.init() (+ overrides).
    train_rng = jax.random.PRNGKey(cfg["seed"])
    init_train_state = None
    start_iteration = 0
    if resume_dir is not None:
        template = agent.init(jax.random.PRNGKey(cfg["seed"]))
        init_train_state, train_rng, meta = load_resume_checkpoint(resume_dir, template, train_rng)
        start_iteration = int(meta["next_iteration"])
        best_eval_reward = float(meta.get("best_eval_reward", float("-inf")))
        if meta.get("algo", algo) != algo:
            raise ValueError(f"{resume_dir} was trained with algo={meta['algo']!r}, config says {algo!r}.")
        metrics_npz = resume_dir / "metrics.npz"
        if metrics_npz.exists():
            logger.load(metrics_npz, max_step=start_iteration)
        print(
            f"Resuming {algo} from {resume_dir} at iteration {start_iteration} "
            f"(best eval_reward so far {best_eval_reward:.4f}); training to "
            f"{train_cfg['num_iterations']}."
        )
        if start_iteration >= train_cfg["num_iterations"]:
            print("[WARNING] already at num_iterations; raise it with --num-iterations to train further.")

    resume_save_dir = resume_dir_for(Path(train_cfg["checkpoint_path"]).resolve())
    resume_checkpointer = ocp.StandardCheckpointer()

    def save_fn(next_iteration, train_state, rng):
        save_resume_checkpoint(
            resume_save_dir, resume_checkpointer, next_iteration, train_state, rng,
            {"best_eval_reward": best_eval_reward, "algo": algo, "config": Path(args.config).name},
        )
        logger.save(resume_save_dir / "metrics.npz", verbose=False)
        shutil.copy(Path(args.config).resolve(), resume_save_dir / Path(args.config).name)
        print(f"iter {next_iteration - 1:3d}  saved resume checkpoint -- {resume_save_dir}")

    def checkpoint_fn(it, train_state, eval_metrics):
        nonlocal best_eval_reward
        eval_reward = float(eval_metrics["reward"])
        if eval_reward > best_eval_reward:
            best_eval_reward = eval_reward
            best_checkpointer.save(best_checkpoint_path, train_state[param_key], force=True)
            print(f"iter {it:3d}  new best eval_reward={eval_reward:.4f} -- saved {best_checkpoint_path}")

    def log_fn(it, metrics):
        nonlocal last_metrics
        last_metrics = metrics
        logger.log(it, metrics)
        eval_reward = metrics.get("eval_reward", float("nan"))
        param_norm = float(metrics["param_norm"])
        params_isnan = bool(metrics["params_isnan"])
        print(
            f"iter {it:3d}  loss={float(metrics['loss']):.4f} eval_reward={float(eval_reward):.4f} "
            f"param_norm={param_norm:.4f} params_isnan={params_isnan}"
        )
        if "eval_reward" in metrics:
            print_jp_dict(metrics)

    train_state = train(
        env=env,
        agent=agent,
        rng=train_rng,
        num_iterations=train_cfg["num_iterations"],
        steps_per_iteration=train_cfg["steps_per_iteration"],
        eval_interval=train_cfg["eval_interval"],
        eval_episodes=train_cfg["eval_episodes"],
        log_fn=log_fn,
        init_train_state_overrides=init_overrides,
        # Hold the eval rng fixed across the whole run, so consecutive eval
        # points differ only by the policy -- and give eval enough steps for
        # the requested number of episodes to actually finish, instead of
        # `eval`'s 2000-step default silently averaging whatever fraction of
        # them fits (~3 at num_envs=1 and episode_length=512).
        eval_rng=jax.random.PRNGKey(cfg["seed"] + 1),
        eval_max_steps=train_cfg["eval_episodes"] * episode_length + episode_length,
        checkpoint_fn=checkpoint_fn,
        init_train_state=init_train_state,
        start_iteration=start_iteration,
        save_fn=save_fn,
        save_interval=train_cfg.get("save_interval", train_cfg["eval_interval"]),
    )
    best_checkpointer.wait_until_finished()
    logger.plot(train_cfg["metrics_path"])
    logger.close()
    params = train_state[param_key]

    # Save parameters
    print("Saving model parameters...")
    checkpointer = ocp.StandardCheckpointer()
    path = Path(train_cfg["checkpoint_path"]).resolve()
    checkpointer.save(path, params, force=True)
    checkpointer.wait_until_finished()

    # Copy the exact config used to train this checkpoint, and a copy of the
    # training plot, into the checkpoint folder itself -- so each checkpoint
    # is self-describing even after configs/metrics_path get edited/reused
    # for later runs.
    shutil.copy(Path(args.config).resolve(), path / Path(args.config).name)
    metrics_src = Path(train_cfg["metrics_path"]).resolve()
    if metrics_src.exists():
        shutil.copy(metrics_src, path / metrics_src.name)

    # Save the running observation-normalization constants training ended
    # with, so inference/eval can reproduce the exact same obs scaling the
    # policy was trained on. Prefer train_state (always current) over
    # last_metrics's copy, which is only as fresh as the last logged
    # iteration.
    obs_norm = train_state.get("obs_norm")
    if obs_norm is None and "obs_norm" in last_metrics:
        obs_norm = last_metrics["obs_norm"]
    if obs_norm is not None:
        mean = obs_norm.mean if hasattr(obs_norm, "mean") else obs_norm["mean"]
        var = obs_norm.var if hasattr(obs_norm, "var") else obs_norm["var"]
        count = obs_norm.count if hasattr(obs_norm, "count") else obs_norm["count"]
        obs_norm_path = path.with_name(path.name + "_obs_norm.npz")
        print(f"Saving observation-normalization constants to {obs_norm_path}...")
        np.savez(
            obs_norm_path,
            mean=np.asarray(mean),
            var=np.asarray(var),
            count=np.asarray(count),
        )


if __name__ == "__main__":
    main()

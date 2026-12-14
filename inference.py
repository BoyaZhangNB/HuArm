"""inference.py -- run a trained policy on ErhuEnv in the interactive MuJoCo
viewer.

Works with checkpoints from either training path, selected via --algo:

    train.py         RL checkpoints, e.g. checkpoints/model_latest (ppo),
                      checkpoints/sac_model_latest (sac)
    bc/train_bc.py    BC checkpoints, e.g. bc/checkpoints/bc_sac_latest

Both are saved with orbax's StandardCheckpointer holding the *same* policy
param pytree for a given algo (PPOAgent's `_PolicyNet` params for ppo,
SACAgent's `_ActorNet` params for sac -- see bc/train_bc.py's module
docstring and train.py's save step), plus a "<path>_obs_norm.npz" sidecar of
running observation-normalization stats. So loading either kind only takes
knowing which algo it was trained as; --checkpoint accepts either path.

train.py also copies the exact YAML config a run was trained with into the
checkpoint directory itself. When one is found there, it is loaded and used
to restore everything that run was built with: `algo` (so --algo can be
omitted), the `env:` section as ErhuEnv kwargs (xml_path, n_frames,
max_ctrl_delta, traj_*, reward_weights, dr_config, obs_noise, ...) and the
`agent:` section as agent kwargs (hidden_dim, ...). Only the inference-time
knobs are overridden on top: episode_time_limit (--episode-time-limit),
dr_pool_size, the SAC replay-buffer size, and xml_path if --xml is given.
BC checkpoints carry no such config, so they fall back to the defaults.

The bow target the policy chases is set by hand, live, from the operator's
phone -- the same streaming setup teleop.py uses for position, one JSON
object per UDP datagram:

    CommandPacket (UDP, unordered/lossy, one-shot datagrams):
        {"velocity": double, "pressure": double}

`velocity` is the desired signed lateral bow speed in m/s (sign = stroke
direction along the erhu's own left/right axis, see
`ErhuEnv._lateral_axis_local`); `pressure` is the desired bow-hair/A-string
contact force in N. During training both come from `envs.utils_traj`'s
scripted parabolic reference stroke, baked into two fixed slots of the
observation vector -- the policy only ever sees those two numbers, so
overwriting the slots with what the operator most recently sent (see
teleop.py's `patch_desired_velocity_pressure`, reused here) is enough to
hand the target over to a human, no retraining or env change involved.
Values are held between arrivals and clipped into the range the policy was
trained on (`--no-clip-command` to send raw values); until the first packet
arrives the policy is fed `--init-velocity`/`--init-pressure`.

This UDP-command path is the default (`--teleop`); with `--no-teleop` no
socket is opened at all and the policy instead chases the env's own scripted
desired_velocity/desired_pressure (already baked into state.obs by
`ErhuEnv._get_obs`), unmodified -- same target distribution as training.

Note the env's own `state.metrics` velocity_error/pressure_error stay
scored against its internal scripted trajectory, which the operator is not
following -- errors against the *commanded* target are logged separately
under "command/".

Audio: same live erhu synthesis as teleop.py (see synthesis.py) -- the
policy's bow-hair/string contact force, lateral bow speed and hair position
drive `ErhuSynth` straight off `state`, so the policy's stroke is heard as
well as watched. A read-only consumer of `state`; `--no-audio` (or missing
`dawdreamer`/`sounddevice`/an output device) just runs silently.

Usage:
    python inference.py                                              # ppo, checkpoints/model_latest
    python inference.py --algo sac                                   # sac, checkpoints/sac_model_latest
    python inference.py --algo sac --checkpoint bc/checkpoints/bc_sac_latest
    python inference.py --algo sac --checkpoint checkpoints/sac_model_latest --stochastic
    python inference.py --xml huarm/arm_rigid.xml                        # override ErhuEnv's model XML
    python inference.py --command-port 5007                           # where the phone streams commands
"""

from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path
from typing import Any

import mujoco
import mujoco.viewer
import jax
import jax.numpy as jp
import numpy as np
import orbax.checkpoint as ocp
import yaml
from mujoco import mjx

from agents.obs_normalizer import RunningNorm
from agents.factory import PARAM_KEYS, build_agent as _factory_build_agent
from envs.erhu_env import ErhuEnv
from training_interface import Agent
# The UDP receiver and the obs desired_velocity/desired_pressure patching
# helpers live in teleop.py, where they were written for the operator's
# phone stream and for BC demo logging; both apply verbatim here, so this
# reuses them rather than restating the packet plumbing and the (fragile,
# layout-derived) obs offset in a second place.
from teleop import (
    UDPReceiver,
    desired_velocity_obs_idx,
    make_synth,
    patch_desired_velocity_pressure,
)
from utils import MetricsLogger, print_jp_dict

# algo -> train_state param key: the same mapping train.py uses, from
# agents/factory.py.
DEFAULT_CHECKPOINTS = {
    "ppo": "checkpoints/model_latest",
    "sac": "checkpoints/sac_model_latest",
}


class CommandReceiver(UDPReceiver):
    """teleop.py's UDP receiver, reading CommandPackets instead of
    PositionPackets -- {"velocity": double, "pressure": double}, the desired
    bow velocity (m/s, signed) and pressure (N) streamed from the operator's
    phone. Both fields are required; a datagram missing either is dropped as
    malformed rather than silently half-applied."""

    @staticmethod
    def parse(pkt: dict) -> dict:
        velocity = float(pkt["velocity"])
        pressure = float(pkt["pressure"])
        if not (np.isfinite(velocity) and np.isfinite(pressure)):
            raise ValueError(f"non-finite command: velocity={velocity}, pressure={pressure}")
        return {"velocity": velocity, "pressure": pressure}


def clip_command(env: ErhuEnv, velocity: float, pressure: float) -> tuple[float, float]:
    """Clamp an operator command into the range the scripted reference
    stroke spanned during training (see ErhuEnv's traj_* args): |velocity|
    <= traj_v_limit, pressure in [0, traj_p_max]. Values outside it are
    off-distribution for the policy -- it never saw such a target, so its
    response is unconstrained rather than merely aggressive."""
    return (
        float(np.clip(velocity, -env.traj_v_limit, env.traj_v_limit)),
        float(np.clip(pressure, 0.0, env.traj_p_max)),
    )


def load_checkpoint_config(checkpoint_path: Path) -> dict | None:
    """Return the training YAML config train.py copied into `checkpoint_path`
    (see train.py's save step), or None if there isn't exactly one -- e.g.
    for bc/train_bc.py checkpoints, which don't save one."""
    configs = sorted(checkpoint_path.glob("*.yaml")) + sorted(checkpoint_path.glob("*.yml"))
    if len(configs) != 1:
        if configs:
            print(f"[WARNING] multiple configs in {checkpoint_path} ({[c.name for c in configs]}); "
                  "ignoring them and using default env/agent parameters.")
        else:
            print(f"[WARNING] no training config found in {checkpoint_path}; "
                  "using default env/agent parameters.")
        return None
    print(f"Restoring env/agent parameters from {configs[0]}")
    with open(configs[0]) as f:
        return yaml.safe_load(f)


def build_agent(algo: str, obs_size: int, action_size: int, agent_cfg: dict | None = None,
                privileged_obs_size: int = 0) -> Agent:
    """agents/factory.py's agent for `algo` + `agent_cfg["memory"]`, minus
    training-only state (SAC's replay buffer). `privileged_obs_size` only
    shapes a privileged critic's params, which have to match the checkpoint
    to restore even though inference never runs the critic."""
    agent, _ = _factory_build_agent(
        algo, obs_size, action_size, agent_cfg,
        privileged_obs_size=privileged_obs_size, inference=True,
    )
    return agent


def load_policy(agent: Agent, algo: str, checkpoint_path: Path, seed: int = 0) -> Any:
    """Restore `checkpoint_path` (a BC or RL StandardCheckpointer dir, see
    module docstring) into a freshly-initialized `agent`'s train_state,
    along with its "<path>_obs_norm.npz" sidecar if one was saved alongside
    it. Falls back to untrained (mean=0, var=1) obs-normalization stats,
    with a warning, if no sidecar is found.
    """
    param_key = PARAM_KEYS[algo]
    train_state = agent.init(jax.random.PRNGKey(seed))

    checkpointer = ocp.StandardCheckpointer()
    train_state[param_key] = checkpointer.restore(checkpoint_path, train_state[param_key])

    obs_norm_path = checkpoint_path.with_name(checkpoint_path.name + "_obs_norm.npz")
    if obs_norm_path.exists():
        npz = np.load(obs_norm_path)
        train_state["obs_norm"] = RunningNorm(
            mean=jp.asarray(npz["mean"]), var=jp.asarray(npz["var"]), count=jp.asarray(npz["count"])
        )
    else:
        print(f"[WARNING] {obs_norm_path} not found; using untrained obs-normalization stats.")

    return train_state


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--algo", choices=sorted(PARAM_KEYS), default=None,
        help="Policy architecture the checkpoint was trained with. Default: the `algo` in "
             "the checkpoint's saved training config, else ppo.",
    )
    parser.add_argument(
        "--checkpoint", default=None,
        help="Path to an orbax StandardCheckpointer directory -- a train.py RL "
             "checkpoint or a bc/train_bc.py BC checkpoint (see module docstring). "
             "Default: checkpoints/model_latest (ppo) or checkpoints/sac_model_latest "
             "(sac), matching train.py's default --config checkpoint_path.",
    )
    parser.add_argument(
        "--xml", default=None,
        help="Path to the MuJoCo model XML for ErhuEnv, overriding the checkpoint config's "
             "env.xml_path (default: the config's, else huarm/arm.xml).",
    )
    parser.add_argument(
        "--stochastic", action="store_true",
        help="Sample actions from the policy's distribution instead of its "
             "deterministic (tanh-mean) action.",
    )
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for env reset and action sampling.")
    parser.add_argument(
        "--episode-time-limit", type=float, default=1000.0,
        help="ErhuEnv episode_time_limit in seconds of sim time (default: 1000).",
    )
    parser.add_argument(
        "--log-interval", type=float, default=0.5,
        help="Seconds of sim time between printed/logged metric snapshots (default: 0.5).",
    )
    parser.add_argument(
        "--metrics-path", default="metrics.png",
        help="Where to save the reward-terms plot on exit (default: metrics.png). The raw "
             "logged values are saved alongside it with an .npz suffix.",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Print the raw action vector every step.",
    )
    parser.add_argument(
        "--teleop", action=argparse.BooleanOptionalAction, default=True,
        help="If set (default), chase the operator's phone-streamed CommandPackets over UDP "
             "(--command-host/--command-port), held between arrivals as before. If "
             "--no-teleop, ignore the command socket entirely and feed the policy the env's "
             "own scripted desired_velocity/desired_pressure (already baked into state.obs by "
             "ErhuEnv._get_obs) unmodified, same as during training.",
    )
    parser.add_argument("--command-host", default="0.0.0.0", help="Bind address for the command socket.")
    parser.add_argument(
        "--command-port", type=int, default=5007,
        help="UDP port the operator streams CommandPackets to (default: 5007; teleop.py's "
             "5005/5006 are left free so a teleop session can run alongside). Unused with "
             "--no-teleop.",
    )
    parser.add_argument(
        "--init-velocity", type=float, default=0.0,
        help="Desired bow velocity (m/s) fed to the policy until the first CommandPacket arrives.",
    )
    parser.add_argument(
        "--init-pressure", type=float, default=0.2,
        help="Desired bow pressure (N) fed to the policy until the first CommandPacket arrives.",
    )
    parser.add_argument(
        "--no-clip-command", dest="clip_command", action="store_false",
        help="Feed operator commands to the policy raw, instead of clipping them into the "
             "range the scripted reference stroke covered during training (see clip_command).",
    )
    parser.add_argument(
        "--no-audio", action="store_true",
        help="do not synthesize the bow stroke (see synthesis.py)",
    )
    parser.add_argument(
        "--audio-device", default=None,
        help="sounddevice output device name or index; default is the system default",
    )
    args = parser.parse_args()
    args.checkpoint = Path(args.checkpoint or DEFAULT_CHECKPOINTS[args.algo or "ppo"]).resolve()
    return args


def main() -> None:
    args = parse_args()
    print(f"Using MuJoCo Version: {mujoco.__version__}")

    # Rebuild the env and agent exactly as the checkpoint was trained (see
    # module docstring), overriding only inference-time knobs.
    cfg = load_checkpoint_config(args.checkpoint) or {}
    cfg_algo = cfg.get("algo", "ppo" if cfg else None)
    if args.algo is None:
        args.algo = cfg_algo or "ppo"
    elif cfg_algo is not None and args.algo != cfg_algo:
        raise ValueError(f"--algo {args.algo} but {args.checkpoint} was trained with algo={cfg_algo}")

    env_kwargs = dict(cfg.get("env") or {})
    # Training-loop wrapper settings (see train.py / utils.make_env), not ErhuEnv kwargs.
    env_kwargs.pop("num_envs", None)
    env_kwargs.pop("episode_length", None)
    if args.xml is not None:
        env_kwargs["xml_path"] = args.xml
    env_kwargs["episode_time_limit"] = args.episode_time_limit
    env_kwargs["dr_pool_size"] = 32
    env = ErhuEnv(**env_kwargs)
    agent = build_agent(args.algo, env.observation_size, env.action_size, cfg.get("agent"),
                        privileged_obs_size=env.privileged_obs_size)
    # A recurrent (agent.memory: gru) policy's hidden state, carried step to
    # step and zeroed on every reset; None for feed-forward policies.
    recurrent = getattr(agent, "recurrent", False)
    carry = agent.init_carry(1)[0] if recurrent else None

    print(f"Loading {args.algo} checkpoint from {args.checkpoint}...")
    train_state = load_policy(agent, args.algo, args.checkpoint, seed=args.seed)

    rng = jax.random.PRNGKey(args.seed)
    rng, reset_rng = jax.random.split(rng)
    state = env.reset(reset_rng)
    model = env.mj_model
    data = mjx.get_data(model, state.pipeline_state)
    # Where the hair sits along its own length (-1 frog, +1 tip) -- the synth's
    # bow_x, not in state.metrics -- see teleop.py.
    _bow_x = jax.jit(env._bow_stroke_position)

    metrics_logger = MetricsLogger(live=True)
    deterministic = not args.stochastic
    synth = make_synth(not args.no_audio, args.audio_device)

    # Operator-commanded bow target, held between packet arrivals -- see the
    # module docstring. Seeded from the --init-* args so the policy has a
    # well-defined target before the phone has sent anything.
    desired_vp_idx = desired_velocity_obs_idx(env)
    command_velocity, command_pressure = args.init_velocity, args.init_pressure
    if args.clip_command:
        command_velocity, command_pressure = clip_command(env, command_velocity, command_pressure)
    command_receiver = None
    if args.teleop:
        command_receiver = CommandReceiver(args.command_host, args.command_port, label="command")
        command_receiver.start()
        print(f"Listening for UDP command packets on {args.command_host}:{args.command_port} "
              f"(velocity, pressure); holding "
              f"v={command_velocity:.4f} m/s, p={command_pressure:.3f} N until the first arrives.")
    else:
        print("--no-teleop: feeding the policy the env's own scripted "
              "desired_velocity/desired_pressure instead of an operator command.")

    _step = jax.jit(env.step)
    # Warm up the jit before the viewer opens so the first real step doesn't
    # stall the real-time tracking below.
    state = _step(state, jp.zeros(env.action_size))
    mjx.get_data_into(data, model, state.pipeline_state)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.sync()
        print(f"Running {args.algo} policy ({'deterministic' if deterministic else 'stochastic'}). "
              "Press ESC in viewer to exit.")
        start = time.time()
        next_log = 0.0

        begin = input("Press Enter to start the simulation and begin logging metrics...")

        # Lets the operator force a reset at any time by pressing Enter at the
        # terminal, without blocking the sim loop on stdin -- a background
        # thread just sets a flag the loop polls each iteration.
        manual_reset_requested = threading.Event()

        def _listen_for_reset() -> None:
            while True:
                try:
                    input()
                except EOFError:
                    break
                manual_reset_requested.set()

        threading.Thread(target=_listen_for_reset, daemon=True).start()
        print("Press Enter at any time to reset the simulation.")

        def do_reset() -> None:
            nonlocal state, rng, start, next_log, metrics_logger, carry
            rng, reset_rng = jax.random.split(rng)
            state = env.reset(reset_rng)
            if recurrent:
                carry = agent.init_carry(1)[0]
            mjx.get_data_into(data, model, state.pipeline_state)
            viewer.sync()
            start = time.time()
            next_log = 0.0
            # Fresh logger per episode so the plot/live window doesn't overlay
            # this episode's metrics on top of the previous one's.
            metrics_logger.close()
            metrics_logger = MetricsLogger(live=True)

        try:
            while viewer.is_running():
                if manual_reset_requested.is_set():
                    manual_reset_requested.clear()
                    synth.update(0.0, 0.0, 0.0)
                    print("\nManual reset requested")
                    do_reset()
                    continue

                elapsed_real = time.time() - start
                print(f"Sim time {data.time:.3f}, elapsed real time {elapsed_real:.3f}, "
                      f"cmd v={command_velocity:+.4f} m/s p={command_pressure:.3f} N", end="\r")

                if data.time >= elapsed_real:
                    time.sleep(0.01)
                    continue

                if args.teleop:
                    # Zero-order hold on the operator's stream: only the newest
                    # datagram is ever acted on, and the last one stays in force
                    # until another lands (or forever, if the phone goes quiet).
                    cmd = command_receiver.get_latest()
                    if cmd is not None:
                        command_velocity, command_pressure = cmd["velocity"], cmd["pressure"]
                        if args.clip_command:
                            command_velocity, command_pressure = clip_command(
                                env, command_velocity, command_pressure
                            )

                    # Swap the env's scripted desired velocity/pressure for the
                    # operator's, so the policy chases the hand-set target.
                    obs = patch_desired_velocity_pressure(
                        state.obs, desired_vp_idx, command_velocity, command_pressure
                    )
                else:
                    # No operator: feed the policy state.obs unmodified, so it
                    # chases the env's own scripted desired_velocity/desired_pressure
                    # (already baked in by ErhuEnv._get_obs) exactly as in training.
                    # Pull the same two slots back out purely for the "cmd" print
                    # and the command/* metrics logged below.
                    obs = state.obs
                    command_velocity = float(obs[desired_vp_idx])
                    command_pressure = float(obs[desired_vp_idx + 1])
                rng, act_rng = jax.random.split(rng)
                if recurrent:
                    action, extra = agent.act(train_state, obs, act_rng,
                                              deterministic=deterministic, carry=carry)
                    carry = extra["carry"]
                else:
                    action, _ = agent.act(train_state, obs, act_rng, deterministic=deterministic)
                if args.verbose:
                    print(f"Action: {action}")

                state = _step(state, action)
                # Play this step's bow stroke -- read-only, same filtered
                # force/velocity the metrics below log (see synthesis.py).
                synth.update_from_state(state, bow_x=float(_bow_x(state.pipeline_state)))
                if state.done:
                    synth.update(0.0, 0.0, 0.0)
                    print("\nEpisode terminated; resetting in 5s...")
                    time.sleep(5.0)
                    do_reset()
                    continue
                mjx.get_data_into(data, model, state.pipeline_state)
                viewer.sync()

                if data.time >= next_log:
                    next_log = data.time + args.log_interval
                    # state.metrics' own velocity_error/pressure_error are
                    # scored against the env's scripted reference stroke,
                    # which the operator is not following -- log the errors
                    # against what was actually commanded alongside them.
                    metrics = dict(state.metrics)
                    metrics["command"] = {
                        "desired_velocity": jp.asarray(command_velocity),
                        "desired_pressure": jp.asarray(command_pressure),
                        "velocity_error": state.metrics["bow_vel_ema"] - command_velocity,
                        "pressure_error": state.metrics["bow_a_force_ema"] - command_pressure,
                    }
                    # print_jp_dict(metrics)
                    metrics_logger.log(data.time, metrics)

        except KeyboardInterrupt:
            print("\nKeyboard interrupt received. Exiting.")
        finally:
            if command_receiver is not None:
                command_receiver.stop()
            synth.stop()

        metrics_logger.plot(args.metrics_path)
        metrics_logger.save(Path(args.metrics_path).with_suffix(".npz"))
        metrics_logger.close()


if __name__ == "__main__":
    main()

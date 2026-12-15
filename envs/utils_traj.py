"""utils_traj.py

Synthetic reference bow-stroke generator used by
`erhu_env.desired_velocity_and_pressure` as a scripted stand-in for a real
motion-capture + pressure-sensor reference (see the TODO note near the top
of erhu_env.py -- this is exactly the kind of placeholder meant to be
swapped out at inference time).

The velocity/pressure targets are functions of the bow's own normalized
lateral position `x`, not of time: `x` in [-1, 1] is the bow's position
along its own length (see `ErhuEnv._lateral_axis_local` / `_bow_geometry`),
0 at the centre, -1/+1 at the frog/tip ends.

Each "segment" (one stroke) runs the bow from its current position x0 to a
freshly sampled target in [-0.85, 0.85] (`_TARGET_RANGE`), at least
`_MIN_STROKE` away. Along it, speed and pressure each follow a parabola in
the stroke's progress s = (x - x0) / (target - x0), s in [0, 1], through
three sampled values -- start, middle and end:

    y(s) = (1 - s) y0 + s yt + 4 (ym - (y0 + yt) / 2) s (1 - s)

so y(0) = y0, y(1/2) = ym, y(1) = yt. Speed is unsigned in the profile and
takes the stroke's direction when queried.

The end values are nonzero: a bow change keeps the hair on the string and
the bow moving (see `_END_SPEED_FRAC` / `_END_PRESSURE`). A segment's end
values become the next segment's start values, so pressure is continuous
across a bow change and speed keeps its magnitude (flipping sign if the
stroke reverses).

Everything here operates on a single (unbatched) env -- like the rest of
`erhu_env.py`, batching is handled by an outer `vmap` in the training loop.
State is a handful of jax arrays carried as flat `"traj_*"` keys inside
`State.info` (see `init_traj_info` / `maybe_resample`) so it passes through
jit/vmap/scan for free.

Position is *not* carried in `info`: the bow's current normalized position
`x` is supplied by the caller on every `query_traj`/`maybe_resample` call
-- in `erhu_env.py` this is the real, measured bow position (see
`ErhuEnv._bow_stroke_position`), not anything integrated here. `info` only
carries the current segment (`traj_x0`, `traj_target`, and the
(start, middle, end) values `traj_v` and `traj_p`) plus the RNG key used
to resample the next one.
"""

from typing import Dict, Tuple

import jax
import jax.numpy as jp


# Bow-hair travel per unit of normalized position: a normalized step of
# `dx` corresponds to `dx * BOW_HALF_LENGTH` metres of real lateral travel.
BOW_HALF_LENGTH = 0.20

# Minimum guaranteed "creep" speed toward the segment target, m/s -- see
# `query_traj`.
_MIN_CREEP_VEL = 0.02

# Segment targets are drawn from [-_TARGET_RANGE, _TARGET_RANGE] rather than
# the full [-1, 1], keeping strokes clear of the very frog/tip ends.
_TARGET_RANGE = 0.85

# Shortest stroke, in normalized position (0.2 = 4 cm of hair): a target
# drawn closer than this to x0 is pushed out to it, so no segment is
# shorter than a few env steps and none ends inside `maybe_resample`'s
# arrival margin as soon as it starts.
_MIN_STROKE = 0.2

# Reference values at a segment's two ends (the bow change), sampled per
# segment end. An erhu bow never leaves the string -- its hair is threaded
# between the strings -- so the change keeps light pressure on and turns
# around quickly rather than stopping dead. Speed is a fraction of
# `v_limit` (0.0225-0.0525 m/s at 0.15); pressure is in N, clipped to
# `p_max`. Both sit inside the playable window at those speeds (above the
# synth's 12 N/(m/s) * |v| hiss limit, below the 2 N breakdown floor).
_END_SPEED_FRAC = (0.15, 0.35)
_END_PRESSURE = (0.7, 1.5)

# Speed at the middle of a stroke, as a fraction of `v_limit`. Above the
# end speeds, so a stroke speeds up and slows down again.
_MID_SPEED_FRAC = (0.5, 1.0)


# ---------------------------------------------------------------------------
# Profile helpers.
# ---------------------------------------------------------------------------

def _progress(x0: jax.Array, target: jax.Array, x: jax.Array) -> jax.Array:
    """Stroke progress s in [0, 1]: 0 at x0, 1 at the target. Clipped, so a
    bow behind its start reads the start values and one past its target
    reads the end values -- the profile is never extrapolated."""
    length = target - x0
    length = jp.where(jp.abs(length) < 1e-6, 1e-6, length)
    return jp.clip((x - x0) / length, 0.0, 1.0)


def _parabola(pts: jax.Array, s: jax.Array) -> jax.Array:
    """The parabola through (0, pts[0]), (1/2, pts[1]), (1, pts[2])."""
    y0, ym, yt = pts[0], pts[1], pts[2]
    return (1.0 - s) * y0 + s * yt + 4.0 * (ym - 0.5 * (y0 + yt)) * s * (1.0 - s)


def _direction(x0: jax.Array, target: jax.Array) -> jax.Array:
    d = jp.sign(target - x0)
    return jp.where(d == 0.0, 1.0, d)


def _overshot(x0: jax.Array, target: jax.Array, x: jax.Array) -> jax.Array:
    """True once `x` has travelled past `target` in the segment's direction
    of travel (`x0 -> target`) -- including the case where a single step's
    motion jumps clean across the `margin` band `maybe_resample` uses to
    detect arrival, without ever landing inside it."""
    return _direction(x0, target) * (x - target) > 0.0


# ---------------------------------------------------------------------------
# Segment sampling / trajectory state.
# ---------------------------------------------------------------------------

def sample_end_values(rng: jax.Array, v_limit: float, p_max: float) -> Tuple[jax.Array, jax.Array]:
    """(speed, pressure) for one segment end -- see `_END_SPEED_FRAC` /
    `_END_PRESSURE`."""
    k_v, k_p = jax.random.split(rng)
    v = v_limit * jax.random.uniform(k_v, (), minval=_END_SPEED_FRAC[0], maxval=_END_SPEED_FRAC[1])
    p = jp.minimum(jax.random.uniform(k_p, (), minval=_END_PRESSURE[0], maxval=_END_PRESSURE[1]), p_max)
    return v, p


def sample_segment(
    rng: jax.Array,
    x0: jax.Array,
    v_limit: float,
    p_min: float,
    p_max: float,
    v_start: jax.Array,
    p_start: jax.Array,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Samples one new stroke starting at position `x0`, with speed
    `v_start` (unsigned, m/s) and pressure `p_start` (N) there -- the
    previous segment's end values.

    Returns `(target, v_pts, p_pts)`: the target position, and the
    (start, middle, end) speed (unsigned, m/s) and pressure (N) values the
    parabolas pass through (see the module docstring). The middle speed is
    drawn from `_MID_SPEED_FRAC` of `v_limit`, the middle pressure from
    [p_min, p_max], the end values from `sample_end_values`.
    """
    k_target, k_vm, k_pm, k_end = jax.random.split(rng, 4)

    target = jax.random.uniform(k_target, (), minval=-_TARGET_RANGE, maxval=_TARGET_RANGE)
    # Too short: push the target out to _MIN_STROKE, towards the side with
    # room (x0 <= 0 has room above it, x0 > 0 below it).
    too_short = jp.abs(target - x0) < _MIN_STROKE
    target = jp.where(too_short, jp.where(x0 > 0.0, x0 - _MIN_STROKE, x0 + _MIN_STROKE), target)

    v_mid = v_limit * jax.random.uniform(k_vm, (), minval=_MID_SPEED_FRAC[0], maxval=_MID_SPEED_FRAC[1])
    p_mid = jax.random.uniform(k_pm, (), minval=p_min, maxval=p_max)
    v_end, p_end = sample_end_values(k_end, v_limit, p_max)

    v_pts = jp.stack([jp.asarray(v_start, dtype=v_mid.dtype), v_mid, v_end])
    p_pts = jp.stack([jp.asarray(p_start, dtype=p_mid.dtype), p_mid, p_end])
    return target, v_pts, p_pts


def init_traj_info(
    rng: jax.Array,
    x0: jax.Array,
    v_limit: float,
    p_min: float,
    p_max: float,
) -> Dict[str, jax.Array]:
    """Builds the initial `"traj_*"` fields to seed into `State.info` at
    `reset()`. `x0` should be the *real* measured bow position (e.g.
    `ErhuEnv._bow_stroke_position(data)` right after the episode's domain
    randomization is applied) so the first segment starts where the bow
    actually is. Its start values are drawn like any segment end's."""
    key, subkey, start_key = jax.random.split(rng, 3)
    x0 = jp.asarray(x0)
    v_start, p_start = sample_end_values(start_key, v_limit, p_max)
    target, v_pts, p_pts = sample_segment(subkey, x0, v_limit, p_min, p_max, v_start, p_start)
    return {
        "traj_key": key,
        "traj_x0": x0,
        "traj_target": target,
        "traj_v": v_pts,
        "traj_p": p_pts,
    }


def query_traj(
    info: Dict[str, jax.Array], x: jax.Array, v_limit: float, p_min: float, p_max: float
) -> Tuple[jax.Array, jax.Array]:
    """Evaluates the current segment's velocity (signed, m/s) and pressure
    (N) at the given normalized bow position `x` (the real, measured
    position -- see the module docstring).

    Speed is floored at `_MIN_CREEP_VEL` in the stroke's direction, so the
    reference never asks the bow to stop short of its target (which would
    leave the segment never resampling). Velocity is clipped to
    +-v_limit, pressure to [0, p_max]; a parabola through three in-range
    values can still overshoot them slightly between the points.
    """
    x = jp.clip(x, -1.0, 1.0)
    x0, target = info["traj_x0"], info["traj_target"]
    s = _progress(x0, target, x)
    direction = _direction(x0, target)
    velocity = direction * jp.maximum(_parabola(info["traj_v"], s), _MIN_CREEP_VEL)
    pressure = _parabola(info["traj_p"], s)
    velocity = jp.clip(velocity, -v_limit, v_limit)
    pressure = jp.clip(pressure, 0.0, p_max)
    return velocity, pressure


def segment_reached(info: Dict[str, jax.Array], x: jax.Array, margin: float = 0.02) -> jax.Array:
    """True once the real bow position `x` is within `margin` of the current
    segment's target, or has overshot it (see `_overshot`) -- the arrival
    test that triggers `maybe_resample`, and that `ErhuEnv` rewards."""
    return (jp.abs(x - info["traj_target"]) < margin) | _overshot(
        info["traj_x0"], info["traj_target"], x
    )


def maybe_resample(
    info: Dict[str, jax.Array],
    x: jax.Array,
    v_limit: float,
    p_min: float,
    p_max: float,
    margin: float = 0.02,
) -> Dict[str, jax.Array]:
    """Once the real bow position `x` comes within `margin` of the current
    segment's target (or has overshot it outright, see `_overshot`),
    resamples a fresh segment starting there, from the old segment's end
    values.

    Call once per env step, after `query_traj` has been used for that
    step's reward/obs, so the resampled state is ready for the next step
    (mirrors how `ErhuEnv.step` updates `info["prev_bow_mid"]`).
    """
    reached = segment_reached(info, x, margin)

    # Always draw a candidate next segment (a handful of uniform samples)
    # and select it only where `reached` -- branch-free and jit/vmap-safe.
    key, subkey = jax.random.split(info["traj_key"])
    cand_target, cand_v, cand_p = sample_segment(
        subkey, x, v_limit, p_min, p_max, info["traj_v"][2], info["traj_p"][2]
    )

    out = dict(info)
    out["traj_x0"] = jp.where(reached, x, info["traj_x0"])
    out["traj_target"] = jp.where(reached, cand_target, info["traj_target"])
    out["traj_v"] = jp.where(reached, cand_v, info["traj_v"])
    out["traj_p"] = jp.where(reached, cand_p, info["traj_p"])
    out["traj_key"] = jp.where(reached, key, info["traj_key"])
    return out


# ---------------------------------------------------------------------------
# `python -m envs.utils_traj`: plot a sample reference -- a chain of
# strokes, with an ideal bow that follows the reference velocity exactly.
#   --save PATH   write the figure to PATH instead of opening a window
#   --seed N      rng seed (default: random)
#   --time S      seconds to simulate (default 12)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    import numpy as np
    import matplotlib

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--save", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--time", type=float, default=12.0)
    # ErhuEnv's defaults.
    ap.add_argument("--v-limit", type=float, default=0.15)
    ap.add_argument("--p-min", type=float, default=0.1)
    ap.add_argument("--p-max", type=float, default=3.0)
    ap.add_argument("--margin", type=float, default=0.02)
    args = ap.parse_args()
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # The playable window the env and the synth assume (ErhuEnv's
    # audio_force_floor / audio_force_per_speed, synthesis.BowMapping's
    # min_force_per_speed) -- drawn for reference only.
    F_FLOOR, K_BREAK, K_HISS = 2.0, 25.0, 12.0

    seed = args.seed if args.seed is not None else int(np.random.SeedSequence().entropy % (2**31 - 1))
    dt = 0.04  # the env's control step (25 Hz)
    lim = (args.v_limit, args.p_min, args.p_max)
    query = jax.jit(lambda info, x: query_traj(info, x, *lim))
    resample = jax.jit(lambda info, x: maybe_resample(info, x, *lim, margin=args.margin))

    x = 0.0
    info = init_traj_info(jax.random.PRNGKey(seed), x, *lim)
    ts, xs, vs, ps, changes = [], [], [], [], []
    for i in range(int(args.time / dt)):
        v, p = query(info, x)
        ts.append(i * dt); xs.append(x); vs.append(float(v)); ps.append(float(p))
        x = float(np.clip(x + float(v) * dt / BOW_HALF_LENGTH, -1.0, 1.0))
        new = resample(info, x)
        if float(new["traj_x0"]) != float(info["traj_x0"]) or float(new["traj_target"]) != float(info["traj_target"]):
            changes.append((i + 1) * dt)
        info = new
    ts, xs, vs, ps = map(np.asarray, (ts, xs, vs, ps))

    fig, (ax_x, ax_v, ax_p) = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for ax in (ax_x, ax_v, ax_p):
        for c in changes:
            ax.axvline(c, color="gray", lw=0.8, ls=":")
        ax.grid(alpha=0.25)
    ax_x.plot(ts, xs, color="tab:green", lw=2)
    ax_x.set_ylabel("bow position x\n(-1 frog, +1 tip)")
    ax_x.set_ylim(-1.05, 1.05)
    ax_x.set_title(f"Reference bow strokes (seed {seed}); dotted lines = new segment")
    ax_v.plot(ts, vs, color="tab:blue", lw=2)
    ax_v.axhline(0.0, color="gray", lw=0.5)
    ax_v.set_ylim(-args.v_limit * 1.15, args.v_limit * 1.15)
    ax_v.set_ylabel("velocity (m/s)")
    speed = np.abs(vs)
    ax_p.fill_between(ts, K_HISS * speed, np.maximum(F_FLOOR, K_BREAK * speed),
                      color="tab:green", alpha=0.12, label="playable window")
    ax_p.plot(ts, ps, color="tab:orange", lw=2, label="reference pressure")
    ax_p.set_ylim(0.0, args.p_max * 1.15)
    ax_p.set_ylabel("pressure (N)")
    ax_p.set_xlabel("time (s), ideal bow following the reference velocity")
    ax_p.legend(loc="upper right", fontsize=8)
    fig.tight_layout()

    if args.save:
        fig.savefig(args.save, dpi=120)
        print(f"wrote {args.save} (seed {seed})")
    else:
        plt.show()

"""Checks envs/utils_bam.py (MJX BAM servo model) against bam itself.

1. friction: utils_bam.compute_frictions vs bam.model.Model.compute_frictions
   on random torques/velocities.
2. trajectory: huarm/arm_v2.xml driven by a 25 Hz staircase of servo goals,
   stepped by utils_bam.bam_pipeline_step (MJX) and by
   bam.mujoco.MujocoController (CPU, huarm/bam_servo.py). bam 1.0.1 has no
   command delay, so the MJX delay is set to ~0 for this comparison.

    python test_bam.py
"""
import os
import sys

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "huarm"))
from bam_servo import ARM_ACTUATORS, PARAMS, load_bam_arm, load_sts3215_12v  # noqa: E402
from envs import utils_bam  # noqa: E402

XML = os.path.join(ROOT, "huarm", "arm_v2.xml")
N_FRAMES = 20          # 25 Hz env step at the 2 ms timestep, as in ErhuEnv
DURATION = 3.0         # s


def test_friction():
    p = utils_bam.load_bam_params(PARAMS)
    ref = load_sts3215_12v()
    rng = np.random.default_rng(0)
    n = 20000
    motor = rng.uniform(-3, 3, n)
    ext = rng.uniform(-3, 3, n)
    dq = rng.choice([0.0, 1.0], n) * rng.normal(0, 0.3, n)
    expected, _ = ref.compute_frictions(motor, ext, dq)
    # float32, as in training
    got = np.asarray(utils_bam.compute_frictions(
        p, jnp.asarray(motor), jnp.asarray(ext), jnp.asarray(dq)), dtype=float)
    err = np.max(np.abs(got - expected))
    print(f"friction: max |mjx - bam| = {err:.2e} N*m over {n} samples "
          f"(budget range {expected.min():.3f}..{expected.max():.3f} N*m)")
    assert err < 1e-5, err


def goals(q0, n_steps):
    """25 Hz staircase: each servo sweeps a sine in 0.05 rad-ish steps, plus a
    0.3 rad jump on joint1 at 1 s, then a hold from 2 s."""
    t = np.arange(n_steps) * N_FRAMES * 0.002
    amp = np.array([0.4, 0.3, 0.3, 0.5, 0.6])
    g = q0 + amp * np.sin(2 * np.pi * 0.5 * t)[:, None] * (t < 2.0)[:, None]
    g[(t >= 1.0) & (t < 2.0), 0] += 0.3
    return g


def test_trajectory():
    n_steps = int(round(DURATION / (N_FRAMES * 0.002)))

    # CPU reference: bam.mujoco.MujocoController on torque motors.
    m, d, ctrl = load_bam_arm(XML)
    qadr = [m.jnt_qposadr[m.actuator(n).trnid[0]] for n in ARM_ACTUATORS]
    q0 = d.qpos[qadr].copy()
    G = goals(q0, n_steps)
    cpu = np.zeros((n_steps, len(ARM_ACTUATORS)))
    for k in range(n_steps):
        for _ in range(N_FRAMES):
            for n, q in zip(ARM_ACTUATORS, G[k]):
                ctrl.set_q_target(n, q)
            ctrl.update()
            mujoco.mj_step(m, d)
        cpu[k] = d.qpos[qadr]

    # MJX: the XML's position servos + utils_bam on top.
    mj = mujoco.MjModel.from_xml_path(XML)
    idx = utils_bam.bam_indices(mj)
    p = utils_bam.load_bam_params(PARAMS)
    mx = mjx.put_model(mj)
    mx = mx.replace(actuator_dynprm=mx.actuator_dynprm.at[idx.aids, 0].set(1e-9))
    data = mjx.make_data(mx)
    aids = np.asarray(idx.aids)
    qadr_mjx = mj.jnt_qposadr[mj.actuator_trnid[aids, 0]]
    q0_mjx = np.asarray(data.qpos)[qadr_mjx]
    data = data.replace(ctrl=data.ctrl.at[idx.aids].set(q0_mjx),
                        act=data.act.at[idx.actadr].set(q0_mjx))
    data = mjx.forward(mx, data)

    @jax.jit
    def step(data, goal):
        ctrl_ = data.ctrl.at[idx.aids].set(goal)
        return utils_bam.bam_pipeline_step(mx, data, ctrl_, N_FRAMES, idx, p)

    mjx_q = np.zeros_like(cpu)
    for k in range(n_steps):
        data = step(data, jnp.asarray(G[k], dtype=jnp.float32))
        mjx_q[k] = np.asarray(data.qpos)[qadr_mjx]

    assert np.allclose(q0, q0_mjx, atol=1e-6)
    assert np.isfinite(mjx_q).all()
    diff = np.abs(mjx_q - cpu) * 1e3
    track_cpu = np.abs(cpu - G) * 1e3
    print("trajectory, per servo", ARM_ACTUATORS)
    print("  max |mjx - cpu bam| (mrad): ", np.round(diff.max(0), 2))
    print("  rms |mjx - cpu bam| (mrad): ", np.round(np.sqrt((diff ** 2).mean(0)), 2))
    print("  cpu bam max tracking error (mrad, for scale):", np.round(track_cpu.max(0), 1))
    print("  final hold error, mjx / cpu (mrad):",
          np.round((mjx_q[-1] - G[-1]) * 1e3, 2), "/", np.round((cpu[-1] - G[-1]) * 1e3, 2))
    assert diff.max() < 20.0, diff.max()


if __name__ == "__main__":
    test_friction()
    test_trajectory()
    print("ok")

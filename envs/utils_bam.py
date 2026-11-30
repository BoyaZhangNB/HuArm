"""
utils_bam.py

MJX (JAX) implementation of the BAM actuator model (github.com/Rhoban/bam) of
the arm's Feetech STS3215 12 V servos -- the full m6 model that
`huarm/bam_servo.py` runs on CPU through `bam.mujoco.MujocoController`, made
jit/vmap-able so `ErhuEnv` can train on it.

The arm servos stay ordinary MuJoCo position servos (see huarm/gen_arm_v2.py)
with back-EMF as the velocity bias, which reproduces BAM's torque law:
    bam:    tau = clip(kt/R * vin * clip(err * kp * eg * egr, +-max_pwm)
                       - kt^2/R * qvel, +-max_current * kt)
    mjcf:   tau = clip(kp_mj * err - kv * qvel, +-forcerange)
            kp_mj = kt/R*vin*kp*eg*egr, kv = kt^2/R, forcerange = 2.94 N*m stall
The inner duty-cycle clip (|kp_mj * err| <= vin*max_pwm*kt/R, ~6.3 N*m) is
applied here by clamping err, i.e. the internal target fed to the servo, so the
torque matches bam exactly. On top of that, `bam_pipeline_step` adds per
physics substep what a static MJCF can't express:

1. Command delay: a pure transport delay of `actuator_dynprm[:, 0]` seconds
   (gen_arm_v2.py writes bam's `command_delay` there, so utils_dr's
   `actuator_delay_range` randomizes it). ctrl only changes at env-step
   boundaries, so no history buffer is needed: substep i tracks the previous
   step's ctrl until the delay has elapsed, the substep straddling it blends.
2. Firmware target rate limit: the servo moves its internal target towards the
   (delayed) goal at most `max_velocity` rad/s, and runs its P controller on
   that. The internal target is kept in the servos' activation `data.act`
   (allocated because they are dyntype="filter", seeded to qpos on reset by
   `set_joint_ctrl_jax` -- bam's reset semantics), overwritten each substep so
   MuJoCo's own filter integration is discarded.
3. m6 friction: `dof_frictionloss` is recomputed every substep from the motor
   and external torques -- a jnp port of `bam.model.Model.compute_frictions` --
   and scaled by `model.dof_frictionloss / friction_base`, so utils_dr's
   `frictionloss_range` randomizes the whole friction budget. MJX allocates the
   friction constraint rows from the static `dof_hasfrictionloss` (true: the
   XML's base frictionloss is > 0) and reads their values dynamically.
"""

from __future__ import annotations

import json
from typing import NamedTuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from .utils_envs import ARM_JOINT_NAMES, _is_position_servo, joint_to_actuator_id


class BamParams(NamedTuple):
    """Identified BAM m6 parameters (scalars) of one servo model."""
    duty_torque: float       # N*m, vin*max_pwm*kt/R -- the duty-cycle torque limit
    max_velocity: float      # rad/s, firmware target rate limit
    friction_base: float
    friction_stribeck: float
    load_friction_motor: float
    load_friction_external: float
    load_friction_motor_stribeck: float
    load_friction_external_stribeck: float
    load_friction_motor_quad: float
    load_friction_external_quad: float
    dtheta_stribeck: float
    alpha: float


def load_bam_params(json_path: str, vin: float = 12.0, max_pwm: float = 0.97) -> BamParams:
    """Reads a bam m6 params JSON, e.g. huarm/actuators/feetech_sts3215_12V_m6.json.
    max_pwm is bam.feetech.actuator.STS3215Actuator's."""
    with open(json_path) as f:
        d = json.load(f)
    if d.get("model") != "m6":
        raise ValueError(f"{json_path}: expected an m6 model, got {d.get('model')!r}")
    return BamParams(
        duty_torque=vin * max_pwm * d["kt"] / d["R"],
        **{k: float(d[k]) for k in BamParams._fields if k != "duty_torque"},
    )


def compute_frictions(p: BamParams, motor_torque, external_torque, dtheta):
    """jnp port of `bam.model.Model.compute_frictions` for the m6 model
    (load-dependent, directional, Stribeck, quadratic). Returns the
    frictionloss budget [N*m] (bam's damping output is the constant
    friction_viscous, which is the XML joint damping)."""
    gearbox = jnp.abs(external_torque * p.load_friction_external
                      - motor_torque * p.load_friction_motor)
    gearbox_stribeck = jnp.abs(external_torque * p.load_friction_external_stribeck
                               - motor_torque * p.load_friction_motor_stribeck)
    stribeck = jnp.exp(-(jnp.abs(dtheta / p.dtheta_stribeck) ** p.alpha))

    frictionloss = p.friction_base + gearbox
    frictionloss += stribeck * p.friction_stribeck
    frictionloss += gearbox_stribeck * stribeck

    abs_ext, abs_mot = jnp.abs(external_torque), jnp.abs(motor_torque)
    enable_quadratic = jnp.sign(external_torque) != jnp.sign(motor_torque)
    quad = jnp.where(abs_ext < abs_mot, p.load_friction_external_quad * abs_ext ** 2, 0.0)
    quad += jnp.where(abs_ext > abs_mot, p.load_friction_motor_quad * abs_mot ** 2, 0.0)
    frictionloss += stribeck * quad * enable_quadratic
    return frictionloss


class BamIndices(NamedTuple):
    aids: jnp.ndarray     # actuator ids of the BAM servos
    dofs: jnp.ndarray     # their joints' dof addresses
    qadr: jnp.ndarray     # their joints' qpos addresses
    actadr: jnp.ndarray   # their activation addresses (internal target)


def bam_indices(mj_model, joint_names=ARM_JOINT_NAMES) -> BamIndices:
    """Static indices of the filtered position servos among `joint_names`."""
    aids, dofs, qadr, actadr = [], [], [], []
    for jn in joint_names:
        a = joint_to_actuator_id(mj_model, jn)
        if a < 0 or not _is_position_servo(mj_model, a):
            continue
        if mj_model.actuator_actadr[a] < 0:
            raise ValueError(f"BAM servo on {jn} needs dyntype='filter' (its act holds the internal target)")
        jid = mj_model.actuator_trnid[a, 0]
        aids.append(a)
        dofs.append(mj_model.jnt_dofadr[jid])
        qadr.append(mj_model.jnt_qposadr[jid])
        actadr.append(mj_model.actuator_actadr[a])
    if not aids:
        raise ValueError("no position servos found for the BAM model")
    dofs_np = np.asarray(dofs)
    if np.any(mj_model.dof_frictionloss[dofs_np] <= 0):
        raise ValueError("BAM servo joints need frictionloss > 0 in the MJCF so MJX allocates "
                         "their friction rows (gen_arm_v2.py writes bam's friction_base)")
    as_i32 = lambda x: jnp.asarray(x, dtype=jnp.int32)
    return BamIndices(as_i32(aids), as_i32(dofs), as_i32(qadr), as_i32(actadr))


def _dof_friction_force(d: mjx.Data) -> jax.Array:
    """Generalized force of the dof-frictionloss constraint rows, shape (nv,)."""
    impl = d._impl
    # int(): a jax array == a raw pybind enum is silently all-False
    mask = impl.efc_type == int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)
    return impl.efc_J.T @ jnp.where(mask, impl.efc_force, 0.0)


def bam_pipeline_step(model: mjx.Model, data: mjx.Data, ctrl: jax.Array,
                      n_frames: int, idx: BamIndices, p: BamParams) -> mjx.Data:
    """Integrates n_frames physics substeps with ctrl as the new servo goals
    (and `data.ctrl` the previous ones, for the command delay) -- see the
    module docstring. Drop-in for `MjxEnv.pipeline_step`."""
    dt = model.opt.timestep
    prev_goal = data.ctrl[idx.aids]
    goal = ctrl[idx.aids]
    delay = model.actuator_dynprm[idx.aids, 0]
    friction_scale = model.dof_frictionloss[idx.dofs] / p.friction_base
    max_step = p.max_velocity * dt
    max_err = p.duty_torque / model.actuator_gainprm[idx.aids, 0]

    def substep(d, i):
        # 1. command delay (fractional on the substep it ends in)
        w = jnp.clip(((i + 1) * dt - delay) / dt, 0.0, 1.0)
        target = prev_goal + w * (goal - prev_goal)
        # 2. firmware rate limit on the internal target
        act = d.act[idx.actadr]
        q_target = jnp.clip(target, act - max_step, act + max_step)
        # duty-cycle clip: the P term kp*(act - q) never exceeds duty_torque
        q = d.qpos[idx.qadr]
        q_drive = q + jnp.clip(q_target - q, -max_err, max_err)
        # 3. m6 friction budget from the previous substep's torques (the
        # actuator force is bam's motor torque, back-EMF included)
        qvel = d.qvel[idx.dofs]
        motor = d.qfrc_actuator[idx.dofs]
        external = (-d.qfrc_bias + d.qfrc_constraint - _dof_friction_force(d))[idx.dofs]
        frictionloss = compute_frictions(p, motor, external, qvel) * friction_scale
        m = model.replace(dof_frictionloss=model.dof_frictionloss.at[idx.dofs].set(frictionloss))

        d = d.replace(ctrl=ctrl, act=d.act.at[idx.actadr].set(q_drive))
        d = mjx.step(m, d)
        return d.replace(act=d.act.at[idx.actadr].set(q_target)), None

    data, _ = jax.lax.scan(substep, data, jnp.arange(n_frames))
    return data

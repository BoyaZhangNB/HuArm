import jax
import jax.numpy as jp

import mujoco
from mujoco import mjx
from mujoco.mjx._src import support as mjx_support
from .mjx_env import MjxEnv, State
from .utils_envs import (
    arm_joint_indices, build_erhu_pose_pool, joint_to_actuator_id, mat_to_quat,
    quat_conj, quat_mul,
)
from . import utils_bam, utils_dr, utils_noise, utils_traj, utils_traj_simple
import json
import os

from typing import Any, Dict, Tuple


def _get_contact(data: mjx.Data):
    """`Data.contact` moved under `Data._impl` in newer mujoco.mjx; support both."""
    impl = getattr(data, "_impl", None)
    return impl.contact if impl is not None else data.contact

# ---------------------------------------------------------------------------
# Thin switchboard over the two interchangeable scripted-reference backends,
# `utils_traj` (quartic profile over bow *position*) and `utils_traj_simple`
# (sine wave over *time*) -- see their module docstrings. Each wrapper below
# takes the union of both backends' arguments and forwards to whichever one
# is active; swapping backends is just commenting/uncommenting the one
# `return` line in each wrapper, instead of touching every call site.
# ---------------------------------------------------------------------------

def init_traj_info(
    rng: jax.Array, x0: jax.Array, v_limit: float, p_min: float, p_max: float,
    accel_range: Tuple[float, float], period_range: Tuple[float, float],
) -> Dict[str, jax.Array]:
    # return utils_traj_simple.init_traj_info(rng, p_min, p_max, period_range)
    return utils_traj.init_traj_info(rng, x0, v_limit, p_min, p_max, accel_range)


def query_traj(
    info: Dict[str, Any], t: jax.Array, x: jax.Array,
    v_limit: jax.Array, p_min: jax.Array, p_max: jax.Array,
) -> Tuple[jax.Array, jax.Array]:
    # return utils_traj_simple.query_traj(info, t, v_limit, p_min, p_max)
    return utils_traj.query_traj(info, x, v_limit, p_min, p_max)


def maybe_resample_traj(
    info: Dict[str, Any], x: jax.Array, v_limit: float, p_min: float, p_max: float,
    accel_range: Tuple[float, float], margin: float,
) -> Dict[str, Any]:
    # return info
    return utils_traj.maybe_resample(info, x, v_limit, p_min, p_max, accel_range, margin=margin)


def desired_velocity_and_pressure(
    data, info: Dict[str, Any], x: jax.Array, v_limit: jax.Array, p_min: jax.Array, p_max: jax.Array
) -> Tuple[jax.Array, jax.Array]:
    """Returns (desired lateral bow velocity, target pressure in N).

    `velocity` is a signed scalar (m/s), not a world-frame direction vector:
    it's the desired speed of the bow along the erhu's own left/right
    (lateral) axis -- see `ErhuEnv._lateral_axis_local` -- positive/negative
    indicating stroke direction (e.g. push vs. pull) relative to the erhu,
    independent of the erhu's world pose.

    Both values are read off a scripted reference bow stroke, evaluated
    against the per-episode state carried in `info["traj_*"]` -- see
    `query_traj` above for which backend is active. `data.time` and `x`
    (the real, measured bow position -- see `ErhuEnv._bow_stroke_position`)
    are each used by one backend and ignored by the other.
    """
    return query_traj(info, data.time, x, v_limit, p_min, p_max)


def forbidden_area_distance(mjx_model: mjx.Model, data: mjx.Data) -> jax.Array:
    """Signed distance to the forbidden volume: positive = outside/safe,
    negative = inside the forbidden region. Placeholder is a large positive
    constant so the term stays inert until a real query is wired in."""
    return jp.asarray(1e3)


# ---------------------------------------------------------------------------
# Default observation noise, per block of `ErhuEnv._get_obs`'s vector (see
# `utils_noise` for the models). Each block gets an independent per-step read
# error plus a slowly drifting bias, because a real sensor has both.
#
# The blocks below are the ones `_get_obs` perturbs. The scripted reference
# values are commands rather than measurements, so they stay exact. The
# history blocks are not perturbed *again* here, but `force_history` is not
# clean either: `step` writes the noisy measurement into it as it is
# observed, which is what a policy reading a real sensor's history would
# have (actions are known exactly, so `action_history` is exact).
# ---------------------------------------------------------------------------

DEFAULT_OBS_NOISE = {
    # joint encoders, rad
    "qpos": ({"kind": "white", "scale": 0.001}, {"kind": "pink", "scale": 0.001}),
    # differentiated encoder counts, rad/s -- an order noisier than position
    "qvel": ({"kind": "white", "scale": 0.02}, {"kind": "pink", "scale": 0.01}),
    # erhu/bow poses, m -- vision-estimated at inference time, so a jittery
    # reading on top of a slowly drifting calibration offset
    "pose": ({"kind": "white", "scale": 0.002}, {"kind": "pink", "scale": 0.004}),
    # bow-mount load cell, N -- sensor noise plus thermal zero drift
    "force": ({"kind": "white", "scale": 0.05}, {"kind": "pink", "scale": 0.025}),
    # STS3215 present-current register, A -- a couple of LSBs of read noise
    # plus a slow offset drift (verify on hardware)
    "current": ({"kind": "white", "scale": 0.01}, {"kind": "pink", "scale": 0.005}),
}

# STS3215 present-current register resolution: 6.5 mA per LSB (verify on
# hardware; hardware/sts_servo.py's AMP_PER_CURRENT_UNIT).
CURRENT_LSB = 0.0065


class ErhuEnv(MjxEnv):
    """Erhu bowing task for the HuArm robot. n_frames is frame_skip.

    Servo model (`servo_model`): "bam" steps physics with the full BAM
    STS3215 12 V model (command delay, firmware target rate limit, m6
    load-dependent friction -- see `utils_bam`), "linear" with the MJCF's
    plain position servos, "auto" (default) picks "bam" when every arm
    servo joint has frictionloss > 0 (huarm/arm_v2.xml, generated with the
    BAM servo) and "linear" otherwise (huarm/arm.xml).

    Action space: joint-space position control. action[:5] in [-1, 1]^5 is a
    normalized *delta* on the 5 arm position servos' targets (joint1,
    joint2, joint5, joint3, joint4 -- actuator order), scaled by
    `max_ctrl_delta` (rad) and added to the target already held in
    `data.ctrl`, so a zero action holds the current target.

    ctrl is clamped to `mjx_model.actuator_ctrlrange` each step.

    action[5] drives the 6th actuator, a direct torque `<motor>` on the
    bow_frog_hinge (see arm.xml), standing in for a motor at the bow frog.
    Unlike the arm dims it is a normalized *delta*, not an absolute target:
    it's added to the torque already held in `data.ctrl` (MuJoCo carries
    ctrl from step to step, so no extra state is needed) scaled by
    `max_frog_torque_delta` (N*m per step), and clamped to the motor's
    ctrlrange (+-1 N*m in arm.xml, exposed as `max_frog_torque`) -- i.e. a
    torque-rate command, the same delta scheme as action[:5].
    Reset zeroes it, so each episode starts with a passive hinge (damping
    only). The current torque is part of the observation (see `_get_obs`),
    so the policy always sees the state its delta acts on.
    """

    def __init__(
        self,
        xml_path: str = "huarm/arm.xml",
        n_frames: int = 20, # timestep 0.002 * 20 = 0.04s per step, 25Hz
        n_stack: int = 3,
        enable_forbidden_zone: bool = True,
        max_ctrl_delta: float = 0.05, # rad, max per-step change in each arm servo target -- 1.25 rad/s at 25Hz.
        episode_time_limit: float = 100.0,
        f_max: float = 10.0,
        f_safe: float = 3.0,
        clip_penetration_limit: float = 0.01,
        forbidden_margin: float = 0.1,
        contact_duration_scale: float = 20.0, # 20 steps (0.8s) give you reward of 0.76, 40 steps give you reward of 0.96, 60 steps give you reward of 0.99.
        contact_force_ema_alpha: float = 0.2, # low-pass factor on bow_a_force (per RL step, 25Hz); see `_step_kinematics`.
        velocity_ema_alpha: float = 0.3, # low-pass factor on lateral_vel (per RL step, 25Hz); see `_step_kinematics`.
        contact_steps_decay: float = 5.0, # steps of `contact_steps` lost per non-contact step, instead of an instant reset to 0.
        velocity_kernel_scale: float = 100.0, # corresopnd to accpetable error of 0.01 [m/s].
        pressure_kernel_scale: float = 10.0, # corresopnd to accpetable error of 0.1 [N].
        traj_v_limit: float = 0.1, # m/s, symmetric cap on the scripted reference velocity -- see utils_traj.
        traj_p_min: float = 0.1, # N, lower bound used only when sampling a profile's interior control points.
        traj_p_max: float = 1.5, # N, cap on the scripted reference pressure (kept under f_safe).
        traj_accel_min: float = 0.005, # (m/s)^2, lower bound on the sampled velocity-profile curvature target `a_bar`.
        traj_accel_max: float = 0.05, # (m/s)^2, upper bound on `a_bar` -- see utils_traj._fit_quartic.
        traj_margin: float = 0.02, # normalized bow-position margin that triggers sampling a new reference segment.
        traj_period_min: float = 4.0, # s, lower bound on the sampled sine-wave period -- see utils_traj_simple.
        traj_period_max: float = 6.0, # s, upper bound on the sampled sine-wave period.
        max_frog_torque_delta: float = 0.02, # N*m, max per-step change in the bow_frog_hinge motor torque --
                                              # action[5]'s analogue of `max_ctrl_delta`. At the default, a full
                                              # -1 -> +1 N*m sweep takes 100 steps (4s at 25Hz).
        reward_weights: Dict[str, float] = None,
        dr_pool_size: int = 1024,
        dr_pool_seed: int = 0,
        dr_config: Dict[str, Any] = None, # overrides for utils_dr.DomainRandConfig, e.g. {"enabled": False}.
        obs_noise: Dict[str, Any] = None, # per-block overrides for DEFAULT_OBS_NOISE.
        obs_noise_scale: float = 1.0, # global multiplier on every obs-noise scale; 0 turns it off.
        servo_model: str = "auto", # "bam" | "linear" | "auto" -- see the class docstring.
        bam_params: str = None, # bam m6 params JSON; default huarm/actuators/feetech_sts3215_12V_m6.json.
        observe_poses: bool = False, # include the erhu/bow pose blocks in the observation -- see `_get_obs`.
        servo_kt: float = None, # N*m/A, output-referred torque constant for the present-current obs; default bam's kt.
        **kwargs,
    ):
        super().__init__(xml_path=xml_path, n_frames=n_frames, **kwargs)
        self.mjx_model = mjx.put_model(self.mj_model)
        self.mjx_data = mjx.put_data(self.mj_model, self.mj_data)

        if servo_model == "auto":
            servo_dofs = [self.mj_model.jnt_dofadr[self.mj_model.actuator_trnid[a, 0]]
                          for a in range(self.mj_model.nu)
                          if self.mj_model.actuator_biasprm[a, 1] != 0]
            servo_model = ("bam" if servo_dofs and
                           all(self.mj_model.dof_frictionloss[i] > 0 for i in servo_dofs)
                           else "linear")
        if servo_model not in ("bam", "linear"):
            raise ValueError(f"servo_model must be 'bam', 'linear' or 'auto', got {servo_model!r}")
        self.servo_model = servo_model
        if servo_model == "bam":
            bam_params = bam_params or os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "huarm", "actuators", "feetech_sts3215_12V_m6.json")
            self._bam_params = utils_bam.load_bam_params(bam_params)
            self._bam_idx = utils_bam.bam_indices(self.mj_model)

        # Torque constant behind the present-current observation (see
        # `_present_current`). The STS3215's, identified by bam (2.26 N*m/A,
        # output-referred), whichever servo model steps the physics.
        if servo_kt is None:
            kt_path = bam_params or os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "huarm", "actuators", "feetech_sts3215_12V_m6.json")
            with open(kt_path) as f:
                servo_kt = float(json.load(f)["kt"])
        self.servo_kt = servo_kt

        self._erhu_pose_pool = build_erhu_pose_pool(
            self.mj_model, self.mjx_model,
            jax.random.PRNGKey(dr_pool_seed), dr_pool_size, seed=dr_pool_seed,
        )

        # Static index arrays for utils_dr.domain_randomize, computed once
        # here instead of on every reset() to cut python-side mj_name2id
        # lookups off the hot path.
        self._arm_idxs = arm_joint_indices(self.mj_model)
        self._dr_idxs = utils_dr.dr_indices(self.mj_model)
        self.dr_config = utils_dr.DomainRandConfig.from_dict(dr_config)

        self.n_stack = n_stack
        self.enable_forbidden_zone = enable_forbidden_zone
        self.max_ctrl_delta = max_ctrl_delta
        self.episode_time_limit = episode_time_limit
        self.f_max = f_max
        self.f_safe = f_safe
        self.clip_penetration_limit = clip_penetration_limit
        self.forbidden_margin = forbidden_margin
        self.contact_duration_scale = contact_duration_scale
        self.contact_force_ema_alpha = contact_force_ema_alpha
        self.velocity_ema_alpha = velocity_ema_alpha
        self.contact_steps_decay = contact_steps_decay
        self.velocity_kernel_scale = velocity_kernel_scale
        self.pressure_kernel_scale = pressure_kernel_scale
        self.traj_v_limit = traj_v_limit
        self.traj_p_min = traj_p_min
        self.traj_p_max = traj_p_max
        self.traj_accel_range = (traj_accel_min, traj_accel_max)
        self.traj_margin = traj_margin
        self.traj_period_range = (traj_period_min, traj_period_max)
        self.max_frog_torque_delta = max_frog_torque_delta
        self.observe_poses = observe_poses

        self.reward_weights = dict(
            velocity=1.0,
            pressure=1.0,
            contact_duration=0.5,
            action_smoothness=0.5,
            bow_flat=0.2,
            bow_touch=0.2,
            contact_penalty=1.0,
            forbidden=1.0,
            termination=1.0,
            survival=1.0,
        )
        if reward_weights:
            self.reward_weights.update(reward_weights)

        m = self.mj_model

        def bid(name):
            return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)

        def gid(name):
            return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)

        def sid(name):
            return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, name)

        self._base_id = bid("base")
        self._erhu_root_id = bid("erhu_root")
        self._sound_box_id = bid("sound_box")
        self._string_d_id = bid("string_D")
        self._string_a_id = bid("string_A")
        self._bow_link1_id = bid("bow_link_1")

        self._sound_box_geom_id = gid("sound_box_geom")
        self._bow_hair_geom_id = gid("bow_hair_geom")
        self._string_d_geom_id = gid("string_D_geom")
        self._string_a_geom_id = gid("string_A_geom")

        self._bow_hair_frog_site = sid("bow_hair_frog_site")
        self._bow_hair_tip_site = sid("bow_hair_tip_site")

        self._bow_frog_site_id = sid("bow_frog_site")
        self._end_effector_id = bid("end_effector")

        sensor_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "bow_arm_contact")
        self._force_adr = int(m.sensor_adr[sensor_id])
        self._force_raw_dim = int(m.sensor_dim[sensor_id])
        # obs/force_history carry the sensor projected down to a scalar --
        # see `_axial_force`.
        self._force_dim = 1

        # Number of contact slots mjx allocates per step -- static (fixed by
        # the model), so it's safe to unroll a Python loop over it inside
        # jit when reading per-contact forces (mjx.contact_force takes a
        # concrete/static contact index, not a traced one).
        self._ncon = int(_get_contact(self.mjx_data).geom.shape[0])

        # Bow-hair/string contact-detection tolerance -- both pairs share
        # the "bow_hair_string_contact" class in arm.xml, so read it once
        # from either pair rather than hard-coding it here.
        pair_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_PAIR, "bow_hair_string_D_pair")
        self._bow_string_margin = float(m.pair_margin[pair_id])
        self._bow_string_gap = float(m.pair_gap[pair_id])

        self._sound_box_radius = float(m.geom_size[self._sound_box_geom_id][0])
        self._ctrl_lo = self.mjx_model.actuator_ctrlrange[:, 0]
        self._ctrl_hi = self.mjx_model.actuator_ctrlrange[:, 1]

        # The bow-frog hinge is driven by an STS3215 used as a torque motor
        # (see `utils_envs.frog_hinge_gravity` and hardware/teleop.py's
        # servo 3). Its encoder still reads the hinge angle, so its qpos is
        # observed -- with the arm's joint angles it pins down where the bow
        # is. Its qvel stays out of the observation. These index arrays are
        # computed once here instead of on every `_get_obs` call.
        frog_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "bow_frog_hinge")
        frog_dof_adr = int(m.jnt_dofadr[frog_jid])
        self._obs_qpos_idxs = jp.arange(m.nq)
        self._obs_qvel_idxs = jp.asarray(
            [i for i in range(m.nv) if i != frog_dof_adr]
        )
        # The hinge's torque motor, driven by action[5] -- see the class
        # docstring. action[i] maps onto ctrl[i], so it has to be the last
        # actuator for action[-1] to be the torque dim.
        self._frog_aid = joint_to_actuator_id(m, "bow_frog_hinge")
        assert self._frog_aid == m.nu - 1, (
            f"bow_frog_hinge motor must be the last actuator, got id {self._frog_aid} of nu={m.nu}"
        )
        self.max_frog_torque = float(m.actuator_ctrlrange[self._frog_aid, 1])

        # The erhu's local left/right axis, expressed in the erhu root frame.
        self._lateral_axis_local = jp.array([1.0, 0.0, 0.0])

        # Observation layout: block name -> width, in `_get_obs`'s
        # concatenation order. The single source of truth for obs offsets --
        # consumers (teleop.py, inference.py) read `obs_offset(name)` instead
        # of re-deriving the layout.
        #
        # With `observe_poses=False` (the default) the policy gets no erhu or
        # bow pose at all -- no sound-box position, no bow position/orientation
        # relative to the instrument. It has to infer where the instrument is
        # from proprioception (qpos/qvel), the bow-mount force and the history
        # blocks. The poses are still simulated and still drive the reward,
        # termination and scripted reference; they're just not observed.
        measured = {
            "qpos": int(self._obs_qpos_idxs.shape[0]),
            "qvel": int(self._obs_qvel_idxs.shape[0]),
        }
        if observe_poses:
            # sound_box_rel(3), rel_quat(4), frog/tip/mid_rel(3 each)
            measured["pose"] = 16
        # Present current of every servo, actuator order -- see `_present_current`.
        measured["current"] = m.nu
        measured["force"] = self._force_dim
        self.obs_layout = {
            **measured,
            "desired_velocity": 1,
            "desired_pressure": 1,
            "forbidden_dist": 1,
            "frog_torque": 1,
            "action_history": n_stack * self.action_size,
            "force_history": n_stack * self._force_dim,
        }

        # Observation noise, over the measurement prefix of the layout above.
        noise_specs = {**DEFAULT_OBS_NOISE, **(obs_noise or {})}
        if not observe_poses:
            noise_specs.pop("pose", None)
        self.obs_noise = utils_noise.ObsNoise(
            sizes=measured, specs=noise_specs, scale=obs_noise_scale,
        )

    def obs_slice(self, name: str) -> slice:
        """Slice of block `name` in the observation vector."""
        start = self.obs_offset(name)
        return slice(start, start + self.obs_layout[name])

    def obs_offset(self, name: str) -> int:
        """Index of block `name`'s first entry in the observation vector."""
        offset = 0
        for block, width in self.obs_layout.items():
            if block == name:
                return offset
            offset += width
        raise KeyError(f"no observation block {name!r}; have {list(self.obs_layout)}")

    # ------------------------------------------------------------------
    def pipeline_step(self, data: mjx.Data, action: jax.Array, model: mjx.Model = None) -> mjx.Data:
        """`MjxEnv.pipeline_step`, through the BAM servo model when it is
        active -- `data.ctrl` (the previous goals) feeds its command delay."""
        if self.servo_model != "bam":
            return super().pipeline_step(data, action, model=model)
        model = self.mjx_model if model is None else model
        return utils_bam.bam_pipeline_step(
            model, data, action, self.n_frames, self._bam_idx, self._bam_params)

    # ------------------------------------------------------------------
    def effective_model(
        self,
        dr_params: Dict[str, jax.Array],
        drift: Dict[str, jax.Array],
        time: jax.Array,
    ) -> mjx.Model:
        """Merges this episode's randomized fields onto the closure-captured
        base `self.mjx_model`, with the erhu moved to wherever its slow drift
        has taken it by `time` -- see `utils_dr.erhu_pose_at`."""
        pos, quat = utils_dr.erhu_pose_at(
            dr_params["body_pos"][self._erhu_root_id],
            dr_params["body_quat"][self._erhu_root_id],
            drift, time,
        )
        dr_params = dict(dr_params)
        dr_params["body_pos"] = dr_params["body_pos"].at[self._erhu_root_id].set(pos)
        dr_params["body_quat"] = dr_params["body_quat"].at[self._erhu_root_id].set(quat)
        return self.mjx_model.replace(**dr_params)

    # ------------------------------------------------------------------
    # Geometry helpers (static ids captured by closure, dynamic data args)
    # ------------------------------------------------------------------
    def _relative(self, world_pos: jax.Array, frame_id: int, data: mjx.Data) -> jax.Array:
        """`world_pos` expressed in the frame of body `frame_id`."""
        origin = data.xpos[frame_id]
        rot = data.xmat[frame_id].reshape(3, 3)
        return rot.T @ (world_pos - origin)

    def _bow_geometry(self, data: mjx.Data):
        """Returns (frog, tip, mid, axis_unit) in world frame."""
        frog = data.site_xpos[self._bow_hair_frog_site]
        tip = data.site_xpos[self._bow_hair_tip_site]
        mid = 0.5 * (frog + tip)
        axis = tip - frog
        axis_unit = axis / (jp.linalg.norm(axis) + 1e-8)
        return frog, tip, mid, axis_unit

    def _between_strings_target(self, data: mjx.Data) -> jax.Array:
        local_tip = jp.array([0.0, 0.0, -0.6])
        d_tip = data.xpos[self._string_d_id] + data.xmat[self._string_d_id].reshape(3, 3) @ local_tip
        a_tip = data.xpos[self._string_a_id] + data.xmat[self._string_a_id].reshape(3, 3) @ local_tip
        midpoint = 0.5 * (d_tip + a_tip)
        top_z = data.xpos[self._sound_box_id][2] + self._sound_box_radius
        midpoint = midpoint.at[2].set(jp.maximum(midpoint[2], top_z) + 0.01)
        return midpoint

    def _bow_stroke_position(self, data: mjx.Data) -> jax.Array:
        """Real, measured normalized bow position in [-1, 1] (0 = centred
        on the strings, -1/+1 = frog/tip) -- how far the bow has slid
        laterally from the strings-crossing point, in units of
        `utils_traj.BOW_HALF_LENGTH`. This is the positional analogue of
        `lateral_vel` (see `_step_kinematics`): `mid` is a point rigid on
        the bow, `_between_strings_target` is the point the bow's centre
        should sit at, so their erhu-local,
        lateral-axis-projected difference is a direct measurement, not
        anything integrated over time -- see `utils_traj.query_traj`.
        """
        _, _, mid, _ = self._bow_geometry(data)
        target = self._between_strings_target(data)
        erhu_root = data.xmat[self._erhu_root_id].reshape(3, 3)
        offset_local = erhu_root.T @ (mid - target)
        lateral_offset = jp.dot(offset_local, self._lateral_axis_local)
        return jp.clip(lateral_offset / utils_traj.BOW_HALF_LENGTH, -1.0, 1.0)

    def _sound_box_normal(self, data: mjx.Data) -> jax.Array:
        """Unit normal vector of the sound box's top surface, in world frame. Proxied by the string's normal."""
        return data.xmat[self._string_a_id].reshape(3, 3)[:, 2]

    def _bow_string_contact(self, data: mjx.Data):
        """Returns (touching, min_dist) for the bow hair vs. either string. Not taking into account for contact margin"""
        margin = self._bow_string_margin
        gap = self._bow_string_gap
        contact = _get_contact(data)
        g1, g2, dist = contact.geom[:, 0], contact.geom[:, 1], contact.dist
        is_pair = (
            (g1 == self._bow_hair_geom_id)
            & ((g2 == self._string_a_geom_id) | (g2 == self._string_d_geom_id))
        ) | (
            (g2 == self._bow_hair_geom_id)
            & ((g1 == self._string_a_geom_id) | (g1 == self._string_d_geom_id))
        )
        
        active = is_pair & (dist < margin + gap)
        touching = jp.any(active)
        min_dist = jp.min(jp.where(active, dist, jp.inf))
        return touching, min_dist

    def _axial_force(self, data: mjx.Data) -> jax.Array:
        """Scalar, signed reaction force at the bow-frog joint, projected
        onto the arm's last-link axis (the direction from joint4/end_effector
        along the final rigid link, i.e. the arm's reach direction) --
        rather than the raw 3-axis sensor vector.

        The `bow_arm_contact` force sensor reports its 3-vector in the
        `bow_frog_site` local frame, so it's rotated to world before being
        projected onto that axis.
        """
        force_local = data.sensordata[self._force_adr:self._force_adr + self._force_raw_dim]
        force_world = data.site_xmat[self._bow_frog_site_id].reshape(3, 3) @ force_local
        # end_effector shares joint4_body's orientation (zero relative
        # rotation between them); the last link runs from joint4_body to
        # end_effector along that frame's local -x.
        axis_world = -data.xmat[self._end_effector_id].reshape(3, 3)[:, 0]
        return jp.dot(force_world, axis_world)

    def _present_current(self, data: mjx.Data) -> jax.Array:
        """Each servo's winding current (A), actuator order, before sensor
        noise and quantization -- what the STS3215 present-current register
        reads. I = tau_m / kt, with tau_m the motor torque after back-EMF and
        the force limit (`actuator_force`; every actuator drives its joint at
        gear 1) and kt `servo_kt`, output-referred.

        Signed here; `_get_obs` reports the magnitude, because the hardware
        only trusts the register's magnitude (hardware/sts_servo.py `read_pos_current`),
        and quantizes it to `CURRENT_LSB`.
        """
        return data.actuator_force / self.servo_kt

    def _contact_force_mags(self, data: mjx.Data, model: mjx.Model) -> jax.Array:
        """Per-contact-slot linear contact force magnitude, shape (ncon,).
        
        `model` should be this episode's effective (possibly randomized)
        model -- see `effective_model` -- not necessarily `self.mjx_model`.
        """
        forces = [
            mjx_support.contact_force(model, data, i)[:3]
            for i in range(self._ncon)
        ]
        return jp.linalg.norm(jp.stack(forces), axis=-1)

    def _max_contact_force(self, data: mjx.Data, model: mjx.Model) -> jax.Array:
        """Largest contact force magnitude among ALL active contacts."""
        return jp.max(self._contact_force_mags(data, model), initial=0.0)

    def _bow_hair_a_string_force(self, data: mjx.Data, model: mjx.Model) -> jax.Array:
        """Contact force magnitude between the bow hair and the A-string
        specifically"""
        contact = _get_contact(data)
        g1, g2 = contact.geom[:, 0], contact.geom[:, 1]
        is_pair = (
            (g1 == self._bow_hair_geom_id) & (g2 == self._string_a_geom_id)
        ) | (
            (g2 == self._bow_hair_geom_id) & (g1 == self._string_a_geom_id)
        )
        mags = jp.where(is_pair, self._contact_force_mags(data, model), 0.0)
        return jp.max(mags, initial=0.0)

    # ------------------------------------------------------------------
    def reset(self, rng: jax.Array) -> State:
        rng, env_rng, traj_rng, noise_rng = jax.random.split(rng, 4)

        dr_params, drift, data = utils_dr.domain_randomize(
            self.mjx_model, self.mjx_data, env_rng, self._erhu_pose_pool,
            self._arm_idxs, self._dr_idxs, self.dr_config,
        )
        model = self.effective_model(dr_params, drift, data.time)

        _, _, mid, _ = self._bow_geometry(data)
        info: Dict[str, Any] = {
            "dr_params": dr_params,
            # Where the erhu drifts to over this episode, and how fast --
            # applied to the model every step, see `effective_model`.
            "erhu_drift": drift,
            "action_history": jp.zeros((self.n_stack, self.action_size)),
            "force_history": jp.zeros((self.n_stack, self._force_dim)),
            "prev_bow_mid_local": self._relative(mid, self._erhu_root_id, data),
            "contact_steps": jp.asarray(0.0),
            "bow_a_force_ema": jp.asarray(0.0),
            "bow_vel_ema": jp.asarray(0.0),
            # Scripted reference bow-stroke state, seeded from the bow's
            # real measured position -- see `init_traj_info` above for
            # which backend is active.
            **init_traj_info(
                traj_rng, self._bow_stroke_position(data), self.traj_v_limit,
                self.traj_p_min, self.traj_p_max, self.traj_accel_range,
                self.traj_period_range,
            ),
            # This step's observation noise, plus the rng and pink-noise
            # state behind it -- see `utils_noise` and `_get_obs`.
            **utils_noise.init_noise_info(self.obs_noise, noise_rng),
        }
        obs = self._get_obs(data, info, model)
        reward, done = jp.asarray(0.0, dtype=jp.float32), jp.asarray(0.0, dtype=jp.float32)
        # metrics dict must match step()'s structure so wrappers that scan
        # over state (e.g. EpisodeWrapper's action_repeat) see a consistent
        # pytree between the initial carry and the scanned output.
        metrics = {
            "joint_positions": data.qpos,
            "force_mag": jp.asarray(0.0, dtype=jp.float32),
            "max_contact_force": jp.asarray(0.0, dtype=jp.float32),
            "bow_a_force": jp.asarray(0.0, dtype=jp.float32),
            "bow_a_force_ema": jp.asarray(0.0, dtype=jp.float32),
            "bow_velocity": jp.asarray(0.0, dtype=jp.float32),
            "bow_vel_ema": jp.asarray(0.0, dtype=jp.float32),
            "velocity_error": jp.asarray(0.0, dtype=jp.float32),
            "pressure_error": jp.asarray(0.0, dtype=jp.float32),
            "contact": jp.asarray(0.0, dtype=jp.float32),
            "reward_terms": {name: jp.asarray(0.0, dtype=jp.float32) for name in self.reward_weights},
        }
        return State(data, obs, reward, done, metrics, info)

    def _get_obs(self, data: mjx.Data, info: Dict[str, Any], model: mjx.Model = None) -> jax.Array:
        model = self.mjx_model if model is None else model
        # qpos includes the bow_frog_hinge angle, qvel excludes it -- see the
        # `_obs_qpos_idxs`/`_obs_qvel_idxs` comment in __init__.
        qpos = data.qpos[self._obs_qpos_idxs]
        qvel = data.qvel[self._obs_qvel_idxs]

        # Erhu/bow pose blocks, only when `observe_poses` -- see the
        # `obs_layout` comment in __init__.
        pose = []
        if self.observe_poses:
            sound_box_rel = self._relative(data.xpos[self._sound_box_id], self._base_id, data)

            frog, tip, mid, _ = self._bow_geometry(data)
            frog_rel = self._relative(frog, self._erhu_root_id, data)
            tip_rel = self._relative(tip, self._erhu_root_id, data)
            mid_rel = self._relative(mid, self._erhu_root_id, data)

            bow_quat = mat_to_quat(data.xmat[self._bow_link1_id].reshape(3, 3))
            erhu_quat = mat_to_quat(data.xmat[self._erhu_root_id].reshape(3, 3))
            rel_quat = quat_mul(quat_conj(erhu_quat), bow_quat)
            pose = [sound_box_rel, rel_quat, frog_rel, tip_rel, mid_rel]

        current = self._present_current(data)

        force = self._axial_force(data)

        bow_x = self._bow_stroke_position(data)
        desired_velocity, desired_pressure = desired_velocity_and_pressure(
            data, info, bow_x, self.traj_v_limit, self.traj_p_min, self.traj_p_max
        )
        forbidden_dist = forbidden_area_distance(model, data)

        obs = jp.concatenate([
            qpos, qvel,
            *pose,
            current,
            jp.reshape(force, (1,)),
            jp.reshape(desired_velocity, (1,)), jp.reshape(desired_pressure, (1,)),
            jp.reshape(forbidden_dist, (1,)),
            # Current bow_frog_hinge motor torque (N*m) that action[5] is a
            # delta on -- without it the policy can't know the state its
            # torque action integrates (MDP property). Exact, not noised:
            # it's a commanded state the controller knows, like
            # action_history.
            jp.reshape(data.ctrl[self._frog_aid], (1,)),
            info["action_history"].reshape(-1),
            info["force_history"].reshape(-1),
        ])
        # Sensor noise, covering the measurement blocks above (everything up
        # to `desired_velocity`) -- drawn once per step into info so the
        # observation stays a pure function of (data, info).
        if self.obs_noise.size:
            obs = obs.at[:self.obs_noise.size].add(info["obs_noise"])
        # The current register reports a magnitude in whole LSBs, so the
        # noisy reading is rectified and quantized after the noise is added,
        # as the servo would.
        cur = self.obs_slice("current")
        obs = obs.at[cur].set(jp.round(jp.abs(obs[cur]) / CURRENT_LSB) * CURRENT_LSB)
        return obs

    # ------------------------------------------------------------------
    # Per-step kinematics shared across reward/termination terms, computed
    # once so each reward-category function below stays cheap and self-
    # contained.
    # ------------------------------------------------------------------
    def _step_kinematics(self, data: mjx.Data, info: Dict[str, Any], model: mjx.Model) -> Dict[str, jax.Array]:
        # Sensor force, projected to a uni-directional scalar -- see `_axial_force`.
        force = self._axial_force(data)
        force_mag = jp.abs(force)
        # Both are magnitudes
        max_contact_force = self._max_contact_force(data, model)
        bow_a_force = self._bow_hair_a_string_force(data, model)

        frog, tip, mid, bow_axis = self._bow_geometry(data)
        # Tracking error is computed in the erhu's local frame, and so is the
        # velocity itself: what a bow stroke *is* is motion of the hair
        # relative to the strings, so the finite difference is taken between
        # the bow's position expressed in erhu_root now and one step ago
        # (`prev_bow_mid_local`), not between two world positions. With the
        # erhu drifting under the bow (see `utils_dr.sample_erhu_drift`) the
        # two differ: a world-frame difference would credit the policy for
        # holding still while the instrument slid past the hair.
        mid_local = self._relative(mid, self._erhu_root_id, data)
        bow_vel_local = (mid_local - info["prev_bow_mid_local"]) / self.dt
        # Bow should move in the normal direction of the cynlider.
        lateral_vel = jp.dot(bow_vel_local, self._lateral_axis_local)

        # touching, min_dist = self._bow_string_contact(data)

        bow_a_force_ema = (
            self.contact_force_ema_alpha * bow_a_force
            + (1.0 - self.contact_force_ema_alpha) * info["bow_a_force_ema"]
        )
        # Low-pass the (noisy, finite-difference) bow velocity the same way
        # bow_a_force is smoothed above -- consumers that want a clean
        # "actual velocity" signal (e.g. teleop.py's obs patching) should
        # use this instead of the raw per-step lateral_vel.
        bow_vel_ema = (
            self.velocity_ema_alpha * lateral_vel
            + (1.0 - self.velocity_ema_alpha) * info["bow_vel_ema"]
        )
        touching = jp.where(bow_a_force_ema > 1e-3, jp.asarray(1.0), jp.asarray(0.0))
        # Losing contact for a single step now costs `contact_steps_decay`
        # steps of progress instead of the whole accumulated streak.
        contact_steps = jp.where(
            touching,
            info["contact_steps"] + 1.0,
            jp.maximum(info["contact_steps"] - self.contact_steps_decay, 0.0),
        )

        bow_x = self._bow_stroke_position(data)
        desired_velocity, desired_pressure = desired_velocity_and_pressure(
            data, info, bow_x, self.traj_v_limit, self.traj_p_min, self.traj_p_max
        )
        forbidden_dist = forbidden_area_distance(model, data)

        return dict(
            force=force,
            force_mag=force_mag,
            max_contact_force=max_contact_force,
            bow_a_force=bow_a_force,
            bow_a_force_ema=bow_a_force_ema,
            mid=mid,
            mid_local=mid_local,
            bow_axis=bow_axis,
            lateral_vel=lateral_vel,
            bow_vel_ema=bow_vel_ema,
            touching=touching,
            contact_steps=contact_steps,
            bow_x=bow_x,
            desired_velocity=desired_velocity,
            desired_pressure=desired_pressure,
            forbidden_dist=forbidden_dist,
        )

    # ------------------------------------------------------------------
    # Reward categories -- each returns its (signed) contribution to the
    # total reward *before* the corresponding `reward_weights` entry is
    # applied. Positive = good, negative = penalty.
    # ------------------------------------------------------------------
    def _reward_velocity(self, k: Dict[str, jax.Array]) -> jax.Array:
        """Tracking accuracy: lateral bow velocity (erhu-local frame) vs. desired velocity."""
        err = (k["lateral_vel"] - k["desired_velocity"]) * self.velocity_kernel_scale
        return 1.0 / (1.0 + jp.square(err))

    def _reward_pressure(self, k: Dict[str, jax.Array]) -> jax.Array:
        """Tracking accuracy: bow-hair/A-string contact force (low-pass
        filtered, see `_step_kinematics`) vs. desired pressure."""
        err = (k["bow_a_force_ema"] - k["desired_pressure"]) * self.pressure_kernel_scale
        return 1.0 / (1.0 + jp.square(err))

    def _reward_contact_duration(self, k: Dict[str, jax.Array]) -> jax.Array:
        """Bonus for sustained (not just momentary) hair-string contact."""
        return jp.tanh(k["contact_steps"] / self.contact_duration_scale)

    def _reward_action_smoothness(self, action: jax.Array, info: Dict[str, Any]) -> jax.Array:
        """Penalize large jumps between consecutive actions."""
        prev_action = info["action_history"][-1]
        return -jp.sum(jp.square(action - prev_action))

    def _reward_bow_flat(self, data: mjx.Data, k: Dict[str, jax.Array]) -> jax.Array:
        """Bow should lie flat: its axis perpendicular to the sound box normal."""
        normal = self._sound_box_normal(data)
        return -jp.square(jp.dot(k["bow_axis"], normal)) # both are unit vectors

    def _reward_bow_touch_box(self, data: mjx.Data, k: Dict[str, jax.Array]) -> jax.Array:
        """Bow should ride at the top surface of (the curve top surface of) the sound box."""
        mid_local = self._relative(k["mid"], self._sound_box_id, data)
        err = (mid_local[2] - self._sound_box_radius) / self._sound_box_radius
        return 1.0 / (1.0 + jp.square(err))

    def _reward_contact_penalty(self, k: Dict[str, jax.Array]) -> jax.Array:
        """Penalize the largest contact force in the scene above the soft
        safety threshold `f_safe` (not just force at the bow-mount sensor)."""
        return jp.maximum(-1, -jp.square(jp.maximum(0.0, k["max_contact_force"] - self.f_safe)))

    def _reward_forbidden(self, k: Dict[str, jax.Array]) -> jax.Array:
        """Penalize approaching the forbidden volume. Inert if disabled."""
        if not self.enable_forbidden_zone:
            return jp.asarray(0.0)
        return -jp.square(jp.maximum(0.0, self.forbidden_margin - k["forbidden_dist"]))

    def _reward_termination(self, terminated: jax.Array) -> jax.Array:
        """Flat penalty for any event that triggers `_termination`."""
        return jp.where(terminated, -100.0, 0.0)

    def _reward_survival(self, terminated: jax.Array) -> jax.Array:
        """Flat bonus of 1 for every step the agent survives (not the
        terminating step itself)."""
        return jp.where(terminated, 0.0, 1.0)

    def _reward_terms(
        self,
        data: mjx.Data,
        k: Dict[str, jax.Array],
        action: jax.Array,
        info: Dict[str, Any],
        terminated: jax.Array,
    ) -> Dict[str, jax.Array]:
        return {
            "velocity": self._reward_velocity(k),
            "pressure": self._reward_pressure(k),
            "contact_duration": self._reward_contact_duration(k),
            "action_smoothness": self._reward_action_smoothness(action, info),
            "bow_flat": self._reward_bow_flat(data, k),
            "bow_touch": self._reward_bow_touch_box(data, k),
            "contact_penalty": self._reward_contact_penalty(k),
            "forbidden": self._reward_forbidden(k),
            "termination": self._reward_termination(terminated),
            "survival": self._reward_survival(terminated),
        }

    # ------------------------------------------------------------------
    # Termination categories.
    # ------------------------------------------------------------------
    def _termination(self, data: mjx.Data, k: Dict[str, jax.Array]) -> jax.Array:
        force_exceeded = k["max_contact_force"] > self.f_max
        if self.enable_forbidden_zone:
            entered_forbidden = k["forbidden_dist"] < 0.0
        else:
            entered_forbidden = jp.asarray(False)
        time_up = data.time > self.episode_time_limit
        return force_exceeded | entered_forbidden | time_up

    def step(self, state: State, action: jax.Array) -> State:
        action = jp.clip(action, -1.0, 1.0)
        prev_data = state.pipeline_state
        # Per-episode randomized model fields sampled in reset() and carried
        # in info, so the same randomized dynamics apply all episode long --
        # except the erhu's placement, which drifts with `prev_data.time`.
        # Merged onto the closure-captured base model here rather than
        # carrying a full mjx.Model through info -- see `effective_model`.
        model = self.effective_model(
            state.info["dr_params"], state.info["erhu_drift"], prev_data.time
        )

        # action[:5]: a delta on the arm servo targets already held in ctrl
        # (rad). action[5]: a delta on the bow_frog_hinge motor torque
        # already held in ctrl (N*m) -- see the class docstring. Both land in
        # ctrl, clamped to the actuators' ctrlrange (which bounds the targets
        # to the joint range and the torque to +-max_frog_torque).
        delta_scale = jp.concatenate([
            jp.full((self._frog_aid,), self.max_ctrl_delta),
            jp.asarray([self.max_frog_torque_delta]),
        ])
        ctrl = prev_data.ctrl + action * delta_scale
        ctrl = jp.clip(ctrl, self._ctrl_lo, self._ctrl_hi)

        data = self.pipeline_step(prev_data, ctrl, model=model)

        info: Dict[str, Any] = state.info.copy()
        k = self._step_kinematics(data, info, model)

        terminated = self._termination(data, k)
        terms = self._reward_terms(data, k, action, info, terminated)
        reward = sum(self.reward_weights[name] * term for name, term in terms.items())
        reward = reward.astype(jp.float32)

        done = terminated.astype(jp.float32)

        info["action_history"] = jp.concatenate(
            [info["action_history"][1:], action[None, :]], axis=0
        )
        info["prev_bow_mid_local"] = k["mid_local"]
        info["contact_steps"] = k["contact_steps"]
        info["bow_a_force_ema"] = k["bow_a_force_ema"]
        info["bow_vel_ema"] = k["bow_vel_ema"]
        # Draw this step's sensor noise before the force history is written:
        # the history holds what the load cell *reported*, i.e. the same
        # noisy value this step's observation carries in its force slot, so
        # the policy sees the same kind of signal in the history at
        # inference time as it does in training. `_get_obs` adds no further
        # noise to the history block -- see `DEFAULT_OBS_NOISE`.
        info.update(utils_noise.step_noise_info(info, self.obs_noise))
        measured_force = jp.reshape(k["force"], (self._force_dim,)) + self.obs_noise.block(
            info["obs_noise"], "force"
        )
        info["force_history"] = jp.concatenate(
            [info["force_history"][1:], measured_force[None, :]], axis=0
        )

        obs = self._get_obs(data, info, model)

        # Resample the scripted reference stroke's segment for next step,
        # once the bow's real position has come within `traj_margin` of
        # the current target -- a no-op unless the position-based backend
        # is active, see `maybe_resample_traj` above. `bow_x` is a
        # stateless function of `data` alone, so `_get_obs` above and
        # `_step_kinematics` earlier necessarily agreed on it regardless of
        # ordering; this is kept after `obs` only to preserve "this step's
        # outputs come from this step's segment, then advance for next
        # step" as an easy invariant to reason about.
        info = maybe_resample_traj(
            info, k["bow_x"],
            self.traj_v_limit, self.traj_p_min, self.traj_p_max,
            self.traj_accel_range, margin=self.traj_margin,
        )

        metrics = {
            "joint_positions": data.qpos,
            "force_mag": k["force_mag"],
            "max_contact_force": k["max_contact_force"],
            "bow_a_force": k["bow_a_force"],
            "bow_a_force_ema": k["bow_a_force_ema"],
            "bow_velocity": k["lateral_vel"],
            "bow_vel_ema": k["bow_vel_ema"],
            "velocity_error": k["lateral_vel"] - k["desired_velocity"],
            "pressure_error": k["bow_a_force_ema"] - k["desired_pressure"],
            "contact": k["touching"].astype(jp.float32),
            "reward_terms": terms,
        }

        return State(data, obs, reward, done, metrics, info)

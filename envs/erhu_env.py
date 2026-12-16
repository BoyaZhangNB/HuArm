import jax
import jax.numpy as jp
from jax.flatten_util import ravel_pytree

import mujoco
import numpy as np
from mujoco import mjx
from mujoco.mjx._src import support as mjx_support
from .mjx_env import MjxEnv, State
from .utils_envs import (
    ARM_JOINT_NAMES, _is_position_servo, arm_joint_indices, torque_servo_goal, build_erhu_pose_pool, joint_to_actuator_id, mat_to_quat,
    quat_conj, quat_mul,
)
from . import utils_bam, utils_dr, utils_noise, utils_traj, utils_traj_simple
import os

from typing import Any, Dict, Tuple


def _get_contact(data: mjx.Data):
    """`Data.contact` moved under `Data._impl` in newer mujoco.mjx; support both."""
    impl = getattr(data, "_impl", None)
    return impl.contact if impl is not None else data.contact

# ---------------------------------------------------------------------------
# Thin switchboard over the two interchangeable scripted-reference backends,
# `utils_traj` (parabolic profile over bow *position*) and `utils_traj_simple`
# (sine wave over *time*) -- see their module docstrings. Each wrapper below
# takes the union of both backends' arguments and forwards to whichever one
# is active; swapping backends is just commenting/uncommenting the one
# `return` line in each wrapper, instead of touching every call site.
# ---------------------------------------------------------------------------

def init_traj_info(
    rng: jax.Array, x0: jax.Array, v_limit: float, p_min: float, p_max: float,
    period_range: Tuple[float, float],
) -> Dict[str, jax.Array]:
    # return utils_traj_simple.init_traj_info(rng, p_min, p_max, period_range)
    return utils_traj.init_traj_info(rng, x0, v_limit, p_min, p_max)


def query_traj(
    info: Dict[str, Any], t: jax.Array, x: jax.Array,
    v_limit: jax.Array, p_min: jax.Array, p_max: jax.Array,
) -> Tuple[jax.Array, jax.Array]:
    # return utils_traj_simple.query_traj(info, t, v_limit, p_min, p_max)
    return utils_traj.query_traj(info, x, v_limit, p_min, p_max)


def maybe_resample_traj(
    info: Dict[str, Any], x: jax.Array, v_limit: float, p_min: float, p_max: float,
    margin: float,
) -> Dict[str, Any]:
    # return info
    return utils_traj.maybe_resample(info, x, v_limit, p_min, p_max, margin=margin)


def traj_segment_reached(info: Dict[str, Any], x: jax.Array, margin: float) -> jax.Array:
    """True on the step the bow reaches the current segment's target bow
    point -- the same test `maybe_resample_traj` resamples on."""
    # return jp.asarray(False)  # sine backend: no targets
    return utils_traj.segment_reached(info, x, margin)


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
# values are commands rather than measurements, so they stay exact, and
# actions are known exactly, so `action_history` is exact too.
# ---------------------------------------------------------------------------

DEFAULT_OBS_NOISE = {
    # joint encoders, rad
    "qpos": ({"kind": "white", "scale": 0.001}, {"kind": "pink", "scale": 0.001}),
    # differentiated encoder counts, rad/s -- an order noisier than position
    "qvel": ({"kind": "white", "scale": 0.02}, {"kind": "pink", "scale": 0.01}),
    # erhu/bow poses, m -- vision-estimated at inference time, so a jittery
    # reading on top of a slowly drifting calibration offset
    "pose": ({"kind": "white", "scale": 0.002}, {"kind": "pink", "scale": 0.004}),
    # bow height above the sound box's top, m -- derived from the same
    # vision-estimated poses, so the same noise model
    "bow_height": ({"kind": "white", "scale": 0.002}, {"kind": "pink", "scale": 0.004}),
}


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

    action[5] commands a torque on the bow_frog_hinge. Unlike the arm dims
    it is a normalized *delta*, not an absolute target: it's added to the
    torque command held in `info["frog_tau"]`, scaled by
    `max_frog_torque_delta` (N*m per step), and clamped to
    +-`max_frog_torque` -- i.e. a torque-rate command, the same delta
    scheme as action[:5]. Reset zeroes it, so each episode starts with zero
    commanded torque. The command is part of the observation (see
    `_get_obs`), so the policy always sees the state its delta acts on.

    How the torque reaches the hinge depends on the frog's actuator:
      - a torque `<motor>` (arm.xml, arm_v2.xml): ctrl is the torque itself.
      - a position servo (arm_v3.xml: an STS3215 at P = 4, as on the
        hardware): ctrl is a goal angle, placed ahead of the hinge's present
        angle q so the servo's position loop pushes with that torque --
        goal = clip(q + clip(tau / kp, +-frog_max_err), ctrlrange), with kp
        the servo's nominal N*m/rad. That is hardware/sts_servo.py's
        ServoTorque.step (`utils_envs.torque_servo_goal`), recomputed from
        the present angle every *physics substep* inside `pipeline_step`
        -- a torque loop at the sim rate, so the torque doesn't fade as
        the hinge moves within an env step. tau = 0 puts the goal at q: a
        back-drivable hinge.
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
        f_safe: float = 4.0,
        clip_penetration_limit: float = 0.01,
        forbidden_margin: float = 0.1,
        contact_duration_scale: float = 20.0, # 20 steps (0.8s) give you reward of 0.76, 40 steps give you reward of 0.96, 60 steps give you reward of 0.99.
        contact_force_ema_alpha: float = 0.2, # low-pass factor on bow_a_force (per RL step, 25Hz); see `_step_kinematics`.
        velocity_ema_alpha: float = 0.3, # low-pass factor on lateral_vel (per RL step, 25Hz); see `_step_kinematics`.
        contact_steps_decay: float = 5.0, # steps of `contact_steps` lost per non-contact step, instead of an instant reset to 0.
        velocity_kernel_scale: float = 100.0, # corresopnd to accpetable error of 0.01 [m/s].
        pressure_kernel_scale: float = 10.0, # corresopnd to accpetable error of 0.1 [N].
        traj_v_limit: float = 0.15, # m/s, symmetric cap on the scripted reference velocity -- see utils_traj.
        traj_p_min: float = 0.1, # N, lower bound used only when sampling a profile's interior control points.
        traj_p_max: float = 3.0, # N, cap on the scripted reference pressure (1 N under f_safe at the defaults; synthesis.BowMapping's force_ref).
        traj_margin: float = 0.02, # normalized bow-position margin that triggers sampling a new reference segment.
        traj_period_min: float = 4.0, # s, lower bound on the sampled sine-wave period -- see utils_traj_simple.
        traj_period_max: float = 6.0, # s, upper bound on the sampled sine-wave period.
        max_frog_torque_delta: float = 0.02, # N*m, max per-step change in the bow_frog_hinge motor torque --
                                              # action[5]'s analogue of `max_ctrl_delta`. At the default, a full
                                              # -1 -> +1 N*m sweep takes 100 steps (4s at 25Hz).
        max_frog_torque: float = 1.0, # N*m, cap on the frog torque command when the frog is a position
                                      # servo (hardware --frog-max-torque); a <motor> frog uses its ctrlrange.
        frog_max_err: float = 20.0, # deg, cap on the frog servo's goal offset from its present angle
                                    # (hardware --frog-max-err); position-servo frog only.
        reward_weights: Dict[str, float] = None,
        dr_pool_size: int = 1024,
        dr_pool_seed: int = 0,
        dr_config: Dict[str, Any] = None, # overrides for utils_dr.DomainRandConfig, e.g. {"enabled": False}.
        obs_noise: Dict[str, Any] = None, # per-block overrides for DEFAULT_OBS_NOISE.
        obs_noise_scale: float = 1.0, # global multiplier on every obs-noise scale; 0 turns it off.
        servo_model: str = "auto", # "bam" | "linear" | "auto" -- see the class docstring.
        bam_params: str = None, # bam m6 params JSON; default huarm/actuators/feetech_sts3215_12V_m6.json.
        observe_poses: bool = False, # include the erhu/bow pose blocks in the observation -- see `_get_obs`.
        observe_audio_quality: bool = True, # include the bad-stroke probability -- see `_audio_quality`.
        observe_bow_height: bool = True, # include the bow's height above the sound box top -- see `_bow_height_above_box`.
        audio_force_floor: float = 2.0, # N, breakdown force at slow bow speeds (F_floor).
        audio_force_per_speed: float = 25.0, # N per m/s, slope of the breakdown force with bow speed (k).
        audio_width: float = 0.25, # N, sigmoid width of the bad-stroke transition (w).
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
        self.traj_margin = traj_margin
        self.traj_period_range = (traj_period_min, traj_period_max)
        self.max_frog_torque_delta = max_frog_torque_delta
        self.observe_poses = observe_poses
        self.observe_audio_quality = observe_audio_quality
        self.observe_bow_height = observe_bow_height
        self.audio_force_floor = audio_force_floor
        self.audio_force_per_speed = audio_force_per_speed
        self.audio_width = audio_width

        self.reward_weights = dict(
            velocity=1.0,
            pressure=1.0,
            contact_duration=0.5,
            bow_point=10.0,
            action_smoothness=0.5,
            bow_flat=0.2,
            bow_touch=0.2,
            contact_penalty=1.0,
            sound=1.0,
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

        # The bow-frog hinge is driven by an STS3215 used as a torque source
        # (see the class docstring and hardware/teleop.py's
        # servo 3). Its encoder still reads the hinge angle, so its qpos and
        # qvel are observed like every other joint's -- with the arm's joint
        # angles they pin down where the bow is and how it's moving. Only the
        # encoder-backed joints (ARM_JOINT_NAMES, actuator order) are
        # observed: arm_v3's bow_spring_hinge (the bow's deflection on its
        # spring behind the frog servo) has no sensor on the hardware, so it
        # stays out. These index arrays are computed once here instead of on
        # every `_get_obs` call.
        obs_jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINT_NAMES]
        self._obs_qpos_idxs = jp.asarray([int(m.jnt_qposadr[j]) for j in obs_jids])
        self._obs_qvel_idxs = jp.asarray([int(m.jnt_dofadr[j]) for j in obs_jids])
        # The hinge's actuator, driven by action[5] -- see the class
        # docstring. action[i] maps onto ctrl[i], so it has to be the last
        # actuator for action[-1] to be the torque dim.
        self._frog_aid = joint_to_actuator_id(m, "bow_frog_hinge")
        assert self._frog_aid == m.nu - 1, (
            f"bow_frog_hinge actuator must be the last actuator, got id {self._frog_aid} of nu={m.nu}"
        )
        self._frog_is_servo = bool(_is_position_servo(m, self._frog_aid))
        if self._frog_is_servo:
            # Torque -> goal conversion (see the class docstring) with the
            # servo's *nominal* kp, as the hardware converts with its nominal
            # BAM model: utils_dr's kp randomization then acts as model error.
            self.max_frog_torque = float(max_frog_torque)
            self._frog_kp = float(m.actuator_gainprm[self._frog_aid, 0])
            self._frog_max_err = float(np.radians(frog_max_err))
            self._frog_qadr = int(m.jnt_qposadr[m.actuator_trnid[self._frog_aid, 0]])
            # The substep torque loop (see `pipeline_step`). Under BAM it also
            # carries the servo's command delay in a short goal history, which
            # has to cover the longest delay domain randomization can draw.
            pos = (list(np.asarray(self._bam_idx.aids)).index(self._frog_aid)
                   if self.servo_model == "bam" else -1)
            self._frog_loop = utils_bam.FrogLoop(
                pos=pos, aid=self._frog_aid, qadr=self._frog_qadr, kp=self._frog_kp,
                max_err=self._frog_max_err,
                lo=float(m.actuator_ctrlrange[self._frog_aid, 0]),
                hi=float(m.actuator_ctrlrange[self._frog_aid, 1]))
            if self.servo_model == "bam":
                max_delay = (float(m.actuator_dynprm[self._frog_aid, 0])
                             * max(1.0, self.dr_config.actuator_delay_range[1]))
                assert max_delay < (utils_bam.GOAL_HISTORY - 1) * m.opt.timestep, (
                    f"frog command delay up to {max_delay * 1e3:.1f} ms needs a longer "
                    f"utils_bam.GOAL_HISTORY than {utils_bam.GOAL_HISTORY} substeps")
        else:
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
        # from proprioception (qpos/qvel) and the history
        # blocks. The poses are still simulated and still drive the reward,
        # termination and scripted reference; they're just not observed.
        measured = {
            "qpos": int(self._obs_qpos_idxs.shape[0]),
            "qvel": int(self._obs_qvel_idxs.shape[0]),
        }
        if observe_poses:
            # sound_box_rel(3), rel_quat(4), frog/tip/mid_rel(3 each)
            measured["pose"] = 16
        if observe_bow_height:
            # bow hair midpoint's height above the sound box top -- see
            # `_bow_height_above_box`. A single scalar, so unlike "pose" it's
            # independent of `observe_poses`.
            measured["bow_height"] = 1
        self.obs_layout = {
            **measured,
            "desired_velocity": 1,
            "desired_pressure": 1,
            "forbidden_dist": 1,
            "frog_torque": 1,
            **({"audio_quality": 1} if observe_audio_quality else {}),
            "action_history": n_stack * self.action_size,
        }

        # Observation noise, over the measurement prefix of the layout above.
        noise_specs = {**DEFAULT_OBS_NOISE, **(obs_noise or {})}
        if not observe_poses:
            noise_specs.pop("pose", None)
        if not observe_bow_height:
            noise_specs.pop("bow_height", None)
        self.obs_noise = utils_noise.ObsNoise(
            sizes=measured, specs=noise_specs, scale=obs_noise_scale,
        )

        # Privileged (critic-only) observation -- see `_privileged_obs`.
        # Only the DR entries that actually vary are included: the
        # randomized fields cover whole model arrays (every geom's friction,
        # every body's mass), most of which DR never touches. Which entries
        # vary is fixed by the model and `dr_config`, so it's probed once
        # here from a few draws rather than hand-listed.
        self._priv_dr_keys, self._priv_dr_idxs = self._probe_varying_dr()
        self.privileged_layout = {
            "qpos": int(self._obs_qpos_idxs.shape[0]),
            "qvel": int(self._obs_qvel_idxs.shape[0]),
            "pose": 16,
            # bow_a_force_ema, bow_vel_ema, contact_steps, true audio logit
            "contact_state": 4,
            "audio_calib": 2,
            # offset(3), rot(4), duration(1) -- ravel order of the dict
            "erhu_drift": 8,
            "dr_params": int(self._priv_dr_idxs.shape[0]),
        }

    def _probe_varying_dr(self, n_draws: int = 8):
        """(sorted keys of `utils_dr.randomize_model`'s output, indices into
        their `ravel_pytree` vector that differ across draws). Empty when DR
        is disabled."""
        if not self.dr_config.enabled:
            return (), np.zeros((0,), dtype=np.int32)
        draw = lambda rng: utils_dr.randomize_model(
            self.mjx_model, rng, self.dr_config, self._dr_idxs)
        samples = jax.vmap(draw)(jax.random.split(jax.random.PRNGKey(0), n_draws))
        keys = tuple(sorted(samples))
        flat = jax.vmap(lambda s: ravel_pytree({k: s[k] for k in keys})[0])(samples)
        flat = np.asarray(flat)
        varying = np.nonzero(np.ptp(flat, axis=0) > 1e-9)[0].astype(np.int32)
        return keys, varying

    @property
    def privileged_obs_size(self) -> int:
        return sum(self.privileged_layout.values())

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
    def pipeline_step(self, data: mjx.Data, action: jax.Array, model: mjx.Model = None,
                      frog_tau: jax.Array = None) -> mjx.Data:
        """`MjxEnv.pipeline_step`, through the BAM servo model when it is
        active -- `data.ctrl` (the previous goals) feeds its command delay.

        With `frog_tau` (N*m) and a position-servo frog, the frog's entry of
        `action` is ignored: its goal is recomputed from the present hinge
        angle every substep (`utils_envs.torque_servo_goal`) -- see the class
        docstring."""
        model = self.mjx_model if model is None else model
        frog = self._frog_loop if (frog_tau is not None and self._frog_is_servo) else None
        if self.servo_model == "bam":
            return utils_bam.bam_pipeline_step(
                model, data, action, self.n_frames, self._bam_idx, self._bam_params,
                frog=frog, frog_tau=frog_tau)
        if frog is None:
            return super().pipeline_step(data, action, model=model)

        def substep(d, _):
            g = torque_servo_goal(d.qpos[frog.qadr], frog_tau, frog.kp, frog.max_err, frog.lo, frog.hi)
            return mjx.step(model, d.replace(ctrl=action.at[frog.aid].set(g))), None

        data, _ = jax.lax.scan(substep, data, None, length=self.n_frames)
        return data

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

    def _bow_height_above_box(self, data: mjx.Data) -> jax.Array:
        """Signed distance (m) from the top of the sound box up to the bow
        hair's midpoint: positive = bow above the box top, 0 = on it,
        negative = below it.

        Measured in the `sound_box` body's frame. That frame isn't rotated
        relative to the erhu; only its cylinder geom is (zaxis="1 0 0"), so
        the cylinder's axis is the body's local x and the body's local z is
        the box's own "up". The top of the box -- the highest line of the
        curved surface the bow lies across -- is therefore local z = radius,
        along the whole axis. The distance tilts with the erhu (it is along
        the box's up, not world z), which is a few degrees at most under
        `utils_dr.sample_erhu_drift`.
        """
        _, _, mid, _ = self._bow_geometry(data)
        mid_local = self._relative(mid, self._sound_box_id, data)
        return mid_local[2] - self._sound_box_radius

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
        """Total normal force between the bow hair and the A-string (N).

        MJX often resolves one hair/string touch as two contact points that
        share the load, so this sums the normal component over every
        hair/A contact -- the force the string actually feels, and what the
        hinge torque balances. (Taking the largest single point instead
        under-reads it by a pose-dependent ~40%, so a policy trained on that
        would press ~1.6x too hard on the real string.)
        """
        contact = _get_contact(data)
        g1, g2 = contact.geom[:, 0], contact.geom[:, 1]
        is_pair = (
            (g1 == self._bow_hair_geom_id) & (g2 == self._string_a_geom_id)
        ) | (
            (g2 == self._bow_hair_geom_id) & (g1 == self._string_a_geom_id)
        )
        fn = jp.stack([
            mjx_support.contact_force(model, data, i)[0]
            for i in range(self._ncon)
        ])
        return jp.sum(jp.where(is_pair, jp.maximum(fn, 0.0), 0.0))

    def _audio_quality_logit(self, force: jax.Array, vel: jax.Array) -> jax.Array:
        """Logit of `_audio_quality`, (F - F_b(v)) / w."""
        f_b = jp.maximum(self.audio_force_floor, self.audio_force_per_speed * jp.abs(vel))
        return (force - f_b) / self.audio_width

    def _audio_quality(self, force: jax.Array, vel: jax.Array,
                       calib: Dict[str, jax.Array] = None) -> jax.Array:
        """Probability that the stroke sounds bad from too much bow pressure.

        Schelleng's upper bow-force limit grows with bow speed: above it the
        string can't release from the hair each cycle and the tone breaks
        into a raucous crunch. Modelled as a breakdown force
            F_b(v) = max(F_floor, k * |v|)
        and a soft threshold s = sigmoid((F - F_b) / w). The defaults come
        from synthesis.py's acoustic model: k = force_ref / speed_ref
        (3 N / 0.12 m/s) puts F_b at the synth's pressure ceiling at full
        bow speed. On hardware a sound classifier supplies this signal.

        `force` and `vel` are the low-pass filtered bow_a_force_ema /
        bow_vel_ema (N, m/s), so both up- and down-bows count the same.

        `calib` (`info["audio_calib"]`, see `utils_dr.sample_audio_calib`)
        models the classifier's miscalibration: sigmoid(a * logit + b). The
        observation uses it; the logged metric is the true value (calib=None).
        """
        logit = self._audio_quality_logit(force, vel)
        if calib is not None:
            logit = calib["gain"] * logit + calib["bias"]
        return jax.nn.sigmoid(logit)

    # ------------------------------------------------------------------
    def reset(self, rng: jax.Array) -> State:
        rng, env_rng, traj_rng, noise_rng = jax.random.split(rng, 4)
        # `rng` is otherwise unused below; drawn from it rather than adding a
        # fifth split, so the existing streams keep their draws.
        audio_rng = rng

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
            # This episode's audio-classifier calibration (a, b) -- see
            # `_audio_quality`.
            "audio_calib": utils_dr.sample_audio_calib(audio_rng, self.dr_config),
            "action_history": jp.zeros((self.n_stack, self.action_size)),
            # Commanded bow_frog_hinge torque (N*m) -- see the class docstring.
            "frog_tau": jp.asarray(0.0),
            "prev_bow_mid_local": self._relative(mid, self._erhu_root_id, data),
            "contact_steps": jp.asarray(0.0),
            "bow_a_force_ema": jp.asarray(0.0),
            "bow_vel_ema": jp.asarray(0.0),
            # Scripted reference bow-stroke state, seeded from the bow's
            # real measured position -- see `init_traj_info` above for
            # which backend is active.
            **init_traj_info(
                traj_rng, self._bow_stroke_position(data), self.traj_v_limit,
                self.traj_p_min, self.traj_p_max, self.traj_period_range,
            ),
            # This step's observation noise, plus the rng and pink-noise
            # state behind it -- see `utils_noise` and `_get_obs`.
            **utils_noise.init_noise_info(self.obs_noise, noise_rng),
        }
        obs = self._get_obs(data, info, model)
        info["privileged_obs"] = self._privileged_obs(data, info)
        reward, done = jp.asarray(0.0, dtype=jp.float32), jp.asarray(0.0, dtype=jp.float32)
        # metrics dict must match step()'s structure so wrappers that scan
        # over state (e.g. EpisodeWrapper's action_repeat) see a consistent
        # pytree between the initial carry and the scanned output.
        metrics = {
            "joint_positions": data.qpos,
            "max_contact_force": jp.asarray(0.0, dtype=jp.float32),
            "bow_a_force": jp.asarray(0.0, dtype=jp.float32),
            "bow_a_force_ema": jp.asarray(0.0, dtype=jp.float32),
            "bow_velocity": jp.asarray(0.0, dtype=jp.float32),
            "bow_vel_ema": jp.asarray(0.0, dtype=jp.float32),
            "velocity_error": jp.asarray(0.0, dtype=jp.float32),
            "pressure_error": jp.asarray(0.0, dtype=jp.float32),
            "audio_quality": jp.asarray(0.0, dtype=jp.float32),
            "contact": jp.asarray(0.0, dtype=jp.float32),
            "bow_height": self._bow_height_above_box(data).astype(jp.float32),
            "reward_terms": {name: jp.asarray(0.0, dtype=jp.float32) for name in self.reward_weights},
        }
        return State(data, obs, reward, done, metrics, info)

    def _pose_block(self, data: mjx.Data) -> jax.Array:
        """The 16-wide erhu/bow pose block: sound_box_rel(3), rel_quat(4),
        frog/tip/mid_rel(3 each)."""
        sound_box_rel = self._relative(data.xpos[self._sound_box_id], self._base_id, data)

        frog, tip, mid, _ = self._bow_geometry(data)
        frog_rel = self._relative(frog, self._erhu_root_id, data)
        tip_rel = self._relative(tip, self._erhu_root_id, data)
        mid_rel = self._relative(mid, self._erhu_root_id, data)

        bow_quat = mat_to_quat(data.xmat[self._bow_link1_id].reshape(3, 3))
        erhu_quat = mat_to_quat(data.xmat[self._erhu_root_id].reshape(3, 3))
        rel_quat = quat_mul(quat_conj(erhu_quat), bow_quat)
        return jp.concatenate([sound_box_rel, rel_quat, frog_rel, tip_rel, mid_rel])

    def _privileged_obs(self, data: mjx.Data, info: Dict[str, Any]) -> jax.Array:
        """Critic-only observation: noise-free simulator state the policy
        can't see but has to infer from history -- true proprioception, the
        erhu/bow poses (whatever `observe_poses` says), contact/audio state
        and this episode's randomization. Layout: `privileged_layout`.

        Only a training-time critic (agents/recurrent_ppo_agent.py) reads
        it, so hardware never needs to produce it."""
        if self._priv_dr_keys:
            dr_flat, _ = ravel_pytree({k: info["dr_params"][k] for k in self._priv_dr_keys})
            dr_flat = dr_flat[self._priv_dr_idxs]
        else:
            dr_flat = jp.zeros((0,))
        drift_flat, _ = ravel_pytree(info["erhu_drift"])
        contact_state = jp.stack([
            info["bow_a_force_ema"],
            info["bow_vel_ema"],
            info["contact_steps"],
            self._audio_quality_logit(info["bow_a_force_ema"], info["bow_vel_ema"]),
        ])
        calib = jp.stack([info["audio_calib"]["gain"], info["audio_calib"]["bias"]])
        return jp.concatenate([
            data.qpos[self._obs_qpos_idxs],
            data.qvel[self._obs_qvel_idxs],
            self._pose_block(data),
            contact_state,
            calib,
            drift_flat,
            dr_flat,
        ]).astype(jp.float32)

    def _get_obs(self, data: mjx.Data, info: Dict[str, Any], model: mjx.Model = None) -> jax.Array:
        model = self.mjx_model if model is None else model
        # qpos/qvel include the bow_frog_hinge -- see the
        # `_obs_qpos_idxs`/`_obs_qvel_idxs` comment in __init__.
        qpos = data.qpos[self._obs_qpos_idxs]
        qvel = data.qvel[self._obs_qvel_idxs]

        # Erhu/bow pose blocks, only when `observe_poses` -- see the
        # `obs_layout` comment in __init__.
        pose = [self._pose_block(data)] if self.observe_poses else []
        bow_height = ([jp.reshape(self._bow_height_above_box(data), (1,))]
                      if self.observe_bow_height else [])

        bow_x = self._bow_stroke_position(data)
        desired_velocity, desired_pressure = desired_velocity_and_pressure(
            data, info, bow_x, self.traj_v_limit, self.traj_p_min, self.traj_p_max
        )
        forbidden_dist = forbidden_area_distance(model, data)

        obs = jp.concatenate([
            qpos, qvel,
            *pose,
            *bow_height,
            jp.reshape(desired_velocity, (1,)), jp.reshape(desired_pressure, (1,)),
            jp.reshape(forbidden_dist, (1,)),
            # Commanded bow_frog_hinge torque (N*m) that action[5] is a
            # delta on -- without it the policy can't know the state its
            # torque action integrates (MDP property). Exact, not noised:
            # it's a commanded state the controller knows, like
            # action_history.
            jp.reshape(info["frog_tau"], (1,)),
            # Bad-stroke probability -- see `_audio_quality`. Through this
            # episode's randomized classifier calibration, no per-step noise;
            # on hardware it comes from the sound classifier.
            *([jp.reshape(self._audio_quality(info["bow_a_force_ema"], info["bow_vel_ema"],
                                              info["audio_calib"]), (1,))]
              if self.observe_audio_quality else []),
            info["action_history"].reshape(-1),
        ])
        # Sensor noise, covering the measurement blocks above (everything up
        # to `desired_velocity`) -- drawn once per step into info so the
        # observation stays a pure function of (data, info).
        if self.obs_noise.size:
            obs = obs.at[:self.obs_noise.size].add(info["obs_noise"])
        return obs

    # ------------------------------------------------------------------
    # Per-step kinematics shared across reward/termination terms, computed
    # once so each reward-category function below stays cheap and self-
    # contained.
    # ------------------------------------------------------------------
    def _step_kinematics(self, data: mjx.Data, info: Dict[str, Any], model: mjx.Model) -> Dict[str, jax.Array]:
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
        # `info` still holds this step's (pre-resample) segment, so this is
        # exactly the arrival `maybe_resample_traj` acts on at the end of step().
        reached = traj_segment_reached(info, bow_x, self.traj_margin)
        bow_height = self._bow_height_above_box(data)

        return dict(
            reached=reached,
            bow_height=bow_height,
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

    def _reward_bow_point(self, k: Dict[str, jax.Array]) -> jax.Array:
        """Sparse bonus on the step the bow reaches the current segment's
        target bow point (the same arrival test that triggers resampling).
        Gated on hair/string contact so lifting the bow and sliding it over
        doesn't pay. Each new target is >= utils_traj._MIN_STROKE away, so
        every bonus takes real travel."""
        return jp.where(k["reached"] & (k["touching"] > 0), 1.0, 0.0)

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
        """Bow should ride at the top surface of (the curve top surface of)
        the sound box -- see `_bow_height_above_box`."""
        err = k["bow_height"] / self._sound_box_radius
        return 1.0 / (1.0 + jp.square(err))

    def _reward_contact_penalty(self, k: Dict[str, jax.Array]) -> jax.Array:
        """Penalize the largest contact force in the scene above the soft
        safety threshold `f_safe`."""
        return jp.maximum(-1, -jp.square(jp.maximum(0.0, k["max_contact_force"] - self.f_safe)))

    def _reward_sound(self, k: Dict[str, jax.Array]) -> jax.Array:
        """Penalize a bad-sounding (over-pressed) stroke: -s, with s the
        *true* bad-stroke probability (`_audio_quality` without the
        per-episode classifier miscalibration the observation carries), so
        tracking a reference that asks for too much pressure for its speed
        still costs."""
        return -self._audio_quality(k["bow_a_force_ema"], k["bow_vel_ema"])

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
            "bow_point": self._reward_bow_point(k),
            "action_smoothness": self._reward_action_smoothness(action, info),
            "bow_flat": self._reward_bow_flat(data, k),
            "bow_touch": self._reward_bow_touch_box(data, k),
            "contact_penalty": self._reward_contact_penalty(k),
            "sound": self._reward_sound(k),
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
        # (rad), clamped to their ctrlrange (the joint range). action[5]: a
        # delta on the commanded frog torque held in info (N*m), clamped to
        # +-max_frog_torque. A <motor> frog takes that torque as its ctrl; a
        # position-servo frog's goal is set from it every physics substep
        # inside `pipeline_step` (see the class docstring), so its ctrl entry
        # here just carries the last goal through.
        frog_tau = jp.clip(
            state.info["frog_tau"] + action[self._frog_aid] * self.max_frog_torque_delta,
            -self.max_frog_torque, self.max_frog_torque)
        ctrl = prev_data.ctrl + jp.concatenate([
            action[:self._frog_aid] * self.max_ctrl_delta, jp.zeros(1)])
        if not self._frog_is_servo:
            ctrl = ctrl.at[self._frog_aid].set(frog_tau)
        ctrl = jp.clip(ctrl, self._ctrl_lo, self._ctrl_hi)

        data = self.pipeline_step(prev_data, ctrl, model=model,
                                  frog_tau=frog_tau if self._frog_is_servo else None)

        info: Dict[str, Any] = state.info.copy()
        k = self._step_kinematics(data, info, model)

        terminated = self._termination(data, k)
        terms = self._reward_terms(data, k, action, info, terminated)
        reward = sum(self.reward_weights[name] * term for name, term in terms.items())
        reward = reward.astype(jp.float32)

        done = terminated.astype(jp.float32)

        info["frog_tau"] = frog_tau
        info["action_history"] = jp.concatenate(
            [info["action_history"][1:], action[None, :]], axis=0
        )
        info["prev_bow_mid_local"] = k["mid_local"]
        info["contact_steps"] = k["contact_steps"]
        info["bow_a_force_ema"] = k["bow_a_force_ema"]
        info["bow_vel_ema"] = k["bow_vel_ema"]
        # Draw this step's sensor noise -- see `DEFAULT_OBS_NOISE`.
        info.update(utils_noise.step_noise_info(info, self.obs_noise))

        obs = self._get_obs(data, info, model)
        info["privileged_obs"] = self._privileged_obs(data, info)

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
            margin=self.traj_margin,
        )

        metrics = {
            "joint_positions": data.qpos,
            "max_contact_force": k["max_contact_force"],
            "bow_a_force": k["bow_a_force"],
            "bow_a_force_ema": k["bow_a_force_ema"],
            "bow_velocity": k["lateral_vel"],
            "bow_vel_ema": k["bow_vel_ema"],
            "velocity_error": k["lateral_vel"] - k["desired_velocity"],
            "pressure_error": k["bow_a_force_ema"] - k["desired_pressure"],
            "audio_quality": self._audio_quality(k["bow_a_force_ema"], k["bow_vel_ema"]).astype(jp.float32),
            "contact": k["touching"].astype(jp.float32),
            "bow_height": k["bow_height"].astype(jp.float32),
            "reward_terms": terms,
        }

        return State(data, obs, reward, done, metrics, info)

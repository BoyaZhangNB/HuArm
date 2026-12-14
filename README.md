# HuArm
A robot arm that plays Erhu

## Action Space

`ErhuEnv.action_size` is `nu = 6`, one dim per actuator in
[arm.xml](huarm/arm.xml)'s `<actuator>` order, each in `[-1, 1]` (see
`ErhuEnv`'s class docstring):

| Dim | Actuator | Description |
|---|---|---|
| 0-4 | `joint1, joint2, joint5, joint3, joint4` position servos | *Delta* on the servo targets held in `data.ctrl`, scaled by `max_ctrl_delta` (0.05 rad/step, i.e. 1.25 rad/s) and clamped to the ctrlrange of ±3.14 rad. A zero action holds the current target |
| 5 | `bow_frog_motor` (torque motor on `bow_frog_hinge`) | *Delta* on the hinge torque held in `data.ctrl`, scaled by `max_frog_torque_delta` (0.02 N·m/step) and clamped to the motor's ctrlrange of ±1 N·m (`max_frog_torque`). Reset zeroes it, so each episode starts with a passive hinge |

## Observation Space

Built by `ErhuEnv._get_obs` (see [erhu_env.py](envs/erhu_env.py)) as a single
flat vector via `jp.concatenate`, in this order. Dims are for the current
model (`nq=6`, `nv=6`, `nu=6`, `n_stack=3`, `action_size=6`),
giving a total observation size of **35** by default, or **51** with
`observe_poses: true` (one less of each with `observe_audio_quality: false`;
verified via `ErhuEnv.observation_size` / `state.obs.shape`).

**No erhu or bow pose by default.** `ErhuEnv(observe_poses=False)` (the
default) leaves out the five pose blocks marked *(pose)* below, so the policy
gets no sound-box position and no bow position or orientation relative to the
instrument. It has to work out where the erhu is, and where the bow sits on
it, from proprioception and the action history. The poses
are still simulated and still drive the reward, termination and scripted
reference; they are just not observed. Set `observe_poses: true` in a config's
`env:` block to put them back, e.g. as a baseline to compare against. The block
offsets come from `ErhuEnv.obs_layout` / `ErhuEnv.obs_offset(name)`, which
teleop.py and inference.py read instead of hardcoding indices.

Demos and checkpoints recorded with a different layout (e.g. with the pose
blocks, 51-dim, or from before `audio_quality` was added, 34-dim) won't load
into a default (35-dim) env; `train.py` / `bc/train_bc.py` assert on the
mismatch.

The model has 6 joints (`joint1, joint2, joint5, joint3, joint4,
`bow_frog_hinge`). `bow_frog_hinge` is unsprung and driven only by its torque
motor (action dim 5). That motor is an STS3215 used for torque, so its encoder
still reads the hinge angle: `qpos` covers all `nq` joints, so the policy has
the full chain from base to bow and can work out where the bow is. `qvel`
covers the same joints (`ErhuEnv._obs_qpos_idxs` / `_obs_qvel_idxs`).
The torque the hinge is being driven with is observed too (`frog_torque`).

| Component | Dim | Description |
|---|---|---|
| `qpos` | 6 | Joint positions, including the `bow_frog_hinge` servo's angle (`nq`) |
| `qvel` | 6 | Joint velocities of the same encoder-backed joints |
| `sound_box_rel` | 3 | Sound box position, relative to base *(pose)* |
| `rel_quat` | 4 | Bow orientation quaternion, relative to erhu root *(pose)* |
| `frog_rel` | 3 | Bow frog position, relative to erhu root *(pose)* |
| `tip_rel` | 3 | Bow tip position, relative to erhu root *(pose)* |
| `mid_rel` | 3 | Bow midpoint position, relative to erhu root *(pose)* |
| `desired_velocity` | 1 | Target bow velocity |
| `desired_pressure` | 1 | Target bow pressure |
| `forbidden_dist` | 1 | Distance to forbidden bowing area |
| `frog_torque` | 1 | Current `bow_frog_hinge` motor torque command (`data.ctrl[5]`), N·m in [-1, 1] -- the state `action[5]` is a delta on; exact, no noise |
| `audio_quality` | 1 | Probability of a bad (over-pressed) stroke, in (0, 1) -- `sigmoid((F - F_b(v)) / w)`, see below; no per-step noise, but miscalibrated per episode (see Domain Randomization). Omitted with `observe_audio_quality: false` |
| `action_history` | 18 | Last `n_stack=3` actions, flattened (`3 x action_size=6`) |
| **Total** | **35** (51 with `observe_poses`) | |

**Audio quality.** On the hardware a sound classifier reports how likely the
current stroke is to sound broken from too much bow pressure; in sim the same
signal is computed from the filtered bow-hair/A-string force `F`
(`bow_a_force_ema`, N) and lateral bow speed `v` (`bow_vel_ema`, m/s), after
Schelleng's upper bow-force limit, which grows with bow speed:

    F_b(v) = max(F_floor, k * |v|)
    s      = sigmoid((F - F_b(v)) / w)

| Param (`ErhuEnv` kwarg) | Default | Source |
|---|---|---|
| `audio_force_floor` (F_floor) | 2.0 N | Breakdown force for slow strokes (speed <= 0.08 m/s) |
| `audio_force_per_speed` (k) | 25 N/(m/s) | `synthesis.BowMapping`'s `force_ref / speed_ref` = 3 N / 0.12 m/s: breakdown hits the synth's pressure ceiling at full bow speed. With its lower Schelleng slope (`min_force_per_speed` = 12) the playable window is F_max/F_min ≈ 2.1 |
| `audio_width` (w) | 0.25 N | 10-90 % transition over ≈ 1.1 N around F_b |

So F_b is 2 N at rest and up to 0.08 m/s, 3 N at 0.12 m/s and 3.75 N at
`traj_v_limit` (0.15 m/s); `s` ≈ 0.0003 at reset. The true `s` is logged as `metrics["audio_quality"]`;
the observed value goes through a per-episode randomized classifier
calibration (see Domain Randomization). Note the
scripted reference samples pressure (up to `traj_p_max` = 3 N) independently of velocity,
so a slow, heavy reference stroke is itself "bad" by this measure.

Observation noise is added to the measurement blocks -- `qpos`, `qvel`
and, when observed, the five pose blocks -- i.e. the first
12 entries (28 with `observe_poses`). The reference
values (`desired_*`, `forbidden_dist`, `frog_torque`) stay exact, being commands rather
than measurements; `audio_quality` gets no per-step noise, only its per-episode calibration. `action_history` is exact, since actions are known. See the Domain Randomization section below.

## Domain Randomization

Both halves are drawn fresh every `reset()` and can be tuned per training
run through `ErhuEnv`'s `dr_config` / `obs_noise` / `obs_noise_scale`
arguments (i.e. from a config's `env:` block).

**Physics** -- [envs/utils_dr.py](envs/utils_dr.py), carried through the
episode in `state.info["dr_params"]` and merged onto the base model by
`ErhuEnv.effective_model`:

| What | How |
|---|---|
| Bow weight | One factor for the whole bow assembly (mass and inertia together), on top of the per-body mass jitter applied to the rest of the model |
| Actuator params | Position-servo gains `kp`/`kv` and the first-order filter time constant that stands in for actuation delay, per actuator. The `kp` factor also scales the frog motor's torque constant (it has no position/velocity term or filter, so the `kv` and delay factors are no-ops there) |
| Erhu placement | Drawn from the pre-solved pose pool (`utils_envs.build_erhu_pose_pool`), then drifted slowly across the episode: a cylinder is drawn around the instrument, one point sampled on each end cap, and the erhu walks toward the pose that best fits its top/bottom centres to them |
| Bow placement | Start pose comes with the drawn pool entry; the reference stroke it is scored against is resampled continuously by [utils_traj.py](envs/utils_traj.py) |
| Contact params | `solref` (time constant, damping ratio) and `solimp` (`d0`, `d1`, width) on the bow-hair/string pairs only -- the contact that is the task; every other contact in the scene is a backstop the bow should never reach |
| String friction | Sliding friction of the bow-hair/string pairs (and the string geoms), on an extra factor of its own on top of the per-element friction jitter |
| Joint damping | Per-dof factor |

The drifted pose *is* the erhu's real pose: it goes into the model, so MJX
recomputes the instrument's kinematics from it and every consumer --
observations, contacts, the reference stroke's bow position, the reward
terms -- reads it back out of `data`, all seeing the same pose within a
step. Bow velocity is differenced in the erhu's own frame for the same
reason (`prev_bow_mid_local`): a stroke is motion of the hair relative to
the strings, so an instrument sliding under a stationary bow counts as
bowing, and a world-frame difference would miss it.

**Observations** -- [envs/utils_noise.py](envs/utils_noise.py), drawn into
`state.info["obs_noise"]` each step and added to the observation by
`_get_obs`. `qpos`, `qvel` and pose carry independent standard
deviations, each as a per-step read error (white) plus a slowly drifting
bias (pink, an Ornstein-Uhlenbeck process). `corrupt` and `block_noise` are
implemented there too, for discrete and image observations this env does
not currently have.

**Audio classifier calibration** -- `utils_dr.sample_audio_calib`, drawn once
per episode into `state.info["audio_calib"]`. A real sound classifier is
never perfectly calibrated, so the observed `audio_quality` is
`s_obs = sigmoid(a * logit + b)` with `logit = (F - F_b(v)) / w`, where
`a ~ U(0.9, 1.1)` (`dr_config.audio_logit_gain_range`: classifier over/under
confident) and `b ~ U(-0.1, 0.1)` (`audio_logit_bias_range`: classifier
biased toward calling strokes bad/good). `metrics["audio_quality"]` stays the
true, uncalibrated `s`. `dr_config: {enabled: false}` sets `a = 1, b = 0`.

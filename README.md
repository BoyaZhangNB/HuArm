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
model (`nq=6`, `nv=6`, `nu=6`, force dim `1`, `n_stack=3`, `action_size=6`),
giving a total observation size of **43** by default, or **59** with
`observe_poses: true` (verified via `ErhuEnv.observation_size` /
`state.obs.shape`).

**No erhu or bow pose by default.** `ErhuEnv(observe_poses=False)` (the
default) leaves out the five pose blocks marked *(pose)* below, so the policy
gets no sound-box position and no bow position or orientation relative to the
instrument. It has to work out where the erhu is, and where the bow sits on
it, from proprioception, the bow-mount force and the history blocks. The poses
are still simulated and still drive the reward, termination and scripted
reference; they are just not observed. Set `observe_poses: true` in a config's
`env:` block to put them back, e.g. as a baseline to compare against. The block
offsets come from `ErhuEnv.obs_layout` / `ErhuEnv.obs_offset(name)`, which
teleop.py and inference.py read instead of hardcoding indices.

Demos and checkpoints recorded with the pose blocks are 52-dim and won't load
into a default (43-dim) env; `train.py` / `bc/train_bc.py` assert on the
mismatch.

The model has 6 joints (`joint1, joint2, joint5, joint3, joint4,
`bow_frog_hinge`). `bow_frog_hinge` is unsprung and driven only by its torque
motor (action dim 5). That motor is an STS3215 used for torque, so its encoder
still reads the hinge angle: `qpos` covers all `nq` joints, so the policy has
the full chain from base to bow and can work out where the bow is. `qvel`
leaves the hinge out (`nv - 1`; `ErhuEnv._obs_qpos_idxs` / `_obs_qvel_idxs`).
The torque the hinge is being driven with is observed too (`frog_torque`).

| Component | Dim | Description |
|---|---|---|
| `qpos` | 6 | Joint positions, including the `bow_frog_hinge` servo's angle (`nq`) |
| `qvel` | 5 | Joint velocities, excluding `bow_frog_hinge` (`nv - 1`) |
| `sound_box_rel` | 3 | Sound box position, relative to base *(pose)* |
| `rel_quat` | 4 | Bow orientation quaternion, relative to erhu root *(pose)* |
| `frog_rel` | 3 | Bow frog position, relative to erhu root *(pose)* |
| `tip_rel` | 3 | Bow tip position, relative to erhu root *(pose)* |
| `mid_rel` | 3 | Bow midpoint position, relative to erhu root *(pose)* |
| `current` | 6 | Each servo's present current (A), actuator order: `|actuator_force| / kt` (motor torque after back-EMF and the force limit, `kt` = bam's 2.26 N·m/A output-referred, `servo_kt` to override), noised, then rectified and quantized to the STS3215 register's 6.5 mA LSB like the hardware reading (`ErhuEnv._present_current`) |
| `force` | 1 | Uni-directional bow/arm contact force: the raw 3-axis `bow_arm_contact` sensor reading, rotated to world and projected onto the arm's last-link axis (`ErhuEnv._axial_force`) |
| `desired_velocity` | 1 | Target bow velocity |
| `desired_pressure` | 1 | Target bow pressure |
| `forbidden_dist` | 1 | Distance to forbidden bowing area |
| `frog_torque` | 1 | Current `bow_frog_hinge` motor torque command (`data.ctrl[5]`), N·m in [-1, 1] -- the state `action[5]` is a delta on; exact, no noise |
| `action_history` | 18 | Last `n_stack=3` actions, flattened (`3 x action_size=6`) |
| `force_history` | 3 | Last `n_stack=3` force readings as observed (noise included), flattened (`3 x force_dim=1`) -- the newest entry is this step's, so it repeats the `force` slot above |
| **Total** | **43** (59 with `observe_poses`) | |

Observation noise is added to the measurement blocks -- `qpos`, `qvel`,
`current`, `force` and, when observed, the five pose blocks -- i.e. the first
18 entries (34 with `observe_poses`). `current` is quantized *after* its noise
is added, as the servo's register would be. The reference
values (`desired_*`, `forbidden_dist`, `frog_torque`) stay exact, being commands rather
than measurements. The history blocks get no *second* noise draw, but
`force_history` is not clean either: it stores each step's force as it was
observed, noise included, so the history a policy reads in training is the
same kind of signal a real sensor's history gives it. `action_history` is
exact, since actions are known. See the Domain Randomization section below.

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
`_get_obs`. `qpos`, `qvel`, pose, `current` and `force` carry independent standard
deviations, each as a per-step read error (white) plus a slowly drifting
bias (pink, an Ornstein-Uhlenbeck process). `corrupt` and `block_noise` are
implemented there too, for discrete and image observations this env does
not currently have.

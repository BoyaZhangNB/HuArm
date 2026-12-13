# HuArm hardware

Six Feetech STS3215 servos on one bus (`/dev/cu.usbmodem5B910265991`, 1 Mbaud,
`scservo_sdk`). Position is a 12-bit encoder: 4096 ticks per turn, 0.0879° per tick.

**All six are the 12 V STS3215** (30 kg·cm), powered at 12 V. None are the 7.4 V
(19.5 kg·cm) model, so use only 12 V figures and the 12 V BAM fit
(`huarm/actuators/feetech_sts3215_12V_m6.json`). The 7.4 V datasheet doesn't apply.

### Torque constant (KT): unresolved

The sim (`ErhuEnv.servo_kt`) and `sts_servo.STS3215_KT` both use BAM's
**kt = 2.26 N·m/A** (output-referred). The 12 V vendor listings disagree by
about 2x:

| Source | Stall torque | Stall current | Implied KT |
|---|---|---|---|
| BAM m6 fit (12 V) | 12 · 0.97 · kt/R = 6.33 N·m | 12 · 0.97 / R = 2.80 A | **2.26 N·m/A** |
| 12 V listings (RobotShop, DFRobot) | 30 kg·cm = 2.94 N·m | 2.7 A | **1.09 N·m/A** |

Both agree on the stall current, about 2.7–2.8 A. They disagree on the torque that
current produces. The BAM figure extrapolates past its fit, since the fit isn't
taken at stall. The datasheet figure is net output after gearbox losses, and the
"stall current" may be measured on the supply side. Neither settles it, and I
couldn't get Feetech's own 12 V datasheet.

**Measure it.** Hold servo 3 still against a known weight on a known lever arm.
Read the *motor* current, not the raw present current: addr 69 is the servo's
**supply** current, which is the motor current times the PWM duty (addr 60,
"present load", 0.1 %). Use I = I_supply / |duty| (`sts_servo.motor_current`;
`test_servo.py` prints both). KT = (m · g · r) / I. Dividing by the raw supply
current instead overstates KT by 1 / |duty|, which is about 3x at 30 % duty. Then set it in both
places, `servo_kt` in the training config and `--frog-kt` here. Keep them equal:
a wrong KT scales the policy's current observation and the torque that
`ServoTorque` produces by the same factor.

## Servo ↔ joint map

The MJCF joint names are from `huarm/arm_v2.xml`. Servos are listed from the base plate to the tip.

| Servo ID | MJCF joint       | Axis | XML range (°)  |
|---------:|------------------|------|----------------|
| 1        | `joint1`         | y    | -90 .. 90      |
| 2        | `joint2`         | y    | -180 .. 55     |
| 4        | `joint5`         | y    | -10 .. 112     |
| 5        | `joint3`         | z    | -110 .. 110    |
| 6        | `joint4`         | z    | -150 .. 150    |
| 3        | `bow_frog_hinge` | y    | -90 .. 90      |

Servo 3 drives the bow frog hinge. In the sim the hinge is driven by a torque
motor; on the hardware teleop drives it as a torque source too (open-loop
through its position loop, see **Bow frog torque** below).

## Measured range and calibration

Each joint was swept by hand from hard stop to hard stop with `plot_positions.py`.
Joint angle 0 is the XML zero pose, with the links straight. Where 0 sits within
each sweep is worked out from how the sweep compares with the XML joint range:

- **Span matches a symmetric XML range** (servos 1, 5 and 6): zero is the middle of the sweep.
- **Span doesn't match an asymmetric XML range** (servos 2 and 4): one XML limit is
  a real self-collision stop. Zero is measured from that stop, and the other end
  of the sweep lands wherever the measurement puts it.
  - `joint2`, XML -180..55°: the 55° limit is a collision on the CAD. The -180° limit
    is exactly -π, which looks like a cap rather than a measured stop. **55° is
    anchored at its stop**, so the sweep covers -196..55°.
  - `joint5`, XML -10..112°: per the XML comment, 112° is where link4 hits the base
    mount *with joint2 = 0*. That limit depends on the pose, so a hand sweep in
    another pose goes further. **-10° is anchored at its stop**, so the sweep
    covers -10..165.5°.

| Servo | Joint    | Swept ticks                  | Span   | XML range    | Zero at              | Swept range (q)  |
|------:|----------|------------------------------|--------|--------------|----------------------|------------------|
| 1     | `joint1` | 3709–4095 and 0–1726 (wraps) | 185.8° | ±90°         | mid-sweep → 670      | ±92.9°           |
| 2     | `joint2` | 36–2892                      | 251.1° | -180..55°    | 55° stop → 662 | -196.1..55°      |
| 4     | `joint5` | 800–2796                     | 175.5° | -10..112°    | -10° stop → 2682 | -10..165.5°      |
| 5     | `joint3` | 521–3066                     | 223.8° | ±110°        | mid-sweep → 1794     | ±111.9°          |
| 6     | `joint4` | 318–3742                     | 301.0° | ±150°        | mid-sweep → 2030     | ±150.5°          |
| 3     | `bow_frog_hinge` | 1998 only (not swept) | —     | ±120° (arm_v3) | 1998 (provisional)   | ±`--frog-range` (teleop 120°, inference 30°) |

All five arm servos turn opposite to the MJCF joint axes (`sign = -1`,
verified with `--monitor`): increasing ticks means decreasing joint angle. For
the anchored joints, that is what makes the low-tick end the stop (servo 2:
36 ticks = 55°; servo 4: 2796 ticks = -10°).

Teleop commands at most the intersection of the swept range, minus a 30-tick
(about 2.6°) margin at each stop, and the XML range:

| Joint    | Commanded range |
|----------|-----------------|
| `joint1` | -90..58.8°, see the servo 1 caveat |
| `joint2` | -180..52.4°     |
| `joint5` | -7.4..112°      |
| `joint3` | ±109.2°         |
| `joint4` | ±147.8°         |

These values are in `JOINTS` in `sts_servo.py`. Each joint stores the raw sweep and
an optional `anchor`, and the zero point is calculated from those.

### Caveats

- **Verify with the straight pose first.** Turn torque off with
  `mjpython hardware/teleop.py --monitor`, put the arm in the straight XML pose and
  check that every joint reads about 0°. The MuJoCo window mirrors the arm, so a
  joint that moves the wrong way on screen needs its sign flipped. If a joint reads backwards when you move it, flip its `sign`.
  The anchored joints show this clearly: a wrong sign on `joint2` puts zero
  1604 ticks (141°) away, and on `joint5` 1768 ticks (155°) away.
  If `joint2` reads about ±16° off with the correct sign, the -180° end was the
  real stop: change its anchor to `("min", -180.0)`.
- **Servo 1 wraps through 0/4095.** A position-mode servo moves between
  targets along the raw 0–4095 scale. Going from 100 to 4000, it turns the long way
  through 2048, which is the blocked side of the joint. To prevent that, `teleop.py`
  only commands the part of servo 1's sweep on the same side of 0 as its zero,
  ticks 0–1696. That loses about 34° at one end. To get the full range back, shift
  servo 1's position offset (EEPROM registers 31–32) or re-seat its horn so the
  sweep doesn't cross 0. Then re-measure.
- **`joint5`'s 112° limit depends on the pose** (link4 hits the base mount). Teleop
  keeps the XML's conservative 112° for every pose.
- **Servo 3 was not swept.** Teleop treats tick 1998 as frog angle 0 (unverified) with
  `sign = +1` (checked on the bench) and keeps its goals within `--frog-range`
  (±120° by default in teleop, matching arm_v3's sim hinge; ±30° in inference). Make
  sure the frog can physically reach ±120° from tick 1998 without hitting
  anything, or pass a smaller `--frog-range`. `--hold-frog` holds it at 1998 and ignores `torque`.

## Scripts

| Script              | Purpose |
|---------------------|---------|
| `sts_servo.py`      | Shared module: servo calibration (`JOINTS`, `FROG`), register helpers and `ServoTorque`, the torque loop below |
| `test_servo.py`     | `--scan`; `--id N` prints status; `--id N --torque T` runs torque control on one servo (type new torques while it runs) |
| `config_registers.py` | Read/write any servo register by name, e.g. `--id 3 P=4` or `--id 6 ID=1` (EEPROM writes are unlocked, locked and read back) |
| `plot_positions.py` | Live per-servo range bars: sweep joints by hand to measure their range |
| `teleop.py`         | Phone teleoperation of the real arm (see below) |

### `teleop.py`

This uses the same UDP position / TCP control protocol as the sim `teleop.py` at the
repo root, and reuses its receivers. Each loop does the following:

1. Take the operator offset (x, y, z) and rotate it into the phone's
   yaw-at-reset frame (see below). Then clip it to `--max-offset` and scale it.
2. Add it to the EE origin, which is the EE position when `reset` last arrived.
3. Solve damped-least-squares IK (`utils.jacobian_ik`) on the `arm_v2.xml`
   kinematics, with the joint ranges narrowed to the hardware limits above.
4. Limit each joint's change per loop to `--max-step` rad.
5. Convert the joint angles to ticks and send them to all servos in one sync-write.

**Movement axes.** Only the phone's heading at the moment you press reset
matters. ARKit reports position in a gravity-aligned frame, so tilting the phone
never changes the axes. On reset, the app records the phone's yaw (`heading`, sent in every
`PositionPacket`), and the script rotates (x, z) by `-heading`. Forward is
then the direction the phone's top edge pointed when reset was pressed (or the
back camera's direction if the phone was upright). Turning the phone afterwards
does not change the axes until the next reset. The sim `teleop.py` ignores `heading`.

**Bow frog torque.** The phone's `torque` field (N·m, clipped to
`--frog-max-torque`, default ±1 like the sim's `bow_frog_motor`) drives servo 3
as a torque source. The STS3215 only offers position control, so torque is made
open-loop through the servo's position loop (feedforward only; the current
register is too coarse to close a loop on, so it is only logged):

```
I_des  = tau_des / KT                       # KT = 2.26 N·m/A (BAM m6 kt, 12 V STS3215)
e      = I_des / stiffness                  # clipped to ±--frog-max-err
q_des  = q + e                              # goal offset from the present angle
```

The servo pushes with a current that grows with its position error, so
placing the goal `e` beyond the present angle gives the torque you ask for. The
stiffness comes from the BAM model in
`huarm/actuators/feetech_sts3215_12V_m6.json`, at zero velocity:
`vin · P · error_gain · error_gain_ratio / R = 12 · P · 0.166 · 1.074 / 4.158 Ω`.
At P = 32 (the arm servos) that is 37.2 N·m/rad, the same as `arm_v2.xml`.
Servo 3 runs at **P = 4**, which gives 2.06 A/rad (4.65 N·m/rad), so 1 N·m
needs a goal offset of about 12°. Teleop reads P from servo 3 at startup. Set it with
`python hardware/config_registers.py --id 3 P=4`. Friction, back-EMF and
model error are not corrected. `--frog-kt` and `--frog-stiffness`
override the model values. `torque = 0`, or a stopped
stream, puts the goal at the present angle, which leaves the hinge back-drivable like
the sim's passive hinge. The goal goes out every loop at max servo
speed/acceleration. On Ctrl-C the frog's goal is set to its present position.

`reset` re-reads the servos and re-arms the origin and the axes. Nothing teleports. When
`collect` is on, each step's measured and commanded joint angles and ticks, the
EE target and the raw operator packet are written to
`demonstrations/hardware/hw_demo_*.npz`.

```bash
mjpython hardware/teleop.py --monitor           # torque off; angles printed + mirrored in a MuJoCo window
python hardware/teleop.py --monitor --no-viewer # same, print only
python hardware/teleop.py --home      # move to the straight pose, then teleop
python hardware/teleop.py             # teleop from the current pose
```

Torque stays on when you exit, so the arm holds its last pose instead of dropping.

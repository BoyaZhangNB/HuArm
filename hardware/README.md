20 - 10 - 5 - 25 - 10 - bow

# HuArm hardware

Six Feetech STS3215 servos on one bus (`/dev/cu.usbmodem5B910265991`, 1 Mbaud,
`scservo_sdk`). Position is a 12-bit encoder: 4096 ticks per turn, 0.0879° per tick.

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

Servo 3 drives the bow frog hinge. It is position-controlled on the hardware,
but in the sim the hinge is driven by a torque motor.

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
| 3     | `bow_frog_hinge` | 1998 only (not swept) | —     | ±90°         | held at 1998         | —                |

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

These values are in `JOINTS` in `teleop.py`. Each joint stores the raw sweep and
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
- **Servo 3 was not swept.** Teleop holds it at 1998 and ignores the phone's
  `torque` field.

## Scripts

| Script              | Purpose |
|---------------------|---------|
| `test_servo.py`     | Bus scan plus a basic move and status read for one servo |
| `config_id.py`      | Change a servo's ID (writes EEPROM) |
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

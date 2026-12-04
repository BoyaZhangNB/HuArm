"""hardware/sts_servo.py -- HuArm's STS3215 servos: calibration, register
helpers and torque control through the position loop.

Shared by hardware/teleop.py (phone teleop) and hardware/test_servo.py
(bench tests of one servo). Only needs numpy and scservo_sdk.

Torque control (`ServoTorque`): the STS3215 only offers position control, so
a torque is made with closed-loop current control. The target current is
I_des = tau_des / KT, and the servo's goal is set to q_des = q + e, an offset
from its present angle q, so its own position loop pushes with that current.
e is a feedforward I_des / stiffness plus an integral of (I_des - I_meas)
read back from the servo's current register (addr 69, 6.5 mA per unit). KT
and the stiffness come from the BAM model of the 12 V STS3215
(huarm/actuators/feetech_sts3215_12V_m6.json) and the servo's P register
(set it with hardware/config_registers.py); the integral term trims out
whatever the model gets wrong.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scservo_sdk import COMM_SUCCESS

ROOT = Path(__file__).resolve().parent.parent

TICKS = 4096
RAD_PER_TICK = 2 * math.pi / TICKS
TICKS_PER_DEG = TICKS / 360
STOP_MARGIN = 30  # ticks (~2.6 deg) kept clear of each measured hard stop, so the servo never stalls on it

SMS_STS_P_COEF = 21            # EEPROM: position loop P
SMS_STS_TORQUE_ENABLE = 40
SMS_STS_PRESENT_POSITION = 56
SMS_STS_PRESENT_CURRENT = 69   # current draw, value * 6.5 mA
AMP_PER_CURRENT_UNIT = 0.0065

# BAM m6 identification of the 12 V STS3215 (the same model the sim's arm
# servos use; see huarm/arm_v2.xml). bam's servo model, at zero velocity:
#   duty = clip(err * P * error_gain * error_gain_ratio, +-max_pwm)
#   I    = vin * duty / R,   tau = kt * I       (kt output-referred, N*m/A)
# so in the linear range the servo's current per rad of position error is
#   vin * P * error_gain * error_gain_ratio / R   (A/rad)
# -- about 2.06 A/rad at P = 4 (and 37.2 N*m/rad at P = 32, arm_v2.xml's kp).
# Moving, back-EMF (kt * qvel / R) lowers the current; the integral term of
# ServoTorque absorbs that.
BAM = json.loads((ROOT / "huarm/actuators/feetech_sts3215_12V_m6.json").read_text())
BAM_VIN = 12.0
BAM_ERROR_GAIN = 0.166  # bam.feetech.actuator.STS3215Actuator's error_gain
STS3215_KT = BAM["kt"]  # N*m/A


def sts3215_stiffness(p_coef: int) -> float:
    """Current per rad of position error (A/rad) at firmware P = p_coef."""
    return BAM_VIN * p_coef * BAM_ERROR_GAIN * BAM["error_gain_ratio"] / BAM["R"]


# ---------------------------------------------------------------- calibration

@dataclass(frozen=True)
class Joint:
    """Calibration of one servo.

    `lo`/`hi` is the measured hand sweep in ticks (hard stop to hard stop).
    For a sweep that wraps through 0/4095, `hi` is unwrapped past 4095
    (servo 1: 3709 .. 1726 + 4096).

    Where zero (the straight-link XML pose) sits inside that sweep:
      anchor=None          -> the middle of the sweep. Used when the XML range
                              is symmetric and matches the measured span.
      anchor=("max", deg)  -> the stop at the joint's positive end is the XML
      anchor=("min", deg)     upper/lower limit `deg`; zero is measured from it.
    Which raw end is the "max" end depends on `sign`, so a wrong sign puts
    zero in a very different place -- the straight pose then reads far from
    0 deg in --monitor, which is how sign errors get caught.
    """
    name: str               # MJCF joint name in huarm/arm_v2.xml
    sid: int                # servo ID on the bus
    lo: int
    hi: int
    sign: int = 1           # +1 if increasing ticks = increasing MJCF angle (all arm joints are -1, verified with --monitor)
    anchor: tuple | None = None

    @property
    def zero(self) -> float:
        """Unwrapped tick at joint angle 0."""
        if self.anchor is None:
            return (self.lo + self.hi) / 2
        end, deg = self.anchor
        stop = self.hi if (end == "max") == (self.sign > 0) else self.lo
        return stop - self.sign * deg * TICKS_PER_DEG

    def command_range(self) -> tuple[int, int]:
        """Unwrapped ticks we are willing to command: the measured sweep minus
        STOP_MARGIN, and -- for a sweep that wraps -- only the piece on the
        same side of 0/4095 as zero. A position-mode servo given 4000 while
        at 100 turns the long way round (through 2048), which for a wrapping
        joint is through its blocked side."""
        lo, hi = self.lo + STOP_MARGIN, self.hi - STOP_MARGIN
        base = (int(self.zero) // TICKS) * TICKS
        return max(lo, base), min(hi, base + TICKS - 1)


# Measured sweep (hardware/plot_positions.py), servo IDs base -> tip:
#   ID 1: 0-1726 + 3709-4095 (wraps)  ID 2: 36-2892  ID 4: 800-2796
#   ID 5: 521-3066                     ID 6: 318-3742  ID 3: 1998 only
# See hardware/README.md for why each joint is calibrated the way it is.
JOINTS = (
    Joint("joint1", 1, 3709, 1726 + TICKS, sign=-1),  # 185.8 deg vs XML +-90: symmetric
    Joint("joint2", 2, 36, 2892, sign=-1, anchor=("max", 55.0)),    # 251.1 deg vs XML -180..55
    Joint("joint5", 4, 800, 2796, sign=-1, anchor=("min", -10.0)),  # 175.5 deg vs XML -10..112
    Joint("joint3", 5, 521, 3066, sign=-1),           # 223.8 deg vs XML +-110: symmetric
    Joint("joint4", 6, 318, 3742, sign=-1),           # 301.0 deg vs XML +-150: symmetric
)
FROG = Joint("bow_frog_hinge", 3, 1998, 1998)       # not swept: zero (and the centre of --frog-range) here; sign +1
FROG_HOLD = 1998
CALIBRATED = {j.sid: j for j in (*JOINTS, FROG)}


def ticks_to_rad(j: Joint, ticks: int) -> float:
    # Unwrap the raw reading to the copy nearest the middle of the sweep, not
    # nearest zero: joint2's range reaches past -180 deg from its zero.
    mid = (j.lo + j.hi) / 2
    u = mid + (ticks - mid + TICKS / 2) % TICKS - TICKS / 2
    return j.sign * (u - j.zero) * RAD_PER_TICK


def rad_to_ticks(j: Joint, q: float) -> int:
    """Clipped to the joint's measured command range."""
    lo, hi = j.command_range()
    u = np.clip(j.zero + j.sign * q / RAD_PER_TICK, lo, hi)
    return int(round(u)) % TICKS


def rad_to_ticks_unclipped(j: Joint, q: float) -> int:
    """For joints without a measured sweep (servo 3): the caller clips q."""
    return int(round(j.zero + j.sign * q / RAD_PER_TICK)) % TICKS


def joint_limits_rad(j: Joint) -> tuple[float, float]:
    lo, hi = j.command_range()
    a, b = (j.sign * (t - j.zero) * RAD_PER_TICK for t in (lo, hi))
    return min(a, b), max(a, b)


# ------------------------------------------------------------- bus helpers
# `ph` is an scservo_sdk sms_sts packet handler.

def read_p_coef(ph, sid: int) -> int:
    p, res, _ = ph.read1ByteTxRx(sid, SMS_STS_P_COEF)
    if res != COMM_SUCCESS:
        raise RuntimeError(f"read failed on servo {sid}")
    return p


def read_pos_current(ph, sid: int) -> tuple[int, float]:
    """Present position (ticks) and current magnitude (A), in one read of
    registers 56..70. Only the current's magnitude is used; ServoTorque takes
    its direction from the position error (see ServoTorque.step)."""
    n = SMS_STS_PRESENT_CURRENT + 2 - SMS_STS_PRESENT_POSITION
    data, res, _ = ph.readTxRx(sid, SMS_STS_PRESENT_POSITION, n)
    if res != COMM_SUCCESS:
        raise RuntimeError(f"read failed on servo {sid}")
    word = lambda addr: ph.scs_makeword(data[addr - SMS_STS_PRESENT_POSITION],
                                        data[addr - SMS_STS_PRESENT_POSITION + 1])
    pos = ph.scs_tohost(word(SMS_STS_PRESENT_POSITION), 15)
    cur = abs(ph.scs_tohost(word(SMS_STS_PRESENT_CURRENT), 15)) * AMP_PER_CURRENT_UNIT
    return pos, cur


def set_torque_enable(ph, sid: int, on: bool):
    ph.write1ByteTxRx(sid, SMS_STS_TORQUE_ENABLE, int(on))


# ----------------------------------------------------------- torque control

class ServoTorque:
    """Torque control of one STS3215 through its position loop.

    In position mode the servo drives a current that grows with its position
    error, so a goal placed an offset e beyond the present angle q makes it
    push with a corresponding torque -- against an obstacle, or, unopposed,
    moving the joint while q_des = q + e stays ahead of it. Each step:

        I_des  = clip(tau_des, +-max_tau) / KT
        I_meas = |present current| * sign(goal - present)
        integ += ki * (I_des - I_meas) * dt
        e      = clip(I_des / stiffness + integ, +-max_err)   (integ anti-windup)
        q_des  = clip(q + e, q_lo, q_hi)

    The current register's own sign bit is not relied on: in position mode the
    servo pushes toward its goal, so that is the current's direction (and
    inside the servo's deadband the current is ~0 anyway). tau_des = 0 makes
    I_des = 0, so the loop drives e to whatever keeps the current at zero --
    a back-drivable joint (for servo 3, the hardware stand-in for the sim's
    passive frog hinge). `stiffness` (A/rad) is the BAM model's current per
    rad of error at the servo's P (see sts3215_stiffness); it is only the
    feedforward, and the integral term corrects what it gets wrong (friction,
    back-EMF, model error). Positive tau is positive MJCF angle, which relies
    on the joint's `sign`.

    Send the returned goal at max speed/acceleration (0, 0): the goal is a
    force setpoint here, and the servo's speed profile would only add lag."""

    def __init__(self, joint: Joint, kt, stiffness, ki, max_tau, max_err, q_lo, q_hi):
        self.joint = joint
        self.kt, self.stiffness, self.ki = kt, stiffness, ki
        self.max_tau, self.max_err, self.q_lo, self.q_hi = max_tau, max_err, q_lo, q_hi
        self.reset()

    @classmethod
    def from_model(cls, joint: Joint, p_coef: int, max_tau, max_err, q_lo, q_hi,
                   kt=STS3215_KT, stiffness=None, ti=0.2):
        """Gains from the BAM model at firmware P = p_coef; ti is the
        integral time constant (s), ki = 1 / (stiffness * ti)."""
        stiffness = stiffness or sts3215_stiffness(p_coef)
        return cls(joint, kt, stiffness, 1.0 / (stiffness * ti), max_tau, max_err, q_lo, q_hi)

    def reset(self):
        self.integ = 0.0
        self.goal = None  # last goal sent (ticks); None = no goal from this loop yet
        self.tau_des = self.i_des = self.i_meas = self.q = 0.0
        self.at_limit = False  # q_des was clipped to [q_lo, q_hi]: holding position there, not torque

    def step(self, tau_des: float, ticks: int, i_abs: float, dt: float) -> int:
        j = self.joint
        self.q = ticks_to_rad(j, ticks)
        self.tau_des = float(np.clip(tau_des, -self.max_tau, self.max_tau))
        self.i_des = self.tau_des / self.kt
        push = 0.0 if self.goal is None else float(np.sign(j.sign * (self.goal - ticks)))
        self.i_meas = push * i_abs
        ff = self.i_des / self.stiffness
        self.integ += self.ki * (self.i_des - self.i_meas) * dt
        e = float(np.clip(ff + self.integ, -self.max_err, self.max_err))
        self.integ = e - ff
        q_des = float(np.clip(self.q + e, self.q_lo, self.q_hi))
        # At the limit the servo holds q_lo/q_hi instead of pushing: an
        # unopposed joint under constant torque runs out to it and the torque
        # (and the measured current) drops to ~0 there.
        self.at_limit = q_des != self.q + e
        self.goal = rad_to_ticks_unclipped(j, q_des)
        return self.goal

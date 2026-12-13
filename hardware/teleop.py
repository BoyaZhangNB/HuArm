"""hardware/teleop.py -- teleoperate the real HuArm (STS3215 servos) from the phone.

Same operator protocol as the simulated `teleop.py` at the repo root (its
UDPReceiver/TCPReceiver are reused; the UDP one also reads `heading`):

    PositionPacket (UDP):  {"x": float, "y": float, "z": float, "torque": float, "heading": float}
    ControlPacket  (TCP):  {"reset": bool, "collect": bool}   newline-delimited

(x, y, z) is an end-effector displacement relative to where the EE was when
`reset` last arrived, in the robot's axes (+x forward, +y left, +z up; the app
converts from ARKit). Only the phone's yaw at reset affects the axes: x/y/z come
from ARKit's gravity-aligned frame (tilt never enters), and (x, y) is rotated
about +z by -heading, the phone's yaw captured at the last reset, so "forward" is
wherever the phone's top edge pointed when reset was pressed (see
`level_offset`). Packets without `heading` (older app) are treated as heading 0. Each loop it is solved with the same damped-least-squares
IK (`utils.jacobian_ik`) on the `huarm/arm_v2.xml` kinematics into the five arm
joint angles, which are converted to encoder ticks and sent to the servos as
position targets in one sync-write.

Differences from the sim version:
  - No physics: the arm is the real thing. `reset` does not teleport anything;
    it re-reads the servos and re-arms the (x, y, z) origin at the current
    EE position.
  - No jumps: the EE target is anchored at the arm's current position on
    every reset *and* whenever the position stream resumes after a gap
    (--stale-after), using the phone's offset at that moment as zero. The
    target is then low-pass filtered (--smooth-tau) and speed-limited
    (--max-ee-speed) before IK. While the stream is stopped the arm holds.
  - `torque` drives the bow_frog_hinge servo (ID 3) as a torque source, the
    way the sim's bow_frog_motor does: open-loop through the servo's position
    loop, goal offset = (tau_des / KT) / stiffness (see `sts_servo.ServoTorque`).
    While the commanded torque is zero (|torque| <= --frog-deadband, or the
    stream is stopped) servo 3's torque is switched off, leaving the hinge
    free apart from the servo's gearbox drag; it is switched back on, with a
    goal computed from the present angle, as soon as a non-zero torque arrives.
    --hold-frog restores the old behaviour (held at its centre).
  - `collect` records measured/commanded joint angles and raw ticks per step
    (see `Recorder`), not ErhuEnv observations.

Servo calibration (where joint angle 0, the straight-link XML pose, sits in
each servo's measured sweep) lives in `JOINTS` in sts_servo.py; see hardware/README.md
for how it was derived.

Usage (from the repo root or hardware/):
    python hardware/teleop.py                 # teleop
    mjpython hardware/teleop.py --monitor     # torque OFF, print + mirror joint angles in MuJoCo (check SIGNs)
    python hardware/teleop.py --home          # move to the all-zero pose first
"""

import argparse
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# Put the repo root ahead of hardware/ so `import teleop` resolves to the sim
# teleop.py, not this file; hardware/ stays on the path for sts_servo.
sys.path.insert(0, str(ROOT))
if str(HERE) not in sys.path:
    sys.path.append(str(HERE))
from teleop import TCPReceiver, UDPReceiver as _SimUDPReceiver  # noqa: E402
from utils import jacobian_ik  # noqa: E402
from scservo_sdk import COMM_SUCCESS, PortHandler, sms_sts  # noqa: E402
from sts_servo import (  # noqa: E402
    FROG, FROG_HOLD, JOINTS, STS3215_KT, TICKS, ServoTorque, joint_limits_rad, rad_to_ticks,
    read_p_coef, read_pos_current, set_torque_enable, ticks_to_rad,
)


class UDPReceiver(_SimUDPReceiver):
    """The sim PositionPacket receiver, also keeping the phone's reset heading
    and the (monotonic) time each packet arrived, so the control loop can tell
    a live stream from the last packet of one that has stopped."""

    @staticmethod
    def parse(pkt: dict) -> dict:
        out = _SimUDPReceiver.parse(pkt)
        out["heading"] = float(pkt.get("heading", 0.0))
        out["t_rx"] = time.monotonic()
        return out


def level_offset(pkt: dict) -> np.ndarray:
    """Phone displacement in the yaw-at-reset frame, robot axes (x forward,
    y left, z up). ARKit's world frame is already gravity-aligned, so
    rotating (x, y) about +z by -heading leaves only the phone's yaw at the
    last reset: the phone's tilt, and its yaw since reset, never change the
    axes."""
    c, s = math.cos(pkt["heading"]), math.sin(pkt["heading"])
    x, y, z = pkt["x"], pkt["y"], pkt["z"]
    return np.array([c * x + s * y, -s * x + c * y, z])

class Arm:
    def __init__(self, port: str, baud: int, speed: int, acc: int):
        self.port = PortHandler(port)
        self.ph = sms_sts(self.port)
        if not self.port.openPort():
            raise SystemExit(f"Failed to open {port}")
        self.port.setBaudRate(baud)
        self.speed, self.acc = speed, acc
        missing = [j.sid for j in (*JOINTS, FROG) if self.ph.ping(j.sid)[1] != COMM_SUCCESS]
        if missing:
            self.close()
            raise SystemExit(f"Servo(s) {missing} not responding on {port}")

    def read_ticks(self) -> list[int]:
        out = []
        for j in JOINTS:
            pos, res, _ = self.ph.ReadPos(j.sid)
            if res != COMM_SUCCESS:
                raise RuntimeError(f"read failed on servo {j.sid}")
            out.append(pos)
        return out

    def read_q(self) -> np.ndarray:
        return np.array([ticks_to_rad(j, t) for j, t in zip(JOINTS, self.read_ticks())])

    def read_frog_p(self) -> int:
        return read_p_coef(self.ph, FROG.sid)

    def read_frog(self) -> tuple[int, float]:
        """Servo 3's present position (ticks) and current magnitude (A)."""
        return read_pos_current(self.ph, FROG.sid)

    def write_ticks(self, ticks, frog_ticks=FROG_HOLD, frog_fast=False):
        """Arm goals plus servo 3's goal, in one sync-write. frog_fast sends
        servo 3 its goal at max speed/acceleration (0, 0): under torque
        control the goal is a force setpoint, and the servo's speed profile
        would only add lag between it and the current it produces.
        frog_ticks=None leaves servo 3 out (its torque is off, and a goal
        write could switch it back on)."""
        gsw = self.ph.groupSyncWrite
        gsw.clearParam()
        for j, t in zip(JOINTS, ticks):
            self.ph.SyncWritePosEx(j.sid, int(t), self.speed, self.acc)
        if frog_ticks is not None:
            fs, fa = (0, 0) if frog_fast else (self.speed, self.acc)
            self.ph.SyncWritePosEx(FROG.sid, int(frog_ticks), fs, fa)
        gsw.txPacket()

    def frog_torque(self, on: bool):
        set_torque_enable(self.ph, FROG.sid, on)

    def torque(self, on: bool):
        for j in (*JOINTS, FROG):
            set_torque_enable(self.ph, j.sid, on)

    def close(self):
        self.port.closePort()


class Kinematics:
    """arm_v2.xml forward kinematics + IK, with the IK joint ranges narrowed
    to what the hardware can actually be commanded to."""

    def __init__(self, xml: Path, posture=None):
        # posture: list of (joint_name, neutral, tolerance, weight), radians --
        # soft dead-band pull toward a neutral angle, see utils.jacobian_ik.
        self.posture = posture
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.data = mujoco.MjData(self.model)
        self.names = [j.name for j in JOINTS]
        self.qadr = []
        for j in JOINTS:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j.name)
            sim_lo, sim_hi = self.model.jnt_range[jid]
            hw_lo, hw_hi = joint_limits_rad(j)
            lo, hi = max(sim_lo, hw_lo), min(sim_hi, hw_hi)
            if lo >= hi:
                raise SystemExit(f"{j.name}: sim range and servo range do not overlap -- check SIGN/centre")
            self.model.jnt_range[jid] = (lo, hi)
            self.model.jnt_limited[jid] = 1
            self.qadr.append(self.model.jnt_qposadr[jid])
        self.ee = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "end_effector")

    def limits(self):
        return [tuple(self.model.jnt_range[self.model.joint(n).id]) for n in self.names]

    def fk(self, q) -> np.ndarray:
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.xpos[self.ee].copy()

    def ik(self, q_seed, target) -> np.ndarray:
        self.data.qpos[self.qadr] = q_seed
        jacobian_ik(self.model, self.data, [("end_effector", np.zeros(3), 1.0)], target,
                    self.names, max_iters=20, damping=1e-2, step_clip=0.05, tol=1e-4,
                    joint_posture=self.posture)
        return self.data.qpos[self.qadr].copy()


class Recorder:
    """One .npz per collected episode."""

    KEYS = ("t", "q_meas", "q_cmd", "ticks_meas", "ticks_cmd", "ee_target", "ee_origin", "operator",
            "frog_q_meas", "frog_tau_des", "frog_i_des", "frog_i_meas", "frog_ticks_cmd", "frog_on")

    def __init__(self, out_dir: Path):
        self.out_dir, self.buf = out_dir, None

    @property
    def active(self):
        return self.buf is not None

    def start(self):
        self.buf = {k: [] for k in self.KEYS}
        print("[collect] recording started")

    def log(self, **kw):
        if self.active:
            for k in self.KEYS:
                self.buf[k].append(np.asarray(kw[k]))

    def stop_and_save(self):
        if not self.active:
            return
        buf, self.buf = self.buf, None
        if not buf["t"]:
            print("[collect] stopped -- 0 steps, nothing saved")
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        fname = self.out_dir / f"hw_demo_{datetime.now():%Y%m%d_%H%M%S_%f}.npz"
        np.savez_compressed(fname, **{k: np.stack(v) for k, v in buf.items()},
                            servo_ids=[j.sid for j in JOINTS], joint_names=[j.name for j in JOINTS])
        print(f"[collect] stopped -- saved {len(buf['t'])} steps to {fname}")


def monitor(arm: Arm, kin: Kinematics, viewer: bool = True):
    """Torque off; print joint angles and mirror them in a MuJoCo viewer, so
    each SIGN / zero can be checked against the model by moving the arm by hand.

    The viewer shows kinematics only (no physics is stepped). The bow frog
    hinge (servo 3) is mirrored too, from its provisional calibration (zero at
    tick 1998, sign +1) -- a hinge that turns the wrong way on screen means
    FROG.sign needs flipping. On macOS the passive
    viewer needs the script to be run with `mjpython` instead of `python`."""
    arm.torque(False)
    print("Torque OFF. Move joints by hand; Ctrl-C (or close the viewer) to quit.")

    vis_data = mujoco.MjData(kin.model)
    frog_adr = kin.model.jnt_qposadr[kin.model.joint(FROG.name).id]
    if viewer:
        try:
            handle = mujoco.viewer.launch_passive(kin.model, vis_data)
        except RuntimeError as e:  # macOS without mjpython
            raise SystemExit(f"{e}\nRun with `mjpython hardware/teleop.py --monitor`, or add --no-viewer.")
    else:
        handle = None

    try:
        while handle is None or handle.is_running():
            q = arm.read_q()
            ee = kin.fk(q)
            frog_ticks, frog_i = arm.read_frog()
            q_frog = ticks_to_rad(FROG, frog_ticks)
            print("  ".join(f"{j.name}={math.degrees(a):7.1f}°" for j, a in zip(JOINTS, q)),
                  f"| EE {ee.round(3)} | frog {math.degrees(q_frog):6.1f}° "
                  f"{frog_i:4.2f}A", end="\r", flush=True)
            if handle is not None:
                with handle.lock():
                    vis_data.qpos[kin.qadr] = q
                    vis_data.qpos[frog_adr] = q_frog
                    mujoco.mj_kinematics(kin.model, vis_data)
                handle.sync()
            time.sleep(0.03)
    finally:
        if handle is not None:
            handle.close()


def move_smooth(arm: Arm, q_from, q_to, duration=3.0, rate=50, frog_ticks=FROG_HOLD):
    n = max(1, int(duration * rate))
    for i in range(1, n + 1):
        q = q_from + (q_to - q_from) * (i / n)
        arm.write_ticks([rad_to_ticks(j, a) for j, a in zip(JOINTS, q)], frog_ticks)
        time.sleep(1 / rate)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", default="/dev/cu.usbmodem5B910265991")
    p.add_argument("--baud", type=int, default=1_000_000)
    p.add_argument("--xml", default=str(ROOT / "huarm/arm_v2.xml"))
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--udp-port", type=int, default=5005)
    p.add_argument("--tcp-port", type=int, default=5006)
    p.add_argument("--rate", type=float, default=50.0, help="control loop rate, Hz")
    p.add_argument("--max-offset", type=float, default=0.4, help="clip |x|,|y|,|z| from the operator, m")
    p.add_argument("--scale", type=float, default=1 / 1.5, help="operator offset -> EE offset scale (sim teleop uses 1/1.5)")
    p.add_argument("--max-step", type=float, default=0.05, help="max joint change per loop, rad")
    p.add_argument("--posture-joint", default="joint4",
                   help="joint (nearest the frog) the IK keeps near --posture-neutral; '' = off")
    p.add_argument("--posture-neutral", type=float, default=0.0, help="its neutral angle, deg")
    p.add_argument("--posture-tol", type=float, default=60.0,
                   help="dead band around neutral, deg: no pull while inside it")
    p.add_argument("--posture-weight", type=float, default=0.05,
                   help="weight of the posture row vs the EE position rows (m vs rad)")
    p.add_argument("--max-ee-speed", type=float, default=0.15, help="max speed of the EE target, m/s")
    p.add_argument("--smooth-tau", type=float, default=0.08,
                   help="time constant of the EE target low-pass filter, s (0 = off)")
    p.add_argument("--stale-after", type=float, default=1,
                   help="no position packet for this long = stream stopped; hold, and re-anchor when it resumes, s")
    p.add_argument("--speed", type=int, default=2000, help="servo goal speed, ticks/s (0 = servo max)")
    p.add_argument("--acc", type=int, default=50, help="servo acceleration (0 = servo max)")
    p.add_argument("--hold-frog", action="store_true",
                   help="ignore `torque` and hold the bow frog servo at its centre (the old behaviour)")
    p.add_argument("--frog-kt", type=float, default=STS3215_KT,
                   help="servo 3 torque constant at the output shaft, N*m/A (I_des = tau_des / KT); "
                        "default: BAM m6 kt of the 12 V STS3215")
    p.add_argument("--frog-deadband", type=float, default=0.0,
                   help="|torque| at or below this (N*m) counts as zero: servo 3's torque is switched off "
                        "and the hinge is left free")
    p.add_argument("--frog-max-torque", type=float, default=1.0,
                   help="clip |torque| from the operator, N*m (sim bow_frog_motor ctrlrange)")
    p.add_argument("--frog-stiffness", type=float, default=None,
                   help="servo 3's current per rad of position error, A/rad; default: from the BAM model "
                        "and servo 3's P register")
    p.add_argument("--frog-max-err", type=float, default=20.0,
                   help="max goal offset from the present frog angle, deg (bounds the torque the servo can be asked for)")
    p.add_argument("--frog-range", type=float, default=120.0,
                   help="frog goals are kept within +- this of tick 1998 (neutral), deg; "
                        "default matches arm_v3's frog hinge, +-120 deg")
    p.add_argument("--demo-dir", default=str(ROOT / "demonstrations/hardware"))
    p.add_argument("--home", action="store_true", help="move to the all-zero (straight) pose before teleop")
    p.add_argument("--monitor", action="store_true",
                   help="torque off; print joint angles and mirror them in a MuJoCo viewer")
    p.add_argument("--no-viewer", action="store_true", help="with --monitor: print only, no MuJoCo window")
    args = p.parse_args()

    posture = None
    if args.posture_joint:
        posture = [(args.posture_joint, math.radians(args.posture_neutral),
                    math.radians(args.posture_tol), args.posture_weight)]
    kin = Kinematics(Path(args.xml), posture)
    for j, (lo, hi) in zip(JOINTS, kin.limits()):
        print(f"  {j.name:7s} servo {j.sid}: zero @ {round(j.zero) % TICKS:4d} ticks, "
              f"{math.degrees(lo):7.1f}° .. {math.degrees(hi):6.1f}°")

    arm = Arm(args.port, args.baud, args.speed, args.acc)
    if args.monitor:
        try:
            monitor(arm, kin, viewer=not args.no_viewer)
        except KeyboardInterrupt:
            print()
        finally:
            arm.close()
        return

    q_cmd = np.clip(arm.read_q(), *np.array(kin.limits()).T)
    frog_hold = FROG_HOLD if args.hold_frog else arm.read_frog()[0]
    arm.torque(True)
    arm.write_ticks([rad_to_ticks(j, a) for j, a in zip(JOINTS, q_cmd)], frog_hold)  # hold where it is
    p_coef = arm.read_frog_p()
    frog_range = math.radians(args.frog_range)
    frog = ServoTorque.from_model(FROG, p_coef, args.frog_max_torque, math.radians(args.frog_max_err),
                                  -frog_range, frog_range, kt=args.frog_kt,
                                  stiffness=args.frog_stiffness)
    print(f"  frog servo {FROG.sid}: P = {p_coef} -> {frog.stiffness:.2f} A/rad, "
          f"{frog.stiffness * frog.kt:.2f} N*m/rad (KT {frog.kt:.2f} N*m/A)")
    if args.home:
        print("Homing to the straight pose ...")
        move_smooth(arm, q_cmd, np.zeros(len(JOINTS)), frog_ticks=frog_hold)
        q_cmd = np.zeros(len(JOINTS))
    ee_origin = kin.fk(arm.read_q())
    print(f"EE origin = {ee_origin.round(4)}")

    pos_rx = UDPReceiver(args.host, args.udp_port)
    ctrl_rx = TCPReceiver(args.host, args.tcp_port)
    pos_rx.start()
    ctrl_rx.start()
    recorder = Recorder(Path(args.demo_dir))
    prev_collect, last_seq = False, None
    dt = 1.0 / args.rate
    alpha = 1.0 if args.smooth_tau <= 0 else 1.0 - math.exp(-dt / args.smooth_tau)
    max_ee_step = args.max_ee_speed * dt

    # The operator stream drives the EE *relative* to an anchor:
    #   target = ee_origin + (operator offset - op_zero) * scale
    # Re-anchoring sets ee_origin to where the arm is and op_zero to the
    # operator offset in that same packet, so the target starts exactly at
    # the arm and nothing jumps. It happens on reset and whenever the stream
    # resumes after a gap (phone stopped streaming, moved, started again).
    # Only packets that arrived after the anchoring event are used, so a
    # stale packet from before a reset can't become the new zero.
    anchored = False
    anchor_after = time.monotonic()
    op_zero = np.zeros(3)
    ee_target = ee_origin.copy()  # smoothed, rate-limited target actually sent to IK
    frog_on = True  # servo 3's torque enable, as last set (arm.torque(True) above)
    print(f"Listening: UDP {args.host}:{args.udp_port}, TCP {args.host}:{args.tcp_port}. Ctrl-C to stop.")

    try:
        while True:
            t0 = time.time()
            pkt, ctrl = pos_rx.get_latest(), ctrl_rx.get_latest()

            # Same reset/collect semantics as the sim teleop: reset fires once
            # per newly-arrived control packet with reset=true; collect is a level.
            if ctrl is not None and ctrl["seq"] != last_seq:
                last_seq = ctrl["seq"]
                if ctrl["reset"]:
                    # The arm's current position becomes (0, 0, 0): command it
                    # to stay where it is, and anchor on the next fresh packet.
                    q_cmd = np.clip(arm.read_q(), *np.array(kin.limits()).T)
                    ee_origin = kin.fk(q_cmd)
                    ee_target = ee_origin.copy()
                    anchored, anchor_after = False, time.monotonic()
                    frog.reset()
                    print(f"\n[reset] EE origin = {ee_origin.round(4)}")
                    if ctrl["collect"]:
                        recorder.stop_and_save()
                        recorder.start()
            collect = bool(ctrl and ctrl["collect"])
            if collect and not prev_collect:
                recorder.start()
            if prev_collect and not collect:
                recorder.stop_and_save()
            prev_collect = collect

            now = time.monotonic()
            fresh = pkt is not None and pkt["t_rx"] > anchor_after and now - pkt["t_rx"] < args.stale_after
            if anchored and not fresh:
                # Stream stopped: hold the current command and re-anchor
                # (from wherever the arm and the phone are) when it resumes.
                anchored, anchor_after = False, now
                print("\n[stream] paused -- holding; will re-anchor on resume")

            # Bow frog torque, every loop: the operator's absolute `torque`
            # while the stream is live, 0 (back-drivable hinge) when it isn't.
            # Zero torque switches servo 3 off entirely (free hinge) rather
            # than asking its position loop for a zero offset.
            frog_ticks, frog_i = arm.read_frog()
            frog_enable_now = False
            if args.hold_frog:
                frog_goal = FROG_HOLD
            else:
                tau_cmd = pkt["torque"] if fresh else 0.0
                want_on = abs(tau_cmd) > args.frog_deadband
                if frog_on and not want_on:
                    arm.frog_torque(False)
                    frog_on = False
                elif want_on and not frog_on:
                    frog_enable_now = True  # after its first goal is written below
                    frog.goal = None  # the last goal no longer drives the servo
                if want_on:
                    frog_goal = frog.step(tau_cmd, frog_ticks, frog_i)
                else:
                    frog.step(0.0, frog_ticks, frog_i)  # keep q / tau_des current for the recorder
                    frog.goal = frog_goal = None

            if fresh:
                op = level_offset(pkt)
                if not anchored:
                    ee_origin = kin.fk(q_cmd)
                    ee_target = ee_origin.copy()
                    op_zero, anchored = op, True
                    print(f"\n[stream] anchored: EE origin = {ee_origin.round(4)}")
                offset = np.clip(op - op_zero, -args.max_offset, args.max_offset)
                target = ee_origin + offset * args.scale
                # Low-pass, then cap the target's speed, so tracking glitches
                # or a fast hand never turn into a jump of the arm.
                step = alpha * (target - ee_target)
                n = np.linalg.norm(step)
                if n > max_ee_step:
                    step *= max_ee_step / n
                ee_target = ee_target + step
                q_ik = kin.ik(q_cmd, ee_target)
                q_cmd = q_cmd + np.clip(q_ik - q_cmd, -args.max_step, args.max_step)

            # Written every loop (not only while fresh) so the frog's torque
            # loop keeps running; re-sending an unchanged arm goal is a no-op.
            ticks_cmd = [rad_to_ticks(j, a) for j, a in zip(JOINTS, q_cmd)]
            arm.write_ticks(ticks_cmd, frog_goal, frog_fast=not args.hold_frog)
            if frog_enable_now:
                # Its goal (present angle + torque offset) is already written,
                # so switching torque on can't jump to a stale goal.
                arm.frog_torque(True)
                frog_on = True

            if fresh and recorder.active:
                ticks_meas = arm.read_ticks()
                recorder.log(
                    t=time.time(), ticks_cmd=ticks_cmd, ticks_meas=ticks_meas, q_cmd=q_cmd,
                    q_meas=[ticks_to_rad(j, tk) for j, tk in zip(JOINTS, ticks_meas)],
                    ee_target=ee_target, ee_origin=ee_origin,
                    operator=[pkt["x"], pkt["y"], pkt["z"], pkt["torque"], pkt["heading"]],
                    frog_q_meas=ticks_to_rad(FROG, frog_ticks), frog_tau_des=frog.tau_des,
                    frog_i_des=frog.i_des, frog_i_meas=frog.i_meas,
                    frog_ticks_cmd=frog_ticks if frog_goal is None else frog_goal, frog_on=frog_on,
                )

            time.sleep(max(0.0, dt - (time.time() - t0)))
    except KeyboardInterrupt:
        print("\nStopping. Servos keep holding their last target (torque stays on).")
        if not args.hold_frog:
            # Don't leave the frog pushing toward a torque-control goal.
            try:
                arm.write_ticks([rad_to_ticks(j, a) for j, a in zip(JOINTS, q_cmd)],
                                arm.read_frog()[0] if frog_on else None)
            except RuntimeError as e:
                print(f"could not park the frog servo: {e}")
    finally:
        recorder.stop_and_save()
        pos_rx.stop()
        ctrl_rx.stop()
        arm.close()


if __name__ == "__main__":
    main()

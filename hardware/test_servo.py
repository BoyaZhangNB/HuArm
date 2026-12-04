"""hardware/test_servo.py -- bench tests of one STS3215: bus scan, status, and
torque control (sts_servo.ServoTorque, the same loop teleop runs on servo 3).

    python hardware/test_servo.py --scan               # list servo IDs on the bus
    python hardware/test_servo.py --id 3               # print position / load / current
    python hardware/test_servo.py --id 3 --torque 0.2  # hold 0.2 N*m on servo 3

While torque control runs, type a new torque (N*m) and Enter to change it,
or q / Ctrl-C to stop. On exit the goal is set to the present position, so
the servo stops pushing but keeps holding (torque stays enabled).

Positive torque is positive joint angle in arm_v2.xml, using the joint's
calibration in sts_servo.py (servo 3: zero at tick 1998, unswept; sign +1). An ID with no calibration is treated as sign +1 around its
present position. The goal is kept within the joint's measured command
range, or within +-range (deg) of zero for servos 3 and uncalibrated IDs.
A joint with nothing resisting it runs out to that limit under constant torque,
and the torque drops to ~0 there (the line shows LIMIT): the goal is clipped,
so the servo holds the limit instead of pushing. To see a steady torque, load
the joint (hold it, or push it against something).
"""

import argparse
import math
import sys
import threading
import time

from scservo_sdk import COMM_SUCCESS, PortHandler, sms_sts

from sts_servo import (
    CALIBRATED, FROG, STS3215_KT, Joint, ServoTorque, joint_limits_rad, read_p_coef, read_pos_current,
    set_torque_enable, ticks_to_rad,
)

SMS_STS_PRESENT_LOAD = 60
SMS_STS_MOVING = 66


def print_status(ph, sid, j: Joint):
    pos, cur = read_pos_current(ph, sid)
    load_raw, _, _ = ph.read2ByteTxRx(sid, SMS_STS_PRESENT_LOAD)
    load = (load_raw & 0x3FF) / 10 * (-1 if load_raw & 0x400 else 1)  # bit 10 = direction
    moving, _, _ = ph.read1ByteTxRx(sid, SMS_STS_MOVING)
    print(f"pos {pos:4d} ticks = {math.degrees(ticks_to_rad(j, pos)):7.1f}° ({j.name}) | "
          f"load {load:6.1f}% | current {cur * 1000:6.1f} mA | moving {'yes' if moving else 'no'}",
          end="\r", flush=True)


def stdin_reader(state):
    """Background thread: each line is a new torque, or q to quit."""
    for line in sys.stdin:
        line = line.strip()
        if line.lower() in ("q", "quit", "exit"):
            state["quit"] = True
            return
        try:
            state["tau"] = float(line)
            print(f"\n-> torque {state['tau']:+.3f} N*m")
        except ValueError:
            print(f"\nnot a number: {line!r} (type a torque in N*m, or q)")
    state["quit"] = True


def run_torque(ph, sid, j: Joint, args):
    pos, _ = read_pos_current(ph, sid)
    if sid in CALIBRATED and j is not FROG:
        q_lo, q_hi = joint_limits_rad(j)
    else:
        q_lo, q_hi = -math.radians(args.range), math.radians(args.range)
    p_coef = read_p_coef(ph, sid)
    ctl = ServoTorque.from_model(j, p_coef, args.max_torque, math.radians(args.max_err), q_lo, q_hi,
                                 kt=args.kt,
                                 stiffness=args.stiffness, ti=args.ti)
    print(f"servo {sid} ({j.name}): P = {p_coef} -> {ctl.stiffness:.2f} A/rad, KT {ctl.kt:.2f} N*m/A, "
          f"goal range {math.degrees(q_lo):.1f}..{math.degrees(q_hi):.1f}°")

    ph.WritePosEx(sid, pos, 0, 0)  # hold where it is before enabling torque
    set_torque_enable(ph, sid, True)
    state = {"tau": args.torque, "quit": False}
    threading.Thread(target=stdin_reader, args=(state,), daemon=True).start()
    print(f"torque {state['tau']:+.3f} N*m. Type a new torque + Enter, q to stop.")

    dt = 1.0 / args.rate
    try:
        while not state["quit"]:
            t0 = time.time()
            ticks, i_abs = read_pos_current(ph, sid)
            goal = ctl.step(state["tau"], ticks, i_abs, dt)
            ph.WritePosEx(sid, goal, 0, 0)  # max speed/acc: the goal is a force setpoint
            print(f"tau_des {ctl.tau_des:+.3f} N*m | I_des {ctl.i_des:+.3f} A  I_meas {ctl.i_meas:+.3f} A "
                  f"(~{ctl.i_meas * ctl.kt:+.3f} N*m) | q {math.degrees(ctl.q):7.1f}°  "
                  f"goal {goal:4d} ({goal - ticks:+d} ticks){'  LIMIT' if ctl.at_limit else '       '}",
                  end="\r", flush=True)
            time.sleep(max(0.0, dt - (time.time() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        pos, _ = read_pos_current(ph, sid)
        ph.WritePosEx(sid, pos, 0, 0)  # stop pushing; keep holding
        print(f"\nstopped; servo {sid} holding at {pos} ticks (torque enabled)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", default="/dev/cu.usbmodem5B910265991")
    p.add_argument("--baud", type=int, default=1_000_000)
    p.add_argument("--scan", action="store_true", help="ping IDs 1..20 and exit")
    p.add_argument("--id", type=int, help="servo ID")
    p.add_argument("--torque", type=float, default=None,
                   help="run torque control at this torque, N*m (0 = back-drivable)")
    p.add_argument("--max-torque", type=float, default=1.0, help="clip |torque|, N*m")
    p.add_argument("--max-err", type=float, default=20.0, help="max goal offset from the present angle, deg")
    p.add_argument("--range", type=float, default=30.0,
                   help="servo 3 / uncalibrated IDs: keep goals within +- this of zero, deg")
    p.add_argument("--kt", type=float, default=STS3215_KT, help="torque constant, N*m/A (default: BAM m6 kt)")
    p.add_argument("--stiffness", type=float, default=None,
                   help="current per rad of position error, A/rad (default: BAM model at the servo's P)")
    p.add_argument("--ti", type=float, default=0.2, help="integral time constant of the current loop, s")
    p.add_argument("--rate", type=float, default=50.0, help="loop rate, Hz")
    args = p.parse_args()

    port = PortHandler(args.port)
    ph = sms_sts(port)
    if not port.openPort():
        raise SystemExit(f"Failed to open {args.port}")
    port.setBaudRate(args.baud)
    try:
        if args.scan:
            for sid in range(1, 21):
                model, res, _ = ph.ping(sid)
                if res == COMM_SUCCESS:
                    print(f"Found servo ID {sid}, model {model}")
            return
        if args.id is None:
            p.error("--id is required (or --scan)")
        sid = args.id
        if ph.ping(sid)[1] != COMM_SUCCESS:
            raise SystemExit(f"servo {sid} not responding")
        if sid in CALIBRATED:
            j = CALIBRATED[sid]
        else:
            pos, _ = read_pos_current(ph, sid)
            j = Joint(f"servo{sid}", sid, pos, pos)  # uncalibrated: zero at its present position
        if args.torque is None:
            try:
                while True:
                    print_status(ph, sid, j)
                    time.sleep(0.1)
            except KeyboardInterrupt:
                print()
        else:
            run_torque(ph, sid, j, args)
    finally:
        port.closePort()


if __name__ == "__main__":
    main()

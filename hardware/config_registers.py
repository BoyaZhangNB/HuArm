"""hardware/config_registers.py -- read / write STS3215 registers by name.

    python hardware/config_registers.py --scan              # list servo IDs on the bus
    python hardware/config_registers.py --id 3              # dump every register of servo 3
    python hardware/config_registers.py --id 3 P            # read some registers
    python hardware/config_registers.py --id 3 P=4          # write, then read back
    python hardware/config_registers.py --id 6 ID=1         # change a servo's ID

EEPROM registers (address < 40) persist across power cycles: they are written
between an unlock and a lock of the EEPROM (register 55). SRAM registers
(>= 40) are lost on power-off. Every write is read back and checked.

Values are raw register units (see the table below); signed registers are shown
and accepted as signed. After changing P, re-run hardware/teleop.py: it reads
servo 3's P to compute the frog torque loop's stiffness.
"""

import argparse
import sys
from dataclasses import dataclass

from scservo_sdk import COMM_SUCCESS, PortHandler, sms_sts

LOCK = 55


@dataclass(frozen=True)
class Reg:
    addr: int
    size: int               # bytes
    desc: str
    writable: bool = True
    sign_bit: int | None = None  # sign-magnitude registers: which bit is the sign


# STS3215 memory table (Feetech). Address < 40 is EEPROM.
REGS = {
    "MODEL":              Reg(3, 2, "model number", writable=False),
    "ID":                 Reg(5, 1, "servo ID"),
    "BAUD":               Reg(6, 1, "baud rate index (0 = 1 Mbaud)"),
    "RETURN_DELAY":       Reg(7, 1, "return delay, 2 us"),
    "STATUS_LEVEL":       Reg(8, 1, "response status level"),
    "MIN_ANGLE":          Reg(9, 2, "min angle limit, ticks"),
    "MAX_ANGLE":          Reg(11, 2, "max angle limit, ticks"),
    "MAX_TEMP":           Reg(13, 1, "max temperature, C"),
    "MAX_VOLTAGE":        Reg(14, 1, "max input voltage, 0.1 V"),
    "MIN_VOLTAGE":        Reg(15, 1, "min input voltage, 0.1 V"),
    "MAX_TORQUE":         Reg(16, 2, "max torque, 0.1 % (power-on torque limit)"),
    "PHASE":              Reg(18, 1, "phase"),
    "UNLOAD_COND":        Reg(19, 1, "unloading conditions"),
    "LED_ALARM":          Reg(20, 1, "LED alarm conditions"),
    "P":                  Reg(21, 1, "position loop P (stiffness)"),
    "D":                  Reg(22, 1, "position loop D"),
    "I":                  Reg(23, 1, "position loop I"),
    "MIN_STARTUP_FORCE":  Reg(24, 2, "min startup force, 0.1 %"),
    "CW_DEAD":            Reg(26, 1, "CW deadband, ticks"),
    "CCW_DEAD":           Reg(27, 1, "CCW deadband, ticks"),
    "PROTECT_CURRENT":    Reg(28, 2, "protection current, 6.5 mA"),
    "ANGLE_RESOLUTION":   Reg(30, 1, "angular resolution"),
    "OFFSET":             Reg(31, 2, "position offset, ticks", sign_bit=11),
    "MODE":               Reg(33, 1, "0 position, 1 wheel, 2 PWM, 3 step"),
    "PROTECT_TORQUE":     Reg(34, 1, "protective torque, %"),
    "PROTECT_TIME":       Reg(35, 1, "protection time, 10 ms"),
    "OVERLOAD_TORQUE":    Reg(36, 1, "overload torque, %"),
    "SPEED_P":            Reg(37, 1, "speed loop P"),
    "OVERCURRENT_TIME":   Reg(38, 1, "overcurrent protection time, 10 ms"),
    "SPEED_I":            Reg(39, 1, "speed loop I"),
    "TORQUE_ENABLE":      Reg(40, 1, "torque enable"),
    "ACC":                Reg(41, 1, "acceleration"),
    "GOAL_POSITION":      Reg(42, 2, "goal position, ticks", sign_bit=15),
    "GOAL_TIME":          Reg(44, 2, "goal time, ms"),
    "GOAL_SPEED":         Reg(46, 2, "goal speed, ticks/s", sign_bit=15),
    "TORQUE_LIMIT":       Reg(48, 2, "torque limit, 0.1 %"),
    "LOCK":               Reg(55, 1, "EEPROM lock (0 unlocked)"),
    "PRESENT_POSITION":   Reg(56, 2, "present position, ticks", writable=False, sign_bit=15),
    "PRESENT_SPEED":      Reg(58, 2, "present speed, ticks/s", writable=False, sign_bit=15),
    "PRESENT_LOAD":       Reg(60, 2, "present load, 0.1 %", writable=False, sign_bit=10),
    "PRESENT_VOLTAGE":    Reg(62, 1, "present voltage, 0.1 V", writable=False),
    "PRESENT_TEMP":       Reg(63, 1, "present temperature, C", writable=False),
    "MOVING":             Reg(66, 1, "moving flag", writable=False),
    "PRESENT_CURRENT":    Reg(69, 2, "current draw, 6.5 mA", writable=False, sign_bit=15),
}


def to_signed(raw: int, reg: Reg) -> int:
    if reg.sign_bit is not None and raw & (1 << reg.sign_bit):
        return -(raw & ~(1 << reg.sign_bit))
    return raw


def to_raw(value: int, reg: Reg) -> int:
    if value < 0:
        if reg.sign_bit is None:
            raise SystemExit(f"register at {reg.addr} is unsigned, got {value}")
        value = -value | (1 << reg.sign_bit)
    if value >= 1 << (8 * reg.size):
        raise SystemExit(f"{value} does not fit in {reg.size} byte(s)")
    return value


class Bus:
    def __init__(self, port, baud):
        self.port = PortHandler(port)
        self.ph = sms_sts(self.port)
        if not self.port.openPort():
            raise SystemExit(f"Failed to open {port}")
        self.port.setBaudRate(baud)

    def check(self, sid, res, err, what):
        if res != COMM_SUCCESS:
            raise SystemExit(f"servo {sid}: {what}: {self.ph.getTxRxResult(res)}")
        if err:
            print(f"servo {sid}: {what}: {self.ph.getRxPacketError(err)}", file=sys.stderr)

    def read(self, sid, reg: Reg) -> int:
        fn = self.ph.read1ByteTxRx if reg.size == 1 else self.ph.read2ByteTxRx
        raw, res, err = fn(sid, reg.addr)
        self.check(sid, res, err, f"read @{reg.addr}")
        return to_signed(raw, reg)

    def write(self, sid, reg: Reg, raw: int):
        fn = self.ph.write1ByteTxRx if reg.size == 1 else self.ph.write2ByteTxRx
        res, err = fn(sid, reg.addr, raw)
        self.check(sid, res, err, f"write @{reg.addr}")

    def close(self):
        self.port.closePort()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", default="/dev/cu.usbmodem5B910265991")
    p.add_argument("--baud", type=int, default=1_000_000)
    p.add_argument("--id", type=int, help="servo ID")
    p.add_argument("--scan", action="store_true", help="ping IDs 1..20 and exit")
    p.add_argument("regs", nargs="*", metavar="NAME[=VALUE]",
                   help=f"registers to read, or write with =VALUE: {', '.join(REGS)}")
    args = p.parse_args()

    bus = Bus(args.port, args.baud)
    try:
        if args.scan:
            for sid in range(1, 21):
                model, res, _ = bus.ph.ping(sid)
                if res == COMM_SUCCESS:
                    print(f"ID {sid}: model {model}")
            return
        if args.id is None:
            p.error("--id is required (or --scan)")
        sid = args.id
        if bus.ph.ping(sid)[1] != COMM_SUCCESS:
            raise SystemExit(f"servo {sid} not responding")

        reads, writes = [], []
        for item in args.regs or REGS:
            name, _, value = item.partition("=")
            name = name.upper()
            if name not in REGS:
                raise SystemExit(f"unknown register {name!r}; known: {', '.join(REGS)}")
            reg = REGS[name]
            if value:
                if not reg.writable:
                    raise SystemExit(f"{name} is read-only")
                writes.append((name, reg, int(value, 0)))
            else:
                reads.append((name, reg))

        for name, reg, value in writes:
            before = bus.read(sid, reg)
            eeprom = reg.addr < REGS["TORQUE_ENABLE"].addr
            if eeprom:
                bus.write(sid, REGS["LOCK"], 0)
            bus.write(sid, reg, to_raw(value, reg))
            if name == "ID":
                sid = value  # the servo answers on its new ID from here on
            if eeprom:
                bus.write(sid, REGS["LOCK"], 1)
            after = bus.read(sid, reg)
            status = "ok" if after == value else "MISMATCH"
            print(f"{name:18s} @{reg.addr:<3d} {before} -> {after}  [{status}]"
                  f"{'  (EEPROM)' if eeprom else ''}")
            if after != value:
                sys.exit(1)

        for name, reg in reads:
            print(f"{name:18s} @{reg.addr:<3d} {bus.read(sid, reg):6d}   {reg.desc}")
    finally:
        bus.close()


if __name__ == "__main__":
    main()

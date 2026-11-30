"""Live range-of-motion plot for each Feetech STS servo.

Each servo gets its own 1-D bar spanning the full encoder range (0-4095).
Positions the servo has swept through are highlighted; a red marker shows
the current position. Move the joints by hand (torque off) to map their range.

Usage:
    python plot_positions.py                      # scan IDs 0..19, plot all found
    python plot_positions.py --ids 1 2 3          # plot specific IDs

Keys (in plot window):
    r   reset all recorded ranges
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.colors import ListedColormap
from scservo_sdk import *  # Feetech's SDK

RES = 4096  # encoder ticks per revolution

parser = argparse.ArgumentParser()
parser.add_argument("--port", default="/dev/cu.usbmodem5B910265991")
parser.add_argument("--baud", type=int, default=1_000_000)
parser.add_argument("--ids", type=int, nargs="*", help="servo IDs (default: scan 0..19)")
parser.add_argument("--interval", type=int, default=30, help="refresh period in ms")
args = parser.parse_args()

portHandler = PortHandler(args.port)
packetHandler = sms_sts(portHandler)
if not portHandler.openPort():
    raise SystemExit(f"Failed to open {args.port}")
portHandler.setBaudRate(args.baud)

# Discover servos
ids = args.ids
if not ids:
    ids = []
    for sid in range(0, 20):
        _, result, _ = packetHandler.ping(sid)
        if result == COMM_SUCCESS:
            ids.append(sid)
if not ids:
    portHandler.closePort()
    raise SystemExit("No servos found")
print("Plotting servo IDs:", ids)

swept = {sid: np.zeros(RES, dtype=bool) for sid in ids}
last = {sid: None for sid in ids}


def mark_sweep(sid, pos):
    """Mark ticks between the previous and current reading as swept.
    Jumps > half a turn are treated as wrapping through 0/4095."""
    prev = last[sid]
    last[sid] = pos
    if prev is None:
        swept[sid][pos] = True
        return
    lo, hi = sorted((prev, pos))
    if hi - lo <= RES // 2:
        swept[sid][lo:hi + 1] = True
    else:  # wrapped around
        swept[sid][hi:] = True
        swept[sid][:lo + 1] = True


def range_text(mask):
    """Describe swept ticks as contiguous intervals, e.g. '812-2950 (188.4°)'."""
    if not mask.any():
        return "no data"
    idx = np.flatnonzero(mask)
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]
    parts = [f"{s}-{e}" for s, e in zip(starts, ends)]
    return f"{', '.join(parts)}  ({mask.sum() * 360 / RES:.1f}° total)"


cmap = ListedColormap(["#e6e6e6", "#2a7de1"])  # unswept, swept
fig, axes = plt.subplots(len(ids), 1, figsize=(10, 1.1 * len(ids) + 0.8), squeeze=False)
axes = axes[:, 0]
images, markers, labels = {}, {}, {}
for ax, sid in zip(axes, ids):
    images[sid] = ax.imshow(swept[sid][None, :], aspect="auto", cmap=cmap, vmin=0, vmax=1,
                            extent=(0, RES, 0, 1), interpolation="nearest")
    markers[sid] = ax.axvline(np.nan, color="red", lw=2)
    ax.set_xlim(0, RES)
    ax.set_yticks([])
    ax.set_ylabel(f"ID {sid}", rotation=0, ha="right", va="center")
    ax.set_xticks(np.arange(0, RES + 1, 512))
    labels[sid] = ax.set_title("", loc="left", fontsize=9, family="monospace")
axes[-1].set_xlabel("position (ticks)")
fig.tight_layout()


def update(_):
    for sid in ids:
        pos, result, _ = packetHandler.ReadPos(sid)
        if result == COMM_SUCCESS:
            pos = int(np.clip(pos, 0, RES - 1))
            mark_sweep(sid, pos)
            markers[sid].set_xdata([pos, pos])
            cur = f"now {pos:4d} ({pos * 360 / RES:5.1f}°)"
        else:
            cur = "read failed"
        images[sid].set_data(swept[sid][None, :])
        labels[sid].set_text(f"{cur} | swept: {range_text(swept[sid])}")
    return [*images.values(), *markers.values(), *labels.values()]


def on_key(event):
    if event.key == "r":
        for sid in ids:
            swept[sid][:] = False
            last[sid] = None


fig.canvas.mpl_connect("key_press_event", on_key)
anim = FuncAnimation(fig, update, interval=args.interval, cache_frame_data=False)
try:
    plt.show()
finally:
    portHandler.closePort()
    print("\nRecorded ranges:")
    for sid in ids:
        print(f"  ID {sid}: {range_text(swept[sid])}")

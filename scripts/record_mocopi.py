"""Record Sony mocopi sensors straight over Bluetooth LE -- no phone, no UDP.

Usage
    # 1. see what's awake (turn the sensors on first; leave the phone app closed)
    python scripts/record_mocopi.py --scan

    # 2. record everything it finds, 10 minutes, into data/raw/walk1.mocopi.csv
    python scripts/record_mocopi.py --out data/raw/walk1 --duration 600

    # 3. same, but name the sensors so the CSV is readable
    python scripts/record_mocopi.py --out data/raw/walk1 \
        --label head=AB12C --label back=XY9Z8 --label tail=QQ4R7

Ctrl+C stops early and still closes the file cleanly.

CSV columns
    t_s        seconds since the FIRST sample (host clock, use this to sync)
    sensor     label, or the sensor's 5-character id
    t_dev_ms   sensor's own clock, epoch ms (set at connect; good for jitter)
    qx qy qz qw  orientation quaternion, sensor frame
    ax ay az    acceleration, sensor frame (SDK scale; check |a| at rest)

Note: mocopi does not expose raw gyro over BLE. Differentiate the
quaternion with canine_sense.sensors.mocopi_ble.angular_velocity() to get
yaw rate for the head-snap detector.

Requires: pip install bleak
"""
import argparse
import asyncio
import csv
import math
import os
import signal
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from canine_sense.sensors.mocopi_ble import (  # noqa: E402
    CONNECTION_LIMIT, MocopiBLESensor, scan, short_id,
)

HEADER = ["t_s", "sensor", "t_dev_ms", "qx", "qy", "qz", "qw", "ax", "ay", "az"]


async def do_scan(timeout):
    print("scanning {:.0f}s ...".format(timeout))
    devices = await scan(timeout)
    if not devices:
        print("no mocopi sensors found.")
        print("  - press the button on each sensor until the LED is on")
        print("  - quit the mocopi phone app (it holds the connection)")
        print("  - on macOS, allow Bluetooth for your terminal in "
              "System Settings > Privacy & Security > Bluetooth")
        return devices
    print("found {}:".format(len(devices)))
    for address, name in devices:
        print("  {:<12} {}".format(short_id(name), address))
    return devices


async def record(args):
    devices = await do_scan(args.scan_time)
    if not devices:
        return 1

    labels = {}
    for pair in args.label:
        if "=" not in pair:
            print("bad --label {!r}, expected name=ID".format(pair))
            return 2
        lab, sid = pair.split("=", 1)
        labels[sid.strip().upper()] = lab.strip()

    if labels:
        devices = [(a, n) for a, n in devices if short_id(n).upper() in labels]
        missing = set(labels) - {short_id(n).upper() for _, n in devices}
        if missing:
            print("not in range: {}".format(", ".join(sorted(missing))))
            return 1
    devices = devices[:CONNECTION_LIMIT]

    out = args.out
    if not out.endswith(".csv"):
        out = out + ".mocopi.csv"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    t_launch = time.time()
    fh = open(out, "w", newline="")
    writer = csv.writer(fh)
    writer.writerow(HEADER)

    stats = {}
    # The duration clock starts at the FIRST SAMPLE, not at launch: BLE
    # connect + service discovery + the paced GATT handshake can eat
    # several seconds, and that time is not data.
    clock = {"t0": None}

    def on_sample(sensor_id, t_host, t_dev_ms, quat, accel):
        if clock["t0"] is None:
            clock["t0"] = t_host
            print("\nfirst sample after {:.1f}s of setup; clock starts now"
                  .format(t_host - t_launch))
        writer.writerow([
            round(t_host - clock["t0"], 4), sensor_id, t_dev_ms,
            round(quat[0], 6), round(quat[1], 6), round(quat[2], 6), round(quat[3], 6),
            round(accel[0], 4), round(accel[1], 4), round(accel[2], 4),
        ])
        s = stats.setdefault(sensor_id, {"n": 0, "amag": 0.0})
        s["n"] += 1
        s["amag"] += math.sqrt(sum(v * v for v in accel))

    sensors = [
        MocopiBLESensor(address=a, name=n,
                        label=labels.get(short_id(n).upper()),
                        on_sample=on_sample,
                        auto_reconnect=not args.no_reconnect)
        for a, n in devices
    ]

    stop_event = asyncio.Event()
    loop = asyncio.get_event_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    print("\nrecording -> {}   (Ctrl+C to stop)".format(out))
    tasks = [asyncio.ensure_future(s.run(stop_event)) for s in sensors]
    tasks.append(asyncio.ensure_future(
        status(sensors, stats, stop_event, clock, args.duration, fh)))
    await asyncio.gather(*tasks)

    fh.close()
    total = sum(s.samples for s in sensors)
    span = 0.0 if clock["t0"] is None else time.time() - clock["t0"]
    print("\nwrote {} samples over {:.1f}s of streaming -> {}".format(
        total, span, out))
    for s in sensors:
        if s.dropped:
            print("  [{}] {} queued samples dropped".format(s.sensor_id, s.dropped))
    return 0


async def status(sensors, stats, stop_event, clock, duration, fh):
    """One status line per second: per-sensor rate and mean |a|.

    The duration countdown does not begin until the first sample lands.
    """
    last = {s.sensor_id: 0 for s in sensors}
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=1.0)
            break
        except asyncio.TimeoutError:
            pass
        fh.flush()
        parts = []
        for s in sensors:
            n = s.samples
            hz = n - last[s.sensor_id]
            last[s.sensor_id] = n
            st = stats.get(s.sensor_id)
            amag = (st["amag"] / st["n"]) if st and st["n"] else 0.0
            flag = "" if s.connected else "!"
            parts.append("{}{} {:3d}Hz |a|{:.2f}".format(flag, s.sensor_id, hz, amag))
        if clock["t0"] is None:
            sys.stdout.write("\r  connecting ...   ")
            sys.stdout.flush()
            continue
        elapsed = time.time() - clock["t0"]
        sys.stdout.write("\r{:6.1f}s  {}   ".format(elapsed, "  ".join(parts)))
        sys.stdout.flush()
        if duration and elapsed >= duration:
            stop_event.set()
            break
    print()


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scan", action="store_true", help="list sensors and exit")
    p.add_argument("--scan-time", type=float, default=6.0, help="scan seconds")
    p.add_argument("--out", default="data/raw/mocopi", help="output CSV path or stem")
    p.add_argument("--duration", type=float, default=0.0,
                   help="stop after N seconds OF DATA, counted from the "
                        "first sample, not from launch (0 = until Ctrl+C)")
    p.add_argument("--label", action="append", default=[], metavar="NAME=ID",
                   help="name a sensor, e.g. --label head=AB12C (repeatable)")
    p.add_argument("--no-reconnect", action="store_true",
                   help="do not retry after a dropout")
    args = p.parse_args()

    if args.scan:
        asyncio.run(do_scan(args.scan_time))
        return 0
    return asyncio.run(record(args))


if __name__ == "__main__":
    sys.exit(main() or 0)

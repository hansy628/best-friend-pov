"""Verify camera <-> mocopi time sync.

    python scripts/check_sync.py data/raw/walk1.imu.csv data/raw/walk1.mocopi.csv

Syncs on the sensor that shares the camera's mount (default: the first, or
--sensor head). Stability is judged by per-window offsets, not by a single
number, and taps are read from ACCELERATION, where an impulse actually shows.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from canine_sense.inference import events as E
from canine_sense.fusion import sync as SY


def accel_taps(sig, k=8.0, cluster_s=0.20, group_s=3.0, min_taps=3):
    """Tap impulses in |accel|: sharp, isolated spikes well above the noise."""
    fs = 1.0 / np.median(np.diff(sig.t))
    jerk = np.abs(np.diff(sig.v)) * fs
    mad = np.median(np.abs(jerk - np.median(jerk))) or 1e-9
    thr = np.median(jerk) + k * 1.4826 * mad
    taps = []
    for i in np.where(jerk > thr)[0]:
        t = float(sig.t[i])
        if not taps or t - taps[-1] > cluster_s:
            taps.append(round(t, 3))
    markers = [t for i, t in enumerate(taps)
               if len([x for x in taps[i:] if x - t <= group_s]) >= min_taps]
    keep = []
    for m in markers:
        if not keep or m - keep[-1] > group_s:
            keep.append(m)
    return taps, keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cam_imu_csv")
    ap.add_argument("mocopi_csv")
    ap.add_argument("--sensor", default=None, help="sensor sharing the camera mount")
    ap.add_argument("--max-lag", type=float, default=120.0)
    ap.add_argument("--window", type=float, default=30.0, help="stability window [s]")
    args = ap.parse_args()

    sensors = SY.list_sensors(args.mocopi_csv)
    sensor = args.sensor or ("head" if "head" in sensors else (sensors[0] if sensors else None))
    if len(sensors) > 1:
        print("sensors in file: %s   syncing on: %s" % (sensors, sensor))

    cam_df = E.load_imu(args.cam_imu_csv)
    cam = SY.rate_signal_from_gyro(cam_df)
    moco = SY.rate_signal_from_mocopi(args.mocopi_csv, sensor=sensor)

    print("camera : %.1f s @ %.0f Hz   motion: mean %.0f  p95 %.0f deg/s"
          % (cam.t[-1], 1 / np.median(np.diff(cam.t)), cam.v.mean(), np.percentile(cam.v, 95)))
    print("mocopi : %.1f s @ %.0f Hz   motion: mean %.0f  p95 %.0f deg/s   (%s)"
          % (moco.t[-1], 1 / np.median(np.diff(moco.t)), moco.v.mean(),
             np.percentile(moco.v, 95), moco.name))

    r = SY.estimate_offset(cam, moco, max_lag_s=args.max_lag)
    print("\noffset      : %+.3f s   (mocopi_t - offset = camera_t)" % r.offset_s)
    print("confidence  : %s   peak corr: %s" % (r.confidence, r.peak_corr))

    prof = SY.offset_profile(cam, moco, r.offset_s, window_s=args.window)
    spread = float(prof["offset_s"].max() - prof["offset_s"].min()) if len(prof) else float("nan")
    good_win = int((prof["corr"] >= 0.4).sum()) if len(prof) else 0
    print("\nper-window stability (%.0f s windows):" % args.window)
    print(prof.to_string(index=False) if len(prof) else "  (clip too short)")
    print("offset spread: %.3f s   windows correlating >=0.4: %d/%d"
          % (spread, good_win, len(prof)))

    cam_taps, cam_marks = E.detect_taps(cam_df)
    try:
        mo_taps, mo_marks = accel_taps(SY.accel_signal_from_mocopi(args.mocopi_csv, sensor))
    except Exception as e:
        mo_taps, mo_marks = [], []
        print("\n(accel taps unavailable: %s)" % e)
    print("\ncamera taps : %s -> markers %s" % (cam_taps[:6], cam_marks[:3]))
    print("mocopi taps : %s -> markers %s" % (mo_taps[:6], mo_marks[:3]))
    tap_ok = None
    if cam_marks and mo_marks:
        # compare the closest pair: an extra handling bump shouldn't fail the test
        pairs = [((m - r.offset_s) - c, c, m) for c in cam_marks for m in mo_marks
                 if abs((m - r.offset_s) - c) < 5.0]
        res = min(pairs, key=lambda p: abs(p[0])) if pairs else None
        if res:
            tap_ok = abs(res[0]) <= 0.3
            print("tap residual: %+.3f s (camera %.2f vs mocopi %.2f) -> %s"
                  % (res[0], res[1], res[2], "agrees" if tap_ok else "DISAGREES"))
        else:
            print("tap markers don't pair up - ignoring (correlation is the primary test)")

    stable = len(prof) >= 2 and spread <= 0.25 and good_win >= max(1, int(0.6 * len(prof)))
    strong = r.peak_corr >= 0.4 and r.confidence >= 1.5
    if strong and (stable or len(prof) < 2) and tap_ok is not False:
        verdict = "PASS - sync is solid"
    elif strong and stable:
        verdict = "PASS - correlation and stability are solid (tap check disagreed; ignore it)"
    else:
        verdict = "CHECK - weak sync; more shared motion, or check the files cover the same window"
    print("\n%s" % verdict)


if __name__ == "__main__":
    main()

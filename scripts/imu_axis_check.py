"""Step 2: identify which gyro axis is yaw / pitch / roll, and find candidate events.

Place at: tools/imu_axis_check.py  (run from the project root)

Usage:
    python tools/imu_axis_check.py data/raw/vid_init.imu.csv
    python tools/imu_axis_check.py data/raw/vid_init.imu.csv --win 5 --plot

What it does
  1. Splits the clip into fixed windows and reports RMS per axis, so the
     yaw / pitch / roll blocks of the test sequence stand out.
  2. Reports the quietest window (still baseline) and the noise floor.
  3. Finds candidate "snap" events: |gyro| peaks well above the baseline.
Python 3.6+ compatible.
"""
import argparse

import numpy as np
import pandas as pd


def window_table(df, win_s):
    """RMS of each gyro axis per window, plus the dominant axis."""
    edges = np.arange(0, df.t_s.iloc[-1] + win_s, win_s)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        seg = df[(df.t_s >= a) & (df.t_s < b)]
        if len(seg) < 10:
            continue
        rms = {c: float(np.sqrt(np.mean(seg[c].values ** 2))) for c in ("gx", "gy", "gz")}
        dom = max(rms, key=rms.get)
        total = sum(rms.values()) or 1.0
        rows.append({
            "t0": round(a, 1), "t1": round(b, 1),
            "gx_rms": round(rms["gx"], 1), "gy_rms": round(rms["gy"], 1),
            "gz_rms": round(rms["gz"], 1),
            "dominant": dom, "dom_share": round(rms[dom] / total, 2),
            "max_mag": round(float(seg.gyro_mag.max()), 1),
        })
    return pd.DataFrame(rows)


def find_events(df, baseline, k=8.0, min_gap_s=1.0, decim=10):
    """Peaks of |gyro| above k * baseline, separated by at least min_gap_s."""
    d = df.iloc[::decim].reset_index(drop=True)  # 1000 Hz -> 100 Hz is plenty
    thr = max(k * baseline, 60.0)
    above = d[d.gyro_mag > thr]
    events, last_t = [], -1e9
    for _, r in above.iterrows():
        if r.t_s - last_t >= min_gap_s:
            events.append({"t_s": round(float(r.t_s), 2), "peak": round(float(r.gyro_mag), 1)})
            last_t = r.t_s
        elif events and r.gyro_mag > events[-1]["peak"]:
            events[-1] = {"t_s": round(float(r.t_s), 2), "peak": round(float(r.gyro_mag), 1)}
    return pd.DataFrame(events), thr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--win", type=float, default=5.0, help="window length [s]")
    ap.add_argument("--k", type=float, default=8.0, help="event threshold = k x baseline")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    if "gyro_mag" not in df:
        df["gyro_mag"] = np.sqrt(df.gx ** 2 + df.gy ** 2 + df.gz ** 2)

    wt = window_table(df, args.win)
    pd.set_option("display.width", 120)
    print("\n--- per-window RMS [deg/s] ---")
    print(wt.to_string(index=False))

    quiet = wt.loc[wt[["gx_rms", "gy_rms", "gz_rms"]].sum(axis=1).idxmin()]
    baseline = float(df[(df.t_s >= quiet.t0) & (df.t_s < quiet.t1)].gyro_mag.std())
    print("\nquietest window: {:.1f}-{:.1f} s   noise floor (std of |gyro|): {:.2f} deg/s"
          .format(quiet.t0, quiet.t1, baseline))

    ev, thr = find_events(df, baseline, k=args.k)
    print("\n--- candidate events (threshold {:.0f} deg/s) ---".format(thr))
    print(ev.to_string(index=False) if len(ev) else "none found")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(df.t_s, df.gyro_mag, lw=0.6, color="0.3")
        ax.axhline(thr, color="r", ls="--", lw=1, label="event threshold")
        for t in ev.t_s:
            ax.axvline(t, color="tab:orange", lw=0.8, alpha=0.7)
        ax.set_xlabel("t [s]"); ax.set_ylabel("|gyro| [deg/s]"); ax.legend()
        out = args.csv.replace(".csv", ".events.png")
        fig.tight_layout(); fig.savefig(out, dpi=120)
        print("\nplot ->", out)


if __name__ == "__main__":
    main()

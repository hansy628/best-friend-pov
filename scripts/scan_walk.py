"""Scan a whole walk for subjects and report what she met, and how she reacted.

    python scripts/scan_walk.py data/raw/outdoortest11 --fps 2
    python scripts/scan_walk.py data/raw/walk1 --fps 2 --open-vocab

Writes data/out/<name>_scan.csv, which make_report.py picks up automatically.
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from canine_sense.inference import events as E, scan as SC
from canine_sense.fusion import body as B

ap = argparse.ArgumentParser()
ap.add_argument("base")
ap.add_argument("--fps", type=float, default=2.0)
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--open-vocab", action="store_true")
a = ap.parse_args()

df, path = SC.scan_video(a.base, fps=a.fps, conf=a.conf, open_vocab=a.open_vocab)
print("\n%d detections -> %s" % (len(df), path))
if len(df):
    print(df.label.value_counts().to_string())

raw = E.load_imu(a.base + ".imu.csv")
d = E.resample(raw)
r, (bt, act) = B.sync_and_hip(raw, a.base + ".mocopi.csv")
enc = SC.add_reactions(SC.encounters(df), d, bt, act)
if len(enc):
    print("\nencounters and how she reacted:")
    cols = [c for c in ("t_start", "label", "conf", "dur_s", "head_peak_dps",
                        "head_lat_s", "body_before", "stop_lat_s") if c in enc]
    print(enc[cols].to_string(index=False))
else:
    print("\nno encounters passed the filters")

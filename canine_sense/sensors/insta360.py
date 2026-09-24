"""Insta360 GO 3 clip loader: extracts embedded gyro/accel data and video metadata.

Place at: canine_sense/sensors/insta360.py

Usage (step 1 sanity check):
    python -m canine_sense.sensors.insta360 path/to/VID_xxx.mp4 --csv --plot

Requires: pip install telemetry-parser pandas matplotlib opencv-python
Python 3.6+ compatible (no walrus, no X | Y types) so it can run on the Jetson later.
"""
import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


class Insta360Clip:
    """One raw Insta360 video file plus its embedded IMU stream."""

    def __init__(self, path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self._imu = None  # type: Optional[pd.DataFrame]
        self._camera = None
        self._model = None

    # ---------- IMU ----------
    def imu(self):
        """DataFrame: t_s (from first sample), gx, gy, gz [deg/s], ax, ay, az [m/s^2]."""
        if self._imu is None:
            import telemetry_parser

            tp = telemetry_parser.Parser(str(self.path))
            self._camera, self._model = tp.camera, tp.model
            samples = tp.normalized_imu()
            if not samples:
                raise RuntimeError(
                    "No IMU samples found. Use the ORIGINAL file copied from the camera, "
                    "not an Insta360-app export (exports drop the gyro data)."
                )
            rows = []
            for s in samples:
                g = s.get("gyro") or [np.nan] * 3
                a = s.get("accl") or [np.nan] * 3
                rows.append((s["timestamp_ms"], g[0], g[1], g[2], a[0], a[1], a[2]))
            df = pd.DataFrame(rows, columns=["t_ms", "gx", "gy", "gz", "ax", "ay", "az"])
            df = df.sort_values("t_ms").drop_duplicates("t_ms").reset_index(drop=True)
            df["t_s"] = (df["t_ms"] - df["t_ms"].iloc[0]) / 1000.0
            df["gyro_mag"] = np.sqrt(df.gx ** 2 + df.gy ** 2 + df.gz ** 2)
            self._imu = df[["t_s", "gx", "gy", "gz", "ax", "ay", "az", "gyro_mag"]]
        return self._imu

    def imu_rate_hz(self):
        dt = np.diff(self.imu()["t_s"].values)
        return float(1.0 / np.median(dt)) if len(dt) else float("nan")

    # ---------- Video ----------
    def video_info(self):
        """fps, frame count, duration [s] via OpenCV."""
        import cv2

        cap = cv2.VideoCapture(str(self.path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        return {"fps": fps, "frames": n, "duration_s": n / fps if fps else float("nan"),
                "width": w, "height": h}

    # ---------- Outputs ----------
    def save_csv(self, out=None):
        out = Path(out) if out else self.path.with_suffix(".imu.csv")
        self.imu().to_csv(out, index=False)
        return out

    def plot(self, out=None):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        df = self.imu()
        fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
        for c in ("gx", "gy", "gz"):
            axes[0].plot(df.t_s, df[c], lw=0.8, label=c)
        axes[0].set_ylabel("gyro [deg/s]")
        axes[0].legend(loc="upper right")
        axes[1].plot(df.t_s, df.gyro_mag, lw=0.8, color="k")
        axes[1].set_ylabel("|gyro| [deg/s]")
        axes[1].set_xlabel("time since first IMU sample [s]")
        fig.suptitle(self.path.name)
        fig.tight_layout()
        out = Path(out) if out else self.path.with_suffix(".imu.png")
        fig.savefig(out, dpi=120)
        plt.close(fig)
        return out

    def report(self):
        df = self.imu()
        lines = [
            "file:           {}".format(self.path.name),
            "camera/model:   {} / {}".format(self._camera, self._model),
            "IMU samples:    {}".format(len(df)),
            "IMU rate:       {:.0f} Hz".format(self.imu_rate_hz()),
            "IMU duration:   {:.2f} s".format(df.t_s.iloc[-1]),
            "max |gyro|:     {:.0f} deg/s".format(df.gyro_mag.max()),
        ]
        try:
            v = self.video_info()
            lines += [
                "video:          {}x{} @ {:.2f} fps, {} frames".format(
                    v["width"], v["height"], v["fps"], v["frames"]),
                "video duration: {:.2f} s  (IMU - video = {:+.2f} s)".format(
                    v["duration_s"], df.t_s.iloc[-1] - v["duration_s"]),
            ]
        except Exception as e:  # OpenCV missing or codec issue shouldn't block IMU work
            lines.append("video info unavailable: {}".format(e))
        return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Extract gyro/accel from an Insta360 clip")
    ap.add_argument("clip")
    ap.add_argument("--csv", action="store_true", help="write <clip>.imu.csv")
    ap.add_argument("--plot", action="store_true", help="write <clip>.imu.png")
    args = ap.parse_args()

    clip = Insta360Clip(args.clip)
    print(clip.report())
    if args.csv:
        print("csv  ->", clip.save_csv())
    if args.plot:
        print("plot ->", clip.plot())


if __name__ == "__main__":
    main()

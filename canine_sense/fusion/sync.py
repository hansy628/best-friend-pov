"""Align the Insta360 gyro stream with a Mocopi motion log.

No shared clock is needed: both sensors observe the same physical motion, so
the time offset is the lag that maximizes the cross-correlation of their
angular-rate signals.

Typical use:
    cam  = sync.rate_signal_from_gyro(E.load_imu('clip.imu.csv'))
    moco = sync.rate_signal_from_mocopi('mocopi_head.csv')
    r = sync.estimate_offset(cam, moco)     # r.offset_s, r.confidence
    # mocopi_t - r.offset_s == camera_t

Python 3.6+ compatible.
"""
from collections import namedtuple

import numpy as np
import pandas as pd

FS = 50.0  # common grid for correlation

Signal = namedtuple("Signal", "t v name")
SyncResult = namedtuple("SyncResult", "offset_s confidence peak_corr drift_s note")


# ---------- building comparable signals ----------

def rate_signal_from_gyro(df, cols=("gx", "gy", "gz"), name="camera"):
    """|gyro| from a camera/IMU CSV (already deg/s)."""
    v = np.sqrt(sum(df[c].values ** 2 for c in cols))
    return Signal(df.t_s.values.astype(float), v, name)


def rate_signal_from_quat(df, t_col="t_s", cols=("qw", "qx", "qy", "qz"), name="mocopi"):
    """Angular rate magnitude [deg/s] from an orientation quaternion series.

    Uses the relative rotation between consecutive samples:
        angle = 2 * arccos(|dot(q_k, q_k+1)|),  rate = angle / dt
    """
    t = df[t_col].values.astype(float)
    q = df[list(cols)].values.astype(float)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    dot = np.abs(np.sum(q[1:] * q[:-1], axis=1)).clip(0, 1)
    dt = np.diff(t)
    dt[dt <= 0] = np.nan
    rate = np.degrees(2.0 * np.arccos(dot)) / dt
    rate = np.nan_to_num(rate)
    return Signal(t[1:], rate, name)


def list_sensors(csv_path):
    """Sensor ids present in a mocopi log."""
    df = pd.read_csv(csv_path)
    return sorted(df["sensor"].astype(str).unique()) if "sensor" in df else []


def _to_seconds(t):
    """Scale a time column to seconds from its own sample spacing."""
    dt = float(np.nanmedian(np.diff(t)))
    for div in (1.0, 1e3, 1e6, 1e9):          # s, ms, us, ns
        if 1e-4 <= dt / div <= 1.0:            # 1 Hz .. 10 kHz
            return t / div
    return t / 1e3 if dt > 100 else t


def rate_signal_from_mocopi(csv_path, sensor=None, t_col=None, name=None,
                            prefer_device_clock=True):
    """Angular-rate signal from a mocopi_ble recording.

    Handles the recorder's real format:
      * several sensors interleaved in one file -> pick one (`sensor=`)
      * two frames per BLE packet share a host timestamp -> use t_dev_ms
      * quaternions are not unit-norm -> normalized before differentiating
    """
    df = pd.read_csv(csv_path)
    low = {c.lower().strip(): c for c in df.columns}

    if "sensor" in low:
        ids = sorted(df[low["sensor"]].astype(str).unique())
        sensor = str(sensor) if sensor is not None else ids[0]
        if sensor not in ids:
            raise ValueError("sensor {} not in {} ({})".format(sensor, csv_path, ids))
        df = df[df[low["sensor"]].astype(str) == sensor]
    name = name or ("mocopi" + (":" + sensor if sensor else ""))

    if t_col is None:
        # device clock first: the host timestamp repeats for paired frames
        order = (["t_dev_ms", "t_dev_ns", "t_dev"] if prefer_device_clock else []) + \
                ["t_s", "time", "timestamp", "t", "time_s", "sec", "ts"]
        t_col = next((low[k] for k in order if k in low), df.columns[0])
    t = _to_seconds(df[t_col].values.astype(float))

    keep = np.concatenate([[True], np.diff(t) > 0])   # drop repeats / rewinds
    df, t = df[keep], t[keep] - t[keep][0]
    df = df.assign(t_s=t)

    gyro = [low[k] for k in ("gx", "gy", "gz") if k in low]
    if len(gyro) == 3:
        return rate_signal_from_gyro(df, tuple(gyro), name)
    quat = [low[k] for k in ("qw", "qx", "qy", "qz") if k in low]
    if len(quat) == 4:
        return rate_signal_from_quat(df, "t_s", tuple(quat), name)
    raise ValueError("no gyro (gx,gy,gz) or quaternion (qw,qx,qy,qz) columns in "
                     + csv_path + "; columns are: " + ", ".join(df.columns))


# ---------- correlation ----------

def _prep(sig, fs=FS, smooth_s=0.2):
    """Uniform grid, smoothed, mean-removed, unit variance."""
    t = np.arange(sig.t[0], sig.t[-1], 1.0 / fs)
    v = np.interp(t, sig.t, sig.v)
    n = max(int(smooth_s * fs), 1)
    v = pd.Series(v).rolling(n, center=True, min_periods=1).mean().values
    v = v - v.mean()
    s = v.std()
    return t, (v / s if s > 0 else v)


def estimate_offset(ref, other, fs=FS, max_lag_s=60.0, check_drift=True):
    """Lag that best aligns `other` onto `ref`.

    Returns SyncResult where other_time - offset_s == ref_time.
    confidence = peak correlation / next-best distinct peak (>1.5 is solid).
    """
    t_a, a = _prep(ref, fs)
    t_b, b = _prep(other, fs)
    n_max = int(max_lag_s * fs)

    corr = np.correlate(a, b, mode="full") / max(len(a), len(b))
    lags = (np.arange(-len(b) + 1, len(a))) / fs + (t_a[0] - t_b[0])
    keep = np.abs(lags - (t_a[0] - t_b[0])) <= max_lag_s if n_max else np.ones_like(lags, bool)
    corr, lags = corr[keep], lags[keep]

    i = int(np.argmax(corr))
    # negated so the result reads: other_time - offset_s == ref_time
    peak, offset = float(corr[i]), -float(lags[i])

    guard = int(1.0 * fs)  # ignore +-1 s around the peak when looking for a rival
    mask = np.ones_like(corr, bool)
    mask[max(0, i - guard):i + guard] = False
    rival = float(np.max(corr[mask])) if mask.any() else 0.0
    conf = peak / rival if rival > 0 else float("inf")

    drift, note = None, ""
    if check_drift and len(t_a) > 20 * fs:
        half = len(a) // 2
        try:
            # search only NEAR the global offset: an unconstrained half-window
            # search can lock onto a spurious peak and invent huge "drift"
            o1 = refine_offset(Signal(t_a[:half], a[:half], "a1"), other, offset, fs=fs)
            o2 = refine_offset(Signal(t_a[half:], a[half:], "a2"), other, offset, fs=fs)
            if o1 is not None and o2 is not None:
                drift = round(o2 - o1, 3)
                if abs(drift) > 0.5:
                    note = ("clock drift {:+.2f}s across the clip - split long "
                            "recordings or resample".format(drift))
        except Exception:
            pass
    if conf < 1.5:
        note = (note + " | " if note else "") + "low confidence - verify against the tap marker"
    return SyncResult(round(offset, 3), round(conf, 2), round(peak, 3), drift, note)


def refine_offset(ref, other, around_s, span_s=3.0, step_s=0.02, fs=FS):
    """Best offset within +-span_s of a known answer (returns None if unusable)."""
    t_a, a = _prep(ref, fs)
    t_b, b = _prep(other, fs)
    best, best_lag = -2.0, None
    for lag in np.arange(around_s - span_s, around_s + span_s, step_s):
        v = np.interp(t_a + lag, t_b, b, left=np.nan, right=np.nan)
        ok = np.isfinite(v)
        if ok.sum() < 2 * fs:
            continue
        c = float(np.corrcoef(a[ok], v[ok])[0, 1])
        if c > best:
            best, best_lag = c, float(lag)
    return None if best_lag is None else round(best_lag, 3)


def offset_profile(ref, other, offset_s, window_s=30.0, fs=FS):
    """Offset and correlation per window - the honest drift/stability check."""
    rows = []
    for t0 in np.arange(ref.t[0], ref.t[-1] - window_s + 1e-9, window_s):
        m = (ref.t >= t0) & (ref.t < t0 + window_s)
        if m.sum() < 2 * fs:
            continue
        sub = Signal(ref.t[m], ref.v[m], "win")
        lag = refine_offset(sub, other, offset_s, fs=fs)
        if lag is None:
            continue
        t_a, a = _prep(sub, fs)
        t_b, b = _prep(other, fs)
        v = np.interp(t_a + lag, t_b, b, left=np.nan, right=np.nan)
        ok = np.isfinite(v)
        corr = float(np.corrcoef(a[ok], v[ok])[0, 1]) if ok.sum() > 2 * fs else float("nan")
        rows.append({"t0": round(float(t0), 1), "t1": round(float(t0 + window_s), 1),
                     "offset_s": lag, "corr": round(corr, 3)})
    return pd.DataFrame(rows)


def accel_signal_from_mocopi(csv_path, sensor=None):
    """|acceleration| from a mocopi log - taps show up here, not in rotation."""
    df = pd.read_csv(csv_path)
    low = {c.lower().strip(): c for c in df.columns}
    if "sensor" in low:
        ids = sorted(df[low["sensor"]].astype(str).unique())
        sensor = str(sensor) if sensor is not None else ids[0]
        df = df[df[low["sensor"]].astype(str) == sensor]
    tcol = low.get("t_dev_ms", low.get("t_s", df.columns[0]))
    t = _to_seconds(df[tcol].values.astype(float))
    keep = np.concatenate([[True], np.diff(t) > 0])
    df, t = df[keep], t[keep] - t[keep][0]
    acc = [low[k] for k in ("ax", "ay", "az") if k in low]
    if len(acc) != 3:
        raise ValueError("no ax/ay/az columns in " + csv_path)
    v = np.sqrt(sum(df[c].values.astype(float) ** 2 for c in acc))
    return Signal(t, v, "mocopi-accel" + (":" + sensor if sensor else ""))


def align_to_camera(mocopi_df, offset_s, t_col="t_s"):
    """Shift a Mocopi frame onto the camera timeline."""
    out = mocopi_df.copy()
    out[t_col] = out[t_col].astype(float) - offset_s
    return out


def verify_with_taps(cam_tap_s, mocopi_tap_s, offset_s, tol_s=0.3):
    """Cross-check the correlation offset against the 3-tap marker."""
    resid = (mocopi_tap_s - offset_s) - cam_tap_s
    return {"residual_s": round(float(resid), 3), "ok": bool(abs(resid) <= tol_s)}

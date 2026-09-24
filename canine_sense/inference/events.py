"""Motion event detection from a head/harness IMU stream.

Two detectors, both working on the gyro:

  detect_taps()       very short, broadband impulses -> the 3-tap sync marker
  detect_head_snaps() fast yaw rotations -> the dog noticed something

Axis mapping is configurable: on the 2026-09-22 handheld calibration clip
gy = yaw, gx = pitch, gz = roll. Re-verify after mounting on the dog.

Python 3.6+ compatible.
"""
import numpy as np
import pandas as pd

AXES = {"yaw": "gy", "pitch": "gx", "roll": "gz"}  # verified handheld, 2026-09-22


def load_imu(csv_path):
    df = pd.read_csv(csv_path)
    if "gyro_mag" not in df:
        df["gyro_mag"] = np.sqrt(df.gx ** 2 + df.gy ** 2 + df.gz ** 2)
    return df


def resample(df, fs=100.0):
    """Uniform grid at fs Hz (raw stream is ~1000 Hz)."""
    t = np.arange(0.0, float(df.t_s.iloc[-1]), 1.0 / fs)
    out = {"t_s": t}
    for c in ("gx", "gy", "gz", "ax", "ay", "az"):
        if c in df:
            out[c] = np.interp(t, df.t_s.values, df[c].values)
    out["gyro_mag"] = np.sqrt(out["gx"] ** 2 + out["gy"] ** 2 + out["gz"] ** 2)
    return pd.DataFrame(out)


def _raw_fs(df):
    return float(1.0 / np.median(np.diff(df.t_s.values)))


def detect_taps(df_raw, jerk_thr=30000.0, cluster_s=0.20, group_s=3.0, min_taps=3):
    """Sync-marker taps: impulses with a very high rate of change of |gyro|.

    Returns (taps, markers): tap times [s], and the start time of each group of
    >= min_taps taps within group_s (the sync marker to align other streams to).
    """
    fs = _raw_fs(df_raw)
    t = df_raw.t_s.values
    jerk = np.abs(np.diff(df_raw.gyro_mag.values)) * fs  # deg/s^2
    idx = np.where(jerk > jerk_thr)[0]
    taps = []
    for i in idx:
        ti = t[i]
        if not taps or ti - taps[-1] > cluster_s:
            taps.append(float(ti))
    markers = []
    for i, ti in enumerate(taps):
        grp = [x for x in taps[i:] if x - ti <= group_s]
        if len(grp) >= min_taps and (not markers or ti - markers[-1] > group_s):
            markers.append(round(ti, 3))
    return [round(x, 3) for x in taps], markers


def detect_head_snaps(df, yaw=None, peak_thr=200.0, accel_thr=2500.0,
                      refractory_s=1.0, fs=100.0):
    """Fast yaw rotations: |yaw rate| peak AND high angular acceleration.

    peak_thr  [deg/s]    minimum peak yaw rate
    accel_thr [deg/s^2]  minimum rise rate into that peak
    Returns a DataFrame: t_s, peak_dps, accel_dps2, score.
    """
    yaw = yaw or AXES["yaw"]
    d = df if abs(_raw_fs(df) - fs) < 5 else resample(df, fs)
    w = d[yaw].values
    acc = np.abs(np.gradient(w, 1.0 / fs))
    mag = np.abs(w)

    hits = np.where((mag > peak_thr) & (acc > accel_thr))[0]
    events, last_t = [], -1e9
    for i in hits:
        ti = float(d.t_s.values[i])
        if ti - last_t >= refractory_s:
            events.append({"t_s": round(ti, 2), "peak_dps": round(float(mag[i]), 1),
                           "accel_dps2": round(float(acc[i]), 0)})
            last_t = ti
        elif events and mag[i] > events[-1]["peak_dps"]:
            events[-1] = {"t_s": round(ti, 2), "peak_dps": round(float(mag[i]), 1),
                          "accel_dps2": round(float(acc[i]), 0)}
    ev = pd.DataFrame(events)
    if len(ev):
        ev["score"] = (ev.peak_dps / peak_thr * ev.accel_dps2 / accel_thr).round(2)
    return ev


def motion_energy(d, win_s=0.5, fs=100.0):
    """Rolling RMS of |gyro| -> how much the head is moving overall [deg/s]."""
    n = max(int(win_s * fs), 1)
    s = pd.Series(d.gyro_mag.values ** 2)
    return np.sqrt(s.rolling(n, center=True, min_periods=1).mean()).values


def detect_orienting(d, snaps=None, fs=100.0, look_s=(0.2, 1.7), pre_s=(-1.2, -0.3),
                     freeze_ratio=0.35, freeze_abs=25.0, **snap_kw):
    """Head snap + the stillness that follows it = an orienting response.

    For each snap, compare motion energy in the window AFTER it against the
    window BEFORE. A freeze is a drop to freeze_ratio of the pre-level, or an
    absolute level below freeze_abs deg/s.

    Returns the snap table plus: e_pre, e_post, ratio, freeze (bool), score.
    """
    if snaps is None:
        snaps = detect_head_snaps(d, fs=fs, **snap_kw)
    if not len(snaps):
        return snaps
    e = motion_energy(d, fs=fs)
    t = d.t_s.values
    rows = []
    for _, s in snaps.iterrows():
        def level(a, b):
            m = (t >= s.t_s + a) & (t < s.t_s + b)
            return float(np.median(e[m])) if m.any() else float("nan")
        e_pre, e_post = level(*pre_s), level(*look_s)
        ratio = e_post / e_pre if e_pre and e_pre == e_pre else float("nan")
        frozen = bool(e_post < freeze_abs or (ratio == ratio and ratio < freeze_ratio))
        r = dict(s)
        r.update({"e_pre": round(e_pre, 1), "e_post": round(e_post, 1),
                  "ratio": round(ratio, 2) if ratio == ratio else None,
                  "freeze": frozen})
        r["score"] = round(float(s.get("score", 1.0)) * (2.0 if frozen else 1.0), 2)
        rows.append(r)
    out = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)
    return out


def top_events(d, k=5, **kw):
    """The k highest-scoring orienting events — what the Walk Report shows."""
    ev = detect_orienting(d, **kw)
    return ev.head(k) if len(ev) else ev


def band_power_ratio(d, t_s, lo=3.0, hi=8.0, win_s=1.0, fs=100.0, col="gyro_mag"):
    """Fraction of motion power in a frequency band around t_s.

    A body shake is a sustained 3-8 Hz oscillation; an orienting turn is a
    one-off sweep with its energy below ~2 Hz.
    """
    m = (d.t_s >= t_s - win_s / 2) & (d.t_s < t_s + win_s / 2)
    v = d[col].values[m.values]
    if len(v) < int(0.5 * fs):
        return 0.0
    v = v - v.mean()
    spec = np.abs(np.fft.rfft(v * np.hanning(len(v)))) ** 2
    f = np.fft.rfftfreq(len(v), 1.0 / fs)
    tot = spec.sum()
    return float(spec[(f >= lo) & (f <= hi)].sum() / tot) if tot > 0 else 0.0


def filter_events(d, events, raw_df=None, tap_times=None, tap_guard_s=2.5,
                  shake_ratio=0.35, require_freeze=False, fs=100.0):
    """Drop handling/tap artifacts and body shakes from an event table.

    tap windows : hands on the collar produce the largest spikes in the whole
                  recording - they are not the dog noticing something.
    shake       : whole-body shake-off, high power in the 3-8 Hz band.
    """
    if not len(events):
        return events
    taps = list(tap_times or [])
    if raw_df is not None and not taps:
        taps, _ = detect_taps(raw_df)
    ev = events.copy()
    ev["near_tap"] = [bool(any(abs(float(t) - x) <= tap_guard_s for x in taps)) for t in ev.t_s]
    ev["shake"] = [band_power_ratio(d, float(t), fs=fs) >= shake_ratio for t in ev.t_s]
    keep = ~(ev.near_tap | ev.shake)
    if require_freeze and "freeze" in ev:
        keep &= ev.freeze.astype(bool)
    return ev[keep].sort_values("score", ascending=False).reset_index(drop=True)


# ---------- body context (hip sensor) ----------
# On a walk the head-only "freeze" test fails: locomotion keeps motion energy
# near 100 deg/s, so the post-snap drop never registers. The body stopping is
# the real orienting signal, and that is what the hip sensor sees.

STOP_THR_DPS = 40.0   # below this the dog is not walking (outdoor data, 2026-09-23)


def body_activity(hip_t, hip_v, offset_s=0.0, smooth_s=0.5):
    """Hip angular rate on the CAMERA timeline, smoothed. Returns (t, act)."""
    t = np.asarray(hip_t, float) - float(offset_s)
    n = max(int(smooth_s / max(np.median(np.diff(t)), 1e-6)), 1)
    act = pd.Series(np.asarray(hip_v, float)).rolling(n, center=True, min_periods=1).median().values
    return t, act


def detect_stops(t, act, thr=STOP_THR_DPS, min_dur_s=0.7):
    """Intervals where the dog stopped moving. Returns [(t0, t1), ...]."""
    low, runs, start = act < thr, [], None
    for i, f in enumerate(low):
        if f and start is None:
            start = i
        elif not f and start is not None:
            if t[i] - t[start] >= min_dur_s:
                runs.append((round(float(t[start]), 2), round(float(t[i]), 2)))
            start = None
    if start is not None and t[-1] - t[start] >= min_dur_s:
        runs.append((round(float(t[start]), 2), round(float(t[-1]), 2)))
    return runs


def add_body_context(events, t, act, look_s=(0.0, 2.5), pre_s=(-2.0, -0.5),
                     thr=STOP_THR_DPS, bonus=2.5):
    """Score events by whether the BODY stopped just after the head snap.

    Adds body_pre, body_post, body_stopped; rescales score. A head snap
    followed by the dog planting its feet is the orienting response we want.
    """
    if not len(events):
        return events
    rows = []
    for _, e in events.iterrows():
        def lvl(a, b):
            m = (t >= e.t_s + a) & (t < e.t_s + b)
            return float(np.median(act[m])) if m.any() else float("nan")
        pre, post = lvl(*pre_s), lvl(*look_s)
        stopped = bool(post == post and post < thr)
        r = dict(e)
        r.update({"body_pre": round(pre, 1) if pre == pre else None,
                  "body_post": round(post, 1) if post == post else None,
                  "body_stopped": stopped})
        base = float(e.get("score", 1.0))
        if "freeze" in e and bool(e.get("freeze")):
            base = base / 2.0        # undo the head-only freeze bonus
        r["score"] = round(base * (bonus if stopped else 1.0), 2)
        rows.append(r)
    return pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)


def dedupe_events(events, min_gap_s=2.0):
    """Keep the best-scoring event within any min_gap_s window.

    Re-scoring (body context, tags) reorders rows, so two detections a few
    hundredths of a second apart can both survive the detector's refractory.
    """
    if not len(events):
        return events
    kept = []
    for _, e in events.sort_values("score", ascending=False).iterrows():
        if all(abs(float(e.t_s) - float(k.t_s)) >= min_gap_s for k in kept):
            kept.append(e)
    return pd.DataFrame(kept).reset_index(drop=True)

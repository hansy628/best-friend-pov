"""Behaviour tags for a walk: what the dog was doing, in owner-readable terms.

Signals used
  head pitch  from the camera's gravity vector (positive = nose down)
  body activity from the hip sensor (walking vs stopped)
  cadence     hip step frequency -> idle / walk / trot
  3-8 Hz band from the head sensor -> shake-off

Tags are labels, not deletions: sniffing is most of what a dog does and
belongs in the report.

Calibrated on outdoortest4/5 (2026-09-23): walking pitch baseline ~ +8 deg,
ground sniff ~ +40 deg, horizon ~ -10 deg.
Python 3.6+ compatible.
"""
import numpy as np
import pandas as pd

from canine_sense.inference.events import band_power_ratio, STOP_THR_DPS

SNIFF_DELTA_DEG = 20.0    # nose this far below the walking baseline
UP_DELTA_DEG = -12.0      # head this far above baseline = looking up
SHAKE_RATIO = 0.35


def head_pitch(imu_df, t_s, win_s=1.0):
    """Head pitch [deg] from gravity. Positive = nose down."""
    m = (imu_df.t_s >= t_s - win_s / 2) & (imu_df.t_s < t_s + win_s / 2)
    if not m.any():
        return float("nan")
    ax, ay, az = (float(imu_df.ax[m].mean()), float(imu_df.ay[m].mean()),
                  float(imu_df.az[m].mean()))
    return float(np.degrees(np.arctan2(az, np.hypot(ax, ay))))


def pitch_baseline(imu_df, body_t=None, act=None, walk_thr=80.0):
    """Neutral head pitch, taken while the dog is walking normally.

    Calibrated per recording, so it survives a change in mount angle.
    """
    p = np.degrees(np.arctan2(imu_df.az.values,
                              np.hypot(imu_df.ax.values, imu_df.ay.values)))
    if body_t is not None and act is not None:
        walking = np.interp(imu_df.t_s.values, body_t, act) > walk_thr
        if walking.sum() > 100:
            return float(np.median(p[walking]))
    return float(np.median(p))


def gait_profile(body_t, act, hip_t=None, hip_accel=None, win_s=2.0,
                 stop_thr=STOP_THR_DPS):
    """Per-window state: idle / walk / trot, with step cadence when available."""
    rows = []
    for t0 in np.arange(body_t[0], body_t[-1] - win_s, win_s):
        m = (body_t >= t0) & (body_t < t0 + win_s)
        if m.sum() < 10:
            continue
        a = float(np.median(act[m]))
        cad = float("nan")
        if hip_t is not None and hip_accel is not None:
            mm = (hip_t >= t0) & (hip_t < t0 + win_s)
            if mm.sum() > 50:
                v = hip_accel[mm] - hip_accel[mm].mean()
                sp = np.abs(np.fft.rfft(v * np.hanning(len(v)))) ** 2
                f = np.fft.rfftfreq(len(v), float(np.median(np.diff(hip_t))))
                band = (f >= 1.0) & (f <= 6.0)
                if band.any():
                    cad = float(f[band][np.argmax(sp[band])])
        if a < stop_thr:
            state = "idle"
        elif cad == cad and cad >= 3.2:
            state = "trot"
        else:
            state = "walk"
        rows.append({"t0": round(float(t0), 1), "activity": round(a, 1),
                     "cadence_hz": round(cad, 2) if cad == cad else None,
                     "state": state})
    return pd.DataFrame(rows)


def tag_events(events, imu_df, d_resampled, baseline_deg=None,
               body_t=None, act=None):
    """Add a behaviour tag + head_pitch to each event row."""
    if not len(events):
        return events
    if baseline_deg is None:
        baseline_deg = pitch_baseline(imu_df, body_t, act)
    rows = []
    for _, e in events.iterrows():
        t = float(e.t_s)
        p = head_pitch(imu_df, t)
        dp = p - baseline_deg
        stopped = bool(e.get("body_stopped", False))
        if band_power_ratio(d_resampled, t) >= SHAKE_RATIO:
            tag = "shake"
        elif dp >= SNIFF_DELTA_DEG:
            tag = "sniff" if stopped else "sniff-on-the-move"
        elif dp <= UP_DELTA_DEG:
            tag = "looked up" if stopped else "glance up"
        else:
            tag = "looked out" if stopped else "glance"
        r = dict(e)
        r.update({"head_pitch": round(p, 1), "pitch_vs_base": round(dp, 1), "tag": tag})
        rows.append(r)
    out = pd.DataFrame(rows)
    # looking out beats sniffing for the highlight reel; sniffing still ranks
    w = {"looked out": 1.0, "looked up": 1.0, "glance": 0.7, "glance up": 0.7,
         "sniff": 0.4, "sniff-on-the-move": 0.3, "shake": 0.2}
    out["score"] = (out.score.astype(float) * out.tag.map(w).fillna(1.0)).round(2)
    return out.sort_values("score", ascending=False).reset_index(drop=True)


def walk_summary(gait, events=None, stops=None):
    """Owner-facing numbers for the top of the Walk Report."""
    total = len(gait) * 2.0 if len(gait) else 0.0
    share = (gait.state.value_counts(normalize=True) * 100).round(0).to_dict() if len(gait) else {}
    s = {"duration_min": round(total / 60.0, 1),
         "idle_pct": int(share.get("idle", 0)), "walk_pct": int(share.get("walk", 0)),
         "trot_pct": int(share.get("trot", 0)),
         "stops": len(stops) if stops is not None else None,
         "longest_stop_s": round(max((b - a for a, b in stops), default=0), 1) if stops else 0}
    if events is not None and len(events) and "tag" in events:
        s["tags"] = events.tag.value_counts().to_dict()
    return s


# ---------- walk type ----------
# Thresholds set from 6 real sessions (2026-09-23/24): exercise walks ran
# 41-45% trotting with 2-4 stops/min; the evening wander ran 66% idle with
# 7.8 stops/min. Motion only - no detector involved.

WALK_TYPES = {
    "watchful wander": "stood and watched the world",
    "sniffari": "nose down, investigating",
    "exercise walk": "brisk, steady movement",
    "steady stroll": "easy pace, few pauses",
}


def classify_walk(idle_pct, trot_pct, stops_per_min, sniff_pct, longest_stop_s=0):
    """Name the kind of walk this was, with the numbers that decided it."""
    if idle_pct >= 45 or stops_per_min >= 6:
        why = "%d%% standing still, %.1f stops/min" % (idle_pct, stops_per_min)
        return "watchful wander", why
    if sniff_pct >= 18 and trot_pct < 35:
        return "sniffari", "%d%% nose down" % sniff_pct
    if trot_pct >= 35:
        return "exercise walk", "%d%% trotting" % trot_pct
    return "steady stroll", "%d%% walking, %d%% trotting" % (100 - idle_pct - trot_pct, trot_pct)


def walk_profile(rows):
    """Across several walks: the mix of types and what a typical walk looks like."""
    if not len(rows):
        return {}
    import numpy as _np
    types = {}
    for r in rows:
        types[r["type"]] = types.get(r["type"], 0) + 1
    med = lambda k: float(_np.median([r[k] for r in rows]))
    return {"n": len(rows), "types": types,
            "typical_min": round(med("min"), 1),
            "typical_stops_per_min": round(med("stops_per_min"), 1),
            "typical_trot": int(round(med("trot"))),
            "typical_idle": int(round(med("idle"))),
            "typical_sniff": int(round(med("sniff_pct")))}

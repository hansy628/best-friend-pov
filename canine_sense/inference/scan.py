"""Scan a whole walk for subjects, then match them to how the dog reacted.

Sampling only a few frames around events misses most encounters: on
outdoortest11 another dog was detected at 0.91 confidence at t=93.5 s, but no
event or stop sampled that instant, so the report never saw it.

    scan_video()   -> every detection, sampled across the clip (CSV)
    encounters()   -> group hits into episodes (subject appears, then leaves)
    add_reactions() -> what the dog did: head turn, stop, and the LATENCY between

Latency is the point: two independent sensors give "subject appeared at t,
head turned x ms later, body stopped y ms after that".
"""
import os

import numpy as np
import pandas as pd

from canine_sense.inference import events as E


def scan_video(base, fps=2.0, conf=0.25, open_vocab=False, vocab=None,
               out_csv=None, progress=True, **grab_kw):
    """Detect subjects across the whole clip. Returns a tidy DataFrame."""
    from canine_sense.inference import scene as S
    from canine_sense.report import clips as C

    raw = E.load_imu(base + ".imu.csv")
    q = C.mount_quadrant(raw)
    dur = float(raw.t_s.iloc[-1])
    rows = []
    times = np.arange(0.0, dur, 1.0 / fps)
    for i, t in enumerate(times):
        try:
            img = C.grab(base + ".mp4", float(t), imu_df=raw, mount_q=q,
                         out_size=640, **grab_kw)
        except RuntimeError:
            continue
        for d in S.detect(img, conf=conf, open_vocab=open_vocab, vocab=vocab):
            rows.append({"t_s": round(float(t), 2), "label": d["label"],
                         "conf": d["conf"], "area_frac": d["area_frac"]})
        if progress and i % 50 == 0:
            print("  scan %5.1fs / %.0fs  (%d hits)" % (t, dur, len(rows)))
    df = pd.DataFrame(rows, columns=["t_s", "label", "conf", "area_frac"])
    out_csv = out_csv or os.path.join("data/out", os.path.basename(base) + "_scan.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df, out_csv


# what can actually turn up on a suburban walk. COCO will happily call a black
# dog a "cow" (0.77 at t=93 on outdoortest11, same instant as dog 0.92) and a
# shadow a "bear" - those classes are dropped outright rather than tuned.
WALK_SUBJECTS = ["dog", "another dog", "person", "cat", "squirrel", "bird",
                 "duck", "rabbit", "bicycle", "motorcycle", "car", "truck",
                 "bus", "skateboard", "scooter", "stroller", "sports ball",
                 "ball", "frisbee", "dog toy"]
IMPLAUSIBLE = {"cow", "bear", "horse", "elephant", "sheep", "zebra", "giraffe",
               "boat", "surfboard", "apple", "orange", "banana", "hot dog",
               "donut", "teddy bear", "airplane", "train", "kite", "vase",
               "scissors", "knife", "tie", "suitcase", "handbag"}


def encounters(scan_df, min_conf=0.40, min_hits=2, gap_s=4.0, labels=None):
    """Group detections into episodes: one row per "X was around, from a to b"."""
    if not len(scan_df):
        return pd.DataFrame()
    df = scan_df[(scan_df.conf >= min_conf) & (~scan_df.label.isin(IMPLAUSIBLE))]
    df = df[df.label.isin(labels if labels else WALK_SUBJECTS)]
    out = []
    for lab, g in df.groupby("label"):
        g = g.sort_values("t_s")
        start = prev = None
        run = []
        for _, h in g.iterrows():
            if start is None or h.t_s - prev > gap_s:
                if run and len(run) >= min_hits:
                    out.append(_episode(lab, run))
                start, run = h.t_s, [h]
            else:
                run.append(h)
            prev = h.t_s
        if run and len(run) >= min_hits:
            out.append(_episode(lab, run))
    ev = pd.DataFrame(out)
    return ev.sort_values("t_start").reset_index(drop=True) if len(ev) else ev


def _episode(label, run):
    r = pd.DataFrame(run)
    peak = r.loc[r.conf.idxmax()]
    return {"label": label, "t_start": round(float(r.t_s.min()), 2),
            "t_end": round(float(r.t_s.max()), 2),
            "t_peak": round(float(peak.t_s), 2),
            "dur_s": round(float(r.t_s.max() - r.t_s.min()), 1),
            "hits": len(r), "conf": round(float(r.conf.max()), 2),
            "max_area": round(float(r.area_frac.max()), 3)}


def add_reactions(enc, d, body_t=None, act=None, look_s=6.0, pre_s=1.5,
                  snap_thr=150.0, stop_thr=E.STOP_THR_DPS):
    """For each encounter: did she turn her head, did she stop, how fast?

    head_lat_s : seconds from first detection to the peak head turn
    stop_lat_s : seconds from first detection to the body dropping below the
                 stop threshold (blank if she never stopped)
    """
    if not len(enc):
        return enc
    yaw = np.abs(d["gy"].values)      # yaw axis; see events.AXES
    t = d.t_s.values
    rows = []
    for _, e in enc.iterrows():
        t0 = float(e.t_start)
        m = (t >= t0 - pre_s) & (t <= t0 + look_s)
        r = dict(e)
        if m.any():
            seg_t, seg_y = t[m], yaw[m]
            i = int(np.argmax(seg_y))
            r["head_peak_dps"] = round(float(seg_y[i]), 0)
            r["head_lat_s"] = round(float(seg_t[i] - t0), 2) if seg_y[i] >= snap_thr else None
        if body_t is not None and act is not None:
            mm = (body_t >= t0 - pre_s) & (body_t <= t0 + look_s)
            if mm.any():
                bt, ba = np.asarray(body_t)[mm], np.asarray(act)[mm]
                pre = float(np.median(ba[:max(1, int(len(ba) * .2))]))
                r["body_before"] = round(pre, 0)
                if pre < stop_thr:
                    r["stop_lat_s"] = None          # already standing still
                    r["stop_note"] = "already stopped"
                else:
                    after = np.where((bt > t0) & (ba < stop_thr))[0]
                    r["stop_lat_s"] = round(float(bt[after[0]] - t0), 2) if len(after) else None
                    r["stop_note"] = "" if len(after) else "kept moving"
        rows.append(r)
    return pd.DataFrame(rows)

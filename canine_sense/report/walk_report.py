"""Walk Report: one self-contained HTML page from one recording.

    python scripts/make_report.py data/raw/walk1 --label-stops

Sections
  summary     duration, activity split, stops, sniff share, steps, head turns
  timeline    body movement (stops shaded, moments marked) + head movement
  moments     top events: POV frame, tag, body state, subject if detected
  every stop  one row per stop: when, how long, what she did, what was in view

Everything is embedded (base64), so the file opens or sends as-is.
"""
import base64
import io
import os

import numpy as np
import pandas as pd

from canine_sense.inference import events as E, tags as T
from canine_sense.fusion import body as B
from canine_sense.report import clips as C

CARD_FOV_DEG = 150.0     # wide view for the cards: context
DETECT_FOV_DEG = 110.0   # narrow view for detection: less edge distortion
INK, MUTED, LINE, MARK = "#1c2024", "#6b7280", "#1f6feb", "#d9730d"
SURFACE, PANEL, GRID = "#ffffff", "#f6f7f9", "#e5e7eb"
TAG_HERO = ("looked out", "looked up")


# ---------- helpers ----------

def _b64_png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor=SURFACE)
    return base64.b64encode(buf.getvalue()).decode()


def _b64_jpg(img, quality=82, width=560):
    import cv2
    h, w = img.shape[:2]
    img = cv2.resize(img, (width, int(h * width / w)))
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return base64.b64encode(buf).decode() if ok else ""


def _mmss(t):
    return "%d:%02d" % (int(t) // 60, int(t) % 60)


def _body_detail(e):
    pre, post = e.get("body_pre"), e.get("body_post")
    ok = all(v is not None and v == v for v in (pre, post))
    tail = ("body %.0f &rarr; %.0f" % (pre, post)) if ok else "body not recorded here"
    return "head turn %.0f&deg;/s &middot; %s" % (e.peak_dps, tail)


# ---------- derived statistics ----------

def walk_stats(d, raw, gait, stops, baseline_deg):
    """Owner-facing numbers that describe the whole walk, not just the peaks."""
    pitch = np.degrees(np.arctan2(raw.az.values, np.hypot(raw.ax.values, raw.ay.values)))
    sniff_share = float(np.mean(pitch > baseline_deg + T.SNIFF_DELTA_DEG)) * 100.0

    # steps: hip cadence integrated over the windows where she was moving
    steps = 0.0
    for _, w in gait.iterrows():
        if w.state in ("walk", "trot") and w.cadence_hz:
            steps += float(w.cadence_hz) * 2.0
    head = E.motion_energy(d)
    turns = int(((head[1:] > 150) & (head[:-1] <= 150)).sum())   # threshold crossings
    dur_min = max(float(d.t_s.iloc[-1]) / 60.0, 1e-6)
    return {"sniff_pct": int(round(sniff_share)),
            "steps": int(round(steps)),
            "head_turns": turns,
            "turns_per_min": round(turns / dur_min, 1),
            "stopped_pct": int(round(100 * sum(b - a for a, b in stops) /
                                     float(d.t_s.iloc[-1]))) if stops else 0}


def stop_rows(d, raw, bt, act, stops, baseline_deg, ev, min_s=1.0):
    """One row per stop: when, how long, what she was doing."""
    rows = []
    for a, b in stops:
        if b - a < min_s or b <= 0:
            continue
        t = (a + b) / 2.0
        m = (raw.t_s >= max(a, 0)) & (raw.t_s < b)
        if not m.any():
            continue
        p = float(np.median(np.degrees(np.arctan2(raw.az[m], np.hypot(raw.ax[m], raw.ay[m])))))
        dp = p - baseline_deg
        near = ev[(ev.t_s >= a - 1.0) & (ev.t_s <= b + 1.0)] if len(ev) else ev
        if len(near):
            what = near.sort_values("score", ascending=False).iloc[0].tag
        elif dp >= T.SNIFF_DELTA_DEG:
            what = "sniffing"
        elif dp <= T.UP_DELTA_DEG:
            what = "head up"
        else:
            what = "standing"
        rows.append({"t0": round(max(a, 0), 1), "t_mid": round(t, 2),
                     "dur_s": round(b - a, 1), "what": what,
                     "pitch": round(dp, 1)})
    return pd.DataFrame(rows)


# ---------- charts ----------

RIBBON = [("trot", "#1f6feb"), ("walk", "#7aa7f0"), ("idle", "#c9ced6"),
          ("nose down", "#8a6d3b")]


def ribbon_png(d, raw, gait, baseline_deg, stops, win_s=2.0):
    """One band across the walk: what she was doing, second by second."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    end = float(d.t_s.iloc[-1])
    pitch = np.degrees(np.arctan2(raw.az.values, np.hypot(raw.ax.values, raw.ay.values)))
    state = {}
    for _, g in gait.iterrows():
        state[round(float(g.t0), 1)] = g.state
    fig, ax = plt.subplots(figsize=(11, 1.5))
    for t0 in np.arange(0, end, win_s):
        st = state.get(round(float(t0), 1))
        if st is None:
            st = "idle" if any(a <= t0 <= b for a, b in stops) else "walk"
        color = dict(RIBBON)[st if st in dict(RIBBON) else "idle"]
        ax.broken_barh([(t0, win_s)], (0.42, 0.5), facecolors=color, edgecolor="none")
        m = (raw.t_s >= t0) & (raw.t_s < t0 + win_s)
        if m.any() and float(np.median(pitch[m.values])) > baseline_deg + T.SNIFF_DELTA_DEG:
            ax.broken_barh([(t0, win_s)], (0.24, 0.14),
                           facecolors=dict(RIBBON)["nose down"], edgecolor="none")
    ax.set_ylim(0.1, 1.0)
    ax.set_xlim(0, end)
    ticks = np.arange(0, end, 30)
    ax.set_xticks(ticks)
    ax.set_xticklabels([_mmss(t) for t in ticks])
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    handles = [plt.Line2D([0], [0], color=c, lw=7, label=n) for n, c in RIBBON]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.45),
              ncol=4, frameon=False, fontsize=8.5, labelcolor=MUTED)
    ax.set_facecolor(SURFACE)
    fig.patch.set_facecolor(SURFACE)
    return _b64_png(fig)

def timeline_png(body_t, act, stops, ev, head_t, head_e):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(11, 4.4), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 2], "hspace": 0.18})
    for a, b in stops:
        ax.axvspan(a, b, color=GRID, lw=0, zorder=0)
        ax2.axvspan(a, b, color=GRID, lw=0, zorder=0)
    ax.plot(body_t, act, lw=1.5, color=LINE, zorder=2)
    ax.axhline(E.STOP_THR_DPS, color=MUTED, lw=1, ls=(0, (4, 4)), zorder=1)
    ax.text(body_t[-1], E.STOP_THR_DPS + 6, "stopped below here ", color=MUTED,
            fontsize=8, va="bottom", ha="right")

    for _, e in (ev.head(5) if len(ev) else ev).iterrows():
        y = float(np.interp(e.t_s, body_t, act))
        ax.plot([e.t_s], [y], "o", ms=8, color=MARK, mec=SURFACE, mew=2, zorder=3)
        ax.annotate(e.tag, (e.t_s, y), textcoords="offset points", xytext=(0, 13),
                    ha="center", fontsize=8.5, color=INK,
                    bbox=dict(boxstyle="round,pad=0.18", fc=SURFACE, ec="none", alpha=.85))

    ax2.plot(head_t, head_e, lw=1.2, color=INK, alpha=.75)
    ax.set_ylabel("body movement", fontsize=9, color=MUTED)
    ax2.set_ylabel("head movement", fontsize=9, color=MUTED)
    ax2.set_xlabel("time", fontsize=9, color=MUTED)
    ax.set_ylim(0, max(np.percentile(act, 98) * 1.3, 60))
    ax2.set_ylim(0, max(np.percentile(head_e, 98) * 1.3, 60))
    end = float(max(body_t[-1], head_t[-1]))
    ticks = np.arange(0, end, 30)
    for a_ in (ax, ax2):
        a_.set_xlim(0, end)
        a_.grid(axis="y", color=GRID, lw=0.8)
        a_.set_axisbelow(True)
        for s in ("top", "right", "left"):
            a_.spines[s].set_visible(False)
        a_.spines["bottom"].set_color(GRID)
        a_.tick_params(colors=MUTED, labelsize=8, length=0)
        a_.set_facecolor(SURFACE)
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([_mmss(t) for t in ticks])
    fig.patch.set_facecolor(SURFACE)
    return _b64_png(fig)


# ---------- build ----------

def build(base, out_dir=None, top_k=5, peak_thr=150.0, accel_thr=1500.0,
          title=None, label_stops=False, open_vocab=False):
    out_dir = out_dir or os.path.join("data/out", os.path.basename(base) + "_report")
    os.makedirs(out_dir, exist_ok=True)

    raw = E.load_imu(base + ".imu.csv")
    d = E.resample(raw)
    r, (bt, act) = B.sync_and_hip(raw, base + ".mocopi.csv")
    stops = E.detect_stops(bt, act)
    mount_q = C.mount_quadrant(raw)

    hip = pd.read_csv(base + ".mocopi.csv")
    hip = hip[hip.sensor == "hip"]
    ht = (hip.t_dev_ms.values - hip.t_dev_ms.values[0]) / 1000.0 - r.offset_s
    ha = np.sqrt((hip[["ax", "ay", "az"]].values ** 2).sum(1))
    gait = T.gait_profile(bt, act, ht, ha)
    baseline = T.pitch_baseline(raw, bt, act)

    ev = E.detect_orienting(d, peak_thr=peak_thr, accel_thr=accel_thr)
    ev = E.filter_events(d, ev, raw_df=raw)
    ev = E.add_body_context(ev, bt, act)
    ev = T.tag_events(ev, raw, d, baseline_deg=baseline, body_t=bt, act=act)
    ev = E.dedupe_events(ev)

    summary = T.walk_summary(gait, ev, stops)
    cam_dur = float(d.t_s.iloc[-1])
    summary["duration_min"] = round(cam_dur / 60.0, 1)
    summary["hip_coverage_pct"] = int(round(100 * min(float(bt[-1]), cam_dur) / cam_dur))
    summary.update(walk_stats(d, raw, gait, stops, baseline))
    wtype, wwhy = T.classify_walk(summary["idle_pct"], summary["trot_pct"],
                                  len(stops) / max(cam_dur / 60.0, 1e-6),
                                  summary["sniff_pct"], summary["longest_stop_s"])
    summary["walk_type"], summary["walk_type_why"] = wtype, wwhy
    srows = stop_rows(d, raw, bt, act, stops, baseline, ev)

    # ---- optional detection (needs ultralytics; open_vocab also needs CLIP) ----
    subjects, stop_subjects, scene_note = {}, {}, ""
    try:
        from canine_sense.inference import scene as S
        kw = dict(imu_df=raw, mount_q=mount_q, out_fov=DETECT_FOV_DEG,
                  open_vocab=open_vocab)
        for _, e in ev.head(top_k).iterrows():
            lab = S.label_event(base + ".mp4", float(e.t_s), **kw)
            if lab.get("subject"):
                subjects[float(e.t_s)] = lab["caption"]
        if label_stops:
            for _, s in srows.iterrows():
                lab = S.label_event(base + ".mp4", float(s.t_mid), window_s=0.8,
                                    n_frames=3, min_frames=2, **kw)
                if lab.get("subject"):
                    stop_subjects[float(s.t_mid)] = lab["caption"]
    except Exception as exc:
        scene_note = " Scene labelling unavailable (%s)." % exc
        print("(scene labelling skipped: %s)" % exc)

    # ---- encounters from a whole-clip scan, if one exists ----
    enc = pd.DataFrame()
    scan_csv = os.path.join("data/out", os.path.basename(base) + "_scan.csv")
    if os.path.exists(scan_csv):
        from canine_sense.inference import scan as SC
        sdf = pd.read_csv(scan_csv)
        enc = SC.add_reactions(SC.encounters(sdf, min_conf=0.55, min_hits=2),
                               d, bt, act)

    enc_rows, enc_cards = [], []
    for _, e in enc.iterrows():
        lat = e.get("head_lat_s")
        head = ("%.0f&deg;/s after %.1fs" % (e.get("head_peak_dps", 0), lat)
                if lat is not None and lat == lat and lat >= 0 else "&mdash;")
        note = e.get("stop_note", "") or ""
        sl = e.get("stop_lat_s")
        stop = ("stopped after %.1fs" % sl) if (sl is not None and sl == sl) else (note or "&mdash;")
        enc_rows.append(_EROW.format(t=_mmss(e.t_start), label=e.label,
                                     conf="%.2f" % e.conf, dur="%.0fs" % e.dur_s,
                                     head=head, stop=stop))
        if len(enc_cards) < 3 and e.label in ("dog", "another dog", "cat", "person"):
            try:
                img = C.sharpest_grab(base + ".mp4", float(e.t_peak), window_s=0.5, n=3,
                                      imu_df=raw, mount_q=mount_q,
                                      out_fov=CARD_FOV_DEG, out_size=900)
                enc_cards.append({"t": _mmss(e.t_peak), "tag": e.label,
                                  "hero": " hero", "score": e.conf,
                                  "img": _b64_jpg(img), "subject": "",
                                  "detail": "confidence %.2f &middot; in view %.0fs &middot; %s"
                                            % (e.conf, e.dur_s, head)})
            except RuntimeError:
                pass

    # ---- cards ----
    cards = []
    for _, e in ev.head(top_k).iterrows():
        try:
            img = C.sharpest_grab(base + ".mp4", float(e.t_s), imu_df=raw,
                                  mount_q=mount_q, out_fov=CARD_FOV_DEG, out_size=900)
        except RuntimeError:
            continue
        cards.append({"t": _mmss(e.t_s), "tag": e.tag, "score": e.score,
                      "hero": " hero" if e.tag in TAG_HERO else "",
                      "img": _b64_jpg(img), "detail": _body_detail(e),
                      "subject": subjects.get(float(e.t_s), "")})

    # ---- stop rows ----
    rows_html = []
    for _, s in srows.iterrows():
        rows_html.append(_ROW.format(
            t=_mmss(s.t0), dur="%.1f s" % s.dur_s, what=s.what,
            subject=stop_subjects.get(float(s.t_mid), "&mdash;")))

    tagline = " &middot; ".join("%d %s" % (v, k) for k, v in
                                (summary.get("tags") or {}).items())
    html = _HTML.format(
        title=title or os.path.basename(base),
        dur=summary["duration_min"], idle=summary["idle_pct"],
        walk=summary["walk_pct"], trot=summary["trot_pct"],
        stops=summary["stops"], longest=summary["longest_stop_s"],
        sniff=summary["sniff_pct"], steps=summary["steps"],
        turns=summary["head_turns"], tpm=summary["turns_per_min"],
        offset=r.offset_s, corr=r.peak_corr, tagline=tagline or "no moments tagged",
        wtype=summary["walk_type"], wtype_class=summary["walk_type"].split()[0],
        wwhy=summary["walk_type_why"],
        wtype_desc=T.WALK_TYPES.get(summary["walk_type"], ""),
        coverage=("" if summary["hip_coverage_pct"] >= 98 else
                  " Hip sensor covered %d%% of the clip." % summary["hip_coverage_pct"]),
        scene_note=scene_note,
        timeline=timeline_png(bt, act, stops, ev, d.t_s.values, E.motion_energy(d)),
        cards="\n".join(_CARD.format(**c) for c in cards) or
              "<p class='muted'>No moments passed the filters.</p>",
        rows="\n".join(rows_html) or "<tr><td colspan='4' class='muted'>no stops</td></tr>",
        nstops=len(srows),
        ribbon=ribbon_png(d, raw, gait, baseline, stops),
        enc_rows="\n".join(enc_rows) or
                 "<tr><td colspan='5' class='muted'>no scan yet - run scripts/scan_walk.py</td></tr>",
        nenc=len(enc),
        enc_cards="\n".join(_CARD.format(**c) for c in enc_cards))
    path = os.path.join(out_dir, "index.html")
    with open(path, "w") as f:
        f.write(html)
    return path, summary, ev


_CARD = """      <figure class="card{hero}">
        <img src="data:image/jpeg;base64,{img}" alt="POV at {t}">
        <figcaption><span class="tag">{tag}</span><span class="t">{t}</span>
          <span class="subject">{subject}</span>
          <span class="muted">{detail}</span></figcaption>
      </figure>"""

_EROW = """        <tr><td class="t">{t}</td><td><b>{label}</b></td><td>{conf}</td>
          <td>{dur}</td><td>{head}</td><td class="muted">{stop}</td></tr>"""

_ROW = """        <tr><td class="t">{t}</td><td>{dur}</td><td>{what}</td>
          <td class="muted">{subject}</td></tr>"""

_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Walk Report - {title}</title>
<style>
  :root {{ --ink:#1c2024; --muted:#6b7280; --line:#e5e7eb; --bg:#ffffff;
           --panel:#f6f7f9; --mark:#d9730d; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink); font:16px/1.55
          ui-sans-serif,-apple-system,"Segoe UI",Roboto,sans-serif; }}
  .wrap {{ max-width:980px; margin:0 auto; padding:32px 16px 64px; }}
  h1 {{ font-size:1.6rem; margin:0 0 4px; letter-spacing:-.01em; }}
  h2 {{ font-size:1.05rem; margin:36px 0 12px; letter-spacing:-.01em; }}
  .muted {{ color:var(--muted); }}
  .lede {{ font-size:1.05rem; margin:12px 0 24px; }}
  .type {{ display:inline-block; border-radius:6px; padding:2px 10px; font-weight:600;
           font-size:.85rem; color:#fff; }}
  .t-watchful {{ background:#d9730d; }} .t-sniffari {{ background:#8a6d3b; }}
  .t-exercise {{ background:#1f6feb; }} .t-steady {{ background:#7aa7f0; }}
  .stats {{ display:flex; flex-wrap:wrap; gap:10px; margin:20px 0 8px; }}
  .stat {{ background:var(--panel); border-radius:10px; padding:10px 14px; min-width:100px; }}
  .stat b {{ display:block; font-size:1.3rem; line-height:1.2; }}
  .stat span {{ font-size:.76rem; color:var(--muted); }}
  img.chart {{ width:100%; height:auto; margin:4px 0 0; }}
  .cards {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(280px,1fr));
            gap:16px; }}
  .card {{ margin:0; border:1px solid var(--line); border-radius:12px; overflow:hidden; }}
  .card.hero {{ border-color:var(--mark); }}
  .card img {{ width:100%; display:block; aspect-ratio:1/1; object-fit:cover; }}
  figcaption {{ padding:10px 12px 12px; font-size:.85rem; }}
  .tag {{ display:inline-block; background:var(--panel); border-radius:6px;
          padding:1px 8px; font-weight:600; margin-right:8px; }}
  .card.hero .tag {{ background:var(--mark); color:#fff; }}
  .t {{ font-variant-numeric:tabular-nums; color:var(--muted); }}
  .subject {{ display:block; margin-top:6px; font-weight:600; }}
  .subject:empty {{ display:none; }}
  figcaption .muted {{ display:block; margin-top:4px; font-size:.8rem; }}
  table {{ width:100%; border-collapse:collapse; font-size:.9rem; }}
  th {{ text-align:left; font-size:.75rem; text-transform:uppercase;
        letter-spacing:.04em; color:var(--muted); font-weight:600;
        padding:6px 10px; border-bottom:1px solid var(--line); }}
  td {{ padding:7px 10px; border-bottom:1px solid var(--line); }}
  tbody tr:hover {{ background:var(--panel); }}
  footer {{ margin-top:40px; padding-top:16px; border-top:1px solid var(--line);
            font-size:.8rem; color:var(--muted); }}
  @media (prefers-color-scheme: dark) {{
    :root {{ --ink:#e8eaed; --muted:#9aa2ad; --line:#2a2f37; --bg:#14171a; --panel:#1d2126; }}
  }}
</style></head><body><div class="wrap">
  <h1>Walk Report &mdash; {title}</h1>
  <p class="lede"><span class="type t-{wtype_class}">{wtype}</span>
    &mdash; {wtype_desc} ({wwhy}).<br>{dur} minutes. {tagline}.</p>
  <div class="stats">
    <div class="stat"><b>{idle}%</b><span>idle</span></div>
    <div class="stat"><b>{walk}%</b><span>walking</span></div>
    <div class="stat"><b>{trot}%</b><span>trotting</span></div>
    <div class="stat"><b>{sniff}%</b><span>nose down</span></div>
    <div class="stat"><b>{stops}</b><span>stops</span></div>
    <div class="stat"><b>{longest}s</b><span>longest stop</span></div>
    <div class="stat"><b>{turns}</b><span>head turns ({tpm}/min)</span></div>
    <div class="stat"><b>~{steps}</b><span>steps</span></div>
  </div>
  <h2>What she was doing, minute by minute</h2>
  <img class="chart" src="data:image/png;base64,{ribbon}" alt="behaviour ribbon">
  <h2>Body and head movement through the walk</h2>
  <img class="chart" src="data:image/png;base64,{timeline}" alt="activity timeline">
  <h2>What she was looking at</h2>
  <div class="cards">
{cards}
  </div>
  <h2>Who and what she met ({nenc})</h2>
  <p class="muted">Detected across the whole clip, then matched to how she
    reacted: how hard she turned her head, how long after, and whether she stopped.</p>
  <div class="cards">
{enc_cards}
  </div>
  <table><thead><tr><th>Time</th><th>Subject</th><th>Conf</th><th>In view</th>
    <th>Head turn</th><th>Body</th></tr></thead><tbody>
{enc_rows}
  </tbody></table>
  <h2>Every stop ({nstops})</h2>
  <table><thead><tr><th>Time</th><th>Length</th><th>What she did</th>
    <th>In view</th></tr></thead><tbody>
{rows}
  </tbody></table>
  <footer>Camera and motion sensors aligned by cross-correlation:
    offset {offset:+.2f} s, peak correlation {corr}. Head turns from the camera's
    own gyro; body state from the hip sensor.{coverage}{scene_note} Tags describe
    observable motion, not emotion.</footer>
</div></body></html>"""

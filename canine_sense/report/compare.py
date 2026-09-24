"""Compare several walks: does the system produce comparable numbers?

    python scripts/compare_walks.py data/raw/outdoortest3 data/raw/outdoortest5 ...

One page: a table of sessions, activity split per walk, and how often she
stopped. Motion data only - no detector, nothing to mis-label.
"""
import base64
import io
import os

import numpy as np
import pandas as pd

from canine_sense.inference import events as E, tags as T
from canine_sense.fusion import body as B
from canine_sense.report import walk_report as W

INK, MUTED, GRID, SURFACE = "#1c2024", "#6b7280", "#e5e7eb", "#ffffff"
# one hue per state, light -> dark with effort (sequential, not categorical)
C_IDLE, C_WALK, C_TROT = "#c9ced6", "#7aa7f0", "#1f6feb"
MARK = "#d9730d"


def session_metrics(base):
    raw = E.load_imu(base + ".imu.csv")
    d = E.resample(raw)
    r, (bt, act) = B.sync_and_hip(raw, base + ".mocopi.csv")
    stops = E.detect_stops(bt, act)
    hip = pd.read_csv(base + ".mocopi.csv")
    hip = hip[hip.sensor == "hip"]
    ht = (hip.t_dev_ms.values - hip.t_dev_ms.values[0]) / 1000.0 - r.offset_s
    ha = np.sqrt((hip[["ax", "ay", "az"]].values ** 2).sum(1))
    gait = T.gait_profile(bt, act, ht, ha)
    baseline = T.pitch_baseline(raw, bt, act)
    ev = E.filter_events(d, E.detect_orienting(d, peak_thr=150, accel_thr=1500), raw_df=raw)
    ev = E.add_body_context(ev, bt, act)
    ev = T.tag_events(ev, raw, d, baseline_deg=baseline, body_t=bt, act=act)
    ev = E.dedupe_events(ev)
    s = T.walk_summary(gait, ev, stops)
    st = W.walk_stats(d, raw, gait, stops, baseline)
    dur_min = float(d.t_s.iloc[-1]) / 60.0
    tags = s.get("tags") or {}
    wtype, why = T.classify_walk(s["idle_pct"], s["trot_pct"],
                                 len(stops) / dur_min, st["sniff_pct"],
                                 s["longest_stop_s"])
    return {"name": os.path.basename(base), "type": wtype, "why": why,
            "min": round(dur_min, 1),
            "idle": s["idle_pct"], "walk": s["walk_pct"], "trot": s["trot_pct"],
            "stops": len(stops), "stops_per_min": round(len(stops) / dur_min, 1),
            "longest_s": s["longest_stop_s"], "sniff_pct": st["sniff_pct"],
            "turns_per_min": st["turns_per_min"],
            "watched": int(tags.get("looked out", 0) + tags.get("looked up", 0)),
            "top_score": round(float(ev.score.max()), 1) if len(ev) else 0.0}


def _b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor=SURFACE)
    return base64.b64encode(buf.getvalue()).decode()


def charts_png(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"wspace": 0.28})
    y = np.arange(len(df))
    left = np.zeros(len(df))
    for col, color, label in (("idle", C_IDLE, "idle"), ("walk", C_WALK, "walking"),
                              ("trot", C_TROT, "trotting")):
        a1.barh(y, df[col], left=left, color=color, height=0.62, label=label,
                edgecolor=SURFACE, linewidth=2)
        left = left + df[col].values
    a1.set_yticks(y)
    a1.set_yticklabels(df.name, fontsize=8.5)
    a1.set_xlim(0, 100)
    a1.set_xlabel("share of the walk (%)", fontsize=9, color=MUTED)
    a1.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, 1.22), labelcolor=MUTED)

    a2.barh(y, df.stops_per_min, color=MARK, height=0.62)
    for i, v in enumerate(df.stops_per_min):
        a2.text(v + 0.12, i, "%.1f" % v, va="center", fontsize=8.5, color=INK)
    a2.set_yticks(y)
    a2.set_yticklabels([])
    a2.set_xlim(0, max(df.stops_per_min) * 1.25)
    a2.set_xlabel("stops per minute", fontsize=9, color=MUTED)

    for ax in (a1, a2):
        ax.invert_yaxis()
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8, length=0)
        ax.set_facecolor(SURFACE)
    fig.patch.set_facecolor(SURFACE)
    return _b64(fig)


def narrative(df, prof):
    """One honest sentence about what separates these walks."""
    busiest = df.loc[df.stops_per_min.idxmax()]
    fastest = df.loc[df.trot.idxmax()]
    mix = ", ".join("%d %s" % (v, k) for k, v in prof["types"].items())
    return ("%d walks: %s. A typical one runs %.1f min at %d%% trotting with "
            "%.1f stops per minute. %s is the outlier - %.1f stops/min and %d%% "
            "standing still, against %s at %d%% trotting. Same dog, same rig; the "
            "numbers separate the walks with no labelling involved."
            % (prof["n"], mix, prof["typical_min"], prof["typical_trot"],
               prof["typical_stops_per_min"], busiest["name"], busiest.stops_per_min,
               busiest.idle, fastest["name"], fastest.trot))


def build(bases, out_html="data/out/walks_compared.html", title="Walks compared"):
    rows = []
    for b in bases:
        try:
            rows.append(session_metrics(b))
        except Exception as exc:
            print("  skipped %s (%s)" % (b, str(exc)[:60]))
    df = pd.DataFrame(rows)
    if not len(df):
        raise SystemExit("no sessions could be read")
    prof = T.walk_profile(df.to_dict("records"))
    trs = "\n".join(
        "<tr><td><b>%s</b></td><td><span class='type t-%s'>%s</span>"
        "<span class='why'>%s</span></td>"
        "<td>%.1f</td><td>%d%%</td><td>%d%%</td><td>%.1f</td><td>%.0fs</td>"
        "<td>%d%%</td><td>%.1f</td><td>%d</td></tr>"
        % (r["name"], r["type"].split()[0], r["type"], r["why"], r["min"], r["idle"],
           r["trot"], r["stops_per_min"], r["longest_s"], r["sniff_pct"],
           r["turns_per_min"], r["watched"])
        for _, r in df.iterrows())
    chips = "".join("<div class='stat'><b>%d</b><span>%s</span></div>" % (v, k)
                    for k, v in prof["types"].items())
    chips += ("<div class='stat'><b>%.1f min</b><span>typical length</span></div>"
              "<div class='stat'><b>%.1f</b><span>typical stops/min</span></div>"
              "<div class='stat'><b>%d%%</b><span>typical trotting</span></div>"
              % (prof["typical_min"], prof["typical_stops_per_min"], prof["typical_trot"]))
    html = _HTML.format(title=title, n=len(df), charts=charts_png(df),
                        narrative=narrative(df, prof), rows=trs, chips=chips)
    os.makedirs(os.path.dirname(out_html), exist_ok=True)
    with open(out_html, "w") as f:
        f.write(html)
    return out_html, df


_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  :root {{ --ink:#1c2024; --muted:#6b7280; --line:#e5e7eb; --bg:#fff; --panel:#f6f7f9; }}
  body {{ margin:0; background:var(--bg); color:var(--ink);
          font:16px/1.55 ui-sans-serif,-apple-system,"Segoe UI",Roboto,sans-serif; }}
  .wrap {{ max-width:980px; margin:0 auto; padding:32px 16px 64px; }}
  h1 {{ font-size:1.6rem; margin:0 0 10px; letter-spacing:-.01em; }}
  h2 {{ font-size:1.05rem; margin:34px 0 12px; }}
  .lede {{ font-size:1.05rem; margin:10px 0 22px; }}
  .muted {{ color:var(--muted); }}
  img {{ width:100%; height:auto; }}
  .stats {{ display:flex; flex-wrap:wrap; gap:10px; margin:18px 0 26px; }}
  .stat {{ background:var(--panel); border-radius:10px; padding:9px 13px; min-width:92px; }}
  .stat b {{ display:block; font-size:1.25rem; line-height:1.2; }}
  .stat span {{ font-size:.75rem; color:var(--muted); }}
  .type {{ display:inline-block; border-radius:6px; padding:1px 8px; font-weight:600;
           font-size:.8rem; color:#fff; }}
  .t-watchful {{ background:#d9730d; }} .t-sniffari {{ background:#8a6d3b; }}
  .t-exercise {{ background:#1f6feb; }} .t-steady {{ background:#7aa7f0; }}
  .why {{ display:block; font-size:.74rem; color:var(--muted); margin-top:3px; }}
  table {{ width:100%; border-collapse:collapse; font-size:.9rem;
           font-variant-numeric:tabular-nums; }}
  th {{ text-align:left; font-size:.72rem; text-transform:uppercase;
        letter-spacing:.04em; color:var(--muted); font-weight:600;
        padding:6px 8px; border-bottom:1px solid var(--line); }}
  td {{ padding:7px 8px; border-bottom:1px solid var(--line); }}
  tbody tr:hover {{ background:var(--panel); }}
  footer {{ margin-top:36px; padding-top:16px; border-top:1px solid var(--line);
            font-size:.8rem; color:var(--muted); }}
  @media (prefers-color-scheme: dark) {{
    :root {{ --ink:#e8eaed; --muted:#9aa2ad; --line:#2a2f37; --bg:#14171a; --panel:#1d2126; }}
  }}
</style></head><body><div class="wrap">
  <h1>{title}</h1>
  <p class="lede">{narrative}</p>
  <div class="stats">{chips}</div>
  <img src="data:image/png;base64,{charts}" alt="activity split and stop rate per walk">
  <h2>All {n} sessions</h2>
  <table><thead><tr><th>Walk</th><th>Type</th><th>Min</th><th>Idle</th><th>Trot</th>
    <th>Stops/min</th><th>Longest</th><th>Nose down</th><th>Turns/min</th>
    <th>Watched</th></tr></thead><tbody>
{rows}
  </tbody></table>
  <footer>Every number here comes from motion sensors only - head IMU on the
    collar, body IMU on the hip - with no object detection involved. "Watched"
    counts moments where she stopped and looked out or up.</footer>
</div></body></html>"""

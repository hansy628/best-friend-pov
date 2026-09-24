"""Build a Walk Report from one recording.

    python scripts/make_report.py data/raw/outdoortest4
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from canine_sense.report import walk_report

ap = argparse.ArgumentParser()
ap.add_argument("base", help="path stem, e.g. data/raw/walk1")
ap.add_argument("--out", default=None)
ap.add_argument("--top", type=int, default=5)
ap.add_argument("--title", default=None)
ap.add_argument("--label-stops", action="store_true", help="detect subjects at every stop")
ap.add_argument("--open-vocab", action="store_true", help="YOLO-World open vocabulary")
a = ap.parse_args()
path, summary, ev = walk_report.build(a.base, a.out, top_k=a.top, title=a.title,
                                      label_stops=a.label_stops, open_vocab=a.open_vocab)
print("summary:", summary)
print(ev.head(a.top)[["t_s", "tag", "score"]].to_string(index=False) if len(ev) else "no events")
print("\nreport ->", path)

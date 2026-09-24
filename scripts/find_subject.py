"""Search a walk recording for specific things, in the dog's own view.

    python scripts/find_subject.py data/raw/outdoortest11 --words "dog toy,ball,squirrel"
    python scripts/find_subject.py data/raw/walk1 --words "another dog" --fps 2 --conf 0.12

Scans the whole clip (not just stops) with an open vocabulary, so you can ask
for things COCO has no class for. Prints every hit with its timestamp and
writes a contact sheet of the best ones.
"""
import argparse, os, sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from canine_sense.inference import events as E, scene as S
from canine_sense.report import clips as C

ap = argparse.ArgumentParser()
ap.add_argument("base", help="path stem, e.g. data/raw/outdoortest11")
ap.add_argument("--words", required=True, help="comma-separated things to look for")
ap.add_argument("--fps", type=float, default=1.0, help="frames per second to scan")
ap.add_argument("--conf", type=float, default=0.15)
ap.add_argument("--out", default=None)
a = ap.parse_args()

words = [w.strip() for w in a.words.split(",") if w.strip()]
raw = E.load_imu(a.base + ".imu.csv")
q = C.mount_quadrant(raw)
dur = float(raw.t_s.iloc[-1])
times = np.arange(0.0, dur, 1.0 / a.fps)
print("scanning %.0f s at %.1f fps for: %s" % (dur, a.fps, ", ".join(words)))

hits = []
for i, t in enumerate(times):
    try:
        img = C.grab(a.base + ".mp4", float(t), imu_df=raw, mount_q=q, out_size=640)
    except RuntimeError:
        continue
    dets = S.detect(img, conf=a.conf, open_vocab=True, vocab=words)
    for d in dets:
        hits.append({"t": float(t), "label": d["label"], "conf": d["conf"],
                     "area": d["area_frac"]})
    if i % 25 == 0:
        print("  %s ... %d hits so far" % (("%d:%02d" % (int(t)//60, int(t)%60)), len(hits)))

if not hits:
    print("\nno hits. try --conf 0.10, a higher --fps, or different words")
    sys.exit(0)

hits.sort(key=lambda h: -h["conf"])
print("\n%d hits:" % len(hits))
for h in hits[:40]:
    print("  %d:%02d  %-14s conf %.2f  size %.3f" %
          (int(h["t"])//60, int(h["t"])%60, h["label"], h["conf"], h["area"]))

out = a.out or os.path.join("data/out", os.path.basename(a.base) + "_found.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
best, seen_t = [], []
for h in hits:
    if all(abs(h["t"] - t0) > 2.0 for t0 in seen_t):
        best.append(h); seen_t.append(h["t"])
    if len(best) == 6:
        break
tiles = []
for h in best:
    img = C.grab(a.base + ".mp4", h["t"], imu_df=raw, mount_q=q, out_size=440)
    cv2.rectangle(img, (0, 0), (440, 24), (0, 0, 0), -1)
    cv2.putText(img, "%d:%02d %s %.2f" % (int(h["t"])//60, int(h["t"])%60, h["label"], h["conf"]),
                (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    tiles.append(img)
rows = [np.hstack(tiles[i:i+3]) for i in range(0, len(tiles) - len(tiles) % 3, 3)]
if rows:
    cv2.imwrite(out, np.vstack(rows))
    print("\ncontact sheet ->", out)

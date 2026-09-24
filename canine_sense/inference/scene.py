"""What was in view when the dog reacted.

Two modes:
  COCO (default)  yolov8s, restricted to classes that can plausibly appear on
                  a dog walk. COCO has no "dog toy" and no "squirrel", so odd
                  guesses (horse, elephant, donut) show up on ambiguous blobs -
                  hence the whitelist, the confidence floor and the requirement
                  that a subject appear in at least two sampled frames.
  open vocabulary YOLO-World with a walk-specific word list, which DOES cover
                  toys and squirrels. Needs to download CLIP weights on first
                  use, so it only runs where the network allows it.

Measured on outdoortest11 (28 stops, yolov8s @ conf 0.30): person at 13 stops
(0.71-0.90), bench at 16 - and single-frame junk (boat, elephant, orange,
donut) that the rules below remove.
"""
import numpy as np
import pandas as pd

# COCO classes that can actually occur on a walk -> owner-readable phrase
INTERESTING = {
    "dog": "another dog", "cat": "a cat", "person": "a person",
    "bird": "a bird", "bicycle": "a bicycle", "motorcycle": "a motorcycle",
    "car": "a car", "truck": "a truck", "bus": "a bus",
    "skateboard": "a skateboard", "sports ball": "a ball",
    "frisbee": "a frisbee", "umbrella": "an umbrella", "bench": "a bench",
    "fire hydrant": "a fire hydrant", "stop sign": "a sign",
}
# everything else in COCO is implausible here (horse, elephant, donut, boat...)

# open-vocabulary word list: covers what COCO cannot
OPEN_VOCAB = [
    "another dog", "person", "squirrel", "bird", "cat", "duck", "rabbit",
    "dog toy", "ball", "frisbee", "rope toy", "stick", "bicycle", "scooter",
    "car", "stroller", "skateboard", "bench", "trash can", "fire hydrant",
]

# what a dog actually cares about, ranked. Scenery (a bench, a bin) is usually
# the biggest thing in frame and would win on size alone - it is reported only
# when nothing living or moving is there.
PRIORITY = {
    "dog": 3.0, "another dog": 3.0, "cat": 3.0, "squirrel": 3.0, "rabbit": 3.0,
    "bird": 2.5, "duck": 2.5, "person": 2.5,
    "dog toy": 3.0, "ball": 3.0, "sports ball": 3.0, "frisbee": 3.0,
    "rope toy": 3.0, "stick": 2.0,
    "bicycle": 2.0, "scooter": 2.0, "skateboard": 2.0, "stroller": 2.0,
    "motorcycle": 1.5, "car": 1.2, "truck": 1.2, "bus": 1.2,
    "bench": 0.3, "trash can": 0.3, "fire hydrant": 0.4, "stop sign": 0.3,
    "sign": 0.3, "tree": 0.2, "umbrella": 0.8,
}
SCENERY = {"bench", "trash can", "fire hydrant", "stop sign", "sign", "tree"}

MIN_CONF = 0.45          # below this, COCO guesses are mostly noise
MIN_FRAMES = 2           # a subject must persist across sampled frames

_MODEL = None
_MODEL_KEY = None


def get_model(weights="yolov8s.pt", open_vocab=False, vocab=None):
    """Load (and cache) the detector. open_vocab uses YOLO-World."""
    global _MODEL, _MODEL_KEY
    key = (weights, open_vocab, tuple(vocab or OPEN_VOCAB) if open_vocab else None)
    if _MODEL_KEY != key:
        if open_vocab:
            from ultralytics import YOLOWorld
            _MODEL = YOLOWorld(weights if "world" in weights else "yolov8s-world.pt")
            _MODEL.set_classes(list(vocab or OPEN_VOCAB))
        else:
            from ultralytics import YOLO
            _MODEL = YOLO(weights)
        _MODEL_KEY = key
    return _MODEL


# The camera rides on the collar, so the dog's own muzzle and tongue hang into
# the top of every frame and get labelled (tongue -> "frisbee" 0.86, "hot dog",
# "apple", "teddy bear"). Anything whose box hangs from the top edge and does
# not reach down into the scene is the dog herself.
SELF_BAND = 0.20          # top fraction of the frame the muzzle occupies
SELF_MAX_HEIGHT = 0.45    # ... and it does not extend past this much of it


def _is_own_body(y1, y2, h):
    return (y1 <= 0.02 * h) and ((y2 - y1) < SELF_MAX_HEIGHT * h) \
        and (((y1 + y2) / 2) < SELF_BAND * h + 0.15 * h)


def detect(frame, conf=MIN_CONF, drop_own_body=True, **model_kw):
    """Detections in one BGR frame -> [{label, conf, area_frac, box}], biggest first."""
    res = get_model(**model_kw)(frame, conf=conf, verbose=False)[0]
    h, w = frame.shape[:2]
    out = []
    for b in res.boxes:
        x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
        if drop_own_body and _is_own_body(y1, y2, h):
            continue
        out.append({"label": res.names[int(b.cls[0])],
                    "conf": round(float(b.conf[0]), 2),
                    "area_frac": round(((x2 - x1) * (y2 - y1)) / (w * h), 3),
                    "box": [int(x1), int(y1), int(x2), int(y2)]})
    return sorted(out, key=lambda d: -d["area_frac"])


def label_event(video, t_s, window_s=1.0, n_frames=5, conf=MIN_CONF,
                min_frames=MIN_FRAMES, open_vocab=False, vocab=None,
                weights="yolov8s.pt", **grab_kw):
    """Vote over frames around an event; return the best persistent subject.

    Scores by confidence x size (a near subject outranks a distant one) and
    drops anything seen in fewer than min_frames sampled frames - the rule that
    removes one-off misreads like "horse".
    """
    from canine_sense.report import clips as C

    model_kw = {"weights": weights, "open_vocab": open_vocab, "vocab": vocab}
    allow = None if open_vocab else INTERESTING
    votes, seen, detail = {}, {}, []
    for t in np.linspace(t_s - window_s, t_s + window_s, n_frames):
        if t < 0:
            continue
        try:
            dets = detect(C.grab(video, float(t), **grab_kw), conf=conf, **model_kw)
        except RuntimeError:
            continue
        detail.append({"t_s": round(float(t), 2), "dets": dets})
        for d in {x["label"]: x for x in dets}.values():     # one vote per frame
            if allow is not None and d["label"] not in allow:
                continue
            w = PRIORITY.get(d["label"], 1.0)
            votes[d["label"]] = votes.get(d["label"], 0.0) + \
                w * d["conf"] * (1 + 1.5 * d["area_frac"])
            seen[d["label"]] = seen.get(d["label"], 0) + 1

    solid = {k: v for k, v in votes.items() if seen.get(k, 0) >= min_frames}
    live = {k: v for k, v in solid.items() if k not in SCENERY}
    solid = live or solid          # scenery only when nothing else is there
    if not solid:
        return {"subject": None, "caption": "", "votes": votes, "seen": seen,
                "frames": detail}
    best = max(solid, key=solid.get)
    caption = (allow or {}).get(best, best if open_vocab else best)
    return {"subject": best, "caption": caption, "conf_frames": seen[best],
            "votes": {k: round(v, 2) for k, v in solid.items()}, "frames": detail}


def label_events(video, events, imu_offset_s=0.0, **kw):
    """Add subject/caption columns to an event table."""
    rows = []
    for _, e in events.iterrows():
        r = dict(e)
        lab = label_event(video, float(e.t_s) - imu_offset_s, **kw)
        r["subject"], r["caption"] = lab["subject"], lab["caption"]
        rows.append(r)
    return pd.DataFrame(rows)

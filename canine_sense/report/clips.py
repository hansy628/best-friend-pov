"""POV frame/clip extraction from a GO 3 FreeFrame recording.

FreeFrame saves the raw circular fisheye (2688x2688), so frames must be
dewarped before they are readable — or usable by an object detector.

  dewarp(frame)                 fisheye -> rectilinear view
  grab(video, t_s)              one dewarped frame at a timestamp
  contact_sheet(video, times)   one PNG with a labeled frame per event
  extract_clip(video, t_s)      an mp4 around an event (ffmpeg)

Python 3.6+ compatible.
"""
import os
import subprocess

import cv2
import numpy as np

LENS_FOV_DEG = 170.0   # GO 3 raw fisheye coverage (approximate)
OUT_FOV_DEG = 110.0    # comfortable rectilinear view
OUT_SIZE = 720

_MAP_CACHE = {}


def _maps(src_shape, out_size, out_fov, lens_fov, yaw_deg, pitch_deg, roll_deg=0.0):
    key = (src_shape, out_size, out_fov, lens_fov, yaw_deg, pitch_deg, roll_deg)
    if key in _MAP_CACHE:
        return _MAP_CACHE[key]
    h, w = src_shape[:2]
    cx, cy = w / 2.0, h / 2.0
    f_src = (min(w, h) / 2.0) / np.deg2rad(lens_fov / 2.0)   # equidistant: r = f * theta

    f_out = (out_size / 2.0) / np.tan(np.deg2rad(out_fov / 2.0))
    j, i = np.meshgrid(np.arange(out_size), np.arange(out_size))
    x = (j - out_size / 2.0) / f_out
    y = (i - out_size / 2.0) / f_out
    if roll_deg:                      # level the horizon about the optical axis
        rr = np.deg2rad(roll_deg)
        x, y = x * np.cos(rr) - y * np.sin(rr), x * np.sin(rr) + y * np.cos(rr)
    z = np.ones_like(x)
    n = np.sqrt(x * x + y * y + z * z)
    x, y, z = x / n, y / n, z / n

    yaw, pitch = np.deg2rad(yaw_deg), np.deg2rad(pitch_deg)
    x, z = x * np.cos(yaw) + z * np.sin(yaw), -x * np.sin(yaw) + z * np.cos(yaw)
    y, z = y * np.cos(pitch) - z * np.sin(pitch), y * np.sin(pitch) + z * np.cos(pitch)

    theta = np.arccos(np.clip(z, -1, 1))
    phi = np.arctan2(y, x)
    r = f_src * theta
    mx = (cx + r * np.cos(phi)).astype(np.float32)
    my = (cy + r * np.sin(phi)).astype(np.float32)
    _MAP_CACHE[key] = (mx, my)
    return mx, my


def dewarp(frame, out_size=OUT_SIZE, out_fov=OUT_FOV_DEG, lens_fov=LENS_FOV_DEG,
           yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0):
    mx, my = _maps(frame.shape, out_size, out_fov, lens_fov, yaw_deg, pitch_deg,
                   round(float(roll_deg), 1))
    return cv2.remap(frame, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def roll_from_accel(imu_df, t_s, win_s=1.0):
    """Camera roll [deg] from the gravity direction in the IMU stream.

    Verified on outdoortest4 (2026-09-23): atan2(ax, ay) levels the horizon.
    The collar lets the camera rotate, so this is typically 5-30 deg.
    """
    m = (imu_df.t_s >= t_s - win_s / 2) & (imu_df.t_s < t_s + win_s / 2)
    if not m.any():
        return 0.0
    ax = float(imu_df.ax[m].mean())
    ay = float(imu_df.ay[m].mean())
    return float(np.degrees(np.arctan2(ax, ay)))


def mount_quadrant(imu_df):
    """The camera's own auto-rotation for this recording, in 90-deg steps.

    The GO 3 rotates the RECORDED picture to match how it is held, but the IMU
    keeps reporting the physical orientation. So the absolute gravity angle is
    not the tilt to correct - only the remainder after the camera's own step is.
    Measured: outdoortest4 mounted upright (quadrant 0), outdoortest11 hung
    upside down (quadrant 180) while its video came out upright.
    """
    ax, ay = float(imu_df.ax.mean()), float(imu_df.ay.mean())
    roll = float(np.degrees(np.arctan2(ax, ay)))
    return float(round(roll / 90.0) * 90.0)


def levelling_roll(imu_df, t_s, quadrant=None, win_s=1.0):
    """Residual tilt to correct at t_s, after the camera's own rotation."""
    if quadrant is None:
        quadrant = mount_quadrant(imu_df)
    r = roll_from_accel(imu_df, t_s, win_s) - quadrant
    return float(((r + 180.0) % 360.0) - 180.0)    # wrap to +-180


def grab(video, t_s, raw=False, imu_df=None, level=True, mount_q=None, **kw):
    """One frame at t_s seconds (video time), dewarped unless raw=True.

    Pass imu_df (from insta360) with level=True to auto-level the horizon.
    """
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_MSEC, float(t_s) * 1000.0)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("could not read frame at {:.2f}s".format(t_s))
    if raw:
        return frame
    if imu_df is not None and level and "roll_deg" not in kw:
        kw["roll_deg"] = levelling_roll(imu_df, t_s, mount_q)
    return dewarp(frame, **kw)


def sharpest_grab(video, t_s, window_s=0.6, n=5, **kw):
    """The least motion-blurred frame within +-window_s of t_s.

    A head snap peaks mid-turn, so the frame AT the event is usually the
    blurriest one in the neighbourhood.
    """
    best, best_score = None, -1.0
    for t in np.linspace(max(0.0, t_s - window_s), t_s + window_s, n):
        try:
            img = grab(video, float(t), **kw)
        except RuntimeError:
            continue
        score = float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                                    cv2.CV_64F).var())
        if score > best_score:
            best, best_score = img, score
    if best is None:
        raise RuntimeError("no readable frame near {:.2f}s".format(t_s))
    return best


_SELF_MASK = {}


def self_mask(video, imu_df=None, mount_q=None, n=24, top_frac=0.40,
              var_pct=25.0, **kw):
    """Where the dog's OWN body sits in frame.

    The camera rides on the collar, so the muzzle and tongue occupy roughly the
    same pixels all walk long and generate constant false detections (a tongue
    reads as "frisbee" 0.86, "hot dog", "apple"...). Sky is static too, so
    low variance alone is not enough - the dog's body is also CLOSE, meaning
    dark relative to the sky and strongly saturated (brown/pink). The mask is
    the intersection: upper region, low temporal variance, not sky-bright.
    Returns a bool mask (True = dog's own body), or None if it can't be built.
    """
    key = (video, n, top_frac, var_pct)
    if key in _SELF_MASK:
        return _SELF_MASK[key]
    cap = cv2.VideoCapture(video)
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    dur = (total / fps) if fps else 0
    frames = []
    for t in np.linspace(0.5, max(dur - 0.5, 1.0), n):
        try:
            frames.append(grab(video, float(t), imu_df=imu_df, mount_q=mount_q,
                               out_size=320, **kw).astype(np.float32))
        except RuntimeError:
            continue
    if len(frames) < 4:
        return None
    stack = np.stack(frames)
    med = np.median(stack, axis=0).astype(np.uint8)
    var = stack.std(axis=0).mean(axis=2)
    hsv = cv2.cvtColor(med, cv2.COLOR_BGR2HSV)
    sat, val = hsv[:, :, 1].astype(float), hsv[:, :, 2].astype(float)

    static = var < np.percentile(var, var_pct)      # barely changes all walk
    close = (val < np.percentile(val, 60)) & (sat > 60)   # dark + saturated, not sky
    mask = static & close
    mask[int(mask.shape[0] * top_frac):, :] = False
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN,
                            np.ones((5, 5), np.uint8))
    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8)).astype(bool)
    if mask.mean() > 0.30:        # implausible - better to mask nothing
        mask = None
    _SELF_MASK[key] = mask
    return mask


def overlaps_self(box, mask, shape, min_overlap=0.5):
    """True if a detection box is mostly the dog's own body."""
    if mask is None:
        return False
    h, w = shape[:2]
    mh, mw = mask.shape
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, x2 = int(x1 * mw / w), int(x2 * mw / w)
    y1, y2 = int(y1 * mh / h), int(y2 * mh / h)
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(max(x2, x1 + 1), mw), min(max(y2, y1 + 1), mh)
    sub = mask[y1:y2, x1:x2]
    return bool(sub.size and sub.mean() >= min_overlap)


def contact_sheet(video, times, out_png, labels=None, cols=3, tile=480, **kw):
    """One PNG: a dewarped frame per event, labeled with its timestamp."""
    tiles = []
    for i, t in enumerate(times):
        img = cv2.resize(grab(video, t, **kw), (tile, tile))
        txt = labels[i] if labels else "t={:.2f}s".format(t)
        cv2.rectangle(img, (0, 0), (tile, 28), (0, 0, 0), -1)
        cv2.putText(img, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        tiles.append(img)
    rows = []
    for i in range(0, len(tiles), cols):
        row = tiles[i:i + cols]
        while len(row) < cols:
            row.append(np.zeros_like(tiles[0]))
        rows.append(np.hstack(row))
    cv2.imwrite(out_png, np.vstack(rows) if rows else np.zeros((tile, tile, 3)))
    return out_png


def extract_clip(video, t_s, out_mp4, pre=2.0, post=2.0):
    """Cut an mp4 around an event. Still fisheye — for quick review."""
    start = max(0.0, t_s - pre)
    cmd = ["ffmpeg", "-y", "-ss", str(start), "-i", video, "-t", str(pre + post),
           "-c:v", "libx264", "-preset", "veryfast", "-an", out_mp4]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out_mp4


def events_to_media(video, events, out_dir, imu_offset_s=0.0, clips=True, **kw):
    """Contact sheet + one clip per event row (needs columns t_s, score)."""
    os.makedirs(out_dir, exist_ok=True)
    times = [float(t) - imu_offset_s for t in events.t_s]
    labels = ["t={:.1f}s score={}".format(t, s) for t, s in zip(events.t_s, events.score)]
    sheet = contact_sheet(video, times, os.path.join(out_dir, "events.png"), labels, **kw)
    made = [sheet]
    if clips:
        for t in times:
            made.append(extract_clip(video, t, os.path.join(out_dir, "event_{:.0f}s.mp4".format(t))))
    return made

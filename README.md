# Best Friend POV

A dog-worn rig that records what a dog sees and how she moves, then turns a
walk into a readable report: when she stopped, when she noticed something, and
what was in front of her at that moment.

Built for a week-long hardware hackathon, validated on one dog across seven
outdoor sessions.

## Hardware

| Part | Where | What it gives |
|---|---|---|
| Insta360 GO 3 | collar | POV video **and** a 1000 Hz IMU embedded in the file |
| Sony mocopi sensor | collar, beside the camera | head orientation (100 Hz, over BLE) |
| Sony mocopi sensor | hip | body motion: walking, trotting, stopped |
| MacBook / Jetson Nano | handler | recording and analysis |

No phone app: `canine_sense/sensors/mocopi_ble.py` talks to the sensors
directly over BLE (protocol reverse-engineered from the official SDK).

## The core idea

Two devices, no shared clock. They see the same motion, so the time offset is
the lag that maximizes the cross-correlation of their angular-rate signals.
Measured on real recordings: offset stable to **0.02 s over 150 s**, and the
correlation agrees with an independent 3-tap marker to **1-10 ms**.

With the streams aligned, the head IMU says *when she looked*, the hip IMU says
*whether she stopped*, and the camera says *what was there*.

## Pipeline

```
camera .mp4 ──► insta360.py ──► <clip>.imu.csv  (1000 Hz gyro + accel)
mocopi BLE ──► record_mocopi.py ──► <clip>.mocopi.csv  (head + hip, 100 Hz)
                     │
                     ▼
              fusion/sync.py        cross-correlation offset + tap check
                     │
                     ▼
          inference/events.py       head snaps, freezes, shakes, taps
          inference/tags.py         sniff / looked out / looked up, gait, walk type
          inference/scan.py         subjects across the whole clip + reaction latency
                     │
                     ▼
          report/walk_report.py     one self-contained HTML per walk
          report/compare.py         several walks side by side
```

## Usage

```bash
pip install -e .
pip install telemetry-parser pandas matplotlib opencv-python ultralytics

# record (mocopi first, then start the camera, tap the mount 3x at both ends)
python scripts/record_mocopi.py --out data/raw/walk1 --duration 600 \
    --label head=AB12C --label hip=XY9Z8

# extract the camera's own IMU, then check the two streams line up
python -m canine_sense.sensors.insta360 data/raw/walk1.mp4 --csv --plot
python scripts/check_sync.py data/raw/walk1.imu.csv data/raw/walk1.mocopi.csv

# optional: find subjects across the whole clip and match them to her reaction
python scripts/scan_walk.py data/raw/walk1 --fps 2

# build the report, and compare several walks
python scripts/make_report.py data/raw/walk1 --title "Morning walk" --label-stops
python scripts/compare_walks.py data/raw/walk1 data/raw/walk2
```

## What the numbers mean

- **Walk type** - watchful wander / sniffari / exercise walk / steady stroll,
  from idle share, stop rate, trot share and nose-down share. Thresholds are
  calibrated on six real sessions with one dog.
- **Looked out / looked up** - a fast head turn followed by the *body* stopping.
  On a walk the head alone is never still, so the hip sensor is what makes this
  detectable.
- **Sniff** - head pitch 20 deg below the walking baseline, recalibrated per
  recording so a changed mount angle doesn't break it.
- **Reaction latency** - time from a subject appearing in view to the peak head
  turn, and to the body stopping.

## Honest limits

- Tags describe **observable motion, not emotion**. No physiological signal is
  measured; there is no heart rate here.
- Leash pulling is **not** measured - no force sensor. A leash load cell is the
  obvious next sensor.
- Object labels come from an off-the-shelf detector. COCO has no class for a dog
  toy or a squirrel, so the open-vocabulary path exists for those; distant or
  low-contrast subjects are still missed.
- Thresholds are tuned on **one dog**. The method generalizes; the constants
  would need recalibrating per dog.

## Privacy

Recordings are dog's-eye video in public places: they contain people who did not
consent to being filmed, and their faces. `data/` and generated `*_report/`
folders are gitignored for that reason. Share reports privately, not in a public
repo.

## Not included

The Sony mocopi SDK is not redistributed here (its EULA restricts that).
`canine_sense/sensors/mocopi_ble.py` is an independent implementation of the
BLE protocol and needs no SDK to run.

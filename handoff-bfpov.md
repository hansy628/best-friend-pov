# Handoff: Best Friend POV — Hardware Hackathon Build
Date: 2026-09-22

## Context / Background

- Michael (Senior Mechanical Systems Engineer, PhD in thermal control; strengths in modeling, Kalman filtering, controls, HIL) is entering a **week-long hardware hackathon** where teams must show a working physical system.
- He's using his side project **"Best Friend POV"** (Python package `canine_sense/` with `sensors/`, `inference/`, `fusion/`, `models/`; OOP with abstract base classes; Python 3.9 on MacBook; GitHub Flow). The project is also a portfolio piece for moving into robotics software.
- Hardware on hand: **Insta360 action camera (assumed Go series, not yet confirmed)**, **Sony Mocopi (6 IMU sensors)**, **AMG8833 8×8 IR thermal sensor**, **GY-68 BMP180 pressure/temperature sensor**, **NVIDIA Jetson Nano**, MacBook Pro.
- Constraints: one week, a hardware product must be visible, and there's no time to buy new sensors (the Polar H10 was ruled out on timing).
- Working preferences: keep code simple and incremental, get it working on the Mac first and then move to the Jetson, don't repeat instructions.

## Decisions made

1. **Concept:** a dog harness that detects attention/arousal moments from **motion**, plus a POV camera that shows **what caused them**. The output is a **Walk Report** (excitement timeline + top 5 POV clips + object labels) and a **live dashboard**.
2. **Sensors used:** Mocopi (head, back, optional tail) + Insta360 on the harness + Jetson Nano as the hub. Phone runs the Mocopi app and streams over Wi-Fi via UDP.
3. **Dropped / out of scope:**
   - Facial expression recognition: feasible, but weaker for a hardware event.
   - BMP180 as a heart-rate sensor: motion artifacts, fur, and it needs a wired processor on the dog.
   - AMG8833 for body temperature: 8×8 resolution plus fur insulation make it too weak.
   - Old **Whistle Health** device: service shut down Aug 31, 2025; accelerometer only, no heart rate; proprietary Bluetooth. At most, reuse it as a form-factor reference.
   - Polar H10 heart rate: no time. Pitch it as the next step.
4. **Framing:** call the signal an "attention/arousal index," never "emotion" or "heart rate."
5. **Motion signatures:** head snap (yaw-rate spike), freeze-after-orient, burst from rest, tail wag (frequency, amplitude, left/right bias).
6. **Sync approach:** cross-correlate the Insta360's built-in gyro (extracted via Gyroflow) with Mocopi head yaw rate. The camera gyro alone is the fallback if Mocopi fails.
7. **Arousal index v1:** A(t) = LPF(w1·s_snap + w2·s_freeze + w3·s_burst + w4·s_wag), each score 0–1, weights hand-tuned (no training).
8. **Scene labels:** YOLOv8n (COCO classes: dog, person, cat, car, bicycle, bird) on frames ±2 s around each peak.

## Code / artifacts history

- **Claude Doc: "Best Friend POV — Hackathon Build Plan"**, https://claude.ai/code/artifact/00aa2880-bb8f-4c05-954f-d83a0d0892ff. Created this session. Sections: Concept & demo story, Hardware & architecture (parts table + mermaid data-flow), Software pipeline (module table + arousal formula + Jetson notes), Day-by-day plan (checklists + go/no-go), Risks/fallbacks/cut list, Demo & pitch. One open comment asks whether the Insta360 is a Go or a 360° X model.
- **Planned modules** (not yet written), under `canine_sense/`:
  - `sensors/mocopi.py`: UDP receiver, logs to CSV
  - `sensors/insta360.py`: gyro extraction to CSV
  - `fusion/sync.py`: cross-correlation time offset
  - `inference/features.py`: yaw rate, motion energy, wag FFT on 1 s windows
  - `inference/events.py`: head snap / freeze / burst / wag detectors
  - `inference/arousal.py`: weighted index + top-k peaks
  - `inference/scene.py`: YOLOv8n on peak clips
  - `report/walk_report.py`: HTML report
  - `report/live.py`: live dashboard
- **Existing code issue (from earlier sessions, unconfirmed):** a `ModuleNotFoundError` caused by the folder being named `canine-sense` instead of `canine_sense`. The fix is to rename the folder and run `pip install -e .`.

## Current state

- Plan finalized and documented; no hackathon code written yet.
- Nothing tested on hardware yet: Mocopi-on-dog calibration, Mocopi UDP format, Insta360 gyro extraction and Jetson setup are all unverified.

## Open questions

- Which Insta360 model: Go (wide) or X-series (360°)? An X model allows cropping to the dog's head direction.
- Does the Mocopi app stream with only 2–3 sensors worn? Does "you calibrate, then move the sensors to the dog" give usable orientation data?
- What is the exact Mocopi output format (Sony's own protocol vs. VMC/OSC), and which parser should we use?
- Does Gyroflow read this camera's gyro data?
- Will the dog tolerate a tail-base sensor?
- Dog size, which affects harness fit and whether a Jetson + power bank could ride on the dog.
- Hackathon dates and venue Wi-Fi situation.
- Jetson Nano runs Python 3.6 (JetPack 4.6): keep the Jetson-side code 3.6-compatible, or use the L4T container?

## Next steps

1. **Day 1:** Pair the Mocopi sensors and test calibration on the dog; receive UDP in Python on the Mac and log to CSV; record an Insta360 clip and extract gyro; boot the Jetson; rough harness fit. Go/no-go: if Mocopi fails, switch to camera-gyro-only mode.
2. **Day 2:** Record 2–3 walks (15–20 min) with staged triggers and a phone log of trigger times, plus one indoor baseline.
3. **Day 3:** `sync.py`, `features.py`, `events.py`; tune thresholds and weights against the trigger log.
4. **Day 4:** Peak clips, then YOLOv8n labels, then HTML Walk Report v1 from one command.
5. **Day 5:** Move to the Jetson (Mac as backup); live dashboard; 10-min stability test with Michael wearing the head sensor.
6. **Day 6:** Harness pockets, camera mount, hub enclosure; backup demo video; auto-reconnect.
7. **Day 7:** Slides, 3-min demo script (hook clip, hardware, report, live trigger, next steps), two rehearsals, pack list.
- **Cut order if behind:** tail wag → Jetson live mode (run on the Mac) → freeze detector → scene labels. **Never cut:** a Walk Report from a real walk, and the backup video.

## How to use this

Paste or upload this file at the start of your next Claude chat (ideally in the "Side Project 1 - Best Friend POV" project) so Claude can pick up exactly where this left off.

import asyncio
import cv2

from canine_sense.sensors.camera import CameraSensor


async def main():
    cam = CameraSensor(source=0)
    await cam.connect()

    print("Capturing frames — press Q to quit.")
    frame_count = 0

    while True:
        frame = await cam.read_frame()
        if frame.confidence > 0:
            frame_count += 1
            cv2.imshow("best-friend-pov", frame.data["frame"])
            if frame_count % 30 == 0:
                print(f"Frame {frame_count} @ {frame.timestamp:%H:%M:%S}")

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    await cam.stop()
    print(f"Done. Total frames: {frame_count}")


if __name__ == "__main__":
    asyncio.run(main())
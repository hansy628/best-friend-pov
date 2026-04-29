import asyncio
from datetime import datetime
from typing import Optional, Union

import cv2

from .base import BaseSensor, SensorFrame


class CameraSensor(BaseSensor):
    def __init__(self, source: Union[int, str] = 0):
        super().__init__(sensor_id="camera", sample_rate_hz=30.0)
        self.source = source
        self._cap: Optional[cv2.VideoCapture] = None

    async def connect(self) -> None:
        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera source: {self.source}")
        print(f"Camera connected: {self.source}")

    async def read_frame(self) -> SensorFrame:
        if self._cap is None:
            raise RuntimeError("Camera not connected. Call connect() first.")
        loop = asyncio.get_event_loop()
        ret, frame = await loop.run_in_executor(None, self._cap.read)
        return SensorFrame(
            timestamp=datetime.now(),
            sensor_id=self.sensor_id,
            data={"frame": frame, "valid": ret},
            confidence=1.0 if ret else 0.0,
        )

    async def stop(self) -> None:
        self._running = False
        if self._cap is not None:
            self._cap.release()
        cv2.destroyAllWindows()
        print("Camera stopped.")
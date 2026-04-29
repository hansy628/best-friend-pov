from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
import asyncio


@dataclass
class SensorFrame:
    timestamp: datetime
    sensor_id: str
    data: dict
    confidence: float = 1.0


class BaseSensor(ABC):
    def __init__(self, sensor_id: str, sample_rate_hz: float):
        self.sensor_id = sensor_id
        self.sample_rate_hz = sample_rate_hz
        self._running = False

    @abstractmethod
    async def connect(self) -> None:
        ...

    @abstractmethod
    async def read_frame(self) -> SensorFrame:
        ...

    async def stop(self) -> None:
        self._running = False
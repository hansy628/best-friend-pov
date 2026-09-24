"""Read Sony mocopi (QM-SS1) sensors directly over Bluetooth LE.

No phone, no mocopi app, no UDP. The Mac talks to each sensor itself.

Protocol reverse-engineered from the official SDK shipped in this repo
(mocopi-sensor-data-reader_v1.0.0 -> Plugins/Android/NativePlugin.aar,
classes com.sony.mocopi.datareader.ble.{Definition,BLEManager,Utility}).

GATT
    command service   0000ff00-0000-1000-8000-00805f9b34fb
      command char    0000ff01-...  (write)
      response char   0000ff03-...  (notify)
    sensor service    91a7608d-4456-479d-b9b1-4706e8711cf8
      sensor char     25047e64-657c-4856-afcf-e315048a965b  (notify)
    battery           0000180f-... / 00002a19-...

Startup sequence (the SDK paces GATT ops ~100 ms apart; so do we):
    subscribe sensor char -> subscribe response char -> set RTC -> start sensor

Sensor notification: 36 bytes = 2 frames, 10 ms apart (100 Hz stream,
50 notifications/s).
    [ 0: 8]  int64  LE   device time in NANOSECONDS (epoch, once RTC is set)
    [ 8:16]  4x int16 LE  frame 0 quaternion x,y,z,w   scale 1/8192
    [16:24]  4x int16 LE  frame 1 quaternion
    [24:30]  3x float16   frame 0 acceleration x,y,z   scale 1/8
    [30:36]  3x float16   frame 1 acceleration

IMPORTANT: mocopi streams ORIENTATION + ACCELERATION. There is no raw
gyro on this characteristic. For yaw rate / head snap, differentiate the
quaternion stream -- see angular_velocity() below.

Quaternion and acceleration are in the sensor's own frame (the Unity SDK
applies its own axis remap on top; we keep the raw sensor frame and let
the analysis code decide).

Measured on a stationary sensor: |a| ~ 0.06, so this is LINEAR
acceleration with gravity already removed by the on-board fusion, not raw
accelerometer output. That also means |a| at rest cannot tell you the
units -- it just reads the noise floor. Quaternion norm is ~0.9982, not 1;
see normalize_quat().
"""
import asyncio
import math
import re
import struct
import time
from typing import Callable, List, Optional, Sequence, Tuple

from bleak import BleakClient, BleakScanner

from .base import BaseSensor, SensorFrame
from datetime import datetime, timezone

# ---------------------------------------------------------------- protocol

CMD_SERVICE = "0000ff00-0000-1000-8000-00805f9b34fb"
CMD_CHAR = "0000ff01-0000-1000-8000-00805f9b34fb"
CMD_RESPONSE_CHAR = "0000ff03-0000-1000-8000-00805f9b34fb"
SENSOR_SERVICE = "91a7608d-4456-479d-b9b1-4706e8711cf8"
SENSOR_CHAR = "25047e64-657c-4856-afcf-e315048a965b"
BATTERY_CHAR = "00002a19-0000-1000-8000-00805f9b34fb"

CMD_START_SENSOR = bytes([0x7E, 0x03, 0x18, 0xD6, 0x01, 0x00, 0x00])
CMD_STOP_SENSOR = bytes([0x7E, 0x03, 0x18, 0xD6, 0x00, 0x00, 0x00])

NAME_PATTERN = re.compile(r"^QM-SS1 [A-Z0-9]{5}$")

PACKET_LEN = 36
FRAMES_PER_PACKET = 2
FRAME_PERIOD_MS = 10
QUAT_SCALE = 1.0 / 8192.0
ACCEL_SCALE = 1.0 / 8.0
GATT_GAP_S = 0.1  # SDK drains its command queue every 100 ms
CONNECTION_LIMIT = 6


def build_set_rtc(epoch_ms: Optional[int] = None) -> bytes:
    """Command that sets the sensor's real-time clock (epoch milliseconds)."""
    if epoch_ms is None:
        epoch_ms = int(time.time() * 1000)
    return bytes([0x7E, 0x0A, 0x18, 0x1E]) + struct.pack("<q", epoch_ms) + b"\x00\x00"


def parse_packet(buf: bytes) -> List[Tuple[int, Tuple[float, float, float, float],
                                           Tuple[float, float, float]]]:
    """Split one notification into [(t_dev_ms, (qx,qy,qz,qw), (ax,ay,az)), ...]."""
    if len(buf) < PACKET_LEN:
        return []
    base_ms = struct.unpack_from("<q", buf, 0)[0] // 1_000_000
    out = []
    for i in range(FRAMES_PER_PACKET):
        q = struct.unpack_from("<4h", buf, 8 + 8 * i)
        a = struct.unpack_from("<3e", buf, 24 + 6 * i)
        out.append((
            base_ms + FRAME_PERIOD_MS * i,
            tuple(v * QUAT_SCALE for v in q),
            tuple(v * ACCEL_SCALE for v in a),
        ))
    return out


# ------------------------------------------------------------------- scan

async def scan(timeout: float = 6.0):
    """Return [(address, name)] for every mocopi sensor in range."""
    found = {}
    for d in await BleakScanner.discover(timeout=timeout):
        if d.name and NAME_PATTERN.match(d.name):
            found[d.address] = d.name
    return sorted(found.items(), key=lambda kv: kv[1])


def short_id(name: str) -> str:
    """'QM-SS1 AB12C' -> 'AB12C'."""
    return name.split()[-1] if name else "?"


# ----------------------------------------------------------------- sensor

class MocopiBLESensor(BaseSensor):
    """One mocopi sensor, streaming over BLE.

    Samples are pushed to `on_sample(sensor_id, t_dev_ms, quat, accel)` as
    soon as they arrive, and also queued so read_frame() works.
    """

    def __init__(self,
                 address: str,
                 label: Optional[str] = None,
                 name: Optional[str] = None,
                 on_sample: Optional[Callable] = None,
                 auto_reconnect: bool = True,
                 queue_maxsize: int = 2000):
        super().__init__(sensor_id=label or short_id(name or "") or address,
                         sample_rate_hz=100.0)
        self.address = address
        self.name = name
        self.on_sample = on_sample
        self.auto_reconnect = auto_reconnect
        self.client: Optional[BleakClient] = None
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=queue_maxsize)
        self.samples = 0
        self.dropped = 0
        self.battery: Optional[int] = None
        self.connected = False

    # -- lifecycle ------------------------------------------------------

    async def connect(self) -> None:
        """Connect and start the sensor stream (single attempt)."""
        client = BleakClient(self.address, disconnected_callback=self._on_disconnect)
        await client.connect()
        self.client = client

        await client.start_notify(SENSOR_CHAR, self._on_sensor_notify)
        await asyncio.sleep(GATT_GAP_S)
        try:
            await client.start_notify(CMD_RESPONSE_CHAR, self._on_cmd_notify)
        except Exception:
            pass  # response channel is informational only
        await asyncio.sleep(GATT_GAP_S)
        await client.write_gatt_char(CMD_CHAR, build_set_rtc(), response=True)
        await asyncio.sleep(GATT_GAP_S)
        await client.write_gatt_char(CMD_CHAR, CMD_START_SENSOR, response=True)

        try:
            self.battery = int((await client.read_gatt_char(BATTERY_CHAR))[0])
        except Exception:
            self.battery = None

        self.connected = True
        self._running = True

    async def stop(self) -> None:
        """Stop the stream and disconnect."""
        self._running = False
        client, self.client = self.client, None
        if client is None:
            return
        try:
            if client.is_connected:
                await client.write_gatt_char(CMD_CHAR, CMD_STOP_SENSOR, response=True)
                await asyncio.sleep(GATT_GAP_S)
                await client.stop_notify(SENSOR_CHAR)
        except Exception:
            pass
        try:
            await client.disconnect()
        except Exception:
            pass
        self.connected = False

    async def run(self, stop_event: asyncio.Event,
                  log: Callable[[str], None] = print) -> None:
        """Stay connected until stop_event is set, reconnecting if dropped."""
        backoff = 1.0
        while not stop_event.is_set():
            try:
                await self.connect()
                batt = "" if self.battery is None else " battery {}%".format(self.battery)
                log("[{}] streaming{}".format(self.sensor_id, batt))
                backoff = 1.0
                while not stop_event.is_set() and self.client is not None \
                        and self.client.is_connected:
                    await asyncio.sleep(0.25)
                if not stop_event.is_set():
                    log("[{}] disconnected".format(self.sensor_id))
            except Exception as exc:
                log("[{}] connect failed: {}".format(self.sensor_id, exc))
            finally:
                await self.stop()
            if stop_event.is_set() or not self.auto_reconnect:
                break
            log("[{}] retrying in {:.0f}s".format(self.sensor_id, backoff))
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=backoff)
            except asyncio.TimeoutError:
                pass
            backoff = min(backoff * 2, 10.0)

    # -- notifications --------------------------------------------------

    def _on_disconnect(self, _client) -> None:
        self.connected = False

    def _on_cmd_notify(self, _char, data: bytearray) -> None:
        pass  # command ACKs; kept subscribed because the SDK does

    def _on_sensor_notify(self, _char, data: bytearray) -> None:
        t_host = time.time()
        for t_dev_ms, quat, accel in parse_packet(bytes(data)):
            self.samples += 1
            if self.on_sample is not None:
                self.on_sample(self.sensor_id, t_host, t_dev_ms, quat, accel)
            try:
                self.queue.put_nowait((t_host, t_dev_ms, quat, accel))
            except asyncio.QueueFull:
                self.dropped += 1

    # -- BaseSensor -----------------------------------------------------

    async def read_frame(self) -> SensorFrame:
        t_host, t_dev_ms, quat, accel = await self.queue.get()
        return SensorFrame(
            timestamp=datetime.fromtimestamp(t_host, tz=timezone.utc),
            sensor_id=self.sensor_id,
            data={"t_dev_ms": t_dev_ms, "quat": quat, "accel": accel},
        )


# --------------------------------------------------------------- helpers

def normalize_quat(q: Sequence[float]) -> Tuple[float, float, float, float]:
    """Unit-normalize a quaternion.

    mocopi's quaternions come out with a norm of ~0.9982, not 1.0 -- constant
    to within 4e-5, so it is a fixed-point artifact in the firmware, not
    drift. The SDK divides by 8192 and hands the result to Unity, which
    normalizes internally, so Sony never has to care. Anything that assumes
    a unit quaternion (rotation matrices, slerp, Euler conversion) must
    normalize first. angular_velocity() below does not need this -- it is
    scale-invariant by construction.
    """
    n = math.sqrt(sum(v * v for v in q))
    if n < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return tuple(v / n for v in q)


def angular_velocity(q_prev: Sequence[float], q_next: Sequence[float],
                     dt: float) -> Tuple[float, float, float]:
    """Body-frame angular velocity (rad/s) between two quaternions (x,y,z,w).

    Uses the log of the relative rotation, so it is exact for any step size
    and free of the small-angle error you get from finite-differencing
    Euler angles. Feed consecutive samples from the stream; dt is in seconds.

    Both quaternions are scaled by the same constant in this stream, and
    the angle comes from atan2(|v|, w) of the relative rotation, so the
    scale cancels -- no need to normalize first.
    """
    if dt <= 0:
        return (0.0, 0.0, 0.0)
    x0, y0, z0, w0 = q_prev
    x1, y1, z1, w1 = q_next
    # q_rel = conj(q_prev) * q_next
    rx = w0 * x1 - x0 * w1 - y0 * z1 + z0 * y1
    ry = w0 * y1 + x0 * z1 - y0 * w1 - z0 * x1
    rz = w0 * z1 - x0 * y1 + y0 * x1 - z0 * w1
    rw = w0 * w1 + x0 * x1 + y0 * y1 + z0 * z1
    if rw < 0.0:  # shortest arc
        rx, ry, rz, rw = -rx, -ry, -rz, -rw
    v = math.sqrt(rx * rx + ry * ry + rz * rz)
    if v < 1e-9:
        return (0.0, 0.0, 0.0)
    angle = 2.0 * math.atan2(v, max(-1.0, min(1.0, rw)))
    k = angle / (v * dt)
    return (rx * k, ry * k, rz * k)

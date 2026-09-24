from .base import BaseSensor, SensorFrame
from .camera import CameraSensor
try:  # optional: needs `pip install bleak`
    from .mocopi_ble import MocopiBLESensor, angular_velocity, scan as scan_mocopi
except ImportError:  # pragma: no cover
    MocopiBLESensor = None
    angular_velocity = None
    scan_mocopi = None

__all__ = [
    "BaseSensor",
    "SensorFrame",
    "CameraSensor",
    "MocopiBLESensor",
    "angular_velocity",
    "scan_mocopi",
]
"""Hip-sensor activity on the camera timeline (thin wrapper over sync)."""
from canine_sense.fusion import sync as _sync
from canine_sense.inference import events as _events


def hip_activity(mocopi_csv, offset_s, sensor="hip", smooth_s=0.5):
    """(t, act) on camera time. offset_s comes from sync.estimate_offset()."""
    sig = _sync.rate_signal_from_mocopi(mocopi_csv, sensor=sensor)
    return _events.body_activity(sig.t, sig.v, offset_s=offset_s, smooth_s=smooth_s)


def sync_and_hip(cam_imu_df, mocopi_csv, head_sensor="head", hip_sensor="hip"):
    """Estimate the offset on the head sensor, return (offset, (t, act))."""
    cam = _sync.rate_signal_from_gyro(cam_imu_df)
    head = _sync.rate_signal_from_mocopi(mocopi_csv, sensor=head_sensor)
    r = _sync.estimate_offset(cam, head)
    return r, hip_activity(mocopi_csv, r.offset_s, sensor=hip_sensor)

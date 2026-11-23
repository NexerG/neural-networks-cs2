import numpy as np

CHANNELS = ["d_yaw", "d_pitch", "ang_speed", "ang_accel", "ang_jerk",
            "xhair_err", "d_xhair_err", "firing", "speed_2d"]
CHANNELS_32HZ = ["d_yaw", "d_pitch", "ang_speed", "ang_accel", "ang_jerk",
                 "xhair_err", "d_xhair_err", "firing"]
LEAD = 3
TICK_RATE = 64

# eye height above origin, standing and fully ducked (units)
EYE_STAND = 64.06
EYE_DUCK = 46.04


# Eye positions from origin and duck amount. Returns (tick, 3).
def eye_positions(x: np.ndarray, y: np.ndarray, z: np.ndarray, duck: np.ndarray) -> np.ndarray:
    return np.stack([x, y, z + EYE_STAND - duck * (EYE_STAND - EYE_DUCK)], axis=1)


# Unit view vectors from yaw (theta) and phi = 90 - pitch elevation, degrees. Returns (tick, 3).
def view_vectors(theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    yaw = np.radians(theta)
    elev = np.radians(90.0 - phi)
    return np.stack([np.cos(elev) * np.cos(yaw), np.cos(elev) * np.sin(yaw), np.sin(elev)], axis=1)


# Channels for one killer window. Inputs span LEAD + window ticks. Returns (window, channel) float32.
def kill_channels(att: dict[str, np.ndarray], vic_eye: np.ndarray, firing: np.ndarray) -> np.ndarray:
    # aim kinematics, degrees per tick
    d_yaw = (np.diff(att["theta_ang"], prepend=np.nan) + 180.0) % 360.0 - 180.0
    d_pitch = -np.diff(att["phi_ang"], prepend=np.nan)
    ang_speed = np.hypot(d_yaw, d_pitch)
    ang_accel = np.diff(ang_speed, prepend=np.nan)
    ang_jerk = np.diff(ang_accel, prepend=np.nan)

    # crosshair-to-victim geometry, degrees
    att_eye = eye_positions(att["x_pos"], att["y_pos"], att["z_pos"], att["duck_amount"])
    to_vic = vic_eye - att_eye
    to_vic /= np.maximum(np.linalg.norm(to_vic, axis=1, keepdims=True), 1e-6)
    cos = np.sum(view_vectors(att["theta_ang"], att["phi_ang"]) * to_vic, axis=1)
    xhair_err = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    d_xhair_err = np.diff(xhair_err, prepend=np.nan)

    # movement, units per second
    speed_2d = np.hypot(np.diff(att["x_pos"], prepend=np.nan), np.diff(att["y_pos"], prepend=np.nan)) * TICK_RATE

    x = np.stack([d_yaw, d_pitch, ang_speed, ang_accel, ang_jerk, xhair_err, d_xhair_err, firing, speed_2d], axis=1)
    return x[LEAD:].astype(np.float32)


# 32 Hz channels from per-sample deltas (deg/sample), crosshair error (deg) and firing, each (n, window).
# Returns (n, window, 8) float32.
def channels_32hz(d_yaw: np.ndarray, d_pitch: np.ndarray, xhair_err: np.ndarray, firing: np.ndarray) -> np.ndarray:
    ang_speed = np.hypot(d_yaw, d_pitch)
    ang_accel = np.diff(ang_speed, axis=1, prepend=ang_speed[:, :1])
    ang_jerk = np.diff(ang_accel, axis=1, prepend=ang_accel[:, :1])
    d_xhair_err = np.diff(xhair_err, axis=1, prepend=xhair_err[:, :1])
    x = np.stack([d_yaw, d_pitch, ang_speed, ang_accel, ang_jerk, xhair_err, d_xhair_err, firing], axis=2)
    return x.astype(np.float32)


# CS2 64-tick windows (n, 384, 9) to 32 Hz, sample i = ticks 2i and 2i + 1. Returns (n, 192, 8).
def cs2_to_32hz(x: np.ndarray) -> np.ndarray:
    p = x.reshape(len(x), x.shape[1] // 2, 2, x.shape[2])
    d_yaw = (p[..., 0].sum(axis=2) + 180.0) % 360.0 - 180.0
    return channels_32hz(d_yaw, p[..., 1].sum(axis=2), p[:, :, 1, 5], p[..., 7].max(axis=2))


# CS:GO Kaggle windows (n, 192, 5) to the same 32 Hz channels. Returns (n, 192, 8).
def csgo_to_32hz(a: np.ndarray) -> np.ndarray:
    xhair_err = np.minimum(np.hypot(a[..., 2], a[..., 3]), 180.0)
    return channels_32hz(a[..., 0], -a[..., 1], xhair_err, a[..., 4])

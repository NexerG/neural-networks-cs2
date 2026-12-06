import numpy as np

CHANNELS = ["d_yaw", "d_pitch", "ang_speed", "ang_accel", "ang_jerk",
            "xhair_err", "d_xhair_err", "firing", "speed_2d"]
CHANNELS_32HZ = ["d_yaw", "d_pitch", "ang_speed", "ang_accel", "ang_jerk",
                 "xhair_err", "d_xhair_err", "firing"]
CONTEXT_CHANNELS = ["vic_in_view", "vic_view_s", "vic_steps_heard", "vic_shot_heard", "wall_kill", "smoke_kill",
                    "att_flashed", "shot_spread"]
LEAD = 3
TICK_RATE = 64

# eye height above origin, standing and fully ducked (units)
EYE_STAND = 64.06
EYE_DUCK = 46.04

# hearing and screen, from CS2 game files
HEAR_STEP = 1100.0
HEAR_SILENCED = 1400.0
STEP_SPEED = 0.55 * 250.0
STEP_SOUND_Z = 20.0
SCREEN_TAN_H = 4.0 / 3.0
SCREEN_TAN_V = 0.75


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


# Killer-view context for one window. Killer arrays (att, firing, flashed, spread) span LEAD + window ticks;
# victim arrays (vic, vic_spotted, vic_fire, vic_fire_sil) stop at the kill tick.
# Returns (window, 8) float32 and the reaction time in seconds (nan if undefined).
def context_channels(att: dict[str, np.ndarray], vic: dict[str, np.ndarray], vic_spotted: np.ndarray,
                     vic_fire: np.ndarray, vic_fire_sil: np.ndarray, firing: np.ndarray, flashed: np.ndarray,
                     spread: np.ndarray, wall: bool, smoke: bool) -> tuple[np.ndarray, float]:
    n, k = len(firing), len(vic["x_pos"])
    att_eye = eye_positions(att["x_pos"], att["y_pos"], att["z_pos"], att["duck_amount"])[:k]

    # victim spotted and on the killer's screen
    fwd = view_vectors(att["theta_ang"], att["phi_ang"])[:k]
    yaw = np.radians(att["theta_ang"][:k])
    right = np.stack([np.sin(yaw), -np.cos(yaw), np.zeros(k)], axis=1)
    up = np.cross(right, fwd)
    d = eye_positions(vic["x_pos"], vic["y_pos"], vic["z_pos"], vic["duck_amount"]) - att_eye
    depth = np.sum(d * fwd, axis=1)
    on_screen = ((depth > 0) & (np.abs(np.sum(d * right, axis=1)) <= SCREEN_TAN_H * depth)
                 & (np.abs(np.sum(d * up, axis=1)) <= SCREEN_TAN_V * depth))
    in_view = np.zeros(n, bool)
    in_view[:k] = on_screen & vic_spotted.astype(bool)

    # victim sounds within hearing range
    src = np.stack([vic["x_pos"], vic["y_pos"], vic["z_pos"] + STEP_SOUND_Z], axis=1)
    dist = np.linalg.norm(src - att_eye, axis=1)
    speed = np.hypot(np.diff(vic["x_pos"], prepend=np.nan), np.diff(vic["y_pos"], prepend=np.nan)) * TICK_RATE
    steps = np.zeros(n)
    steps[:k] = (speed >= STEP_SPEED) & (dist <= HEAR_STEP)
    heard = np.zeros(n, bool)
    heard[:k] = vic_fire.astype(bool) | (vic_fire_sil.astype(bool) & (dist <= HEAR_SILENCED))

    # reaction: last on-screen start before the kill to the killer's first shot after it
    starts = np.flatnonzero(in_view[1:k] & ~in_view[:k - 1]) + 1
    reaction = np.nan
    if len(starts) and starts[-1] >= LEAD:
        shots = np.flatnonzero(firing[starts[-1]:k + 1])
        if len(shots):
            reaction = shots[0] / TICK_RATE

    # window part
    iv = in_view[LEAD:]
    idx = np.arange(n - LEAD)
    view_s = np.where(iv, idx - np.maximum.accumulate(np.where(iv, -1, idx)) - 1, 0) / TICK_RATE
    ones = np.ones(n - LEAD)
    x = np.stack([iv, view_s, steps[LEAD:], np.maximum.accumulate(heard[LEAD:]), wall * ones, smoke * ones,
                  flashed[LEAD:], (spread * firing)[LEAD:]], axis=1)
    return x.astype(np.float32), reaction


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

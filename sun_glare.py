"""Sun glare on a camera frame, from where the sun really is.

The sun is set with CARLA's weather (sun_altitude_angle, sun_azimuth_angle),
so the scene's lighting and shadows already match it. This file only works
out where that sun falls in a camera and draws what a real camera adds on
top of the rendered sky: the look of a low sunset sun shot through a
windscreen, bright enough to hide what is in front of it.

    core     a white disc many times the sun's real size, with a soft edge,
             drawn only through open sky: branches and roofs in front of it
             stay dark
    bloom    the blow-out: the sensor saturates over a wide area round the
             sun, white at its heart and gold further out. A car on the road
             under the sun disappears into it.
    spikes   a starburst of thin spikes of uneven strength, longest straight down
    veil     a warm haze, strongest next to the sun, fading with the angle
    exposure the rest of the frame goes darker, as a camera facing the sun
             stops down for it
    wash     the windscreen: a wide, tall grey wash hanging below the sun, a
             narrow vertical streak through it (smears on the glass), and a
             thin veil over the whole frame. It lifts the blacks, greys out
             colour and flattens contrast, as in a dashcam facing a low sun.

Every layer is light added in linear units, measured in degrees from the
sun (each pixel's angle to it, and for the wash and streak how far across
and below it the pixel looks); the camera's tone curve then rolls the
brightest parts off to white. So the look is the same on any camera, the
sun slides smoothly off the edge of the frame (its glow and wash still reach in
from outside, so a sun just above the frame still washes it out), and two
knobs scale it like the headlight glare:

    severity   0 = off, 1 = the tuned look, 2 = harsher. Scales how bright
               every layer is, so the blow-out reaches further, the core grows
               a little and the rest of the frame goes darker.
    size       scales every angle: 2 = every layer twice as wide.

The haze follows the shape of the Stiles-Holladay disability-glare formula,
veil ~ 1 / angle^2, softened near the sun and saturating smoothly so it never
forms a hard-edged disc.

The sun is infinitely far away, so its place in the image depends only on
its direction and the camera's rotation, never on distance. glare_injector.py
calls this once per glared camera per frame when GLARE_SUN > 0.
"""
import math

import cv2
import numpy as np

# Semantic classes the sun shines through for the visibility test (CARLA
# 0.9.14+ palette, as VEHICLE_TAGS): the sky, and road users. Road users
# count as open because a low sun is so often right behind the vehicle
# ahead; counting them would switch the glare off whenever one passes in
# front of the sun, which is exactly when it should hide them.
SKY_TAG = 11
OPEN_TAGS = (SKY_TAG, 12, 13, 14, 15, 16, 17, 18, 19)   # sky, pedestrian, rider, car..bicycle

# CARLA's sun_azimuth_angle is not a world yaw: the direction towards the sun
# has yaw = azimuth + SUN_YAW_FROM_AZIMUTH. check_sun.py measures this on a
# running CARLA; change it here if that says otherwise.
SUN_YAW_FROM_AZIMUTH = 180.0

# The look at severity 1, size 1: a low sunset sun. Angles in degrees from it.
SKY_TEST_DEG = 3.0          # area checked for open sky: a sun on a treeline is partly seen
# Everything is added as light, in linear units (1 = a white wall in the
# frame), then the camera's tone curve rolls it off to white. So the glare
# brightens what is behind it instead of painting over it, and its gold
# turns white where it is strongest, as overexposed light does.
CORE_DEG = 2.5              # the sun's own light: CORE_LIGHT * exp(-(angle/CORE_DEG)^2),
CORE_LIGHT = 12.0           # so a white disc about 4 degrees across, shrinking as it is hidden
# The blow-out round the sun: light = BLOOM_LIGHT * exp(-(angle/BLOOM_DEG)^2)
#                                   + HALO_LIGHT / (1 + (angle/HALO_DEG)^2)
# At severity 1 it washes a car out to about 8 degrees from the sun.
BLOOM_DEG = 10.0
BLOOM_LIGHT = 5.0
HALO_DEG = 6.0
HALO_LIGHT = 1.2
# Starburst: thin spikes of constant width and uneven strength and length,
# like the streaks a windscreen and lens make. (direction in degrees, 0 =
# right, 90 = down; strength; length to 1/e in degrees)
SPIKES = ((90, 1.0, 28), (-90, 0.6, 16), (32, 0.55, 20), (148, 0.45, 17),
          (-28, 0.35, 13), (-152, 0.3, 12), (0, 0.18, 9), (180, 0.18, 9))
SPIKE_W_DEG = 0.45          # half-width
SPIKE_LIGHT = 1.2
VEIL_DEG = 4.0              # warm haze: light = VEIL_LIGHT / (1 + (angle/VEIL_DEG)^2)
VEIL_LIGHT = 0.35
# The windscreen: light scattered by the glass and its smears. A wash
# hanging below the sun, a vertical streak through it, and a thin veil over
# the whole frame.
WASH_LIGHT = 0.25
WASH_W_DEG = 18.0           # half-width (1/e)
WASH_DOWN_DEG = 40.0        # reach below the sun
WASH_UP_DEG = 14.0          # reach above it
STREAK_LIGHT = 0.5
STREAK_W_DEG = 2.4          # half-width of the bright column
STREAK_SOFT_DEG = 6.0       # its softer shoulder
STREAK_DOWN_DEG = 30.0      # reach below the sun
STREAK_UP_DEG = 10.0
FRAME_LIGHT = 0.04          # over the whole frame, when the sun faces the camera
DESATURATE = 0.5            # how much the glare greys out colour under it
# Exposure: a camera facing the sun stops down for it, so everything else
# goes darker. Up to this much when the sun is dead ahead.
EXPOSURE_DROP = 0.45
EXPOSURE_DEG = 40.0
KNEE = 0.8                  # linear level where the tone curve starts rolling off

# Colours, BGR: the light's colour; strong light turns white in the roll-off.
CORE_BGR = (0.92, 0.97, 1.0)
BLOOM_BGR = (0.42, 0.78, 1.0)
SPIKE_BGR = (0.55, 0.85, 1.0)
VEIL_BGR = (0.50, 0.78, 1.0)
WASH_BGR = (0.60, 0.82, 1.0)


def sun_direction(altitude_deg, azimuth_deg):
    """Unit vector from the scene towards the sun, in CARLA world axes (x, y, z up)."""
    alt = math.radians(altitude_deg)
    yaw = math.radians(azimuth_deg + SUN_YAW_FROM_AZIMUTH)
    return np.array([math.cos(alt) * math.cos(yaw), math.cos(alt) * math.sin(yaw), math.sin(alt)])


def azimuth_for_yaw(yaw_deg):
    """The sun_azimuth_angle that puts the sun at world yaw `yaw_deg`."""
    return (yaw_deg - SUN_YAW_FROM_AZIMUTH) % 360.0


def sun_in_camera(cam_matrix_world, K, image_size, direction):
    """Where the sun is for one camera.

    Returns a dict: ray (the sun direction in the camera's pinhole axes:
    x right, y down, z forward), angle_deg (from the camera's optical axis),
    px, py (None when the sun is behind the camera) and in_frame.
    """
    w, h = image_size
    R = np.asarray(cam_matrix_world, dtype=np.float64)[:3, :3]
    x, y, z = R.T @ np.asarray(direction, dtype=np.float64)     # world -> camera (UE axes)
    ray = np.array([y, -z, x])
    ray /= np.linalg.norm(ray)
    angle = math.degrees(math.acos(float(np.clip(ray[2], -1.0, 1.0))))
    px = py = None
    if ray[2] > 1e-3:
        u = np.asarray(K) @ ray
        px, py = float(u[0] / u[2]), float(u[1] / u[2])
    in_frame = px is not None and 0.0 <= px < w and 0.0 <= py < h
    return {'ray': ray, 'angle_deg': angle, 'px': px, 'py': py, 'in_frame': in_frame}


def sky_test_radius_px(focal_px):
    """Radius of the area round the sun checked for open sky, in pixels."""
    return max(3.0, focal_px * math.tan(math.radians(SKY_TEST_DEG)))


def sky_fraction(labels, px, py, radius):
    """Share of the disc of `radius` px around (px, py) that the sun shines
    through (sky or a road user, OPEN_TAGS): 1 = open sky, 0 = hidden behind
    a building, tree or hill."""
    h, w = labels.shape[:2]
    r = max(1, int(round(radius)))
    x0, x1 = max(0, int(px) - r), min(w, int(px) + r + 1)
    y0, y1 = max(0, int(py) - r), min(h, int(py) + r + 1)
    if x0 >= x1 or y0 >= y1:
        return 0.0
    yy, xx = np.mgrid[y0:y1, x0:x1]
    disc = (xx - px) ** 2 + (yy - py) ** 2 <= r * r
    if not disc.any():
        return 0.0
    return float(np.isin(labels[y0:y1, x0:x1][disc], OPEN_TAGS).mean())


def angle_maps(image_size, K, ray, step=4):
    """Per pixel, on a grid `step` times coarser (the layers are smooth, so
    they are scaled up afterwards): the angle to the sun, the direction around
    it, and the offsets from it across and down the image, all in degrees or
    radians. The offsets measure where the sun projects even when it is just
    outside the frame."""
    w, h = image_size
    sw, sh = max(1, w // step), max(1, h // step)
    K = np.asarray(K, dtype=np.float64)
    uu, vv = np.meshgrid((np.arange(sw) + 0.5) * (w / sw), (np.arange(sh) + 0.5) * (h / sh))
    rx = (uu - K[0, 2]) / K[0, 0]
    ry = (vv - K[1, 2]) / K[1, 1]
    cos_a = (rx * ray[0] + ry * ray[1] + ray[2]) / np.sqrt(rx * rx + ry * ry + 1.0)
    angle = np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))
    sx, sy = ray[0] / ray[2], ray[1] / ray[2]          # caller ensures ray[2] > 0
    around = np.arctan2(ry - sy, rx - sx)
    across = np.degrees(np.arctan(rx) - math.atan(sx))
    down = np.degrees(np.arctan(ry) - math.atan(sy))   # + = below the sun
    return angle, around, across, down


def _below_above(down, below, above):
    """A fall-off that reaches `below` degrees under the sun and `above` over it."""
    return np.exp(-(down / np.where(down > 0, below, above)) ** 2)


def sun_layers(image_size, K, ray, severity=1.0, size=1.0, step=2):
    """The glare as light to add, H x W x 3 float32 in linear units (BGR):
    (the sun's own disc, everything the lens and windscreen spread round it).
    They are kept apart so the disc can be cut by what stands in front of it."""
    w, h = image_size
    angle, around, across, down = angle_maps(image_size, K, ray, step)
    z = max(size, 1e-3)
    a, across, down = angle / z, across / z, down / z
    s = float(severity)
    light = np.zeros(a.shape + (3,), np.float32)

    def add(layer, colour):
        light[...] += layer[:, :, None].astype(np.float32) * np.asarray(colour, np.float32)

    core = (CORE_LIGHT * s * np.exp(-(a / CORE_DEG) ** 2))[:, :, None] * np.asarray(CORE_BGR, np.float32)
    add(s * (BLOOM_LIGHT * np.exp(-(a / BLOOM_DEG) ** 2) + HALO_LIGHT / (1.0 + (a / HALO_DEG) ** 2)), BLOOM_BGR)
    spikes = np.zeros_like(a)
    for direction, strength, length in SPIKES:
        d = around - math.radians(direction)
        along, off = a * np.cos(d), a * np.abs(np.sin(d))
        spikes += np.where(along > 0, strength * np.exp(-(off / SPIKE_W_DEG) ** 2 - along / length), 0.0)
    add(SPIKE_LIGHT * s * spikes, SPIKE_BGR)
    add(VEIL_LIGHT * s / (1.0 + (a / VEIL_DEG) ** 2), VEIL_BGR)
    wash = WASH_LIGHT * np.exp(-(across / WASH_W_DEG) ** 2) * _below_above(down, WASH_DOWN_DEG, WASH_UP_DEG)
    column = 0.6 * np.exp(-(across / STREAK_W_DEG) ** 2) + 0.4 * np.exp(-(across / STREAK_SOFT_DEG) ** 2)
    streak = STREAK_LIGHT * column * _below_above(down, STREAK_DOWN_DEG, STREAK_UP_DEG)
    facing = max(0.0, float(ray[2])) ** 2               # 1 = sun dead ahead, 0 = to the side
    add(s * (wash + streak + FRAME_LIGHT * facing), WASH_BGR)
    up = lambda m: cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return up(core), up(light)


# sRGB <-> linear, as lookup tables: fast enough for every frame.
_TO_LINEAR = ((np.arange(256) / 255.0) ** 2.2).astype(np.float32)
# Back to sRGB through a table indexed by sqrt(linear), which keeps the dark
# levels apart, so an untouched pixel comes back exactly.
_LEVELS = 1 << 16
_TO_SRGB = np.clip(np.round((np.linspace(0, 1, _LEVELS) ** (2 / 2.2)) * 255.0), 0, 255).astype(np.uint8)


def _tone(x):
    """The camera's tone curve, in linear units: unchanged below KNEE, then
    rolling off smoothly towards 1 however much light is added."""
    over = np.maximum(x - KNEE, 0.0)
    return np.minimum(x, KNEE) + (1.0 - KNEE) * (1.0 - np.exp(-over / (1.0 - KNEE)))


def sun_glare(bgr, sun, visible, severity, K, focal_px=None, size=1.0, labels=None):
    """`bgr` with sun glare for one camera.

    sun        sun_in_camera()'s dict for this camera
    visible    0..1, how much of the sun is unhidden (sky_fraction, or a ray test
               when the sun is outside the frame)
    severity   0 = off; 1 = the tuned look; 2 = harsher, with a wider blow-out
    size       1 = the tuned look; 2 = every layer twice as wide
    focal_px   unused: sizes are angles, so they fit any camera by themselves
    labels     optional semantic labels for this camera: the sun's disc is then
               drawn only through open sky (OPEN_TAGS), so branches, roofs and
               hills in front of it stay dark against it. The glow round it is
               in the lens and windscreen, so it covers them anyway.
    """
    strength = float(severity) * float(visible)
    out = np.ascontiguousarray(bgr)
    if strength <= 0.0 or sun['angle_deg'] >= 90.0 or sun['ray'][2] <= 1e-3:
        return out
    h, w = out.shape[:2]
    # A partly hidden sun gives proportionally less light; the shape stays.
    core, light = sun_layers((w, h), K, sun['ray'], severity=severity, size=size)
    if labels is not None and labels.shape[:2] == (h, w):
        open_sky = np.isin(labels, OPEN_TAGS).astype(np.float32)
        core *= cv2.GaussianBlur(open_sky, (5, 5), 0)[:, :, None]
    light += core
    light *= np.float32(visible)
    lin = _TO_LINEAR[out]
    facing = math.exp(-(sun['angle_deg'] / (EXPOSURE_DEG * max(size, 1e-3))) ** 2)
    lin *= np.float32(1.0 - min(0.8, EXPOSURE_DROP * strength * facing))
    amount = light.mean(axis=2, keepdims=True)
    grey = lin.mean(axis=2, keepdims=True)
    lin += (grey - lin) * np.clip(DESATURATE * amount, 0.0, 1.0)
    # Roll off only what the glare adds, so pixels it doesn't reach are untouched.
    lin += _tone(lin + light) - _tone(lin)
    return _TO_SRGB[np.clip(np.rint(np.sqrt(np.maximum(lin, 0.0)) * (_LEVELS - 1)), 0, _LEVELS - 1).astype(np.int32)]

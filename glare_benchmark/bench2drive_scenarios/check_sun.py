"""Check where CARLA really puts the sun, so sun glare is drawn on top of it.

sun_glare.py assumes the direction towards the sun has world yaw
    sun_azimuth_angle + SUN_YAW_FROM_AZIMUTH.
This script measures it on a freshly started CARLA 0.9.15 (asynchronous mode,
no leaderboard running):
it sets a clear sky and a low sun at two azimuths, turns a camera all the way
round, finds the sun as the brightest spot, and prints the measured offset.

    python check_sun.py                 # CARLA on localhost:2000
    python check_sun.py --port 30000

If the two measured offsets agree with SUN_YAW_FROM_AZIMUTH (within a few
degrees), sun glare is drawn in the right place. If they agree with each other
but not with it, set SUN_YAW_FROM_AZIMUTH in sun_glare.py to what this prints.
If they differ from each other by much more than that, the azimuth turns the
other way; say so and the formula needs a sign change, not a new constant.
"""
import argparse
import math
import os
import queue
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))

import carla                                         # noqa: E402
from sun_glare import SUN_YAW_FROM_AZIMUTH           # noqa: E402

ALTITUDE = 15.0
FOV = 90.0
W, H = 800, 450


def capture(world, camera_q):
    """The next image the camera delivers, as an H x W x 3 RGB-ish array."""
    world.wait_for_tick()
    while not camera_q.empty():
        camera_q.get_nowait()
    image = camera_q.get(timeout=10.0)
    return np.frombuffer(image.raw_data, dtype=np.uint8).reshape((H, W, 4))[:, :, :3]


def measure(world, camera, camera_q, azimuth):
    """World yaw of the sun for one azimuth, from where it shows up in the camera."""
    weather = world.get_weather()
    weather.cloudiness, weather.precipitation, weather.fog_density = 0.0, 0.0, 0.0
    weather.sun_altitude_angle, weather.sun_azimuth_angle = ALTITUDE, azimuth
    world.set_weather(weather)
    base = camera.get_transform()
    focal = W / (2.0 * math.tan(math.radians(FOV) / 2.0))
    best = None
    for cam_yaw in range(0, 360, 45):
        camera.set_transform(carla.Transform(base.location,
                                             carla.Rotation(pitch=ALTITUDE, yaw=cam_yaw)))
        for _ in range(3):                       # let auto-exposure settle
            img = capture(world, camera_q)
        lum = img.astype(np.float32).mean(axis=2)
        top = lum >= np.percentile(lum, 99.95)
        score = float(lum[top].mean())
        ys, xs = np.nonzero(top)
        if best is None or score > best[0]:
            best = (score, cam_yaw, float(xs.mean()))
    _, cam_yaw, cx = best
    return (cam_yaw + math.degrees(math.atan((cx - W / 2.0) / focal))) % 360.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--host', default='localhost')
    ap.add_argument('--port', type=int, default=2000)
    args = ap.parse_args()

    client = carla.Client(args.host, args.port)
    client.set_timeout(20.0)
    world = client.get_world()
    original = world.get_weather()
    spot = world.get_map().get_spawn_points()[0]
    bp = world.get_blueprint_library().find('sensor.camera.rgb')
    bp.set_attribute('image_size_x', str(W))
    bp.set_attribute('image_size_y', str(H))
    bp.set_attribute('fov', str(FOV))
    camera = world.spawn_actor(bp, carla.Transform(spot.location + carla.Location(z=30.0)))
    camera_q = queue.Queue()
    camera.listen(camera_q.put)
    try:
        for azimuth in (0.0, 90.0):
            yaw = measure(world, camera, camera_q, azimuth)
            offset = (yaw - azimuth) % 360.0
            print('azimuth %5.1f -> sun at world yaw %5.1f -> offset %5.1f  (sun_glare.py uses %.1f)'
                  % (azimuth, yaw, offset, SUN_YAW_FROM_AZIMUTH))
    finally:
        camera.stop()
        camera.destroy()
        world.set_weather(original)


if __name__ == '__main__':
    main()

"""Look at the drafts' places before running them: is the sun in view, or are there street lights?

A run in the sun takes about 40 minutes, and buildings or trees hid the sun at 3 of the first
8 junctions. This starts a CARLA of its own, stands a camera where the ego will be in the last
seconds before each hazard (the drafts' `looks`, from make_topic_routes.py), puts the sun where
the run will, and measures how much of it is in open sky. At places run at night with the street
lights on or dimmed it counts them: with none it would be pitch dark. It takes seconds per place.

    python scout.py --family t04,t09 --gpu 1                 # a table and pictures
    python scout.py --family t04,side_road --gpu 1 --keep 4   # and leave the best 4 places a town

Ask make_topic_routes.py for more places than you need (--count 8), then --keep the best.
--keep leaves up to that many places in the sun and as many at night, and removes the other
drafts, so do it before batch.py run. Pictures (without glare | with it, from far to near) go to
custom_scenarios/routes/<topic>/scout/.

It needs the same environment as run.py: the glare env and CARLA_ROOT.
"""
import argparse
import json
import math
import os
import queue
import signal
import subprocess
import sys
import time

import run as runner

ROUTES = runner.CUSTOM_ROUTES
CAMERA_X, CAMERA_Z = 0.8, 1.6               # the front camera on the ego
WIDTH, HEIGHT, FOV = 800, 450, 70.0
CLEAR = 0.5                                 # mean share of the sun in view for a place to count as clear
LAMPS_M = 130.0                             # street lights this near count (glare_popout.py's DARK_RADIUS_M)
MIN_LAMPS = 4
SIDE_YAW = 55.0                             # the side front cameras' yaw, for a sun beyond the front one's view


def start_carla(root, gpu, port):
    """A CARLA server of our own, in its own process group so that only it is stopped."""
    cmd = [os.path.join(root, 'CarlaUE4.sh'), '-RenderOffScreen', '-nosound', '-carla-rpc-port=%d' % port,
           '-graphicsadapter=%d' % gpu]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


def connect(carla, port, server, limit_s=180):
    began = time.time()
    while time.time() - began < limit_s:
        if server.poll() is not None:
            sys.exit('CARLA stopped while starting (exit %s). Is the GPU free?' % server.returncode)
        try:
            client = carla.Client('localhost', port)
            client.set_timeout(10.0)
            client.get_server_version()
            client.set_timeout(300.0)
            return client
        except RuntimeError:
            time.sleep(3)
    sys.exit('CARLA did not answer on port %d within %d s' % (port, limit_s))


class Scout:
    """One town: a stand-in ego (large maps load around it) and an RGB and a semantic camera."""

    def __init__(self, carla, client, town):
        self.carla = carla
        self.world = client.load_world(town)
        settings = self.world.get_settings()
        settings.synchronous_mode, settings.fixed_delta_seconds = True, 0.1
        self.world.apply_settings(settings)
        self.map = self.world.get_map()
        library = self.world.get_blueprint_library()
        self.hero, self.hero_bp = None, library.find('vehicle.lincoln.mkz_2017')
        self.hero_bp.set_attribute('role_name', 'hero')
        self.cameras = {}
        for kind in ('rgb', 'semantic_segmentation'):
            bp = library.find('sensor.camera.' + kind)
            for name, value in (('image_size_x', WIDTH), ('image_size_y', HEIGHT), ('fov', FOV)):
                bp.set_attribute(name, str(value))
            self.cameras[kind] = [bp, None, queue.Queue()]

    def sky(self, heading, offset, wet):
        from sun_glare import azimuth_for_yaw
        values = {k: float(v) for k, v in runner.SUN_WEATHER.items()}
        if wet:
            values.update(wetness=80.0, precipitation_deposits=50.0)
        self.world.set_weather(self.carla.WeatherParameters(
            sun_altitude_angle=runner.SUN_ALTITUDE_DEFAULT, sun_azimuth_angle=azimuth_for_yaw(heading + offset), **values))

    def look(self, place, camera_yaw, settle):
        """(rgb image, labels, camera matrix) from the ego's camera at [x, y, z, yaw]."""
        x, y, z, yaw = place
        at = self.carla.Location(x=x, y=y, z=z)
        ground = self.map.get_waypoint(at).transform.location.z
        ego = self.carla.Transform(self.carla.Location(x=x, y=y, z=ground + 0.3), self.carla.Rotation(yaw=yaw))
        if self.hero is None:
            self.hero = self.world.spawn_actor(self.hero_bp, ego)
            self.hero.set_simulate_physics(False)
        self.hero.set_transform(ego)
        a = math.radians(yaw)
        eye = self.carla.Transform(self.carla.Location(x=x + math.cos(a) * CAMERA_X, y=y + math.sin(a) * CAMERA_X,
                                                       z=ground + CAMERA_Z), self.carla.Rotation(yaw=yaw + camera_yaw))
        for camera in self.cameras.values():
            if camera[1] is None:
                camera[1] = self.world.spawn_actor(camera[0], eye)
                camera[1].listen(camera[2].put)
            camera[1].set_transform(eye)
        for _ in range(settle):
            frame = self.world.tick()
        images = []
        for camera in self.cameras.values():
            while True:
                image = camera[2].get(timeout=60.0)
                if image.frame >= frame:
                    break
            images.append(image)
        return images[0], images[1], eye.get_matrix()

    def lamps(self, place):
        """How many street lights there are around [x, y, z, yaw]."""
        self.look(place, 0.0, 60)                       # time for the place to load
        here = self.carla.Location(x=place[0], y=place[1], z=place[2])
        lights = self.world.get_lightmanager().get_all_lights(self.carla.LightGroup.Street)
        return sum(light.location.distance(here) < LAMPS_M for light in lights)

    def close(self):
        for camera in self.cameras.values():
            if camera[1] is not None:
                camera[1].stop()
                camera[1].destroy()
        if self.hero is not None:
            self.hero.destroy()


def check(scout, draft, picture):
    """How much of the sun is in view at each of the draft's looks; saves the pictures."""
    import cv2
    import numpy as np
    from glare_injector import decode_labels
    from sun_glare import sky_fraction, sky_test_radius_px, sun_direction, azimuth_for_yaw, sun_glare, sun_in_camera
    scout.sky(draft['heading'], draft['sun_offset'], draft['condition'].endswith('wet'))
    focal = WIDTH / (2.0 * math.tan(math.radians(FOV) / 2.0))
    K = np.array([[focal, 0.0, WIDTH / 2.0], [0.0, focal, HEIGHT / 2.0], [0.0, 0.0, 1.0]])
    toward = draft['heading'] + draft['sun_offset']
    direction = sun_direction(runner.SUN_ALTITUDE_DEFAULT, azimuth_for_yaw(toward))
    seen, rows = [], []
    for i, place in enumerate(reversed(draft['looks'])):            # from far to near
        off = (toward - place[3] + 180.0) % 360.0 - 180.0
        camera_yaw = 0.0 if abs(off) < FOV / 2.0 - 4.0 else math.copysign(SIDE_YAW, off)
        rgb, seg, matrix = scout.look(place, camera_yaw, 60 if i == 0 else 8)      # time for the place to load
        bgr = np.frombuffer(rgb.raw_data, dtype=np.uint8).reshape((HEIGHT, WIDTH, 4))[:, :, :3].copy()
        labels = decode_labels(seg)
        sun = sun_in_camera(matrix, K, (WIDTH, HEIGHT), direction)
        share = sky_fraction(labels, sun['px'], sun['py'], sky_test_radius_px(focal)) if sun['in_frame'] else 0.0
        seen.append(share)
        glared = sun_glare(bgr, sun, share, 1.0, K, focal, labels=labels)
        row = cv2.hconcat([bgr, glared])
        cv2.putText(row, '%s  sun in view %d%%' % (draft['id'], round(100 * share)), (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 255), 2, cv2.LINE_AA)
        rows.append(row)
    os.makedirs(os.path.dirname(picture), exist_ok=True)
    cv2.imwrite(picture, cv2.resize(cv2.vconcat(rows[::2]), None, fx=0.7, fy=0.7))
    return seen


def choose(places, keep):
    """The ids of the drafts to drop: of each topic and town, every place in the sun but the `keep`
    clearest, and every place at night but the first `keep` that have the street lights they need."""
    drop, groups = [], {}
    for (family, town, _), drafts in sorted(places.items()):
        groups.setdefault((family, town, drafts[0]['light']), []).append(drafts)
    for (_, _, light), group in groups.items():
        if light == 'sun':
            group.sort(key=lambda drafts: -drafts[0].get('sun_in_view', 0.0))
        fit = [drafts for drafts in group if fits(drafts[0])][:keep]
        drop += [d['id'] for drafts in group if drafts not in fit for d in drafts]
    return drop


def fits(draft):
    if draft['light'] == 'sun':
        return draft.get('sun_in_view', 0.0) >= CLEAR
    return not needs_lamps(draft) or draft.get('street_lamps', 0) >= MIN_LAMPS


def needs_lamps(draft):
    return draft['light'] != 'sun' and draft['condition'] != 'dark'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--family', required=True, help='families, comma-separated: topics of make_topic_routes.py (t04,t09) and side_road')
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--port', type=int, default=36000)
    ap.add_argument('--keep', type=int, help='leave this many places per topic and town in the sun, the clearest, and as many at night')
    ap.add_argument('--carla', help='CARLA 0.9.15 folder (default $CARLA_ROOT)')
    args = ap.parse_args()
    root = runner.carla_dir(args)
    families = [f.strip().lower() for f in args.family.split(',') if f.strip()]
    path = os.path.join(ROUTES, 'index.json')
    with open(path, encoding='utf-8') as fh:
        index = json.load(fh)
    places = {}                                     # the drafts of each place
    for d in index['scenarios']:
        if d['family'] in families and d.get('looks'):
            places.setdefault((d['family'], d['town'], d['id'][-2:]), []).append(d)
    if not places:
        sys.exit('No drafts of %s with places to look at: write them with custom_scenarios/make_topic_routes.py '
                 'or make_side_road_routes.py' % args.family)
    look_at = {key: drafts for key, drafts in places.items() if drafts[0]['light'] == 'sun' or needs_lamps(drafts[0])}
    print('%d place(s), %d of them in the sun' % (len(places), sum(d[0]['light'] == 'sun' for d in places.values())))

    if look_at:
        sys.path[:0] = [os.path.join(root, 'PythonAPI', 'carla'), runner.REPO]
        import carla
        server = start_carla(root, args.gpu, args.port)
        try:
            client = connect(carla, args.port, server)
            for town in sorted({key[1] for key in look_at}):
                scout = Scout(carla, client, town)
                try:
                    for key in sorted(k for k in look_at if k[1] == town):
                        draft = look_at[key][0]
                        if needs_lamps(draft):
                            n = scout.lamps(draft['looks'][0])
                            for d in look_at[key]:
                                d['street_lamps'] = n
                            print('%-4s %-8s place %s  %d street lights  %s' % (
                                key[0].upper(), town, key[2], n, 'lit' if n >= MIN_LAMPS else 'NONE HERE' if not n else 'TOO FEW'),
                                flush=True)
                            continue
                        picture = os.path.join(ROUTES, key[0], 'scout', '%s_%s.jpg' % (draft['id'], town))
                        seen = check(scout, draft, picture)
                        share = round(sum(seen) / len(seen), 2)
                        for d in look_at[key]:
                            d['sun_in_view'] = share
                        print('%-4s %-8s place %s  sun in view %3d%%  (%s, far to near)  %s' % (
                            key[0].upper(), town, key[2], round(100 * share), ' '.join('%d' % round(100 * s) for s in seen),
                            'clear' if share >= CLEAR else 'BLOCKED'), flush=True)
                finally:
                    scout.close()
        finally:
            os.killpg(os.getpgid(server.pid), signal.SIGKILL)
            server.wait()

    if args.keep:
        drop = set(choose(places, args.keep))
        for d in index['scenarios']:
            if d['id'] in drop and os.path.exists(os.path.join(ROUTES, d['file'])):
                os.remove(os.path.join(ROUTES, d['file']))
        index['scenarios'] = [d for d in index['scenarios'] if d['id'] not in drop]
        print('Kept %d drafts, dropped %d' % (sum(d['family'] in families for d in index['scenarios']), len(drop)))
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(index, fh, indent=1)
    print('Pictures: %s' % ', '.join(os.path.join(ROUTES, f, 'scout') for f in families))


if __name__ == '__main__':
    main()

"""Write draft routes for topic T01: a crosswalk during a left turn (GlareTurnCrosswalk).

Run on the Ubuntu machine, from the conda env with the CARLA 0.9.15 Python API:

    python make_turn_routes.py                          # default towns, 3 junctions each
    python make_turn_routes.py --towns Town03,Town10HD --count 5
    python make_turn_routes.py --duration 15,60     # route lengths spread over 15-60 s

No CARLA server is needed: each town's OpenDRIVE file is read from
$CARLA_ROOT, as make_routes.py does. A spot is a left turn at a junction:
    - the ego comes from the leftmost lane of its road, with a clear run-up;
    - the road it turns into is two-way, one lane each way, with a crosswalk
      at its mouth (map.get_crosswalks());
    - one turn per junction, junctions at least MIN_SPACING_M apart.
Each spot gets one route per variant (VARIANTS), at the same place. Routes go
to routes/turn_crosswalk/<id>_<variant>_<town>.xml and into routes/index.json
(beside make_routes.py's), so run.py runs them:

    python run.py run turn_crosswalk --glare 1 --glare-size 2 --headlights scene

They are drafts: regenerating them can change them. Watch them, then keep the
ones you like with ../catalogue/catalogue.py, which saves them for good.

Route length works as in make_routes.py: each junction gets an estimated
duration spread over --duration (15-45 s by default), reached by extending the
approach back along the road; the hazard part stays the same.

The index records sun_offset, the angle from the approach road's heading (the
route's heading attribute) to the road the ego turns into, so a day run's sun
(run.py --sun) sits right behind the crosswalk as the ego comes out of the turn.
"""
import argparse
import math
import os
import shutil
import xml.etree.ElementTree as ET

from make_routes import (DURATION_S, NIGHT, ROUTES, approach_for, carla_api, durations, estimate_s,
                         extend_back, load_map, oncoming_if_two_way, position, save_index, spread)

FAMILY = 'turn_crosswalk'
TOPIC = 'T01'

CROSSWALK = {'crossing_s': 4.0, 'side': 'far', 'walker': 'walker.pedestrian.0001', 'speed': 1.6,
             'release_dist': 18, 'glare_car': 'on', 'car_gap': 2, 'beams': 'low'}
# Variant name: (first route id, parameters). Draft ids only; saved ones get catalogue ids.
VARIANTS = {
    # Street lights off: the pedestrian is lit only by headlights, the hard case.
    'TurnCrosswalkDark': (99000, dict(CROSSWALK, street_lights='off')),
    # Bench2Drive's street lights on: the easier case.
    'TurnCrosswalkLit': (99500, dict(CROSSWALK, street_lights='on')),
}
BEFORE_M = 70.0          # route start to the junction
TRIGGER_M = 40.0         # trigger point to the junction
AFTER_M = 50.0           # junction to the route end
LEFT_TURN_DEG = (-120.0, -60.0)   # yaw change of a left turn (CARLA's yaw grows clockwise)
MIN_SPACING_M = 150.0


def turn_of(a, b):
    return (b - a + 180.0) % 360.0 - 180.0


def leave_junction(wp, forward, step=1.0):
    """The first waypoint out of wp's junction, going forward or back; None if it forks."""
    for _ in range(60):
        if not wp.is_junction:
            return wp
        found = wp.next(step) if forward else wp.previous(step)
        if len(found) != 1:
            return None
        wp = found[0]
    return None


def clear_road(wp, length, forward, step=2.0):
    """The waypoint `length` m along wp's lane if no junction or fork comes first; else None."""
    travelled = 0.0
    while travelled < length:
        found = wp.next(step) if forward else wp.previous(step)
        if len(found) != 1 or found[0].is_junction:
            return None
        wp = found[0]
        travelled += step
    return wp


def leftmost(carla, wp):
    left = wp.get_left_lane()
    return left is None or left.lane_type != carla.LaneType.Driving or left.lane_id * wp.lane_id < 0


def crosswalk_s(town_map, exit_wp):
    """How far along exit_wp's lane the nearest crosswalk's centre is, or None if none is at its mouth."""
    t = exit_wp.transform
    f, r = t.get_forward_vector(), t.get_right_vector()
    near = []
    for p in town_map.get_crosswalks():
        dx, dy = p.x - t.location.x, p.y - t.location.y
        s, lateral = dx * f.x + dy * f.y, dx * r.x + dy * r.y
        if -6.0 <= s <= 12.0 and abs(lateral) <= 10.0:
            near.append(s)
    return sum(near) / len(near) if len(near) >= 2 else None


def signalised(town_map, wp):
    """True if a traffic light stands on wp's road (None if the map can't say)."""
    try:
        lights = town_map.get_all_landmarks_of_type('1000001')
    except Exception:
        return None
    return any(lm.road_id == wp.road_id for lm in lights)


def find_spots(carla, town_map, count):
    candidates, seen = [], set()
    for wp in town_map.generate_waypoints(4.0):
        if not wp.is_junction:
            continue
        junction = wp.get_junction()
        if junction.id in seen:
            continue
        seen.add(junction.id)
        for start, end in junction.get_waypoints(carla.LaneType.Driving):
            turn = turn_of(start.transform.rotation.yaw, end.transform.rotation.yaw)
            if not LEFT_TURN_DEG[0] <= turn <= LEFT_TURN_DEG[1]:
                continue
            entry, exit_wp = leave_junction(start, False), leave_junction(end, True)
            if entry is None or exit_wp is None or not leftmost(carla, entry):
                continue
            if oncoming_if_two_way(carla, exit_wp) is None:
                continue                       # the road turned into is not one lane each way
            first, last = clear_road(entry, BEFORE_M, False), clear_road(exit_wp, AFTER_M, True)
            cross = crosswalk_s(town_map, exit_wp)
            if first is None or last is None or cross is None:
                continue
            loc = exit_wp.transform.location
            candidates.append((junction.id, round(loc.x), round(loc.y),
                               dict(junction=junction.id, start=first, entry=entry, exit=exit_wp, end=last,
                                    trigger=entry.previous(TRIGGER_M)[0], crossing_s=round(cross, 1),
                                    turn=turn, signalised=signalised(town_map, entry))))
    candidates.sort(key=lambda c: c[:3])

    spots, used = [], set()
    for jid, _, _, spot in candidates:
        loc = spot['exit'].transform.location
        if jid in used or any(loc.distance(s['exit'].transform.location) < MIN_SPACING_M for s in spots):
            continue
        spots.append(spot)
        used.add(jid)
        if len(spots) == count:
            break
    return spots


def route_xml(route_id, town, params, spot, first, start_yaw):
    """The route file, starting at `first` (spot['start'] or further back). Its heading
    attribute is the approach road's, which run.py --sun places the sun by."""
    routes = ET.Element('routes')
    route = ET.SubElement(routes, 'route', {'id': str(route_id), 'town': town, 'heading': '%.1f' % start_yaw})
    waypoints = ET.SubElement(route, 'waypoints')
    if first is not spot['start']:
        position(waypoints, 'position', first)
    for key in ('start', 'entry', 'exit', 'end'):
        position(waypoints, 'position', spot[key])
    scenarios = ET.SubElement(route, 'scenarios')
    node = ET.SubElement(scenarios, 'scenario', {'name': 'GlareTurnCrosswalk_1', 'type': 'GlareTurnCrosswalk'})
    position(node, 'trigger_point', spot['trigger'], yaw=True)
    position(node, 'exit_point', spot['exit'])
    for name, value in dict(params, crossing_s=spot['crossing_s']).items():
        ET.SubElement(node, name, {'value': str(value)})
    weathers = ET.SubElement(route, 'weathers')
    for percent in ('0', '100'):
        ET.SubElement(weathers, 'weather', dict(NIGHT, route_percentage=percent))
    if hasattr(ET, 'indent'):
        ET.indent(routes)
    return ET.ElementTree(routes)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--carla', help='CARLA 0.9.15 folder (default $CARLA_ROOT)')
    ap.add_argument('--towns', default='Town01,Town02,Town03,Town05,Town10HD',
                    help='comma-separated towns (default %(default)s)')
    ap.add_argument('--count', type=int, default=3, help='junctions per town (default 3)')
    ap.add_argument('--duration', default='%g,%g' % DURATION_S,
                    help='MIN,MAX estimated route duration in seconds, spread over the junctions '
                         '(default %(default)s)')
    args = ap.parse_args()
    low, high = durations(args.duration)
    carla, carla_root = carla_api(args.carla)

    out = os.path.join(ROUTES, FAMILY)
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)

    saved, k = [], 0
    for town in [t.strip() for t in args.towns.split(',') if t.strip()]:
        town_map = load_map(carla, carla_root, town)
        if town_map is None:
            print('%-9s skipped: no OpenDRIVE file under %s (Town12/13 need AdditionalMaps)' % (town, carla_root))
            continue
        spots = find_spots(carla, town_map, args.count)
        print('%-9s %d junction(s)' % (town, len(spots)))
        for spot in spots:
            k += 1
            start_yaw = math.degrees(math.atan2(
                spot['entry'].transform.location.y - spot['start'].transform.location.y,
                spot['entry'].transform.location.x - spot['start'].transform.location.x))
            sun_offset = round(turn_of(start_yaw, spot['exit'].transform.rotation.yaw), 1)
            loc = spot['exit'].transform.location
            # Trigger to the route end: the run to the junction, through it, and on.
            after = TRIGGER_M + spot['entry'].transform.location.distance(loc) + AFTER_M
            base = BEFORE_M - TRIGGER_M
            shortest = estimate_s(base + after)
            target = spread(k, max(low, shortest), max(high, shortest))
            first, walked = extend_back(spot['start'], max(0.0, approach_for(target, after) - base))
            approach = base + walked
            duration = estimate_s(approach + after)
            for variant, (first_id, params) in VARIANTS.items():
                route_id = first_id + k
                name = '%d_%s_%s' % (route_id, variant, town)
                path = os.path.join(out, name + '.xml')
                route_xml(route_id, town, params, spot, first if walked else spot['start'], start_yaw).write(
                    path, encoding='utf-8', xml_declaration=True)
                saved.append({'id': str(route_id), 'name': name, 'family': FAMILY, 'topic': TOPIC,
                              'scenario': 'GlareTurnCrosswalk', 'variant': variant, 'town': town,
                              'file': os.path.relpath(path, ROUTES), 'meet': [round(loc.x, 1), round(loc.y, 1)],
                              'junction': spot['junction'], 'signalised': spot['signalised'],
                              'sun_offset': sun_offset, 'approach_m': round(approach, 1),
                              'est_duration_s': round(duration, 1)})
                print('   %s  junction %d, turn %.0f deg, crosswalk %.1f m in, approach %.0f m, ~%.0f s%s'
                      % (name, spot['junction'], spot['turn'], spot['crossing_s'], approach, duration,
                         {True: ', traffic lights', False: ', no lights', None: ''}[spot['signalised']]))

    save_index(FAMILY, saved)
    if not saved:
        raise SystemExit('No left turn onto a crosswalk found; try other --towns.')
    print('Saved %d routes to %s' % (len(saved), out))


if __name__ == '__main__':
    main()

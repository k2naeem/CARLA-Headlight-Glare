"""Write draft routes for topic T13: a car pulls out of a side road (GlareSideRoadPullOut).

Run on the Ubuntu machine, from the conda env with the CARLA 0.9.15 Python API:

    python make_side_road_routes.py --towns Town12,Town13 --count 1      # a smoke test
    python make_side_road_routes.py --towns Town12,Town13 --count 9      # a batch
    python make_side_road_routes.py --explain      # why junctions were turned down

No CARLA server is needed: each town's OpenDRIVE file is read from
$CARLA_ROOT, as make_routes.py does. A spot is a junction where:
    - the ego goes straight on, in the inner lane of a two-way road;
    - a road comes in from its left, with a lane that turns left into the ego's lane;
    - the ego has no traffic light, stop or give-way sign;
    - the road is straight and has no other junction for --distance metres before it.
Each spot gets the hazard and one control, in turn (--all-controls for both). All of a
spot's routes share one sun position, road, car and speed, so none of those gives the
hazard away. They are for a low sun, which sits a few degrees to the side the car comes
from, or straight ahead (SUN_LEFT), on a dry or a wet road; batch.py places it.

Routes go to routes/side_road/<id>_<variant>_<town>.xml and into routes/index.json, for

    python batch.py run ~/glare_runs/t13_smoke --family side_road

An id is the variant (71 hazard, 72 the car stays, 73 no car), the road (0 dry, 2 wet)
and the spot. To run one by hand, use the sun_offset index.json gives it:

    python run.py run 71001 --glare 0 --sun 1 --sun-offset -3 --headlights scene
 They are drafts: running this again wipes them.
Keep the ones you like with ../catalogue/catalogue.py.
"""
import argparse
import collections
import math
import os
import shutil
import xml.etree.ElementTree as ET

from make_routes import (AFTER_M, CONDITIONS, DURATION_S, LEAD_IN_M, NIGHT, ROUTES, approach_for, carla_api,
                         durations, estimate_s, extend_back, extend_forward, heading, load_map,
                         oncoming_if_two_way, position, save_index, spread, used_places, walk)
from junction_roads import LEFT_TURN_DEG, has_signal, leave_junction, turn_of
from tracks import along

FAMILY = 'side_road'
TOPIC = 'T13'
SCENARIO = 'GlareSideRoadPullOut'

PULL_OUT = {'hazard': 'pull_out', 'hazard_lights': 'on', 'drive_off': 6, 'arrive_before': 1.5, 'hesitate': 1.5,
            'glare_car': 'off', 'edge_gap': 1}
# Variant name: (first route id, parameters).
VARIANTS = {
    'SideRoad': (71000, PULL_OUT),
    'SideRoadStays': (72000, dict(PULL_OUT, hazard='stay')),
    'SideRoadNobody': (73000, dict(PULL_OUT, hazard='none')),
}
CONTROLS = ('SideRoadStays', 'SideRoadNobody')
# By spot, in turn. Each cycle has its own length, so they combine differently.
MIX = ('dry', 'dry', 'wet', 'dry')
# Degrees the sun is left of the road ahead: over the car, which the ego sees 11 to 15 degrees to
# its left all the while it pulls out. Nearer the road (3, 0 and 6 before) left it in view.
SUN_LEFT = (14, 11, 13)
CARS = (('vehicle.audi.tt', '60,60,65'), ('vehicle.lincoln.mkz_2017', '150,150,155'),
        ('vehicle.nissan.micra', '25,30,45'), ('vehicle.mercedes.coupe', '120,20,20'))
SPEEDS = (4.0, 3.5, 4.5)              # m/s while turning
DISTANCE_M = 70.0                     # trigger point to the junction
STRAIGHT_DEG = 8.0                    # how far the ego's way through may bend
MAX_BEND_DEG = 10.0                   # and its road before the junction
MAX_MEDIAN_M = 4.0                    # wider, and the car has too far to cross
SIDE_ROAD_M = 12.0                    # side road needed for the waiting car
MIN_SPACING_M = 250.0


def side_lanes(junction_lanes, entry, exit_wp):
    """Where the side roads' lanes that turn left into exit_wp's lane enter the junction."""
    found = []
    ego_yaw = entry.transform.rotation.yaw
    for start, end in junction_lanes:
        if not LEFT_TURN_DEG[0] <= turn_of(start.transform.rotation.yaw, end.transform.rotation.yaw) <= LEFT_TURN_DEG[1]:
            continue
        out, side = leave_junction(end, True), leave_junction(start, False)
        if out is None or side is None or (out.road_id, out.lane_id) != (exit_wp.road_id, exit_wp.lane_id):
            continue
        # Heading to the ego's right, so coming from its left.
        if 60.0 <= turn_of(ego_yaw, side.transform.rotation.yaw) <= 120.0:
            back = side.previous(SIDE_ROAD_M)
            if back and not back[0].is_junction:
                found.append(side)
    return found


def find_spots(carla, town_map, count, distance, lanes, taken, why):
    candidates, seen = [], set()
    for wp in town_map.generate_waypoints(4.0):
        if not wp.is_junction or wp.junction_id in seen:
            continue
        seen.add(wp.junction_id)
        why['junctions checked'] += 1
        junction_lanes = wp.get_junction().get_waypoints(carla.LaneType.Driving)
        for start, end in junction_lanes:
            if abs(turn_of(start.transform.rotation.yaw, end.transform.rotation.yaw)) > STRAIGHT_DEG:
                continue
            why['ways straight on'] += 1
            entry, exit_wp = leave_junction(start, False), leave_junction(end, True)
            if entry is None or exit_wp is None:
                why['the lane forks at the junction'] += 1
                continue
            road = oncoming_if_two_way(carla, entry, lanes)
            if road is None:
                why['not %s lane(s) each way, or not the inner lane' % '/'.join(map(str, lanes))] += 1
                continue
            _, _, n, median, barrier = road
            if barrier or median > MAX_MEDIAN_M:
                why['a barrier or a wide median'] += 1
                continue
            sides = side_lanes(junction_lanes, entry, exit_wp)
            if not sides:
                why['no road from the left that turns into the lane'] += 1
                continue
            trigger = walk(carla, entry, distance, False, max_turn=MAX_BEND_DEG, lanes=n)
            if trigger is None:
                why['bends, or another junction, within %.0f m before' % distance] += 1
                continue
            through = start.transform.location.distance(end.transform.location)
            if has_signal(trigger, distance + through + 5.0):
                why['a traffic light, stop or give-way sign'] += 1
                continue
            first, back = extend_back(trigger, LEAD_IN_M)
            last, on = extend_forward(exit_wp, AFTER_M)
            if back < LEAD_IN_M - 0.5 or on < AFTER_M - 0.5:
                why['the road begins or ends too close'] += 1
                continue
            loc = entry.transform.location
            candidates.append((round(loc.x), round(loc.y), wp.junction_id,
                               dict(junction=wp.junction_id, start=first, trigger=trigger, entry=entry,
                                    exit=exit_wp, end=last, side=sides[0], lanes=n, median=round(median, 1))))
    candidates.sort(key=lambda c: c[:3])

    # As in make_routes.py: each next spot is the one farthest from all picked so far.
    pool, spots = [c[-1] for c in candidates], []
    places = list(taken)
    while pool and len(spots) < count:
        def room(c):
            loc = c['entry'].transform.location
            return min([math.hypot(loc.x - x, loc.y - y) for x, y in places], default=float('inf'))
        best = max(pool, key=room)
        if room(best) < MIN_SPACING_M:
            break
        spots.append(best)
        pool.remove(best)
        loc = best['entry'].transform.location
        places.append((loc.x, loc.y))
    why['fits, but not picked (--count reached, or too close to a spot)'] += len(pool)
    return spots


def looks(entry):
    """[x, y, z, yaw] of the ego as the car pulls out, from near to far, for scout.py."""
    found = []
    for d in (7, 11, 15, 19, 23, 27):
        t = along(entry, -float(d)).transform
        found.append([round(v, 1) for v in (t.location.x, t.location.y, t.location.z, t.rotation.yaw)])
    return found


def route_xml(route_id, town, params, spot, first, weather):
    """The route file. Its heading attribute is the ego's road's, which run.py --sun places the sun by."""
    routes = ET.Element('routes')
    route = ET.SubElement(routes, 'route', {'id': str(route_id), 'town': town,
                                            'heading': '%.1f' % heading(spot['trigger'], spot['entry'])})
    waypoints = ET.SubElement(route, 'waypoints')
    if first is not spot['start']:
        position(waypoints, 'position', first)
    for key in ('start', 'trigger', 'entry', 'exit', 'end'):
        position(waypoints, 'position', spot[key])
    scenarios = ET.SubElement(route, 'scenarios')
    node = ET.SubElement(scenarios, 'scenario', {'name': SCENARIO + '_1', 'type': SCENARIO})
    position(node, 'trigger_point', spot['trigger'], yaw=True)
    for key in ('entry', 'exit', 'side'):
        position(node, key + '_point', spot[key])
    for name, value in params.items():
        ET.SubElement(node, name, {'value': str(value)})
    weathers = ET.SubElement(route, 'weathers')
    for percent in ('0', '100'):
        ET.SubElement(weathers, 'weather', dict(weather, route_percentage=percent))
    if hasattr(ET, 'indent'):
        ET.indent(routes)
    return ET.ElementTree(routes)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--carla', help='CARLA 0.9.15 folder (default $CARLA_ROOT)')
    ap.add_argument('--towns', default='Town12,Town13', help='comma-separated towns (default %(default)s)')
    ap.add_argument('--count', type=int, default=3, help='junctions per town (default 3)')
    ap.add_argument('--lanes', default='1,2', help='lanes each way the ego\'s road may have (default 1,2)')
    ap.add_argument('--distance', type=float, default=DISTANCE_M,
                    help='metres of straight road before the junction, where the scenario starts (default '
                         '%(default)g; at least 50, or the car sets off late)')
    ap.add_argument('--all-controls', action='store_true', help='both controls at every spot')
    ap.add_argument('--new-places', action='store_true',
                    help='skip places within %.0f m of a %s one in the catalogue or the current drafts'
                         % (MIN_SPACING_M, TOPIC))
    ap.add_argument('--explain', action='store_true', help='print, per town, why junctions were turned down')
    ap.add_argument('--duration', default='%g,%g' % DURATION_S,
                    help='MIN,MAX estimated route duration in seconds (default %(default)s)')
    args = ap.parse_args()
    low, high = durations(args.duration)
    try:
        lanes = tuple(sorted({int(v) for v in args.lanes.split(',')}))
    except ValueError:
        ap.error('--lanes takes numbers like 1 or 1,2')
    if args.distance < 50:
        ap.error('--distance must be at least 50')
    carla, carla_root = carla_api(args.carla)

    taken = used_places(FAMILY, TOPIC) if args.new_places else {}      # before the drafts are wiped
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
        why = collections.Counter()
        spots = find_spots(carla, town_map, args.count, args.distance, lanes, taken.get(town, ()), why)
        print('%-9s %d junction(s)' % (town, len(spots)))
        if args.explain:
            for reason, n in why.most_common():
                print('            %6d  %s' % (n, reason))
        for spot in spots:
            k += 1
            if k >= 100:
                raise SystemExit('Up to 99 spots in all; use a smaller --count')
            condition = MIX[(k - 1) % len(MIX)]
            offset, changes, sky = CONDITIONS.get(condition, (0, {}, {}))
            model, color = CARS[(k - 1) % len(CARS)]
            loc = spot['entry'].transform.location
            # Trigger to the route end: the run to the junction, through it, and on.
            after = args.distance + loc.distance(spot['exit'].transform.location) + AFTER_M
            shortest = estimate_s(LEAD_IN_M + after)
            target = spread(k, max(low, shortest), max(high, shortest))
            first, walked = extend_back(spot['start'], max(0.0, approach_for(target, after) - LEAD_IN_M))
            approach = LEAD_IN_M + walked
            duration = estimate_s(approach + after)
            for variant, (first_id, params) in VARIANTS.items():
                is_control = variant in CONTROLS
                if is_control and not args.all_controls and variant != CONTROLS[(k - 1) % len(CONTROLS)]:
                    continue
                params = dict(params, hazard_model=model, hazard_color=color,
                              speed=SPEEDS[(k - 1) % len(SPEEDS)], **changes)
                route_id = first_id + offset + k
                label = variant + 'Sun' + ('Wet' if condition == 'wet' else '')
                name = '%d_%s_%s' % (route_id, label, town)
                path = os.path.join(out, name + '.xml')
                route_xml(route_id, town, params, spot, first if walked else spot['start'],
                          dict(NIGHT, **sky)).write(path, encoding='utf-8', xml_declaration=True)
                saved.append({'id': str(route_id), 'name': name, 'family': FAMILY, 'topic': TOPIC,
                              'scenario': SCENARIO, 'variant': label, 'control': is_control,
                              'condition': condition, 'town': town, 'file': os.path.relpath(path, ROUTES),
                              'meet': [round(loc.x, 1), round(loc.y, 1)], 'junction': spot['junction'],
                              'signalised': False, 'lanes': spot['lanes'], 'median_m': spot['median'],
                              'light': 'sun', 'sun_offset': -float(SUN_LEFT[(k - 1) % len(SUN_LEFT)]),
                              'looks': looks(spot['entry']), 'heading': round(heading(spot['trigger'], spot['entry']), 1),
                              'approach_m': round(approach, 1),
                              'est_duration_s': round(duration, 1)})
                print('   %s  junction %d at (%.0f, %.0f), approach %.0f m, ~%.0f s, %d lane(s) each way%s'
                      % (name, spot['junction'], loc.x, loc.y, approach, duration, spot['lanes'],
                         ', %.1f m median' % spot['median'] if spot['median'] else ''))

    save_index(FAMILY, saved)
    if not saved:
        raise SystemExit('No side road found; see --explain, or try other --towns or --distance 50.')
    print('Saved %d routes to %s' % (len(saved), out))


if __name__ == '__main__':
    main()

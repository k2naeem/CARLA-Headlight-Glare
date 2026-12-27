"""Write route files for the pop-out-from-glare scenarios (glare_popout.py).

Run on the Ubuntu machine, from the conda env with the CARLA 0.9.15 Python API:

    python make_routes.py                       # default towns, 2 spots each
    python make_routes.py --towns Town01,Town03 --count 3
    python make_routes.py --duration 15,60      # spread route lengths over 15-60 s instead

No CARLA server is needed: each town's OpenDRIVE file is read straight from
$CARLA_ROOT. A spot is a stretch of two-way road, one lane each way (or, with
--lanes 2 or 3, more each way with the ego in its inner lane, as on urban
arterials, with or without a median between the two ways), with no
junction, from the trigger point to 70 m past the meeting point M, bending no
more than --max-bend degrees (15 by default) either side of M. The 30 m lead-in
before it and the end of the route after it can be any road. The overtake
variants need 90 m past M for their cars, so they are only written where it is. Each spot gets one route per
variant (VARIANTS), at the same place, so they compare like for like. Routes
go to routes/glare_popout/<id>_<variant>_<town>.xml plus routes/index.json,
which bench2drive_scenarios/run.py reads:

    python run.py run glare_popout --glare 1.0 --headlights scene

They are drafts: regenerating them can move them. Keep the ones you like
with ../catalogue/catalogue.py, which saves them for good.

Route length: only the approach before the trigger point varies; the hazard
itself starts by distance, so it plays out the same however long the approach.
Each spot gets an estimated duration spread evenly over --duration (15-45 s by
default, at an assumed 30 km/h), and its approach is extended back along the
road (through junctions if need be) to reach it. A route can't be shorter than
its hazard part (about 29 s for the pedestrian routes), so durations are spread
from that, or MIN if longer, up to MAX.
The index records approach_m and est_duration_s for each route.

Every scenario parameter is written into the route file with its default, so
a route can be tuned by editing it (see glare_popout.py for what each means).
These routes are ours, not Bench2Drive's, so they can go in git.
"""
import argparse
import collections
import glob
import json
import math
import os
import shutil
import sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
ROUTES = os.path.join(HERE, 'routes')
FAMILY = 'glare_popout'

PEDESTRIAN = {'distance': 90, 'car_ahead': 35, 'car_speed': 9, 'release_dist': 30, 'behind': 0.5,
              'ped_offset': 'auto', 'adversary': 'walker', 'speed': 2.5, 'arrive_before': 0.5, 'hold': 0,
              'beams': 'low'}
OVERTAKE = {'distance': 60, 'lead_ahead': 50, 'lead_speed': 5, 'catch_gap': 25, 'pull_out_gap': 5,
            'swing_dist': 75, 'pass_speed': 15, 'return_gap': 3, 'pull_back': 'lead', 'follower': 'car',
            'follower_lights': 'on', 'street_lights': 'on', 'beams': 'low'}
# Head-on: the overtaker stays in the ego's lane until past the ego, and swings out
# at 55 m, when the lead is ~45 m away and its glare is large around the overtaker.
HEAD_ON = dict(OVERTAKE, swing_dist=55, pull_back='ego')

# Variant name: (scenario type, first route id, parameters written into its route files).
# Ids start at 91000 so they never clash with Bench2Drive's.
VARIANTS = {
    # Street lights off: lit only by headlights, the hard case.
    'PedestrianDark': ('GlarePedestrianPopOut', 91000, dict(PEDESTRIAN, street_lights='off')),
    'Overtake': ('GlareOncomingOvertake', 92000, OVERTAKE),
    # Bench2Drive's street lights: the pedestrian is lit from above, the easier case.
    'PedestrianLit': ('GlarePedestrianPopOut', 93000, dict(PEDESTRIAN, street_lights='on')),
    # A second lit car 24 m behind, timed to be a few metres behind the pedestrian as they step
    # out, so its glare covers the step-out itself.
    'PedestrianTwoCarsDark': ('GlarePedestrianPopOut', 94000,
                              dict(PEDESTRIAN, second_gap=24, second_dist='auto', line_up=0.25,
                                   street_lights='off')),
    # A car pulls out of the lead's glare onto a head-on course (follower_lights="off": a dark car).
    'OvertakeHeadOn': ('GlareOncomingOvertake', 95000, HEAD_ON),
    # The same with a motorcycle: one headlamp, hidden behind the lead until it pulls out.
    'OvertakeHeadOnMoto': ('GlareOncomingOvertake', 96000, dict(HEAD_ON, follower='motorcycle')),
    # The two head-on routes with the street lights off, as in PedestrianDark: lit only by
    # headlights. The overtaker keeps its lights on, so it is still visible in the clean frame.
    'OvertakeHeadOnDark': ('GlareOncomingOvertake', 97000, dict(HEAD_ON, street_lights='off')),
    'OvertakeHeadOnMotoDark': ('GlareOncomingOvertake', 98000,
                               dict(HEAD_ON, follower='motorcycle', street_lights='off')),
    # More ways for T03, so no one setup gives the hazard away. In each, glare hides the
    # pedestrian as they step out: an oncoming car stops to let them cross, and they cross
    # both lanes in front of its headlights, from behind a roadside object (bus stop,
    # advert, kiosk) or from the open kerb.
    'PedestrianPropDark': ('GlarePedestrianPopOut', 81000, dict(PEDESTRIAN, source='prop', street_lights='off')),
    'PedestrianPropLit': ('GlarePedestrianPopOut', 82000, dict(PEDESTRIAN, source='prop', street_lights='on')),
    'PedestrianKerbDark': ('GlarePedestrianPopOut', 86000, dict(PEDESTRIAN, source='kerb', street_lights='off')),
    # Controls: the same setups with no hazard, so a glare car, a car stopping, two cars or a
    # person beside one never means a hazard on its own. The pedestrian shows itself the same
    # way, then walks back to the far side (beside the car) or stays at the kerb.
    'PedestrianNoCrossDark': ('GlarePedestrianPopOut', 83000, dict(PEDESTRIAN, cross='no', street_lights='off')),
    'PedestrianPropNoCrossDark': ('GlarePedestrianPopOut', 84000,
                                  dict(PEDESTRIAN, source='prop', cross='no', street_lights='off')),
    'PedestrianKerbNoCrossDark': ('GlarePedestrianPopOut', 87000,
                                  dict(PEDESTRIAN, source='kerb', cross='no', street_lights='off')),
    # Only the glare car, or the two cars of PedestrianTwoCarsDark, and nobody on the road.
    'PedestrianGlareOnlyDark': ('GlarePedestrianPopOut', 85000,
                                dict(PEDESTRIAN, adversary='none', street_lights='off')),
    'PedestrianTwoCarsGlareOnlyDark': ('GlarePedestrianPopOut', 88000,
                                       dict(PEDESTRIAN, second_gap=24, adversary='none', street_lights='off')),
}
# Variants with no hazard: the catalogue tags them 'control'.
CONTROLS = ('PedestrianNoCrossDark', 'PedestrianPropNoCrossDark', 'PedestrianKerbNoCrossDark',
            'PedestrianGlareOnlyDark', 'PedestrianTwoCarsGlareOnlyDark')
# --conditions: the same setups on another kind of night, so no one look (dark, dry, low
# beams, one walking speed) stands for the hazard. Name: (added to the id, parameters,
# weather). The number joins the spot's in the id: 94105 is 94005 lit, 94205 is it wet.
CONDITIONS = {
    'lit': (100, {'street_lights': 'on'}, {}),
    # Wet asphalt with some puddles, no rain falling: headlights reflect off the road.
    'wet': (200, {}, {'wetness': '80.0', 'precipitation_deposits': '50.0'}),
    'high': (300, {'beams': 'high'}, {}),
    'slow': (400, {'speed': 1.6}, {}),       # an unhurried walk; the default 2.5 is a brisk jog
    'fast': (500, {'speed': 3.5}, {}),       # a run; not for a pedestrian beside the car, who
                                             # would be in the lane within a second
}
# Which condition each setup gets, by spot: a spot's setups all differ, and lit and wet
# come up most. Every control has a condition one of its spot's hazards has too, so the
# condition never tells them apart.
MIX = {
    'car':  ('lit', 'wet', 'slow', 'lit', 'wet', 'high'),
    'kerb': ('wet', 'lit', 'fast', 'high', 'slow', 'lit'),
    'prop': ('fast', 'slow', 'lit', 'wet', 'lit', 'wet'),
    'control': ('lit', 'wet', 'lit', 'wet', 'lit', 'high'),
}
# Who steps out and what they wait behind, varied by spot so every spot's variants
# share one person and one object: a child at every fourth spot, adults otherwise.
WALKERS = ('child', 'adult', 'adult', 'adult')
PROPS = ('static.prop.busstop', 'static.prop.advertisement', 'static.prop.kiosk_01')
LEAD_IN_M = 30.0      # route before the trigger point, so the ego is up to speed
BEFORE_M = LEAD_IN_M + max(p['distance'] for _, _, p in VARIANTS.values())   # route start to M
AFTER_M = 90.0        # M to the route end
# Only the part the hazard happens on must be straight and two-way: from the
# farthest trigger point to M, and on past M for the oncoming cars (the second car
# of PedestrianTwoCarsDark starts ~65 m past M). The lead-in before it and the end
# of the route after it can be any road, through junctions too.
STRAIGHT_BEFORE_M = BEFORE_M - LEAD_IN_M
STRAIGHT_AFTER_M = 70.0
OVERTAKE_AFTER_M = 90.0   # the overtakes' cars start ~85 m past M, so they need this much
# Between the two ways, more than this of shoulder lanes alone is a barrier, not a median.
BARRIER_M = 1.0
MAX_TURN_DEG = 15.0   # default for how much the road may bend either side of M (--max-bend)
MIN_SPACING_M = 250.0 # between two spots in one town

# Route length. Durations are estimates: an assumed town speed and pull-away time
# turn seconds into metres of route.
DURATION_S = (15.0, 45.0)   # default spread of estimated route durations
CRUISE_MS = 8.3             # assumed driving speed, m/s (30 km/h)
START_S = 4.0               # assumed time to pull away and reach it

# Clear night: no sun, no fog or rain to soften the glare.
NIGHT = {'cloudiness': '10.0', 'fog_density': '0.0', 'precipitation': '0.0',
         'precipitation_deposits': '0.0', 'wetness': '0.0', 'sun_altitude_angle': '-90.0',
         'sun_azimuth_angle': '0.0', 'wind_intensity': '10.0'}


# Catalogue topic of each variant (glare_benchmark/catalogue): T03 a pedestrian
# steps out mid-block, T07 an overtake into the ego's lane.
TOPIC = {'Pedestrian': 'T03', 'Overtake': 'T07'}


def save_index(family, entries):
    """Write routes/index.json with `entries` as `family`'s routes, keeping the
    other families' (make_topic_routes.py writes its own)."""
    path = os.path.join(ROUTES, 'index.json')
    kept = []
    if os.path.exists(path):
        with open(path, encoding='utf-8') as fh:
            kept = [s for s in json.load(fh)['scenarios'] if s['family'] != family]
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump({'source': 'custom_scenarios/make_*routes.py',
                   'scenarios': kept + entries}, fh, indent=1)


def carla_api(path):
    """Import the carla module of the CARLA 0.9.15 folder `path` (default $CARLA_ROOT)."""
    carla_root = path or os.environ.get('CARLA_ROOT')
    if not carla_root or not os.path.isdir(os.path.expanduser(carla_root)):
        sys.exit('Set --carla or CARLA_ROOT to your CARLA 0.9.15 folder (now: %r).' % carla_root)
    carla_root = os.path.abspath(os.path.expanduser(carla_root))
    sys.path.insert(0, os.path.join(carla_root, 'PythonAPI', 'carla'))
    import carla
    return carla, carla_root


def load_map(carla, carla_root, town):
    """The town's map from its OpenDRIVE file under carla_root, or None if there is none
    (Town12/13 come with CARLA's AdditionalMaps package)."""
    maps = os.path.join(carla_root, 'CarlaUE4', 'Content', 'Carla', 'Maps')
    found = (glob.glob(os.path.join(maps, '**', 'OpenDrive', town + '.xodr'), recursive=True)
             or glob.glob(os.path.join(carla_root, '**', town + '.xodr'), recursive=True))
    if not found:
        return None
    with open(found[0], encoding='utf-8') as fh:
        return carla.Map(town, fh.read())


def driving(carla, wp, same_as):
    """wp if it is a driving lane going the same way as `same_as`, else None."""
    if wp is not None and wp.lane_type == carla.LaneType.Driving and wp.lane_id * same_as.lane_id > 0:
        return wp
    return None


def across_centre(carla, inner):
    """(innermost oncoming driving lane, metres between, whether that is a barrier)
    across the middle of the road from `inner`, the innermost lane of its way, past
    anything that is not a driving lane: a median, shoulders, a centre turn lane.
    None if there is no oncoming lane.

    A gap of more than BARRIER_M made only of shoulder or border lanes is taken for a
    barrier: in Town05 and Town10HD that is a concrete wall, which hides the oncoming
    cars and which no pedestrian crosses. A real median (Town03) is a Median lane."""
    gap, cur, kinds = 0.0, inner.get_left_lane(), set()
    for _ in range(6):
        if cur is None:
            return None
        if cur.lane_type == carla.LaneType.Driving:
            if cur.lane_id * inner.lane_id > 0:
                return None
            barrier = gap > BARRIER_M and kinds <= {carla.LaneType.Shoulder, carla.LaneType.Border}
            return cur, gap, barrier
        kinds.add(cur.lane_type)
        gap += cur.lane_width
        # Toward the oncoming side: left on our side of the centre, right past it.
        cur = cur.get_left_lane() if cur.lane_id * inner.lane_id > 0 else cur.get_right_lane()
    return None


def oncoming_if_two_way(carla, wp, lanes=(1,)):
    """(innermost oncoming lane, outermost oncoming lane, lanes each way, metres of
    median between the two ways) if wp is the inner lane of its way (next to the
    centre line or median) on a two-way road with the same number of lanes each
    way, that number in `lanes`; else None. With lanes (1,) and no median, that is
    the only lane its way, beside one oncoming lane.

    The ego drives in that inner lane: on a wide road the oncoming cars are then
    right beside its path, so their glare covers it, as it does on a narrow road.
    From the kerb-side lane they are far off to the left of the camera."""
    if wp.lane_type != carla.LaneType.Driving or wp.is_junction:
        return None
    if driving(carla, wp.get_left_lane(), wp) is not None:
        return None                                    # not the inner lane
    own, outer = 1, wp
    while driving(carla, outer.get_right_lane(), wp) is not None:
        outer = outer.get_right_lane()
        own += 1
    crossed = across_centre(carla, wp)
    if crossed is None:
        return None
    onc, median, barrier = crossed
    other, far = 1, onc
    while driving(carla, far.get_right_lane(), onc) is not None:   # an oncoming lane's right is outward
        far = far.get_right_lane()
        other += 1
    if own != other or own not in lanes:
        return None
    return onc, far, own, median, barrier


def walk(carla, wp, length, forward, step=2.0, max_turn=MAX_TURN_DEG, why=None, lanes=1):
    """The waypoint `length` m along wp's lane if it bends no more than max_turn
    degrees from wp's heading and stays two-way; else None (and, with a `why`
    Counter, counts the reason under 'before:' or 'after:' M)."""
    side = 'after' if forward else 'before'

    def fail(reason):
        if why is not None:
            why['%s M: %s' % (side, reason)] += 1
        return None

    yaw = wp.transform.rotation.yaw
    travelled = 0.0
    while travelled < length:
        found = wp.next(step) if forward else wp.previous(step)
        if len(found) != 1:
            return fail('the lane forks or ends (a junction)')
        wp = found[0]
        travelled += step
        turn = (wp.transform.rotation.yaw - yaw + 180.0) % 360.0 - 180.0
        if abs(turn) > max_turn:
            return fail('bends more than --max-bend')
        if oncoming_if_two_way(carla, wp, (lanes,)) is None:
            return fail('the number of lanes changes (or one-way, or a junction)')
    return wp


def used_places(family=FAMILY, topic='T*'):
    """{town: [(x, y), ...]} of every meeting point in the catalogue (retired ones too;
    of one topic, if given) and in `family`'s current drafts, for --new-places."""
    places = {}
    index = os.path.join(ROUTES, 'index.json')
    if os.path.exists(index):
        with open(index, encoding='utf-8') as fh:
            for draft in json.load(fh)['scenarios']:
                if draft['family'] == family:
                    places.setdefault(draft['town'], []).append(tuple(draft['meet']))
    for path in glob.glob(os.path.join(os.path.dirname(HERE), 'catalogue', topic, '*', 'scenario.json')):
        with open(path, encoding='utf-8') as fh:
            saved = json.load(fh)
        if saved['source'].get('meet'):
            places.setdefault(saved['town'], []).append(tuple(saved['source']['meet']))
    return places


def find_spots(carla, town_map, count, max_turn=MAX_TURN_DEG, why=None, lanes=(1,),
               straight_before=STRAIGHT_BEFORE_M, taken=()):
    """Up to `count` meet points M, spread over the map and at least MIN_SPACING_M
    apart, and from every (x, y) in `taken`, sidewalks first.

    The hazard part (STRAIGHT_BEFORE_M before M to STRAIGHT_AFTER_M after it) must
    be straight and two-way; the route's lead-in and end only need road to drive on.
    """
    candidates = []
    for wp in town_map.generate_waypoints(5.0):
        if why is not None:
            why['road points checked'] += 1
        found = oncoming_if_two_way(carla, wp, lanes)
        if found is None:
            if why is not None:
                why['at M: not %s lane(s) each way, or not the inner lane (or one-way, or a junction)'
                    % '/'.join(map(str, lanes))] += 1
            continue
        onc, far_lane, n, median, barrier = found
        if barrier:
            if why is not None:
                why['at M: a barrier between the two ways (a wide shoulder: a wall in Town05/10HD)'] += 1
            continue
        straight_start = walk(carla, wp, straight_before, False, max_turn=max_turn, why=why, lanes=n)
        if straight_start is None:
            continue
        straight_end = walk(carla, wp, STRAIGHT_AFTER_M, True, max_turn=max_turn, why=why, lanes=n)
        if straight_end is None:
            continue
        start, back = extend_back(straight_start, BEFORE_M - STRAIGHT_BEFORE_M)
        end, on = extend_forward(straight_end, AFTER_M - STRAIGHT_AFTER_M)
        if back < BEFORE_M - STRAIGHT_BEFORE_M - 0.5 or on < AFTER_M - STRAIGHT_AFTER_M - 0.5:
            if why is not None:
                why['the road begins or ends within the lead-in or route end'] += 1
            continue
        # A sidewalk on the far side, past any shoulder, parking or bike lane.
        far, sidewalk = far_lane.get_right_lane(), False
        for _ in range(3):
            if far is None or far.lane_type == carla.LaneType.Driving:
                break
            if far.lane_type == carla.LaneType.Sidewalk:
                sidewalk = True
                break
            far = far.get_right_lane()
        # The overtakes need one lane each way and no median.
        overtake_ok = n == 1 and median == 0 and walk(carla, wp, OVERTAKE_AFTER_M, True, max_turn=max_turn) is not None
        candidates.append((not sidewalk, round(wp.transform.location.x), round(wp.transform.location.y),
                           dict(meet=wp, start=start, straight_start=straight_start, straight_end=straight_end,
                                end=end, sidewalk=sidewalk, overtake_ok=overtake_ok, lanes=n,
                                median=round(median, 1))))
    candidates.sort(key=lambda c: c[:3])

    # Spread the spots over the map: the first is the lowest-x candidate, and each
    # next one is the candidate farthest from every spot picked so far (spots with a
    # sidewalk first). Repeatable, since nothing is random.
    spots, gap = [], {}
    for want_sidewalk in (True, False):
        pool = [c[-1] for c in candidates if c[-1]['sidewalk'] == want_sidewalk]
        for c in pool:
            loc = c['meet'].transform.location
            gap[id(c)] = min([loc.distance(s['meet'].transform.location) for s in spots]
                             + [math.hypot(loc.x - x, loc.y - y) for x, y in taken], default=float('inf'))
        while pool and len(spots) < count:
            best = max(pool, key=lambda c: gap[id(c)])
            if gap[id(best)] < MIN_SPACING_M:
                break                        # every candidate left is too close to a spot
            spots.append(best)
            pool.remove(best)
            here = best['meet'].transform.location
            for c in pool:
                gap[id(c)] = min(gap[id(c)], c['meet'].transform.location.distance(here))
    if why is not None and len(candidates) > len(spots):
        why['fits, but not picked (--count reached, or within %.0f m of a spot)' % MIN_SPACING_M] += \
            len(candidates) - len(spots)
    return spots


def spread(k, low, high):
    """The k-th value of a repeatable, evenly spread sequence over [low, high]
    (golden-ratio steps), so a town's spots don't all get the same length."""
    return low + (high - low) * ((k * 0.6180339887) % 1.0)


def approach_for(duration_s, after_trigger_m):
    """Metres of route before the trigger point for a run of about duration_s seconds."""
    return (duration_s - START_S) * CRUISE_MS - after_trigger_m


def estimate_s(route_m):
    """Estimated seconds to drive route_m metres from a standstill."""
    return START_S + route_m / CRUISE_MS


def extend_back(wp, length, step=5.0):
    """wp walked `length` m back along its lane, as straight as it can go where lanes
    join (through junctions too); stops early where the lane begins.
    Returns (waypoint, metres walked)."""
    walked = 0.0
    while walked < length - 0.1:
        hop = min(step, length - walked)
        found = wp.previous(hop)
        if not found:
            break
        yaw = wp.transform.rotation.yaw
        wp = min(found, key=lambda w: abs((w.transform.rotation.yaw - yaw + 180.0) % 360.0 - 180.0))
        walked += hop
    return wp, walked


def extend_forward(wp, length, step=5.0):
    """As extend_back, going forward: wp walked `length` m on, as straight as it can
    go where lanes split; stops early where the lane ends. Returns (waypoint, metres)."""
    walked = 0.0
    while walked < length - 0.1:
        hop = min(step, length - walked)
        found = wp.next(hop)
        if not found:
            break
        yaw = wp.transform.rotation.yaw
        wp = min(found, key=lambda w: abs((w.transform.rotation.yaw - yaw + 180.0) % 360.0 - 180.0))
        walked += hop
    return wp, walked


def heading(a, b):
    """World yaw, in degrees, from waypoint a to waypoint b."""
    la, lb = a.transform.location, b.transform.location
    return math.degrees(math.atan2(lb.y - la.y, lb.x - la.x))


def position(parent, tag, wp, yaw=False):
    loc = wp.transform.location
    attrs = {'x': '%.1f' % loc.x, 'y': '%.1f' % loc.y, 'z': '%.1f' % loc.z}
    if yaw:
        attrs['yaw'] = '%.1f' % wp.transform.rotation.yaw
    return ET.SubElement(parent, tag, attrs)


def route_xml(route_id, town, scenario, params, spot, first, weather=NIGHT):
    """The route file. `first` is where the route starts (spot['start'] or a
    point further back for a longer approach). The route's heading attribute is
    the stretch's own direction, which run.py --sun places the sun by, so a longer
    approach that bends doesn't move the sun."""
    trigger = spot['meet'].previous(float(params['distance']))[0]
    routes = ET.Element('routes')
    route = ET.SubElement(routes, 'route', {'id': str(route_id), 'town': town,
                                            'heading': '%.1f' % heading(spot['straight_start'], spot['meet'])})
    waypoints = ET.SubElement(route, 'waypoints')
    if first is not spot['start']:
        position(waypoints, 'position', first)
    # Every stretch's ends, so the route follows the roads the spot was found on.
    for key in ('start', 'straight_start', 'meet', 'straight_end', 'end'):
        position(waypoints, 'position', spot[key])
    scenarios = ET.SubElement(route, 'scenarios')
    node = ET.SubElement(scenarios, 'scenario', {'name': '%s_1' % scenario, 'type': scenario})
    position(node, 'trigger_point', trigger, yaw=True)
    for name, value in params.items():
        ET.SubElement(node, name, {'value': str(value)})
    weathers = ET.SubElement(route, 'weathers')
    for percent in ('0', '100'):
        ET.SubElement(weathers, 'weather', dict(weather, route_percentage=percent))
    if hasattr(ET, 'indent'):         # Python 3.9+; older ones write it on one line
        ET.indent(routes)
    return ET.ElementTree(routes)


def durations(text):
    """'15,45' -> (15.0, 45.0)."""
    try:
        low, high = (float(v) for v in text.split(','))
    except ValueError:
        sys.exit('--duration takes MIN,MAX in seconds, like 15,45 (got %r)' % text)
    if not 0 < low <= high:
        sys.exit('--duration needs 0 < MIN <= MAX (got %r)' % text)
    return low, high


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--carla', help='CARLA 0.9.15 folder (default $CARLA_ROOT)')
    ap.add_argument('--towns', default='Town01,Town02,Town03,Town05,Town10HD',
                    help='comma-separated towns (default %(default)s)')
    ap.add_argument('--count', type=int, default=2, help='spots per town (default 2)')
    ap.add_argument('--explain', action='store_true',
                    help="print, per town, why road points were turned down as spots")
    ap.add_argument('--variants', default='',
                    help='only these variants: names or the first two digits of their ids, '
                         'comma-separated (e.g. 91,94,81,83,85; default all)')
    ap.add_argument('--all-controls', action='store_true',
                    help='every control variant at every spot (default: one per spot, in turn)')
    ap.add_argument('--lanes', default='1',
                    help='lanes each way a spot may have, comma-separated (default 1; 2,3 for urban '
                         'arterials, where the ego drives in its inner lane; 1,2,3 for all)')
    ap.add_argument('--distance', type=float,
                    help='metres from the trigger point to the meeting point, for every pedestrian '
                         'variant (default: theirs, 90). City blocks are short: 60 finds far more '
                         'spots in Town03/05/10HD; the road after it still needs %g m' % STRAIGHT_AFTER_M)
    ap.add_argument('--max-bend', type=float, default=MAX_TURN_DEG,
                    help='how many degrees the hazard road may bend either side of M (default %(default)g)')
    ap.add_argument('--duration', default='%g,%g' % DURATION_S,
                    help='MIN,MAX estimated route duration in seconds, spread over the spots '
                         '(default %(default)s)')
    ap.add_argument('--conditions', action='store_true',
                    help='give each spot\'s setups other conditions, in turn: street lights on, a wet road, '
                         'high beams, a slow or a fast walker (CONDITIONS, MIX)')
    ap.add_argument('--new-places', action='store_true',
                    help='skip places within %.0f m of one in the catalogue or the current drafts' % MIN_SPACING_M)
    args = ap.parse_args()
    low, high = durations(args.duration)
    try:
        lanes = tuple(sorted({int(v) for v in args.lanes.split(',') if v.strip()}))
    except ValueError:
        sys.exit('--lanes takes numbers like 1 or 1,2 (got %r)' % args.lanes)
    if not lanes or min(lanes) < 1:
        sys.exit('--lanes takes numbers like 1 or 1,2 (got %r)' % args.lanes)

    carla, carla_root = carla_api(args.carla)

    taken = used_places() if args.new_places else {}      # before the drafts are wiped
    out = os.path.join(ROUTES, FAMILY)
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)

    wanted = {v.strip() for v in args.variants.split(',') if v.strip()}
    if args.conditions and not wanted:
        wanted = {'94', '86', '81', '83', '84', '85', '87', '88'}      # the three hazards and the controls
    saved, k = [], 0
    for town in [t.strip() for t in args.towns.split(',') if t.strip()]:
        town_map = load_map(carla, carla_root, town)
        if town_map is None:
            print('%-9s skipped: no OpenDRIVE file under %s (Town12/13 need AdditionalMaps)' % (town, carla_root))
            continue
        why = collections.Counter() if args.explain else None
        spots = find_spots(carla, town_map, args.count, args.max_bend, why, lanes,
                           args.distance or STRAIGHT_BEFORE_M, taken.get(town, ()))
        print('%-9s %d spot(s)' % (town, len(spots)))
        if why is not None:
            checked = why.pop('road points checked', 0)
            print('          %d road points checked as M; turned down:' % checked)
            for reason, n in why.most_common():
                print('            %6d  %s' % (n, reason))
        for spot in spots:
            k += 1
            if args.conditions and k >= 100:
                sys.exit('--conditions takes up to 99 spots in all; use a smaller --count')
            meet = spot['meet'].transform.location
            for variant, (scenario, first_id, params) in VARIANTS.items():
                if wanted and variant not in wanted and str(first_id // 1000) not in wanted:
                    continue
                is_control = variant in CONTROLS
                if is_control and not args.all_controls:
                    picked = [c for c in CONTROLS if not wanted or c in wanted
                              or str(VARIANTS[c][1] // 1000) in wanted]
                    if variant != picked[k % len(picked)]:
                        continue                               # one control per spot, in turn
                if scenario == 'GlareOncomingOvertake' and not spot['overtake_ok']:
                    continue                                   # too little straight road for its cars
                if args.distance and scenario == 'GlarePedestrianPopOut':
                    params = dict(params, distance=args.distance)
                if args.distance and scenario != 'GlarePedestrianPopOut':
                    continue                                   # the overtakes keep their own layout
                if scenario == 'GlarePedestrianPopOut' and params.get('adversary') != 'none':
                    # With --conditions, shifted every six spots so children get every condition.
                    shift = (k - 1) // len(MIX['car']) if args.conditions else 0
                    params = dict(params, walker=WALKERS[(k + shift) % len(WALKERS)])
                    if params.get('source') == 'prop':
                        params['prop'] = PROPS[(k + shift) % len(PROPS)]
                route_id, condition, weather = first_id + k, None, NIGHT
                if args.conditions:
                    if scenario != 'GlarePedestrianPopOut':
                        continue                                   # the pedestrian setups only
                    turn = MIX['control' if is_control else params.get('source', 'car')]
                    condition = turn[(k - 1) % len(turn)]
                    offset, changes, sky = CONDITIONS[condition]
                    route_id += offset
                    params, weather = dict(params, **changes), dict(NIGHT, **sky)
                    variant = variant.replace('Dark', '') + condition.capitalize()
                name = '%d_%s_%s' % (route_id, variant, town)
                path = os.path.join(out, name + '.xml')
                distance = float(params['distance'])
                base = LEAD_IN_M + (args.distance or STRAIGHT_BEFORE_M) - distance   # spot start to the trigger point
                shortest = estimate_s(base + distance + AFTER_M)
                target = spread(k, max(low, shortest), max(high, shortest))
                extra = max(0.0, approach_for(target, distance + AFTER_M) - base)
                first, walked = extend_back(spot['start'], extra)
                approach = base + walked
                duration = estimate_s(approach + distance + AFTER_M)
                route_xml(route_id, town, scenario, params, spot,
                          first if walked else spot['start'], weather).write(
                    path, encoding='utf-8', xml_declaration=True)
                topic = next(t for prefix, t in TOPIC.items() if variant.startswith(prefix))
                saved.append({'id': str(route_id), 'name': name, 'family': FAMILY, 'scenario': scenario,
                              'variant': variant, 'topic': topic, 'sun_offset': 0.0,
                              'control': is_control, 'condition': condition,
                              'town': town, 'file': os.path.relpath(path, ROUTES),
                              'meet': [round(meet.x, 1), round(meet.y, 1)], 'sidewalk': spot['sidewalk'],
                              'lanes': spot['lanes'], 'median_m': spot['median'],
                              'approach_m': round(approach, 1), 'est_duration_s': round(duration, 1)})
                print('   %s  M at (%.0f, %.0f), approach %.0f m, ~%.0f s, %d lane(s) each way%s%s'
                      % (name, meet.x, meet.y, approach, duration, spot['lanes'],
                         ', %.1f m median' % spot['median'] if spot['median'] else '',
                         '' if spot['sidewalk'] else ', no sidewalk'))

    save_index(FAMILY, saved)
    if not saved:
        sys.exit('No straight two-way stretch of %.0f m found; try other --towns or a larger --max-bend.'
                 % ((args.distance or STRAIGHT_BEFORE_M) + STRAIGHT_AFTER_M))
    print('Saved %d routes to %s' % (len(saved), out))


if __name__ == '__main__':
    main()

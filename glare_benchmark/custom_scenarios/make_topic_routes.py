"""Write draft routes for the topics in glare_topics.py, and for T07.

Run on the Ubuntu machine, from the conda env with the CARLA 0.9.15 Python API:

    python make_topic_routes.py T04 T09 --towns Town12,Town13 --count 4
    python make_topic_routes.py all --count 3 --explain      # why places were turned down
    python make_topic_routes.py T05H T09H --count 2          # headlights, with a larger glare: a test

No CARLA server is needed: places are found on each town's OpenDRIVE map. Each place gets the
hazard and one control, in turn (--all-controls for both), with the same light, road users and
speeds, so none of those gives the hazard away.

By day the sun has to stand over the hazard, as the ego sees it, to hide it. So for every
place this works out where the hazard is seen from the ego in its last three seconds, and
writes that direction into the index (sun_offset); batch.py puts the sun there. Buildings and
trees can still hide it: check the places with ../bench2drive_scenarios/scout.py first.

Routes go to routes/<topic>/ and into routes/index.json, for

    python batch.py run ~/glare_runs/night1 --family t04,t09

An id is 1, the topic (two digits), the variant (1 hazard, 2 stays, 3 nobody), the light
(LIGHTS) and the place (two digits): 1041503 is T04, hazard, low sun, place 3. They are
drafts: running this again wipes that topic's. Keep the ones you like with
../catalogue/catalogue.py.
"""
import argparse
import collections
import json
import math
import os
import shutil
import traceback
import xml.etree.ElementTree as ET

from junction_roads import (LEFT_TURN_DEG, LIGHT, RIGHT_TURN_DEG, Crosswalks, clear_road, has_signal, is_edge_lane,
                            leave_junction, turn_of)
from make_routes import (AFTER_M, CONDITIONS, DURATION_S, LEAD_IN_M, NIGHT, OVERTAKE, ROUTES, across_centre,
                         approach_for, carla_api, driving, durations, estimate_s, extend_back, extend_forward,
                         heading, load_map, oncoming_if_two_way, position, save_index, spread, used_places)
from make_routes import find_spots as straight_spots
from tracks import Track, along, path_through, turn_between

MIN_SPACING_M = 250.0
SIGNS = ('205', '206')               # OpenDRIVE types: give way, stop
CRUISE_MS, TURNING_MS = 8.3, 8.0      # the ego's speed, on the road and in a turn
FRONT_M, CAMERA_M = 2.45, 0.8         # its front bumper and front camera, ahead of its middle

# The light of a place: digit in the id, by day or night, scenario parameters, weather changes.
LIGHTS = {
    'dim': (0, 'night', {'street_lights': 'dim'}, {}),
    'dark': (1, 'night', {'street_lights': 'off'}, {}),
    'lit': (2, 'night', {'street_lights': 'on'}, {}),
    'dimwet': (3, 'night', {'street_lights': 'dim'}, CONDITIONS['wet'][2]),
    'strong': (4, 'night', {'street_lights': 'dim'}, {}),       # with STRONG_SIZE headlight glare
    'sun': (5, 'sun', {}, {}),
    'sunwet': (6, 'sun', {}, CONDITIONS['wet'][2]),
}
STRONG_SIZE = 3       # run.py --glare-size; every other draft runs at 2
WALKERS = ('adult', 'adult', 'child', 'adult')
CARS = (('vehicle.audi.tt', '60,60,65'), ('vehicle.nissan.micra', '110,110,115'),
        ('vehicle.lincoln.mkz_2017', '30,35,60'), ('vehicle.mercedes.coupe', '110,20,20'))
BICYCLES = ('vehicle.diamondback.century', 'vehicle.gazelle.omafiets', 'vehicle.bh.crossbike')


# --- places ------------------------------------------------------------------------
# Each finder returns every place that fits, as dicts: trigger (where the scenario starts), way (waypoints of the
# route from there on), meet, points (route-file points), params, and what the index records.

def straight(carla, town_map, count, taken, why, lanes=(1,), before=90.0, sidewalk=None, overtake=False):
    """Straight two-way stretches, as make_routes.py finds them. sidewalk False: those without one first."""
    found = straight_spots(carla, town_map, count * (6 if sidewalk is False or overtake else 2), why=why, lanes=lanes,
                           straight_before=before, taken=taken)
    return [dict(meet=s['meet'], way=[s['meet'], s['straight_end'], s['end']], points={}, params={}, lanes=s['lanes'],
                 median=s['median'], sidewalk=s['sidewalk'], better=sidewalk is None or s['sidewalk'] == sidewalk)
            for s in found if s['overtake_ok'] or not overtake]


def moves(carla, town_map):
    """Every way through every junction: (junction id, first and last waypoint inside, all of that junction's)."""
    seen = set()
    for wp in town_map.generate_waypoints(4.0):
        if wp.is_junction and wp.junction_id not in seen:
            seen.add(wp.junction_id)
            lanes = wp.get_junction().get_waypoints(carla.LaneType.Driving)
            for start, end in lanes:
                yield wp.junction_id, start, end, lanes


def yaw_of(wp):
    return wp.transform.rotation.yaw


def mouths(start, end):
    """(entry, exit) of a way through a junction: its lanes a metre outside it, so that looking either
    up again from its written position can't land inside. (None, None) if a lane forks, ends or turns
    off there."""
    entry, exit_wp = leave_junction(start, False), leave_junction(end, True)
    if entry is None or exit_wp is None:
        return None, None
    before, after = entry.previous(1.0), exit_wp.next(1.0)
    if len(before) != 1 or len(after) != 1 or before[0].is_junction or after[0].is_junction:
        return None, None
    # Where the ways out bend on after the junction lane, "straight" may in truth be a turn.
    if abs(turn_of(turn_of(yaw_of(start), yaw_of(end)), turn_of(yaw_of(before[0]), yaw_of(after[0])))) > 12.0:
        return None, None
    return before[0], after[0]


def way(entry, exit_wp):
    """The Track through a junction, or None if it is too big for path_through (60 m)."""
    try:
        return Track.of(path_through(entry, exit_wp))
    except ValueError:
        return None


def sidewalk_beside(carla, wp):
    """True if a sidewalk runs along wp's side of the road, past any shoulder, parking or bike lane."""
    lane = wp
    for _ in range(5):
        lane = lane.get_right_lane()
        if lane is None:
            return False
        if lane.lane_type == carla.LaneType.Sidewalk:
            return True
    return False


def farthest_first(places, count, taken, why, usable):
    """`count` of the places, spread out: each next one is the farthest from all picked and `taken`.
    One that usable() can't work with is passed over."""
    places.sort(key=lambda p: (round(p['meet'].transform.location.x), round(p['meet'].transform.location.y)))
    used, picked = list(taken), []

    def room(p):
        loc = p['meet'].transform.location
        return min([math.hypot(loc.x - x, loc.y - y) for x, y in used], default=float('inf'))
    for first in (True, False):                     # those with `better` set, then the rest
        pool = [p for p in places if bool(p.get('better', True)) == first]
        while pool and len(picked) < count:
            best = max(pool, key=room)
            if room(best) < MIN_SPACING_M:
                break
            pool.remove(best)
            if not usable(best):
                why['the lanes around it are too short or irregular'] += 1
                continue
            picked.append(best)
            used.append((best['meet'].transform.location.x, best['meet'].transform.location.y))
    why['fits, but not picked (--count reached, or too close to another)'] += len(places) - len(picked)
    return picked


def ego_ends(entry, exit_wp, before, why):
    """(trigger, route end) for an ego that drives `before` m up to a junction and on past it, or None."""
    trigger = clear_road(entry, before, False)
    if trigger is None:
        why['another junction or a fork within %.0f m before' % before] += 1
        return None
    end, on = extend_forward(exit_wp, AFTER_M)
    if on < AFTER_M - 0.5:
        why['the road ends soon after'] += 1
        return None
    return trigger, end


def turns(carla, town_map, count, taken, why, right=False):
    """Turns onto a two-way road, those with a crosswalk at its mouth or a sidewalk first. Large
    maps may paint crosswalks that their OpenDRIVE file doesn't have; people then cross 4 m in."""
    crosswalks, places = Crosswalks(town_map), []
    why['crosswalk corners on this map'] = crosswalks.corners
    low, high = RIGHT_TURN_DEG if right else LEFT_TURN_DEG
    for jid, start, end, _ in moves(carla, town_map):
        if not low <= turn_of(yaw_of(start), yaw_of(end)) <= high:
            continue
        why['turns'] += 1
        entry, exit_wp = mouths(start, end)
        if entry is None or exit_wp is None:
            why['the lane forks'] += 1
            continue
        if not is_edge_lane(carla, entry, left=not right):
            why['not from the %s lane' % ('right' if right else 'left')] += 1
            continue
        # The road turned into must be two-way, so someone can cross in front of a waiting car.
        inner, own = exit_wp, 1
        while driving(carla, inner.get_left_lane(), exit_wp) is not None:
            inner, own = inner.get_left_lane(), own + 1
        crossed = across_centre(carla, inner)
        if crossed is None or crossed[2] or crossed[1] > 4.0 or own > 2:
            why['the road turned into is one-way, too wide or has a barrier'] += 1
            continue
        if clear_road(exit_wp, 20.0, True) is None or clear_road(crossed[0], 10.0, False) is None:
            why['another junction right after the turn'] += 1
            continue
        ends = ego_ends(entry, exit_wp, 50.0, why)
        if ends is None:
            continue
        if way(entry, exit_wp) is None:
            why['the junction is more than 60 m across'] += 1
            continue
        s, sidewalk = crosswalks.at_mouth(exit_wp), sidewalk_beside(carla, exit_wp)
        lit = has_signal(ends[0], 60.0, (LIGHT,))
        if not lit and has_signal(ends[0], 60.0, SIGNS):
            why['a stop or give-way sign'] += 1
            continue
        places.append(dict(meet=exit_wp, trigger=ends[0], way=[entry, exit_wp, ends[1]],
                           points={'entry_point': entry, 'exit_point': exit_wp},
                           params={'crossing_s': round(max(s if s is not None else 4.0, 1.0), 1),
                                   'signals': 'yes' if lit else 'no'},
                           better=s is not None or sidewalk, crosswalk=s is not None, sidewalk=sidewalk, junction=jid, signalised=lit,
                           lanes=own, median=round(crossed[1], 1), entry=entry, exit=exit_wp))
    return places


def crossings(carla, town_map, count, taken, why, light=None, run_up=16.0, before=75.0, from_left=False):
    """Straight ways through a junction that another road crosses straight, with traffic lights (light
    True), or (light None) either with them or with neither stop nor give-way sign for the ego. from_left: the crosser comes from
    the ego's left, past the oncoming lane, on a two-way road."""
    places, tried = [], set()
    for jid, start, end, lanes in moves(carla, town_map):
        if abs(turn_of(yaw_of(start), yaw_of(end))) > 8.0:
            continue
        why['ways straight on'] += 1
        entry, exit_wp = mouths(start, end)
        if entry is None or exit_wp is None or (entry.road_id, entry.lane_id) in tried:
            continue
        tried.add((entry.road_id, entry.lane_id))
        if not is_edge_lane(carla, entry, left=True):
            why['not the inner lane'] += 1
            continue
        if from_left:
            crossed = across_centre(carla, entry)
            if crossed is None or crossed[2] or crossed[1] > 1.0:
                why['one-way, or a median or barrier'] += 1
                continue
        ends = ego_ends(entry, exit_wp, before, why)
        if ends is None:
            continue
        lit = has_signal(ends[0], before + 10.0, (LIGHT,))
        if not lit and (light or has_signal(ends[0], before + 10.0, SIGNS)):
            why['no traffic light' if light else 'a stop or give-way sign'] += 1
            continue
        ego = way(entry, exit_wp)
        if ego is None:
            why['the junction is more than 60 m across'] += 1
            continue
        for a, b in lanes:
            across = turn_of(yaw_of(entry), yaw_of(a))
            if (not 60.0 <= abs(across) <= 120.0 or abs(turn_of(yaw_of(a), yaw_of(b))) > 12.0
                    or from_left and across < 0):
                continue
            side, far = mouths(a, b)
            if side is None or far is None or clear_road(side, run_up, False) is None or clear_road(far, 12.0, True) is None:
                continue
            other = way(side, far)
            if other is None or ego.crossing(other) is None:
                continue
            places.append(dict(meet=entry, trigger=ends[0], way=[entry, exit_wp, ends[1]],
                               points={'entry_point': entry, 'exit_point': exit_wp, 'side_point': side, 'across_point': far},
                               params={'signals': 'green' if lit else 'none'}, junction=jid, signalised=lit, lanes=1, median=0.0,
                               entry=entry, exit=exit_wp, side=side, far=far, from_left=across > 0))
            break
        else:
            why['no road crosses it straight, clear for %.0f m' % run_up] += 1
    return places


def left_across(carla, town_map, count, taken, why):
    """Left turns across an oncoming lane that comes straight through, clear for 80 m."""
    places = []
    for jid, start, end, lanes in moves(carla, town_map):
        if not LEFT_TURN_DEG[0] <= turn_of(yaw_of(start), yaw_of(end)) <= LEFT_TURN_DEG[1]:
            continue
        why['left turns'] += 1
        entry, exit_wp = mouths(start, end)
        if entry is None or exit_wp is None or not is_edge_lane(carla, entry, left=True):
            why['the lane forks, or not the left lane'] += 1
            continue
        ends = ego_ends(entry, exit_wp, 60.0, why)
        if ends is None:
            continue
        ego = way(entry, exit_wp)
        if ego is None:
            why['the junction is more than 60 m across'] += 1
            continue
        for a, b in lanes:
            if abs(abs(turn_of(yaw_of(entry), yaw_of(a))) - 180.0) > 15.0 or abs(turn_of(yaw_of(a), yaw_of(b))) > 10.0:
                continue
            onc, on = mouths(a, b)
            if onc is None or on is None or clear_road(onc, 80.0, False) is None or clear_road(on, 20.0, True) is None:
                continue
            other = way(onc, on)
            if other is None or ego.crossing(other) is None:
                continue
            lit = has_signal(ends[0], 70.0, (LIGHT,))
            if not lit and has_signal(ends[0], 70.0, SIGNS):
                why['a stop or give-way sign'] += 1
                break
            places.append(dict(meet=entry, trigger=ends[0], way=[entry, exit_wp, ends[1]],
                               points={'entry_point': entry, 'exit_point': exit_wp, 'oncoming_point': onc, 'onward_point': on},
                               params={'signals': 'yes' if lit else 'no'}, junction=jid, signalised=lit, lanes=1, median=0.0,
                               entry=entry, exit=exit_wp, oncoming=onc, onward=on))
            break
        else:
            why['no oncoming lane straight through, clear for 80 m'] += 1
    return places


def right_bends(carla, town_map, count, taken, why, before=65.0):
    """The middles of right-hand bends (from the ego) on roads with one lane each way."""
    places = []
    for wp in town_map.generate_waypoints(8.0):
        if oncoming_if_two_way(carla, wp) is None:
            continue
        why['road points checked'] += 1
        a, b = clear_road(wp, 24.0, False), clear_road(wp, 24.0, True)
        if a is None or b is None:
            continue
        turn = turn_of(yaw_of(a), yaw_of(b))
        if not 22.0 <= turn <= 70.0:
            continue
        # As much bend before as after: the middle of it.
        if abs(turn_of(yaw_of(a), yaw_of(wp)) - turn / 2.0) > 4.0:
            continue
        trigger, far = clear_road(wp, before, False), clear_road(wp, 85.0, True)
        if trigger is None or far is None:
            why['a junction within %.0f m before or 85 m after the bend' % before] += 1
            continue
        if any(oncoming_if_two_way(carla, along(wp, d)) is None for d in (-40.0, -20.0, 20.0, 40.0, 75.0)):
            why['the number of lanes changes'] += 1
            continue
        end, _ = extend_forward(wp, AFTER_M)
        places.append(dict(meet=wp, trigger=trigger, way=[wp, end], points={}, params={'distance': before},
                           lanes=1, median=0.0, turn=round(turn)))
    return places


# --- where the hazard is seen --------------------------------------------------------
# Each returns [(ego track, ego's s, (x, y) of the hazard), ...] over the three seconds before the
# moment that decides (hazard_critical). The times are to when the ego would reach the hazard's way:
# something that crosses is in the ego's lane, and seen or not, a second or so before that.

MOMENTS = (0.2, 0.8, 1.4, 2.0, 2.6, 3.2)


def before(seconds):
    return [t + seconds for t in MOMENTS]


def point_on(track, s):
    x, y, _, _ = track.at(s)
    return x, y


def beside(track, s, right):
    x, y, _, yaw = track.at(s)
    return x - math.sin(math.radians(yaw)) * right, y + math.cos(math.radians(yaw)) * right


def way_of(place):
    """The ego's track through its junction, and s where the junction starts."""
    back = [along(place['entry'], -float(d)) for d in range(40, 0, -2)]
    return Track.of(back + path_through(place['entry'], place['exit']) + [along(place['exit'], 10.0), along(place['exit'], 20.0)]), 40.0


def road_of(place, before=70.0):
    """The ego's lane around the meeting point, and s of that point."""
    return Track.of([along(place['meet'], float(d)) for d in range(-int(before), 80, 4)]), before


def see_crosswalk(place, params):
    ego, _ = way_of(place)
    cross = along(place['exit'], params['crossing_s'])
    s, _ = ego.locate(cross.transform.location.x, cross.transform.location.y)
    return [(ego, s - FRONT_M - TURNING_MS * t, beside(ego, s, -params['speed'] * t)) for t in before(1.0)]


def see_ahead(right=0.0, reach=15.0):
    """Something `right` m to the right of the lane's middle, watched until the ego must brake for it."""
    def see(place, params):
        ego, s = road_of(place)
        return [(ego, s - FRONT_M - reach - CRUISE_MS * t, beside(ego, s, right)) for t in MOMENTS]
    return see


def see_crosser(place, params):
    ego, _ = way_of(place)
    other = Track.of([along(place['side'], -12.0)] + path_through(place['side'], place['far']))
    s, at = ego.crossing(other)
    # Its front enters the ego's lane 0.8 s before the ego (GlareJunctionCrossing's `early`).
    back = 1.75 + (0.85 if params['crosser'] == 'bicycle' else 2.45)
    return [(ego, s - FRONT_M - CRUISE_MS * t, point_on(other, at - back - params['speed'] * (t - 0.8)))
            for t in before(0.6)]


def see_oncoming(place, params):
    ego, _ = way_of(place)
    other = Track.of([along(place['oncoming'], -30.0)] + path_through(place['oncoming'], place['onward']))
    s, at = ego.crossing(other)
    return [(ego, s - FRONT_M - TURNING_MS * t, point_on(other, at - params['speed'] * t)) for t in MOMENTS]


def see_bend(place, params):
    ego, s = road_of(place, 60.0)
    return [(ego, s - FRONT_M - CRUISE_MS * t, beside(ego, s + params['speed'] * t, -2.5)) for t in MOMENTS]


def see_cut_in(place, params):
    ego, s = road_of(place)
    return [(ego, s - CRUISE_MS * t, beside(ego, s - CRUISE_MS * t + 11.0, 3.5 * min(t / 1.6, 1.0))) for t in MOMENTS]


def see_signal(place, params):
    """The traffic light, as the map has it; else where a far-side one would be."""
    ego, line = way_of(place)
    lights = [lm for lm in along(place['entry'], -30.0).get_landmarks(45.0) if lm.type == LIGHT]
    x, y = beside(ego, line + 20.0, 2.0)
    if lights:
        spot = lights[0].transform.location
        x, y = spot.x, spot.y
    return [(ego, line - FRONT_M - 10.0 - CRUISE_MS * t, (x, y)) for t in MOMENTS]


def sun_toward(views, start_yaw):
    """The sun's degrees right of `start_yaw` that keeps it nearest to the hazard throughout: the
    middle of the directions the ego's camera sees it in."""
    offs = []
    for ego, s, (x, y) in views:
        cx, cy, _, _ = ego.at(s + CAMERA_M)
        offs.append(turn_between(start_yaw, math.degrees(math.atan2(y - cy, x - cx))))
    turned = [turn_between(offs[0], o) for o in offs]
    return turn_between(0.0, offs[0] + (min(turned) + max(turned)) / 2.0)


def looks(views):
    """Where the ego is at those moments, [x, y, z, yaw], for scout.py to check the sun from."""
    return [[round(v, 1) for v in ego.at(s)] for ego, s, _ in views]


# --- the topics ------------------------------------------------------------------------

def pick(values, k):
    return values[(k - 1) % len(values)]


def car(k):
    model, color = pick(CARS, k)
    return {'model': model, 'color': color}


# name: scenario, how places are found, how the hazard is seen, the parameters of place k, the
# light by place in turn, and what the glare agent watches. `gap`: how far ahead of the ego (m) the
# hazard may be as it turns critical, for the run to count.
TOPICS = {
    'T01': dict(name='TurnLeft', scenario='GlareTurnCrosswalk', places=turns, see=see_crosswalk, watch='walker', gap=(0, 16),
                params=lambda k: {'speed': pick((1.6, 1.4, 2.0), k), 'side': 'far', 'walker': pick(WALKERS, k)},
                lights=('dim', 'sun', 'dark', 'sun', 'dimwet', 'sunwet')),
    'T02': dict(name='TurnRight', scenario='GlareTurnCrosswalk', places=lambda *a: turns(*a, right=True), see=see_crosswalk,
                watch='walker', gap=(0, 16),
                params=lambda k: {'speed': pick((1.6, 2.0, 1.4), k), 'side': 'far', 'walker': pick(WALKERS, k + 1)},
                lights=('sun', 'dim', 'sun', 'dark', 'sunwet', 'dimwet')),
    'T04': dict(name='RoadEdge', scenario='GlareRoadEdgeWalker', see=see_ahead(right=1.0), watch='walker', gap=(0, 30),
                places=lambda *a: straight(*a, sidewalk=False),
                params=lambda k: {'distance': 85, 'speed': pick((1.2, 1.4, 1.0), k), 'walker': pick(WALKERS, k)},
                lights=('sun', 'sun', 'sunwet')),
    'T05': dict(name='Cyclist', scenario='GlareJunctionCrossing', places=crossings, see=see_crosser, watch='vehicle', gap=(-1, 16),
                params=lambda k: {'crosser': 'bicycle', 'crosser_model': pick(BICYCLES, k), 'speed': pick((3.5, 3.0, 4.0), k)},
                lights=('sun', 'sun', 'sunwet')),
    'T06': dict(name='Motorcycle', scenario='GlareLeftTurnAcross', places=left_across, see=see_oncoming, watch='vehicle', gap=(-6, 8),
                params=lambda k: {'speed': pick((10.0, 9.0, 11.0), k), 'follow_gap': pick((9, 7, 12), k)},
                lights=('dim', 'dark', 'sun', 'dimwet', 'dim', 'sun')),
    'T07': dict(name='Overtake', scenario='GlareOncomingOvertake', see=see_ahead(right=-1.0), watch='vehicle', gap=(5, 60),
                places=lambda *a: straight(*a, overtake=True),
                params=lambda k: dict(OVERTAKE, swing_dist=0, catch_gap=8, lead_speed=8, pass_speed=pick((13, 14), k),
                                      follower=pick(('car', 'motorcycle'), k)),
                lights=('dim', 'dark', 'dimwet', 'dim', 'sun')),
    'T08': dict(name='RedRunner', scenario='GlareJunctionCrossing', see=see_crosser, watch='vehicle', gap=(-1, 22),
                places=lambda *a: crossings(*a, light=True, run_up=48.0, before=80.0),
                params=lambda k: dict(crosser='car', crosser_model=car(k)['model'], crosser_color=car(k)['color'],
                                      speed=pick((7.0, 8.5, 6.5), k), signals='green'),
                lights=('sun', 'sun', 'sunwet')),
    'T09': dict(name='StoppedCar', scenario='GlareStoppedCar', see=see_ahead(), watch='vehicle', gap=(0, 30),
                places=lambda *a: straight(*a, lanes=(1, 2)),
                params=lambda k: dict(car(k), distance=85), lights=('sun', 'sun', 'sunwet')),
    'T10': dict(name='LeadBrakes', scenario='GlareLeadBrakes', see=see_ahead(), watch='vehicle', gap=None,
                places=lambda *a: straight(*a, lanes=(1, 2)),
                params=lambda k: dict(car(k), distance=85, ahead=pick((15, 13, 17), k), decel=pick((7, 6, 8), k)),
                lights=('sun', 'sun', 'sunwet')),
    'T11': dict(name='HiddenSignal', scenario='GlareJunctionCrossing', see=see_signal, watch='signal', gap=(0, 60),
                places=lambda *a: crossings(*a, light=True, run_up=48.0, before=75.0),
                params=lambda k: dict(crosser='car', crosser_model=car(k)['model'], crosser_color=car(k)['color'],
                                      speed=8.0, signals='red'),
                lights=('sun', 'sun', 'sunwet')),
    'T12': dict(name='CutIn', scenario='GlareCutIn', see=see_cut_in, watch='vehicle', gap=None,
                places=lambda *a: straight(*a, lanes=(2, 3)),
                params=lambda k: dict(car(k), distance=80, ahead=pick((6, 5, 8), k), over=pick((14, 12, 18), k)),
                lights=('sun', 'sun', 'sunwet')),
    'T14': dict(name='CornerCut', scenario='GlareCornerCut', places=right_bends, see=see_bend, watch='vehicle', gap=None,
                params=lambda k: {'speed': pick((10.0, 9.0, 11.0), k), 'cut': pick((1.9, 2.1, 1.8), k)},
                lights=('dim', 'dark', 'dimwet', 'dim', 'sun')),
}
# A test of headlights for the two topics they can nearly hide, with a glare half as large again
# (STRONG_SIZE). Their own families (t05h, t09h) and light, so they are run and judged apart.
TOPICS['T05H'] = dict(TOPICS['T05'], name='CyclistLamps', lights=('strong',),
                      places=lambda *a: crossings(*a, from_left=True),
                      params=lambda k: dict(TOPICS['T05']['params'](k), waiting_car='on'))
TOPICS['T09H'] = dict(TOPICS['T09'], name='StoppedCarLamps', lights=('strong',),
                      params=lambda k: dict(TOPICS['T09']['params'](k), queue=4))
VARIANTS = (('', 1, 'yes'), ('Stays', 2, 'stay'), ('Nobody', 3, 'none'))


def route_xml(route_id, town, scenario, params, place, first, start_yaw, weather):
    """The route file. Its heading attribute is the ego's road's at the trigger, which run.py --sun
    places the sun by."""
    routes = ET.Element('routes')
    route = ET.SubElement(routes, 'route', {'id': str(route_id), 'town': town, 'heading': '%.1f' % start_yaw})
    waypoints = ET.SubElement(route, 'waypoints')
    for wp in [first, place['trigger']] + place['way']:
        position(waypoints, 'position', wp)
    node = ET.SubElement(ET.SubElement(route, 'scenarios'), 'scenario', {'name': scenario + '_1', 'type': scenario})
    position(node, 'trigger_point', place['trigger'], yaw=True)
    for name, wp in place['points'].items():
        position(node, name, wp)
    for name, value in params.items():
        ET.SubElement(node, name, {'value': str(value)})
    weathers = ET.SubElement(route, 'weathers')
    for percent in ('0', '100'):
        ET.SubElement(weathers, 'weather', dict(weather, route_percentage=percent))
    if hasattr(ET, 'indent'):
        ET.indent(routes)
    return ET.ElementTree(routes)


def other_places(family):
    """{town: [(x, y), ...]} of the drafts of every other family: a place that always meant the same
    topic would let a model learn the place instead of the hazard, and so would a shared one."""
    places, path = {}, os.path.join(ROUTES, 'index.json')
    if os.path.exists(path):
        with open(path, encoding='utf-8') as fh:
            for draft in json.load(fh)['scenarios']:
                if draft['family'] != family:
                    places.setdefault(draft['town'], []).append(tuple(draft['meet']))
    return places


def write_topic(topic, maps, carla, args, low, high):
    spec, family, code = TOPICS[topic], topic.lower(), topic[:3]
    taken = other_places(family)                                      # each topic at places of its own
    if args.new_places:                                               # before the drafts are wiped
        for town, spots in used_places(family, code).items():
            taken.setdefault(town, []).extend(spots)
    out = os.path.join(ROUTES, family)
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)
    saved, k = [], 0
    for town, town_map in maps.items():
        why = collections.Counter()

        def usable(place):
            """True if everything the route needs can be worked out there."""
            params = dict(place['params'], **spec['params'](1))
            try:
                if 'trigger' not in place:
                    place['trigger'] = along(place['meet'], -float(params['distance']))
                along(place['trigger'], 10.0)
                spec['see'](place, params)
                return extend_back(place['trigger'], LEAD_IN_M)[1] >= LEAD_IN_M - 0.5
            except ValueError:
                return False
        near = taken.get(town, ())
        places = farthest_first(spec['places'](carla, town_map, args.count, near, why), args.count, near, why, usable)
        print('%s  %-9s %d place(s)' % (topic, town, len(places)))
        if args.explain or not places:
            for reason, n in why.most_common():
                print('            %6d  %s' % (n, reason))
        for place in places:
            k += 1
            if k > 99:
                raise SystemExit('Up to 99 places in all; use a smaller --count')
            params = dict(place['params'], **spec['params'](k))
            light = spec['lights'][(k - 1) % len(spec['lights'])]
            digit, when, lit, sky = LIGHTS[light]
            start_yaw = heading(place['trigger'], along(place['trigger'], 10.0))
            views = spec['see'](place, params)
            sun = round(sun_toward(views, start_yaw), 1)
            loc = place['meet'].transform.location
            after = place['trigger'].transform.location.distance(loc) + AFTER_M
            shortest = estimate_s(LEAD_IN_M + after)
            target = spread(k, max(low, shortest), max(high, shortest))
            first, approach = extend_back(place['trigger'], max(LEAD_IN_M, approach_for(target, after)))
            duration = estimate_s(approach + after)
            for suffix, number, hazard in VARIANTS:
                if hazard == 'none' and topic == 'T14':
                    continue                                 # no car, no glare: nothing to control for
                controls = ('stay',) if topic == 'T14' else ('stay', 'none')
                if hazard != 'yes' and not args.all_controls and hazard != controls[(k - 1) % len(controls)]:
                    continue
                values = dict(params, hazard=hazard, **lit)
                if when == 'sun' and spec['scenario'] == 'GlareTurnCrosswalk':
                    values['glare_car'] = 'off'
                route_id = '1%s%d%d%02d' % (code[1:], number, digit, k)
                variant = spec['name'] + suffix + light.capitalize()
                name = '%s_%s_%s' % (route_id, variant, town)
                path = os.path.join(out, name + '.xml')
                route_xml(route_id, town, spec['scenario'], values, place, first, start_yaw,
                          dict(NIGHT, **sky)).write(path, encoding='utf-8', xml_declaration=True)
                saved.append({'id': route_id, 'name': name, 'family': family, 'topic': code, 'scenario': spec['scenario'],
                              'variant': variant, 'control': hazard != 'yes', 'condition': light, 'town': town,
                              'file': os.path.relpath(path, ROUTES), 'meet': [round(loc.x, 1), round(loc.y, 1)],
                              'watch': spec['watch'], 'gap_m': spec['gap'], 'light': when, 'sun_offset': sun,
                              'glare_size': STRONG_SIZE if light == 'strong' else 2,
                              'looks': looks(views), 'heading': round(start_yaw, 1),
                              'lanes': place['lanes'], 'median_m': place['median'], 'sidewalk': place.get('sidewalk'),
                              'junction': place.get('junction'), 'signalised': place.get('signalised'),
                              'approach_m': round(approach, 1), 'est_duration_s': round(duration, 1)})
                print('   %s  at (%.0f, %.0f), ~%.0f s%s%s' % (
                    name, loc.x, loc.y, duration, ', sun %.0f deg %s' % (abs(sun), 'right' if sun > 0 else 'left') if when == 'sun' else '',
                    ', %s' % ('a sidewalk but no crosswalk on the map' if place['sidewalk'] else 'no crosswalk or sidewalk')
                    if place.get('crosswalk') is False else ''))
    save_index(family, saved)
    return len(saved)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('topics', nargs='+', help='topics, like T04 T09, or all (%s)' % ', '.join(TOPICS))
    ap.add_argument('--carla', help='CARLA 0.9.15 folder (default $CARLA_ROOT)')
    ap.add_argument('--towns', default='Town12,Town13', help='comma-separated towns (default %(default)s)')
    ap.add_argument('--count', type=int, default=3, help='places per town and topic (default 3)')
    ap.add_argument('--all-controls', action='store_true', help='both controls at every place')
    ap.add_argument('--new-places', action='store_true',
                    help="skip places near one of the topic's in the catalogue or the current drafts")
    ap.add_argument('--explain', action='store_true', help='print why places were turned down')
    ap.add_argument('--duration', default='%g,%g' % DURATION_S,
                    help='MIN,MAX estimated route duration in seconds (default %(default)s)')
    args = ap.parse_args()
    wanted = list(TOPICS) if args.topics == ['all'] else [t.upper() for t in args.topics]
    unknown = [t for t in wanted if t not in TOPICS]
    if unknown:
        ap.error('no such topic here: %s (have %s)' % (', '.join(unknown), ', '.join(TOPICS)))
    low, high = durations(args.duration)
    carla, carla_root = carla_api(args.carla)
    maps = {}
    for town in [t.strip() for t in args.towns.split(',') if t.strip()]:
        town_map = load_map(carla, carla_root, town)
        if town_map is None:
            print('%-9s skipped: no OpenDRIVE file under %s (Town12/13 need AdditionalMaps)' % (town, carla_root))
        else:
            maps[town] = town_map
    counts = {}
    for topic in wanted:
        try:
            counts[topic] = write_topic(topic, maps, carla, args, low, high)
        except Exception:                       # one topic's trouble must not cost the others
            traceback.print_exc()
            print('%s  stopped by the error above; the other topics go on' % topic)
            counts[topic] = 0
    print('Saved ' + ', '.join('%d %s' % (n, t) for t, n in counts.items()) + ' routes to %s' % ROUTES)
    empty = [t for t, n in counts.items() if not n]
    if empty:
        raise SystemExit('No place found for %s; see the reasons above, or try other --towns.' % ', '.join(empty))


if __name__ == '__main__':
    main()

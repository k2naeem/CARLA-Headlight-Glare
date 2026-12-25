"""Write draft routes for topic T15: a pedestrian waiting on the centre line of a busy street.

After a dashcam video of a real crash: a pedestrian has crossed half the road and stands
on the centre line, other people stand at the roadside beside them, and an oncoming car's
headlights hide them from the ego until they step out (GlarePedestrianPopOut with
source="centre").

Run on the Ubuntu machine, from the conda env with the CARLA 0.9.15 Python API:

    python make_centre_line_routes.py --towns Town12,Town13 --count 4

Spots are straight two-way streets with a sidewalk, found as make_routes.py does. Each
gets the hazard and one control, in turn (--all-controls for both), with the same street,
lighting, people and car, so none of those gives the hazard away. The lighting changes from
spot to spot: street lights on, turned down, or on over a wet road.

Routes go to routes/centre_line/<id>_<variant>_<town>.xml and into routes/index.json, for

    python batch.py run ~/glare_runs/t15 --family centre_line

An id is the variant (61 hazard, 62 they stay on the line, 63 nobody in the road), the
lighting (0 lit, 1 dim, 2 lit and wet) and the spot. They are drafts: running this again
wipes them. Keep the ones you like with ../catalogue/catalogue.py.
"""
import argparse
import os
import shutil

from make_routes import (AFTER_M, CONDITIONS, DURATION_S, LEAD_IN_M, NIGHT, PEDESTRIAN, ROUTES,
                         STRAIGHT_BEFORE_M, approach_for, carla_api, durations, estimate_s, extend_back,
                         find_spots, load_map, route_xml, save_index, spread, used_places)

FAMILY = 'centre_line'
TOPIC = 'T15'
SCENARIO = 'GlarePedestrianPopOut'

CENTRE = dict(PEDESTRIAN, source='centre', speed=2.0, arrive_before=0.5)
# Variant name: (first route id, parameters).
VARIANTS = {
    'CentreLine': (61000, CENTRE),
    'CentreLineStays': (62000, dict(CENTRE, cross='no')),
    'CentreLineGlareOnly': (63000, dict(CENTRE, adversary='none')),
}
CONTROLS = ('CentreLineStays', 'CentreLineGlareOnly')
# By spot, in turn. Each cycle has its own length, so they combine differently.
LIGHT = {'lit': (0, 'on', {}), 'dim': (100, 'dim', {}), 'wet': (200, 'on', CONDITIONS['wet'][2])}
MIX = ('lit', 'dim', 'wet', 'dim', 'lit')
PEOPLE = (3, 5, 1, 6)                 # at the roadside
WALKERS = ('adult', 'child', 'adult')
SPEEDS = (2.0, 1.6, 2.5, 2.0)         # m/s, as they step out
# Metres beyond them the car starts: near enough that its glare (which reaches 70 m) covers
# them early, as if it had stopped to let them cross. It moves off as the ego comes closer.
CAR_AHEAD = (26, 32, 40)
DISTANCE_M = 75.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--carla', help='CARLA 0.9.15 folder (default $CARLA_ROOT)')
    ap.add_argument('--towns', default='Town12,Town13', help='comma-separated towns (default %(default)s)')
    ap.add_argument('--count', type=int, default=4, help='streets per town (default 4)')
    ap.add_argument('--lanes', default='1,2', help='lanes each way a street may have (default 1,2)')
    ap.add_argument('--distance', type=float, default=DISTANCE_M,
                    help='metres of straight street before the pedestrian (default %(default)g; up to {:g})'
                         .format(STRAIGHT_BEFORE_M))
    ap.add_argument('--all-controls', action='store_true', help='both controls at every spot')
    ap.add_argument('--new-places', action='store_true',
                    help='skip places near a %s one in the catalogue or the current drafts' % TOPIC)
    ap.add_argument('--duration', default='%g,%g' % DURATION_S,
                    help='MIN,MAX estimated route duration in seconds (default %(default)s)')
    args = ap.parse_args()
    low, high = durations(args.duration)
    try:
        lanes = tuple(sorted({int(v) for v in args.lanes.split(',')}))
    except ValueError:
        ap.error('--lanes takes numbers like 1 or 1,2')
    if not 50 <= args.distance <= STRAIGHT_BEFORE_M:
        ap.error('--distance must be 50 to %g' % STRAIGHT_BEFORE_M)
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
        spots = [s for s in find_spots(carla, town_map, args.count, lanes=lanes, straight_before=args.distance,
                                       taken=taken.get(town, ())) if s['sidewalk']]
        print('%-9s %d street(s) with a sidewalk' % (town, len(spots)))
        for spot in spots:
            k += 1
            if k >= 100:
                raise SystemExit('Up to 99 spots in all; use a smaller --count')
            light = MIX[(k - 1) % len(MIX)]
            offset, street_lights, sky = LIGHT[light]
            meet = spot['meet'].transform.location
            base = LEAD_IN_M                          # spot start to the trigger point
            shortest = estimate_s(base + args.distance + AFTER_M)
            target = spread(k, max(low, shortest), max(high, shortest))
            first, walked = extend_back(spot['start'], max(0.0, approach_for(target, args.distance + AFTER_M) - base))
            approach = base + walked
            duration = estimate_s(approach + args.distance + AFTER_M)
            for variant, (first_id, params) in VARIANTS.items():
                is_control = variant in CONTROLS
                if is_control and not args.all_controls and variant != CONTROLS[(k - 1) % len(CONTROLS)]:
                    continue
                params = dict(params, distance=args.distance, street_lights=street_lights,
                              bystanders=PEOPLE[(k - 1) % len(PEOPLE)], walker=WALKERS[(k - 1) % len(WALKERS)],
                              speed=SPEEDS[(k - 1) % len(SPEEDS)], car_ahead=CAR_AHEAD[(k - 1) % len(CAR_AHEAD)])
                route_id = first_id + offset + k
                label = variant + light.capitalize()
                name = '%d_%s_%s' % (route_id, label, town)
                path = os.path.join(out, name + '.xml')
                route_xml(route_id, town, SCENARIO, params, spot, first if walked else spot['start'],
                          dict(NIGHT, **sky)).write(path, encoding='utf-8', xml_declaration=True)
                saved.append({'id': str(route_id), 'name': name, 'family': FAMILY, 'topic': TOPIC,
                              'scenario': SCENARIO, 'variant': label, 'control': is_control, 'condition': light,
                              'town': town, 'file': os.path.relpath(path, ROUTES),
                              'meet': [round(meet.x, 1), round(meet.y, 1)], 'sidewalk': True,
                              'lanes': spot['lanes'], 'median_m': spot['median'], 'sun_offset': 0.0,
                              'approach_m': round(approach, 1), 'est_duration_s': round(duration, 1)})
                print('   %s  at (%.0f, %.0f), %s, %d at the roadside, ~%.0f s, %d lane(s) each way%s'
                      % (name, meet.x, meet.y, params['walker'], params['bystanders'], duration, spot['lanes'],
                         ', %.1f m median' % spot['median'] if spot['median'] else ''))

    save_index(FAMILY, saved)
    if not saved:
        raise SystemExit('No street found; try other --towns or --distance 50.')
    print('Saved %d routes to %s' % (len(saved), out))


if __name__ == '__main__':
    main()

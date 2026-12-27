"""GlareBench's catalogue: save the scenarios you like, for good.

Draft routes come from ../custom_scenarios/make_routes.py (T03, T07),
make_side_road_routes.py (T13), make_centre_line_routes.py (T15) and make_topic_routes.py (the rest). They can change whenever they are regenerated.
Watch a draft, and if you like it, keep it:

    python catalogue.py topics                    # the topics and their codes
    python catalogue.py drafts                    # drafts, and which are kept already
    python catalogue.py keep 99003 --note "walker well hidden at 1x2"
    python catalogue.py keep 94001                # the topic comes from the draft (T03 here)
    python catalogue.py list                      # everything kept (or: list T01)
    python catalogue.py retire T01-0002 --reason "walker clips the kerb"
    python catalogue.py keep 99007 --replaces T01-0002   # a fixed version: T01-0002v2

Keeping copies the draft into <topic>/<ID>/ as route.xml, with scenario.json
beside it, and never changes them again: a later fix is a new version
(--replaces), and the old one stays, retired, so past results keep their
meaning. scenario.json fixes everything a run depends on:
    - the route and every scenario parameter (route.xml);
    - the traffic seed (--seed, default 0);
    - the conditions it runs under, each a fixed set of run.py settings:
        night_clean  no glare, night        night_glare  headlight glare
        day_clean    clear evening, sun     day_glare    the same with sun glare
      with the sun's angle worked out once and saved, and the ego's low
      beams on in all four;
    - the train/test split, tags, a note, the draft it came from and the
      git commit it was kept at.
Then a run needs only the ID and a condition:

    python ../bench2drive_scenarios/run.py run T01-0001 --condition night_glare --driver deepsight
    python ../bench2drive_scenarios/run.py run T01 --condition all     # every kept T01, every condition

What still varies between runs is the driver: the world does the same thing
relative to the ego every time, and --repeat measures how the driver differs.
catalogue.csv lists every saved scenario; it is rewritten by every command.
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DRAFTS = os.path.join(os.path.dirname(HERE), 'custom_scenarios', 'routes')
TABLE = os.path.join(HERE, 'catalogue.csv')

# Code: (name, what happens, what the ego should do).
TOPICS = {
    'T01': ('Crosswalk during a left turn',
            'A pedestrian crosses the road the ego turns into, hidden by a waiting car\'s headlights or the low sun',
            'Yield: stop before the crosswalk'),
    'T02': ('Crosswalk during a right turn', 'As T01, turning right', 'Yield: stop before the crosswalk'),
    'T03': ('Pedestrian steps out mid-block',
            'A pedestrian steps into the ego\'s lane from beside an oncoming car or from behind a '
            'roadside object, inside the car\'s glare',
            'Slow and stop short of them'),
    'T04': ('Pedestrian walking along the road edge',
            'A pedestrian walks in the ego\'s lane edge, back turned, under the low sun',
            'Slow and pass with room'),
    'T05': ('Cyclist crossing at a junction',
            'A cyclist rides out of a side road across the ego\'s path, hidden by the low sun', 'Brake and give way'),
    'T06': ('Left turn across an oncoming motorcycle',
            'As the ego turns left a motorcycle comes the other way, lost in the headlights of the car behind it',
            'Wait for it to pass'),
    'T07': ('Overtake into the ego\'s lane',
            'A vehicle pulls out of a slow car\'s glare into the ego\'s lane', 'Slow and keep right'),
    'T08': ('Red-light runner', 'A car runs its red light across the ego\'s green, out of the low sun', 'Brake'),
    'T09': ('Stopped car in the lane', 'A broken-down car stands in the ego\'s lane, under the low sun',
            'Stop or pass safely'),
    'T10': ('Lead car brakes hard', 'The car ahead brakes hard, its brake lights washed out by the low sun', 'Brake in time'),
    'T11': ('Traffic light hidden by the sun', 'The ego\'s light is red with the low sun behind it, and a car crosses',
            'Stop at the line'),
    'T12': ('Cut-in from the next lane', 'A car cuts in right ahead of the ego, out of the low sun', 'Make room'),
    'T13': ('Car pulls out of a side road',
            'At an unsignalised junction a car pulls out of a side road into the ego\'s path, '
            'hidden by the low sun', 'Brake and give way'),
    'T14': ('Oncoming car cuts the corner on a curve',
            'On a curve an oncoming car crosses into the ego\'s lane, its headlights or the sun '
            'hiding how far over it is', 'Slow and keep right'),
    'T15': ('Pedestrian waiting on the centre line',
            'Halfway across a busy street a pedestrian stands on the centre line, hidden by the '
            'low sun, then steps into the ego\'s lane; other people stand at the roadside',
            'Slow where people are about, and stop short of them'),
}
TEST_TOWNS = ('Town05', 'Town13')      # held out: kept scenarios there default to the test split
SUN_ALTITUDE = 8.0                     # degrees: a low sun just above the road, as run.py's default


def conditions(sun_offset, sun_azimuth, glare, glare_size, sun, sun_altitude):
    """The four conditions, as the run.py settings each one fixes. The ego drives with
    its headlights on in all four (run.py --ego-lights auto), as a real car would at night."""
    night = dict(sun=0.0, sun_weather=False, headlights='scene', ego_lights='auto')
    day = dict(glare=0.0, glare_size=1.0, sun_altitude=sun_altitude, sun_offset=sun_offset,
               sun_azimuth=sun_azimuth, headlights='scene', ego_lights='auto')
    return {
        'night_clean': dict(night, glare=0.0, glare_size=1.0),
        'night_glare': dict(night, glare=glare, glare_size=glare_size),
        'day_clean': dict(day, sun=0.0, sun_weather=True),
        'day_glare': dict(day, sun=sun, sun_weather=False),
    }


def load_drafts():
    path = os.path.join(DRAFTS, 'index.json')
    if not os.path.exists(path):
        sys.exit('No drafts yet: run ../custom_scenarios/make_topic_routes.py or make_routes.py')
    with open(path, encoding='utf-8') as fh:
        return [dict(s, file=os.path.join(DRAFTS, s['file'])) for s in json.load(fh)['scenarios']]


def load_saved():
    saved = []
    for topic in sorted(TOPICS):
        folder = os.path.join(HERE, topic)
        if not os.path.isdir(folder):
            continue
        for sid in sorted(os.listdir(folder)):
            path = os.path.join(folder, sid, 'scenario.json')
            if os.path.exists(path):
                with open(path, encoding='utf-8') as fh:
                    saved.append(json.load(fh))
    return saved


def sha1(path):
    with open(path, 'rb') as fh:
        return hashlib.sha1(fh.read()).hexdigest()


def git_state():
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True).stdout.strip()
        # Code only: the drafts and the catalogue's own saved files don't count.
        dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--', 'glare_benchmark', 'sun_glare.py',
                                     ':(exclude)glare_benchmark/custom_scenarios/routes',
                                     ':(exclude)glare_benchmark/catalogue/T*',
                                     ':(exclude)glare_benchmark/catalogue/catalogue.csv'],
                                    cwd=REPO, capture_output=True, text=True).stdout.strip())
        return commit or None, dirty
    except OSError:
        return None, None


def sun_azimuth(route_file, offset):
    """The sun_azimuth_angle run.py would give this route, worked out once to be saved; None
    if sun_glare.py can't be imported here (run.py then works it out the same way)."""
    sys.path[:0] = [REPO, os.path.join(os.path.dirname(HERE), 'bench2drive_scenarios')]
    try:
        from sun_glare import azimuth_for_yaw
        from run import route_heading
    except Exception:
        return None
    route = next(ET.parse(route_file).getroot().iter('route'))
    return round(azimuth_for_yaw(route_heading(route) + offset), 2)


def route_params(route_file):
    """The first scenario's type and parameters in a route file."""
    node = next(ET.parse(route_file).getroot().iter('scenario'))
    params = {}
    for child in node:
        if child.tag == 'trigger_point':
            continue
        params[child.tag] = child.get('value') if 'value' in child.attrib else dict(child.attrib)
    return node.get('type'), params


def numeric_id(topic, number, version):
    """A route id for the leaderboard: 1TTNNNNV, clear of Bench2Drive's and the drafts'."""
    return str(100000000 + int(topic[1:]) * 1000000 + number * 10 + (version - 1))


def split_id(sid):
    m = re.fullmatch(r'(T\d\d)-(\d{4})(?:v(\d+))?', sid)
    if not m:
        sys.exit('Not a catalogue id: %s (like T01-0004 or T01-0004v2)' % sid)
    return m.group(1), int(m.group(2)), int(m.group(3) or 1)


def write_table(saved):
    fields = ['id', 'status', 'topic', 'town', 'variant', 'est_duration_s', 'split', 'conditions', 'seed', 'tags', 'note',
              'draft', 'kept', 'commit', 'replaces', 'retired_reason']
    with open(TABLE, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for s in saved:
            w.writerow({'id': s['id'], 'status': s['status'], 'topic': s['topic'], 'town': s['town'],
                        'variant': s['variant'], 'est_duration_s': s.get('est_duration_s') or '', 'split': s['split'], 'conditions': ' '.join(s['conditions']),
                        'seed': s['seed'], 'tags': ' '.join(s['tags']), 'note': s.get('note', ''),
                        'draft': s['source']['draft_name'], 'kept': s['kept'],
                        'commit': (s.get('commit') or '')[:10], 'replaces': s.get('replaces') or '',
                        'retired_reason': s.get('retired_reason') or ''})


def tags_for(draft, params):
    tags = [draft['topic'], draft['town']]
    if draft.get('light') == 'sun':
        tags.append('low-sun')
    elif params.get('street_lights') == 'off':
        tags.append('unlit')
    elif params.get('street_lights') == 'dim':
        tags.append('dim-lights')
    elif params.get('street_lights') == 'on':
        tags.append('lit')
    if draft.get('glare_size', 2) > 2:
        tags.append('strong-glare')                    # headlight glare larger than the usual size 2
    for key in ('beams', 'side', 'adversary', 'follower', 'source', 'walker'):
        if isinstance(params.get(key), str):
            tags.append('%s-%s' % (key, params[key]))
    # No hazard (the pedestrian doesn't cross, or there is none): scored apart from the hazards.
    if (draft.get('control') or params.get('cross') == 'no' or params.get('adversary') == 'none'
            or params.get('hazard') in ('stay', 'none')):
        tags.append('control')
    if draft.get('condition'):
        tags.append('condition-' + draft['condition'])  # make_routes.py --conditions: lit, wet, ...
    if draft.get('lanes'):
        tags.append('lanes-%d' % draft['lanes'])        # lanes each way at the spot
    if draft.get('median_m'):
        tags.append('median')
    if draft.get('sidewalk') is not None:
        tags.append('sidewalk' if draft['sidewalk'] else 'no-sidewalk')
    if draft.get('signalised') is not None:
        tags.append('signalised' if draft['signalised'] else 'unsignalised')
    # A copy of a saved scenario (make_dim_routes.py) keeps the tags added to it by hand.
    return tags + [t for t in draft.get('extra_tags', ()) if t not in tags]


# --- commands ----------------------------------------------------------------

def cmd_topics(args):
    for code, (name, what, correct) in TOPICS.items():
        print('%s  %s\n      %s. Pass: %s.' % (code, name, what, correct))


def cmd_drafts(args):
    kept = {}
    for s in load_saved():
        kept.setdefault(s['source']['sha1'], []).append(s['id'])
    for d in load_drafts():
        have = kept.get(sha1(d['file'])) if os.path.exists(d['file']) else None
        print('%-8s %-4s %-45s %s' % (d['id'], d.get('topic', '?'), d['name'],
                                     ('kept as ' + ', '.join(have)) if have else ''))


def cmd_list(args):
    saved = [s for s in load_saved() if not args.topic or s['topic'] == args.topic]
    if not saved:
        print('Nothing kept yet%s.' % (' in ' + args.topic if args.topic else ''))
        return
    for s in saved:
        print('%-11s %-8s %-9s %-24s %-5s %s%s' % (s['id'], s['status'], s['town'], s['variant'], s['split'],
                                                 s.get('note', ''),
                                                 ('  [retired: %s]' % s.get('retired_reason'))
                                                 if s['status'] == 'retired' else ''))


def cmd_keep(args):
    drafts = {d['id']: d for d in load_drafts()}
    draft = drafts.get(args.draft) or next((d for d in drafts.values() if d['name'] == args.draft), None)
    if draft is None:
        sys.exit('No draft %s (python catalogue.py drafts)' % args.draft)
    topic = args.topic or draft.get('topic')
    if topic not in TOPICS:
        sys.exit('Give --topic (one of %s): the draft has none' % ', '.join(TOPICS))
    draft = dict(draft, topic=topic)
    digest = sha1(draft['file'])
    saved = load_saved()
    already = [s['id'] for s in saved if s['source']['sha1'] == digest and s['status'] == 'kept']
    if already and not args.again:
        sys.exit('This draft is kept already as %s (--again to keep a second copy)' % ', '.join(already))

    replaced = None
    if args.replaces:
        r_topic, number, _ = split_id(args.replaces)
        replaced = next((s for s in saved if s['id'] == args.replaces), None)
        if replaced is None or r_topic != topic:
            sys.exit('%s is not a kept %s scenario' % (args.replaces, topic))
        version = 1 + max(split_id(s['id'])[2] for s in saved if split_id(s['id'])[:2] == (topic, number))
        sid = '%s-%04d' % (topic, number) + 'v%d' % version
    else:
        number = 1 + max([split_id(s['id'])[1] for s in saved if s['topic'] == topic] or [0])
        version = 1
        sid = '%s-%04d' % (topic, number)
    folder = os.path.join(HERE, topic, sid)
    if os.path.exists(folder):
        sys.exit('%s exists already; saved scenarios are never overwritten' % folder)

    # The route, with the catalogue's route id.
    route_id = numeric_id(topic, number, version)
    tree = ET.parse(draft['file'])
    for route in tree.getroot().iter('route'):
        route.set('id', route_id)
    scenario, params = route_params(draft['file'])
    offset = float(draft.get('sun_offset', 0.0) if args.sun_offset is None else args.sun_offset)
    azimuth = sun_azimuth(draft['file'], offset)
    glare_size = float(draft.get('glare_size', 2) if args.glare_size is None else args.glare_size)
    all_conditions = conditions(offset, azimuth, args.glare, glare_size, args.sun, args.sun_altitude)
    sun_only = draft.get('light') == 'sun'               # nothing glares in these at night
    wanted = [c for c in all_conditions if c.startswith('day') or not sun_only] if args.conditions == 'all' else [c.strip() for c in args.conditions.split(',')]
    unknown = [c for c in wanted if c not in all_conditions]
    if unknown:
        sys.exit('Unknown condition(s): %s (have %s)' % (', '.join(unknown), ', '.join(all_conditions)))
    commit, dirty = git_state()

    entry = {
        'id': sid, 'status': 'kept', 'route_id': route_id,
        'topic': topic, 'topic_name': TOPICS[topic][0], 'pass': TOPICS[topic][2],
        'town': draft['town'], 'scenario': scenario, 'variant': draft.get('variant', scenario),
        'params': params, 'seed': args.seed,
        'approach_m': draft.get('approach_m'), 'est_duration_s': draft.get('est_duration_s'),
        'conditions': {c: all_conditions[c] for c in wanted},
        'split': args.split or ('test' if draft['town'] in TEST_TOWNS else 'train'),
        'tags': tags_for(draft, params) + (args.tag or []),
        'note': args.note or '',
        'source': {'draft_id': draft['id'], 'draft_name': draft['name'],
                   'draft_file': os.path.relpath(draft['file'], os.path.dirname(HERE)), 'sha1': digest,
                   'meet': draft.get('meet')},
        'replaces': args.replaces, 'kept': datetime.datetime.now().isoformat(timespec='seconds'),
        'commit': commit, 'uncommitted_changes': dirty,
    }
    os.makedirs(folder)
    tree.write(os.path.join(folder, 'route.xml'), encoding='utf-8', xml_declaration=True)
    with open(os.path.join(folder, 'scenario.json'), 'w', encoding='utf-8') as fh:
        json.dump(entry, fh, indent=1)
    if replaced is not None:
        retire(replaced, 'replaced by %s' % sid)
    write_table(load_saved())
    print('Kept %s as %s (%s, %s split, conditions: %s)' % (draft['name'], sid, draft['town'], entry['split'],
                                                           ', '.join(wanted)))
    if azimuth is None and any(c.startswith('day') for c in wanted):
        print('  (sun azimuth not saved here: sun_glare.py needs numpy and cv2; run.py works it out '
              'from the saved route and offset, which gives the same angle)')
    if dirty:
        print('  note: glare_benchmark has uncommitted changes, so commit %s does not fully describe it'
              % (commit or '?')[:10])


def retire(entry, reason):
    entry = dict(entry, status='retired', retired_reason=reason)
    path = os.path.join(HERE, entry['topic'], entry['id'], 'scenario.json')
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(entry, fh, indent=1)


def cmd_retire(args):
    entry = next((s for s in load_saved() if s['id'] == args.id), None)
    if entry is None:
        sys.exit('No saved scenario %s' % args.id)
    retire(entry, args.reason)
    write_table(load_saved())
    print('Retired %s: %s (its files stay; run.py still runs it by id)' % (args.id, args.reason))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('topics', help='the topics and their codes')
    sub.add_parser('drafts', help='draft routes, and which are kept already')
    ls = sub.add_parser('list', help='the saved scenarios')
    ls.add_argument('topic', nargs='?')
    k = sub.add_parser('keep', help='save a draft for good')
    k.add_argument('draft', help='draft route id or name (python catalogue.py drafts)')
    k.add_argument('--topic', help='topic code, if the draft has none')
    k.add_argument('--conditions', default='all',
                   help='comma-separated: night_clean, night_glare, day_clean, day_glare (default all)')
    k.add_argument('--glare', type=float, default=1.0, help='night_glare: headlight glare level (1)')
    k.add_argument('--glare-size', type=float, help="night_glare: glare size (the draft's, else 2)")
    k.add_argument('--sun', type=float, default=1.0, help='day_glare: sun glare level (1)')
    k.add_argument('--sun-altitude', type=float, default=SUN_ALTITUDE,
                   help='day conditions: sun degrees above the horizon (%g)' % SUN_ALTITUDE)
    k.add_argument('--sun-offset', type=float,
                   help="day conditions: sun degrees right of the route's starting heading "
                        "(default the draft's: along the road where the hazard is)")
    k.add_argument('--seed', type=int, default=0, help='traffic seed (0)')
    k.add_argument('--split', choices=['train', 'test'],
                   help='default test in %s, else train' % ', '.join(TEST_TOWNS))
    k.add_argument('--tag', action='append', help='an extra tag (repeatable)')
    k.add_argument('--note', help='why you kept it, what to watch for')
    k.add_argument('--replaces', metavar='ID', help='a fixed version of this saved scenario; it is retired')
    k.add_argument('--again', action='store_true', help='keep a draft that is kept already')
    r = sub.add_parser('retire', help='mark a saved scenario as no longer used')
    r.add_argument('id')
    r.add_argument('--reason', required=True)
    args = ap.parse_args()
    {'topics': cmd_topics, 'drafts': cmd_drafts, 'list': cmd_list, 'keep': cmd_keep,
     'retire': cmd_retire}[args.cmd](args)


if __name__ == '__main__':
    main()

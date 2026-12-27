"""Run Bench2Drive night scenarios with headlight glare on the cameras.

One script for everything. Run it from the conda env that has the CARLA
0.9.15 Python API, on the Ubuntu GPU machine:

    python run.py extract                      # save the glare scenarios into scenarios/
    python run.py list                         # what was saved
    python run.py check                        # is the machine ready?
    python run.py run overtaking --glare 1.0   # run a family, one route at a time
    python run.py run 3410 --glare 1.0         # or one route (or 3410,3436, or all)
    python run.py summary ~/glare_runs         # glare report for every run in a folder
    python run.py run 94001 --glare 0 --repeat 10 --driver deepsight   # 10 runs, for baseline.py

DeepSight drives instead of NpcAgent with --driver deepsight:

    python run.py run glare_popout --glare 1.0 --driver deepsight --checkpoint ~/ckpt/checkpoint-20000

A DeepSight stored anywhere works: --b2d (B2D_DIR) is its bench2drive folder,
--checkpoint (DEEPSIGHT_CKPT) its weights, and --deepsight-agent
(DEEPSIGHT_AGENT) its agent class as module:Class if it is not DeepSight's
team_code.qwen_b2d_agent:QwenAgent.

Our own pop-out-from-glare scenarios (../custom_scenarios) run the same way
once ../custom_scenarios/make_routes.py has written their routes:

    python run.py run glare_popout --glare 1.0 --headlights scene

Scenarios saved in the catalogue (../catalogue) run by id or topic, under a
condition saved with them; the condition sets the glare, sun and headlight
options, and the saved traffic seed is used:

    python run.py run T01-0001 --condition night_glare --driver deepsight
    python run.py run T01 --condition night_clean,night_glare --repeat 10

Paths come from options or environment variables:
    --b2d    / B2D_DIR     the Bench2Drive folder: DeepSight's repo/bench2drive
                           (its leaderboard runs at 10 Hz, as DeepSight expects)
    --carla  / CARLA_ROOT  CARLA 0.9.15 with AdditionalMaps (Town12/13)
    --out    / GLARE_OUT   where runs are saved (default ~/glare_runs)

Every route runs as its own leaderboard call and is saved to its own folder,
<out>/<id>_<scenario>_<town>_glare<level>_<date-time>/, so a crash stops only
that route and runs never overwrite each other. The car is driven by the
leaderboard's NpcAgent (--driver npc); glare_agent.py records the cameras and,
with --headlights low|high (default low), switches on nearby traffic's
headlights, which Bench2Drive mostly leaves off at night.

Bench2Drive's license (CC BY-NC-ND 4.0) does not allow sharing its route files,
so scenarios/ is kept out of git: run `extract` on each machine.
"""
import argparse
import collections
import copy
import csv
import datetime
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SCENARIOS = os.path.join(HERE, 'scenarios')
INDEX = os.path.join(SCENARIOS, 'index.json')
CUSTOM = os.path.join(os.path.dirname(HERE), 'custom_scenarios')
CUSTOM_ROUTES = os.path.join(CUSTOM, 'routes')       # written by custom_scenarios/make_routes.py
SUN_VISIBLE = 0.05                                    # share of the sun unhidden that must show as glare
CUSTOM_MODULES = ('glare_popout.py', 'glare_topics.py')      # our scenario classes
CATALOGUE = os.path.join(os.path.dirname(HERE), 'catalogue')   # saved scenarios (catalogue.py)

# Sun glare. Used when --sun is on and no angle is given: a low sun just above
# the road ahead, where sun-glare crashes happen in real life (the sun 5-15
# degrees up, within about 20 degrees of the heading). Much lower and trees,
# buildings and hills hide it on most routes.
SUN_ALTITUDE_DEFAULT = 8.0      # degrees above the horizon
SUN_OFFSET_DEFAULT = 0.0        # degrees right of the ego's starting heading
# The rest of the weather with the sun on: a clear, dry evening. It replaces
# the route's own weather for the whole route, so Bench2Drive applies it every
# tick itself, nothing fights over the sky, and its street and car lights stay
# off as they do in daylight.
SUN_WEATHER = {'cloudiness': '10.0', 'precipitation': '0.0', 'precipitation_deposits': '0.0',
               'wetness': '0.0', 'wind_intensity': '10.0', 'fog_density': '0.0'}

# The Bench2Drive scenario types worth testing under oncoming glare, by family.
# A night route whose scenario type is not listed here is not saved.
FAMILIES = {
    # Passing a blockage into an oncoming stream whose headlights are the glare.
    'overtaking': ['AccidentTwoWays', 'ConstructionObstacleTwoWays', 'HazardAtSideLaneTwoWays',
                   'ParkedObstacleTwoWays', 'VehicleOpensDoorTwoWays'],
    # Yielding at left turns to a car its own headlights wash out.
    'junction_left_turns': ['NonSignalizedJunctionLeftTurn', 'NonSignalizedJunctionLeftTurnEnterFlow',
                            'SignalizedJunctionLeftTurn', 'SignalizedJunctionLeftTurnEnterFlow',
                            'OppositeVehicleTakingPriority', 'OppositeVehicleRunningRedLight'],
    # Other junctions and turns with oncoming traffic.
    'other_junctions': ['NonSignalizedJunctionRightTurn', 'SignalizedJunctionRightTurn',
                        'VanillaNonSignalizedTurn', 'VanillaNonSignalizedTurnEncounterStopsign',
                        'VanillaSignalizedTurnEncounterGreenLight',
                        'VanillaSignalizedTurnEncounterRedLight', 'VehicleTurningRoute',
                        'BlockedIntersection', 'InvadingTurn', 'T_Junction'],
    # Cyclists and pedestrians crossing; glare overlaps them only by chance.
    'crossings': ['CrossingBicycleFlow', 'DynamicObjectCrossing', 'ParkingCrossingPedestrian',
                  'PedestrianCrossing', 'VehicleTurningRoutePedestrian'],
    # Little oncoming glare expected: glare level should change nothing here.
    'controls': ['HighwayCutIn', 'HighwayExit', 'MergerIntoSlowTraffic', 'MergerIntoSlowTrafficV2',
                 'EnterActorFlow', 'YieldToEmergencyVehicle'],
}
FAMILY_OF = {scenario: fam for fam, types in FAMILIES.items() for scenario in types}

# Leaderboard agent per driver. npc: the leaderboard's NpcAgent drives and
# glare_agent.py records the cameras and labels. deepsight: DeepSight drives on
# glared cameras (glare_qwen_agent.py at the repo root); it needs --checkpoint.
DRIVERS = {'npc': os.path.join(HERE, 'glare_agent.py'),
           'deepsight': os.path.join(REPO, 'glare_qwen_agent.py')}

GLARE_CAMERAS = ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT')


# --- paths --------------------------------------------------------------------

def b2d_dir(args):
    path = args.b2d or os.environ.get('B2D_DIR')
    if not path:
        sys.exit('Set --b2d or B2D_DIR to the Bench2Drive folder (DeepSight repo/bench2drive).')
    return os.path.abspath(os.path.expanduser(path))


def carla_dir(args):
    path = args.carla or os.environ.get('CARLA_ROOT')
    if not path:
        sys.exit('Set --carla or CARLA_ROOT to your CARLA 0.9.15 folder.')
    return os.path.abspath(os.path.expanduser(path))


def deepsight_agent(args):
    """The DeepSight agent class glare is added to, as module:Class."""
    return (getattr(args, 'deepsight_agent', None) or os.environ.get('DEEPSIGHT_AGENT')
            or 'team_code.qwen_b2d_agent:QwenAgent')


def out_dir(args):
    return os.path.abspath(os.path.expanduser(args.out or os.environ.get('GLARE_OUT') or '~/glare_runs'))


def load_index():
    """Every saved scenario: Bench2Drive's (run.py extract) and ours (make_routes.py).
    Each entry's 'file' is an absolute path; 'custom' marks ours."""
    scenarios = []
    for folder in (SCENARIOS, CUSTOM_ROUTES):
        path = os.path.join(folder, 'index.json')
        if os.path.exists(path):
            with open(path, encoding='utf-8') as fh:
                for s in json.load(fh)['scenarios']:
                    scenarios.append(dict(s, file=os.path.join(folder, s['file']),
                                          custom=folder == CUSTOM_ROUTES))
    scenarios += load_catalogue()
    if not scenarios:
        sys.exit('No saved scenarios yet. Run: python run.py extract '
                 '(and python ../custom_scenarios/make_routes.py for ours)')
    return scenarios


def load_catalogue():
    """The catalogue's saved scenarios: id T01-0001, family its topic (T01)."""
    saved = []
    if not os.path.isdir(CATALOGUE):
        return saved
    for topic in sorted(os.listdir(CATALOGUE)):
        folder = os.path.join(CATALOGUE, topic)
        if not os.path.isdir(folder):
            continue
        for sid in sorted(os.listdir(folder)):
            path = os.path.join(folder, sid, 'scenario.json')
            if not os.path.exists(path):
                continue
            with open(path, encoding='utf-8') as fh:
                s = json.load(fh)
            saved.append({'id': s['id'], 'name': '%s_%s_%s' % (s['id'], s['variant'], s['town']),
                          'family': s['topic'], 'scenario': s['scenario'], 'variant': s['variant'],
                          'town': s['town'], 'file': os.path.join(folder, sid, 'route.xml'), 'custom': True,
                          'catalogue_id': s['id'], 'status': s['status'], 'seed': s['seed'],
                          'conditions': s['conditions'], 'split': s['split']})
    return saved


# --- extract --------------------------------------------------------------------

def cmd_extract(args):
    """Save each glare-relevant night route as its own route file."""
    source = os.path.join(b2d_dir(args), 'leaderboard', 'data', 'bench2drive220.xml')
    if not os.path.exists(source):
        sys.exit('Not found: %s' % source)
    if os.path.isdir(SCENARIOS):
        shutil.rmtree(SCENARIOS)

    saved = []
    for route in ET.parse(source).iter('route'):
        altitudes = [float(w.get('sun_altitude_angle')) for w in route.iter('weather')
                     if w.get('sun_altitude_angle') is not None]
        scenario = next((s.get('type') for s in route.iter('scenario')), None)
        family = FAMILY_OF.get(scenario)
        if not altitudes or min(altitudes) >= 0.0 or family is None:
            continue                       # daytime, or not a glare scenario
        name = '%s_%s_%s' % (route.get('id'), scenario, route.get('town'))
        path = os.path.join(SCENARIOS, family, name + '.xml')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        root = ET.Element('routes')
        root.append(copy.deepcopy(route))
        ET.ElementTree(root).write(path, encoding='utf-8', xml_declaration=True)
        saved.append({'id': route.get('id'), 'name': name, 'family': family,
                      'scenario': scenario, 'town': route.get('town'),
                      'file': os.path.relpath(path, SCENARIOS)})

    with open(INDEX, 'w', encoding='utf-8') as fh:
        json.dump({'source': source, 'scenarios': saved}, fh, indent=1)
    counts = collections.Counter(s['family'] for s in saved)
    print('Saved %d scenarios to %s' % (len(saved), SCENARIOS))
    for fam in FAMILIES:
        print('  %-20s %d' % (fam, counts[fam]))


def families(scenarios):
    return list(dict.fromkeys(s['family'] for s in scenarios))


def cmd_list(args):
    scenarios = load_index()
    for fam in families(scenarios):
        rows = [s for s in scenarios if s['family'] == fam]
        print('\n%s (%d)' % (fam, len(rows)))
        for s in rows:
            print('  %s' % s['name'])


def select(target, scenarios):
    """Scenarios for 'all', a family, or comma-separated route ids."""
    if target == 'all':                     # saved scenarios run by topic or id, with --condition
        return [s for s in scenarios if not s.get('catalogue_id')]
    if target in families(scenarios):       # a retired saved scenario runs only by its id
        return [s for s in scenarios if s['family'] == target and s.get('status') != 'retired']
    wanted = [t.strip() for t in target.split(',') if t.strip()]
    by_id = {s['id']: s for s in scenarios}
    missing = [w for w in wanted if w not in by_id]
    if missing or not wanted:
        sys.exit('Unknown: %s. Use all, a family (%s) or saved route ids (python run.py list).'
                 % (', '.join(missing) or target, ', '.join(families(scenarios))))
    return [by_id[w] for w in wanted]


# --- check ---------------------------------------------------------------------

def cmd_check(args):
    fails = []

    def report(ok, text, warn=False):
        print('  %s  %s' % ('ok  ' if ok else ('WARN' if warn else 'FAIL'), text))
        if not ok and not warn:
            fails.append(text)

    b2d, carla = b2d_dir(args), carla_dir(args)
    evaluator = os.path.join(b2d, 'leaderboard', 'leaderboard', 'leaderboard_evaluator.py')
    report(os.path.exists(evaluator), 'Bench2Drive leaderboard in %s' % b2d)
    report(os.path.exists(os.path.join(b2d, 'leaderboard', 'leaderboard', 'autoagents', 'npc_agent.py')),
           'NpcAgent found')
    report(os.path.exists(INDEX), 'scenarios saved (python run.py extract)')
    report(os.path.exists(os.path.join(CUSTOM_ROUTES, 'index.json')),
           'pop-out-from-glare routes (python ../custom_scenarios/make_routes.py)', warn=True)
    if os.path.exists(evaluator):
        with open(evaluator, encoding='utf-8') as fh:
            fixed_gpu = 'graphicsadapter={int(4)}' in fh.read()
        report(not fixed_gpu, 'CARLA GPU adapter: the evaluator hard-codes 4; '
               'on fewer GPUs change int(4) on its line 208', warn=True)

    report(os.path.exists(os.path.join(carla, 'CarlaUE4.sh')), 'CarlaUE4.sh in %s' % carla)
    maps = os.path.join(carla, 'CarlaUE4', 'Content', 'Carla', 'Maps')
    for town in ('Town12', 'Town13'):
        present = os.path.isdir(maps) and any(n.startswith(town) for n in os.listdir(maps))
        report(present, '%s installed (AdditionalMaps_0.9.15)' % town)

    agent_module = deepsight_agent(args).partition(':')[0]
    agent_file = os.path.join(*agent_module.split('.')) + '.py'
    report(os.path.exists(os.path.join(b2d, agent_file)),
           "DeepSight's agent (%s in %s), for --driver deepsight" % (agent_file, b2d), warn=True)
    for f in ('glare_injector.py', 'glare_mask_closed_loop.py', 'sun_glare.py', 'deepsight_input_agent.py',
              'glare_qwen_agent.py'):
        report(os.path.exists(os.path.join(REPO, f)), '%s in %s' % (f, REPO))

    sys.path[:0] = [os.path.join(carla, 'PythonAPI', 'carla')]
    for name in ('carla', 'cv2', 'numpy', 'PIL', 'networkx', 'shapely'):
        try:
            __import__(name)
            report(True, 'import %s' % name)
        except Exception as exc:
            report(False, 'import %s (%s)' % (name, exc.__class__.__name__))
    report(shutil.which('nvidia-smi') is not None, 'NVIDIA driver (nvidia-smi)')

    print('\nReady. Next: python run.py run all --glare 1.0' if not fails
          else '\n%d check(s) failed.' % len(fails))
    return 1 if fails else 0


# --- run -----------------------------------------------------------------------

def scenario_overlay(b2d):
    """A scenario_runner root whose srunner/scenarios/ is Bench2Drive's plus ours.

    The leaderboard finds scenario classes by importing every
    $SCENARIO_RUNNER_ROOT/srunner/scenarios/*.py, so linking ours in beside
    Bench2Drive's lets a route use them without editing Bench2Drive.
    """
    root = tempfile.mkdtemp(prefix='glare_srunner_')
    folder = os.path.join(root, 'srunner', 'scenarios')
    os.makedirs(folder)
    source = os.path.join(b2d, 'scenario_runner', 'srunner', 'scenarios')
    for name in os.listdir(source):
        if name.endswith('.py'):
            os.symlink(os.path.join(source, name), os.path.join(folder, name))
    for name in CUSTOM_MODULES:
        os.symlink(os.path.join(CUSTOM, name), os.path.join(folder, name))
    return root


def route_heading(route):
    """World yaw, in degrees, the route sets off along: its heading attribute
    if it has one (our generators write the hazard road's heading there, so a
    longer approach that bends doesn't move the sun), else from its first
    waypoint to the first one at least 5 m further on."""
    if route.get('heading') is not None:
        return float(route.get('heading'))
    points = [(float(p.get('x')), float(p.get('y'))) for p in route.iter('position')]
    x0, y0 = points[0]
    for x, y in points[1:]:
        if math.hypot(x - x0, y - y0) >= 5.0:
            return math.degrees(math.atan2(y - y0, x - x0))
    return 0.0


def sun_route(route_file, run_dir, altitude, offset, fixed_azimuth=None):
    """A copy of the route, in the run folder, whose weather is SUN_WEATHER
    with the sun `altitude` degrees up and `offset` degrees right of where the
    route sets off (or at `fixed_azimuth`, a saved scenario's). Returns its
    path and, for the record, the sun's place."""
    sys.path.insert(0, REPO)
    from sun_glare import azimuth_for_yaw              # needs the glare env (numpy, cv2)
    tree = ET.parse(route_file)
    placed = []
    for route in tree.getroot().iter('route'):
        heading = route_heading(route)
        azimuth = azimuth_for_yaw(heading + offset) if fixed_azimuth is None else fixed_azimuth
        sky = dict(SUN_WEATHER)
        for old in route.findall('weathers'):
            if route.get('heading') is not None:       # one of ours: a wet road stays wet by day
                sky.update({k: w.get(k) for w in old for k in ('wetness', 'precipitation_deposits') if w.get(k)})
            route.remove(old)
        weathers = ET.SubElement(route, 'weathers')
        for percent in ('0', '100'):                   # the same at both ends: it never changes
            ET.SubElement(weathers, 'weather', dict(sky, route_percentage=percent,
                                                    sun_altitude_angle='%.2f' % altitude,
                                                    sun_azimuth_angle='%.2f' % azimuth))
        placed.append(dict(route=route.get('id'), heading=round(heading, 1), azimuth=round(azimuth, 1)))
    path = os.path.join(run_dir, 'route_sun.xml')
    tree.write(path, encoding='utf-8', xml_declaration=True)
    return path, placed


def leaderboard_env(args, b2d, carla, run_dir, route_file, scenario_root):
    env = dict(os.environ)
    paths = [os.path.join(carla, 'PythonAPI'), os.path.join(carla, 'PythonAPI', 'carla'),
             b2d, os.path.join(b2d, 'leaderboard'), os.path.join(b2d, 'leaderboard', 'team_code'),
             os.path.join(b2d, 'scenario_runner'), REPO, HERE]
    env['PYTHONPATH'] = os.pathsep.join(filter(None, [env.get('PYTHONPATH')] + paths))
    env.update({
        'CARLA_ROOT': carla,
        'SCENARIO_RUNNER_ROOT': scenario_root,
        'LEADERBOARD_ROOT': os.path.join(b2d, 'leaderboard'),
        'CHALLENGE_TRACK_CODENAME': 'SENSORS',
        'IS_BENCH2DRIVE': 'True',
        'ROUTES': route_file,
        'SAVE_PATH': run_dir,
        'GLARE_OUTPUT': run_dir,
        'GLARE_SEVERITY': str(args.glare),
        'GLARE_SIZE': str(args.glare_size),
        'GLARE_HEADLIGHTS': args.headlights,
        'GLARE_EGO_LIGHTS': args.ego_lights,
        'GLARE_DEBUG_EVERY': str(args.debug_every),
        'GLARE_STRICT': '0' if args.no_strict else '1',
        'GLARE_SUN': str(args.sun),
        'CUDA_VISIBLE_DEVICES': str(args.gpu),
    })
    if args.driver == 'deepsight':
        env['DEEPSIGHT_AGENT'] = deepsight_agent(args)
    return env


def evaluator_has_seed(b2d):
    """Whether this leaderboard takes --traffic-manager-seed."""
    path = os.path.join(b2d, 'leaderboard', 'leaderboard', 'leaderboard_evaluator.py')
    with open(path, encoding='utf-8') as fh:
        return '--traffic-manager-seed' in fh.read()


def with_condition(args, scenario, name):
    """A copy of args with a saved scenario's condition `name` applied."""
    run_args = argparse.Namespace(**vars(args))
    for key, value in scenario['conditions'][name].items():
        if key == 'headlights' and args.driver == 'deepsight':
            continue                                   # DeepSight always keeps the scene's
        setattr(run_args, key, value)
    run_args.condition = name
    return run_args


def runs_of(args, scenario):
    """(args, condition) for each run of one scenario: one per --condition of a saved
    scenario, or the command line's settings as they are for any other."""
    if not scenario.get('conditions'):
        return [(args, None)]
    have = list(scenario['conditions'])
    names = have if args.condition == 'all' else [c.strip() for c in args.condition.split(',')]
    missing = [c for c in names if c not in have]
    if missing:
        sys.exit('%s has no condition %s (it has: %s)' % (scenario['id'], ', '.join(missing), ', '.join(have)))
    return [(with_condition(args, scenario, c), c) for c in names]


def run_one(args, b2d, carla, scenario, out_root, rep=1, condition=None):
    stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    if args.repeat > 1:
        stamp = 'rep%02d_%s' % (rep, stamp)                              # rep03 = the third of --repeat runs
    size = '' if args.glare_size == 1.0 else 'x%g' % args.glare_size     # glare1x2 = level 1, twice the size
    sky = args.sun > 0 or args.sun_weather                               # clear evening, sun placed
    sun = ('_sun%g' % args.sun if args.sun > 0                           # _sun1 = sun glare level 1
           else '_sunweather' if args.sun_weather else '')               # the same sky, no glare
    driver = '' if args.driver == 'npc' else '_' + args.driver
    run_dir = os.path.join(out_root, '%s_glare%g%s%s_%s%s_%s' % (scenario['name'], args.glare, size, sun,
                                                                 args.headlights, driver, stamp))
    os.makedirs(run_dir)
    route_file, placed = scenario['file'], []
    if sky:
        route_file, placed = sun_route(route_file, run_dir, args.sun_altitude, args.sun_offset,
                                       getattr(args, 'sun_azimuth', None))
        print('sun: %.1f deg up, %.1f deg right of the start heading (%s)'
              % (args.sun_altitude, args.sun_offset, route_file), flush=True)
    overlay = scenario_overlay(b2d) if scenario.get('custom') else None
    scenario_root = overlay or os.path.join(b2d, 'scenario_runner')
    cmd = [sys.executable, os.path.join('leaderboard', 'leaderboard', 'leaderboard_evaluator.py'),
           '--routes=%s' % route_file, '--repetitions=1', '--track=SENSORS',
           '--checkpoint=%s' % os.path.join(run_dir, 'results.json'),
           '--agent=%s' % DRIVERS[args.driver],
           '--agent-config=%s' % (args.checkpoint if args.driver == 'deepsight' else args.driver),
           '--debug=0', '--resume=True', '--port=%d' % args.port,
           '--traffic-manager-port=%d' % args.tm_port, '--gpu-rank=%d' % args.gpu]
    seed = scenario.get('seed')
    if seed is not None:
        if evaluator_has_seed(b2d):
            cmd.append('--traffic-manager-seed=%d' % seed)
        else:
            print('note: this leaderboard has no --traffic-manager-seed; it uses its own fixed seed', flush=True)

    print('\n=== %s' % os.path.basename(run_dir), flush=True)
    started = datetime.datetime.now().isoformat(timespec='seconds')
    with open(os.path.join(run_dir, 'run.log'), 'w', encoding='utf-8') as log:
        try:
            proc = subprocess.Popen(cmd, cwd=b2d,
                                    env=leaderboard_env(args, b2d, carla, run_dir, route_file, scenario_root),
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:          # show it live and keep it in run.log
                sys.stdout.write(line)
                log.write(line)
            status = proc.wait()
        finally:
            if overlay:
                shutil.rmtree(overlay, ignore_errors=True)
    with open(os.path.join(run_dir, 'run_info.json'), 'w', encoding='utf-8') as fh:
        sun = (dict(sun_level=args.sun, sun_altitude=args.sun_altitude, sun_offset=args.sun_offset,
                    sun_placed=placed) if sky else {})
        json.dump(dict(scenario, glare_level=args.glare, glare_size=args.glare_size, **sun, condition=condition,
                       headlights=args.headlights, ego_lights=args.ego_lights, driver=args.driver, repeat=rep, started=started,
                       finished=datetime.datetime.now().isoformat(timespec='seconds'),
                       exit_status=status), fh, indent=1)

    # CARLA processes outlive a crashed run; Bench2Drive ships a cleaner.
    cleaner = os.path.join(b2d, 'tools', 'clean_carla.sh')
    if not args.no_clean and os.path.exists(cleaner):
        subprocess.run(['bash', cleaner], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return status


def cmd_run(args):
    b2d, carla, out_root = b2d_dir(args), carla_dir(args), out_dir(args)
    if not os.path.exists(os.path.join(b2d, 'leaderboard', 'leaderboard', 'leaderboard_evaluator.py')):
        sys.exit('No Bench2Drive leaderboard in %s (python run.py check)' % b2d)
    scenarios = select(args.target, load_index())
    saved = [s['id'] for s in scenarios if s.get('conditions')]
    if saved and not args.condition:
        sys.exit('Saved scenarios (%s) run under a saved condition: add --condition '
                 'night_clean, night_glare, day_clean, day_glare, a comma list, or all' % ', '.join(saved))
    if args.condition and len(saved) < len(scenarios):
        sys.exit('--condition is only for saved scenarios (../catalogue); the others take --glare, --sun etc.')
    if args.driver == 'deepsight':
        args.checkpoint = args.checkpoint or os.environ.get('DEEPSIGHT_CKPT')
        if not args.checkpoint or not os.path.isdir(os.path.expanduser(args.checkpoint)):
            sys.exit('--driver deepsight needs --checkpoint (or DEEPSIGHT_CKPT): '
                     'the folder of the DeepSight model checkpoint.')
        args.checkpoint = os.path.abspath(os.path.expanduser(args.checkpoint))
        if args.headlights != 'scene':
            # Switching on traffic's headlights lives in glare_agent.py (npc only).
            print('--driver deepsight keeps the scene\'s own headlights (--headlights scene).')
            args.headlights = 'scene'
    os.makedirs(out_root, exist_ok=True)
    sun = (', sun %g at %g deg up, %g deg right' % (args.sun, args.sun_altitude, args.sun_offset)
           if args.sun > 0 or args.sun_weather else '')
    print('%d scenario(s) x %d run(s), glare %g (size %g)%s, headlights %s, driver %s -> %s'
          % (len(scenarios), args.repeat, args.glare, args.glare_size, sun, args.headlights, args.driver, out_root))

    if args.condition:
        print('conditions %s: their saved glare, sun and headlight settings replace the ones above'
              % args.condition)
    failed = ['%s%s (run %d)' % (s['name'], ' ' + c if c else '', rep)
              for s in scenarios for run_args, c in runs_of(args, s) for rep in range(1, args.repeat + 1)
              if run_one(run_args, b2d, carla, s, out_root, rep, c) != 0]
    print()
    summarize(out_root)
    if failed:
        print('Leaderboard exited with an error on: %s (see run.log)' % ', '.join(failed))
    return 1 if failed else 0


# --- summary -------------------------------------------------------------------

def summarize_run(run_dir, root):
    """Glare counts and the byte checks of carla_script_closed_loop.py for one run."""
    row = {'run': os.path.relpath(run_dir, root)}
    info = os.path.join(run_dir, 'run_info.json')
    row['exit_status'] = json.load(open(info, encoding='utf-8')).get('exit_status') if os.path.exists(info) else None

    log = []
    log_path = os.path.join(run_dir, 'glare_log.jsonl')
    if os.path.exists(log_path):
        with open(log_path, encoding='utf-8') as fh:
            log = [json.loads(line) for line in fh if line.strip()]
    frame_of = {}
    meta_dir = os.path.join(run_dir, 'meta')
    for name in os.listdir(meta_dir):
        with open(os.path.join(meta_dir, name), encoding='utf-8') as fh:
            meta = json.load(fh)
        frame_of[meta['step']] = meta['frame']
    row['steps'] = len(frame_of)
    for cam in GLARE_CAMERAS:
        row[cam] = sum(1 for e in log if e['camera'] == cam and e['glaring_headlights'] > 0)
    row['missing'] = sum(1 for e in log if e.get('aux_missing'))

    # Steps a pedestrian or cyclist stands out in the clean CAM_FRONT, and those the
    # glare hides: as for hazards below, darkness alone doesn't count as glare.
    row['road_user_steps'] = row['road_user_hidden'] = 0
    users = os.path.join(run_dir, 'road_user_glare.jsonl')
    if os.path.exists(users):
        with open(users, encoding='utf-8') as fh:
            labels = [json.loads(line) for line in fh if line.strip()]
        visible = [e for e in labels if e.get('visible_clean', True)]
        row['road_user_steps'] = len(visible)
        row['road_user_hidden'] = sum(1 for e in visible if e.get('glare_occluded', e['hidden']))

    # Steps a hazard vehicle is in view of CAM_FRONT, and those the glare hides.
    row['hazard_steps'] = row['hazard_hidden'] = 0
    hazards = os.path.join(run_dir, 'hazard_glare.jsonl')
    if os.path.exists(hazards):
        with open(hazards, encoding='utf-8') as fh:
            labels = [json.loads(line) for line in fh if line.strip()]
        # Only steps it stands out in the clean frame: otherwise darkness hides it, not glare.
        visible = [e for e in labels if e['pixels'] and e.get('visible_clean', True)]
        row['hazard_steps'] = len(visible)
        row['hazard_hidden'] = sum(1 for e in visible if e.get('glare_occluded', e['hidden']))

    # A front frame with glaring headlights, or the sun in view, must differ from the
    # clean copy; one without must be byte-identical. A sliver of sun may do either, even one
    # logged as 0.0: older logs round it to 2 decimals.
    front, unsure = {}, set()
    for e in log:
        if e['camera'] == 'CAM_FRONT':
            sky = e.get('sun', {})
            sun = sky.get('visible', 0.0)
            front[e['frame']] = e['glaring_headlights'] + (sun >= SUN_VISIBLE)
            if (sun > 0.0 or sky.get('in_frame')) and sun < SUN_VISIBLE and not e['glaring_headlights']:
                unsure.add(e['frame'])
    row['glare_unchanged'] = row['clean_changed'] = 0
    for step, frame in frame_of.items():
        a = os.path.join(run_dir, 'camera', 'CAM_FRONT', '%05d.jpg' % step)
        b = os.path.join(run_dir, 'clean', 'CAM_FRONT', '%05d.jpg' % step)
        if not (os.path.exists(a) and os.path.exists(b)):
            continue
        with open(a, 'rb') as fa, open(b, 'rb') as fb:
            same = fa.read() == fb.read()
        if frame in unsure:
            continue
        if front.get(frame, 0) > 0 and same:
            row['glare_unchanged'] += 1
        elif front.get(frame, 0) == 0 and not same:
            row['clean_changed'] += 1
    row['pass'] = (row['steps'] > 0 and row['missing'] == 0
                   and row['glare_unchanged'] == 0 and row['clean_changed'] == 0)
    return row


def summarize(root):
    # Runs recorded by glare_agent.py (npc). DeepSight's own output has no clean/ copy.
    runs = sorted(d for d, subdirs, _ in os.walk(root) if 'meta' in subdirs and 'clean' in subdirs)
    if not runs:
        print('No runs under %s' % root)
        return 1
    rows = [summarize_run(d, root) for d in runs]
    width = max(len(r['run']) for r in rows)
    print('%-*s %6s %6s %6s %6s %5s %7s %7s  %s' % (width, 'run', 'steps', 'front', 'left', 'right', 'miss',
                                                  'hidden', 'hazard', 'checks'))
    for r in rows:
        notes = []
        if r['CAM_FRONT'] + r['CAM_FRONT_LEFT'] + r['CAM_FRONT_RIGHT'] == 0:
            notes.append('no glare')
        if r['exit_status']:
            notes.append('exit %s, see run.log' % r['exit_status'])
        hidden = '%d/%d' % (r['road_user_hidden'], r['road_user_steps']) if r['road_user_steps'] else '-'
        hazard = '%d/%d' % (r['hazard_hidden'], r['hazard_steps']) if r['hazard_steps'] else '-'
        print('%-*s %6d %6d %6d %6d %5d %7s %7s  %s%s' % (
            width, r['run'], r['steps'], r['CAM_FRONT'], r['CAM_FRONT_LEFT'], r['CAM_FRONT_RIGHT'],
            r['missing'], hidden, hazard, 'PASS' if r['pass'] else 'FAIL', ('  (%s)' % ', '.join(notes)) if notes else ''))
    print('front/left/right = steps with glaring headlights on that camera; '
          'hidden = steps a pedestrian or cyclist is mostly washed out / steps one is in view; '
          'hazard = steps a scenario\'s hazard vehicle, visible in the clean frame, is hidden by glare '
          '/ steps it is visible in the clean frame')
    with open(os.path.join(root, 'summary.csv'), 'w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return 0 if all(r['pass'] for r in rows) else 1


def cmd_summary(args):
    return summarize(os.path.abspath(os.path.expanduser(args.folder)))


# --- main ----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    paths = argparse.ArgumentParser(add_help=False)
    paths.add_argument('--b2d', help='Bench2Drive folder (default $B2D_DIR)')
    paths.add_argument('--carla', help='CARLA 0.9.15 folder (default $CARLA_ROOT)')
    paths.add_argument('--deepsight-agent', metavar='MODULE:CLASS',
                       help="DeepSight's agent class in --b2d, for --driver deepsight "
                            "(default $DEEPSIGHT_AGENT or team_code.qwen_b2d_agent:QwenAgent)")
    sub = ap.add_subparsers(dest='cmd', required=True)

    sub.add_parser('extract', parents=[paths], help='save the glare scenarios into scenarios/')
    sub.add_parser('list', help='list the saved scenarios')
    sub.add_parser('check', parents=[paths], help='check that this machine can run them')
    r = sub.add_parser('run', parents=[paths], help='run scenarios, one leaderboard call each')
    r.add_argument('target', help='all, a family (glare_popout for ours, T01 for a catalogue topic), '
                                  'or ids like 3410,3436 or T01-0001')
    r.add_argument('--glare', type=float, default=1.0, help='glare level, 0 to 2 (default 1.0)')
    r.add_argument('--glare-size', type=float, default=1.0,
                   help='glare size: 2 makes every part of the glare twice as large (default 1)')
    r.add_argument('--sun', type=float, default=0.0,
                   help='sun glare level, 0 to 2 (default 0 = off). Above 0 it places the sun '
                        'and draws its glare; it works with --glare on or at 0')
    r.add_argument('--sun-weather', action='store_true',
                   help='the same clear evening and sun as --sun, with no sun glare drawn: '
                        'the baseline to compare a --sun run against')
    r.add_argument('--sun-altitude', type=float, default=SUN_ALTITUDE_DEFAULT,
                   help='with --sun or --sun-weather: degrees above the horizon (default %g: a low sun just above '
                        'the road ahead)' % SUN_ALTITUDE_DEFAULT)
    r.add_argument('--sun-offset', type=float, default=SUN_OFFSET_DEFAULT,
                   help="with --sun or --sun-weather: degrees right of the ego's starting heading "
                        '(default %g = straight ahead; negative = left)' % SUN_OFFSET_DEFAULT)
    r.add_argument('--sun-azimuth', type=float,
                   help="with --sun or --sun-weather: the sun's sun_azimuth_angle itself, instead of "
                        '--sun-offset (saved scenarios set it)')
    r.add_argument('--condition',
                   help='saved scenarios only: night_clean, night_glare, day_clean, day_glare, a comma '
                        'list, or all; each sets the glare, sun and headlights saved with the scenario')
    r.add_argument('--repeat', type=int, default=1,
                   help='run each route this many times, each in its own folder, for a baseline '
                        '(DeepSight drives a little differently each time; see baseline.py)')
    r.add_argument('--out', help='output folder (default $GLARE_OUT or ~/glare_runs)')
    r.add_argument('--headlights', choices=['low', 'high', 'scene'], default='low',
                   help="force low or high beams on nearby traffic (default low); "
                        "'scene' keeps Bench2Drive's lighting, where most cars are dark")
    r.add_argument('--ego-lights', choices=['auto', 'low', 'high', 'off'], default='auto',
                   help="the ego's own headlights for the whole route: auto (default) is low beams "
                        "on small maps and high beams on Town12/13, where its low beams barely show; "
                        "'off' leaves Bench2Drive's")
    r.add_argument('--debug-every', type=int, default=10,
                   help='save debug/ frames with each lit car and its glare verdict every N steps (0 = off)')
    r.add_argument('--driver', choices=sorted(DRIVERS), default='npc',
                   help='npc (default): NpcAgent drives, cameras and labels recorded; '
                        'deepsight: DeepSight drives on the glared cameras (needs --checkpoint)')
    r.add_argument('--checkpoint', help='DeepSight model checkpoint folder, for --driver deepsight '
                                        '(default $DEEPSIGHT_CKPT)')
    r.add_argument('--port', type=int, default=30000)
    r.add_argument('--tm-port', type=int, default=50000)
    r.add_argument('--gpu', type=int, default=0)
    r.add_argument('--no-strict', action='store_true',
                   help='pass a frame through without glare instead of stopping when seg/depth is late')
    r.add_argument('--no-clean', action='store_true', help="don't kill CARLA processes between routes")
    s = sub.add_parser('summary', help='glare report for every run under a folder')
    s.add_argument('folder')

    args = ap.parse_args()
    handler = {'extract': cmd_extract, 'list': cmd_list, 'check': cmd_check,
               'run': cmd_run, 'summary': cmd_summary}[args.cmd]
    sys.exit(handler(args) or 0)


if __name__ == '__main__':
    main()

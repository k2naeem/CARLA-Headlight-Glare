"""Run many draft scenarios unattended on several GPUs, and grade each run.

    python batch.py run ~/glare_runs/urban1 --gpus 1,2 --hours 10
    python batch.py run ~/glare_runs/t13 --family side_road     # T13: a car out of a side road
    python batch.py run ~/glare_runs/t15 --family centre_line   # T15: waiting on the centre line
    python batch.py run ~/glare_runs/night1 --family t04,t09    # topics of make_topic_routes.py
    python batch.py report ~/glare_runs/urban1          # any time, also while it runs

`run` takes every draft of custom_scenarios/routes (or --only 94,86 for some
types) and hands them to the GPUs one at a time, a town's spots in turn, so
that stopping early still leaves a balanced set. Each is run by run.py, with the
glare settings of the catalogue's night_glare condition, or day_glare for the side-road
drafts, which are for a low sun. It carries on through
crashes: a run that fails or hangs is tried once more, and only processes that
the run itself started are stopped. Starting it again on the same folder skips
the drafts that are done. If the first 3 hazard runs of a type all have the wrong
timing, the rest of that type is skipped. The route files are copied to
<folder>/routes, since make_routes.py wipes the drafts.

`report` grades every run and puts the videos in <folder>/review, for copying:

    GOOD     the pedestrian enters the ego's lane just ahead of it, and glare
             hides them for a good part of the time they are in view
    CHECK    the timing is right but the glare hides little, or no longer hides them in the last
             two seconds: watch the video
    BAD      the pedestrian never enters the lane, or only once the ego has gone
    CONTROL  a control whose events are as they should be
    FAILED   the run crashed or its glare checks failed (see run.log)

For the side-road drafts it is the same with the car that pulls out, and the share is
counted from when it sets off until its front enters the ego's lane.

The grades only sort the videos; watch one before keeping its scenario.
"""
import argparse
import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time

import run as runner

HERE = os.path.dirname(os.path.abspath(__file__))
# The drafts of each family: the generator in custom_scenarios that writes them.
FAMILIES = {'glare_popout': 'make_routes.py', 'side_road': 'make_side_road_routes.py',
            'centre_line': 'make_centre_line_routes.py', 'dim': 'make_dim_routes.py'}
TOPIC_MAKER = 'make_topic_routes.py'       # writes the rest, one family per topic: t01, t04, ...
FIRST_PORT, FIRST_TM_PORT = 30000, 50000    # the first GPU's; each next one 1000 higher
IN_LANE_M = 10.0          # ego to pedestrian, centre to centre, as they enter its lane
PULL_OUT_M = (1.0, 20.0)  # ego's front to the conflict point, as the side-road car enters its lane
HIDDEN_STEPS, HIDDEN_SHARE = 5, 0.33
SUN_SHARE = 0.5                             # of the sun must be in view, on average, in a low-sun run
LATE_S, LATE_SHARE = 2.0, 0.4               # and the glare must still hide it this much of the last seconds
WATCH_S = 5.0                               # how long before a topic's critical moment to look
GIVE_UP_AFTER = 3         # hazard runs of a type, all BAD
MIN_DISK_GB = 20

lock = threading.Lock()
running = []                # what each current run has started, for Ctrl-C


def say(text):
    with lock:
        print(time.strftime('%H:%M:%S ') + text, flush=True)


# --- grading ------------------------------------------------------------------

def read_events(run_dir):
    path = os.path.join(run_dir, 'scenario_events.jsonl')
    if not os.path.exists(path):
        return {}
    with open(path, encoding='utf-8') as fh:
        return {e['event']: e for e in map(json.loads, filter(str.strip, fh))}


def read_labels(run_dir, name):
    path = os.path.join(run_dir, name)
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as fh:
        return [json.loads(line) for line in fh if line.strip()]


def hidden_steps(run_dir, names, first, last):
    """[(frame, hidden)] for each step between two frames where the hazard stands out without glare
    in some front camera. It is hidden if glare hides it in every camera that would show it."""
    steps = {}
    for name in names:
        for e in read_labels(run_dir, name):
            if first <= e['frame'] <= last and e['pixels'] and e.get('visible_clean', True):
                hidden = e.get('glare_occluded', e['hidden'])
                steps[e['frame']] = steps.get(e['frame'], True) and hidden
    return sorted(steps.items())


def seen_late(steps, last):
    """'' if the glare still hides the hazard near the end, else why not: hidden long before and in
    plain view just before it matters tests nothing."""
    late = [hidden for frame, hidden in steps if frame > last - LATE_S * 10]
    if len(late) >= 5 and sum(late) < LATE_SHARE * len(late):
        return 'in plain view for most of the last %g s' % LATE_S
    return ''


def verdict(steps, last):
    """('GOOD' or 'CHECK', why) from hidden_steps()."""
    hidden = sum(h for _, h in steps)
    if hidden < HIDDEN_STEPS or hidden < HIDDEN_SHARE * len(steps):
        return 'CHECK', 'the glare hides little'
    late = seen_late(steps, last)
    return ('CHECK', late) if late else ('GOOD', '')


def sun_seen(run_dir, first, last):
    """Mean share of the sun not hidden by buildings or trees in CAM_FRONT between two frames, or
    None if it wasn't recorded there."""
    with open(os.path.join(run_dir, 'glare_log.jsonl'), encoding='utf-8') as fh:
        seen = [e['sun']['visible'] for e in map(json.loads, filter(str.strip, fh))
                if e['camera'] == 'CAM_FRONT' and 'sun' in e and first <= e['frame'] <= last]
    return sum(seen) / len(seen) if seen else None


def with_sun(name, why, run_dir, first, last):
    """A low-sun run's grade: not GOOD if something stood in front of the sun for most of it."""
    share = sun_seen(run_dir, first, last)
    if share is None:
        return name, why
    if name == 'GOOD' and share < SUN_SHARE:
        name, why = 'CHECK', 'something blocks the sun'
    return name, why and why + ' (%.0f%% of the sun in view)' % (100 * share)


def grade_pull_out(events, control, run_dir):
    """(grade, why, the ego's distance as the car enters its lane, hidden steps) of a side-road run."""
    if 'side_road_ready' not in events:
        return 'FAILED', 'the scenario never started', '', ''
    if control:
        if 'pullout_stayed' not in events:
            return 'CHECK', 'the ego never got past the side road', '', ''
        return 'CONTROL', '', '', ''
    if 'pullout_in_lane' not in events:
        return 'BAD', 'the car never entered the lane', '', ''
    gap = events['pullout_in_lane']['ego_gap_m']
    first, last = events['pullout_start']['frame'], events['pullout_in_lane']['frame']
    steps = hidden_steps(run_dir, ['hazard_glare.jsonl', 'side_glare.jsonl'], first, last)
    share = '%d/%d' % (sum(h for _, h in steps), len(steps))
    if gap < PULL_OUT_M[0]:
        return 'BAD', 'the ego was there or past as the car entered the lane', gap, share
    if gap > PULL_OUT_M[1]:
        return 'BAD', 'the ego was not close as the car entered the lane', gap, share
    name, why = with_sun(*verdict(steps, last), run_dir, first, last)
    return name, why, gap, share


# What the glare agent writes about each kind of hazard.
WATCHED = {'walker': ['road_user_glare.jsonl', 'side_glare.jsonl'],
           'vehicle': ['hazard_glare.jsonl', 'side_glare.jsonl'], 'signal': ['signal_glare.jsonl']}


def grade_topic(events, info, run_dir):
    """(grade, why, the ego's distance at the critical moment, hidden steps) of a glare_topics.py run
    or an overtake (T07): they log the same events."""
    if 'hazard_ready' not in events:
        return 'FAILED', 'the scenario never started', '', ''
    if info.get('control'):
        if 'hazard_critical' in events:
            return 'BAD', 'a control, but the hazard acted', '', ''
        if 'hazard_stayed' not in events:
            return 'CHECK', 'the ego never got past it', '', ''
        return 'CONTROL', '', '', ''
    if 'hazard_critical' not in events:
        return 'BAD', 'it never came into the ego\'s way' if 'hazard_start' in events else 'the hazard never started', '', ''
    last, gap = events['hazard_critical']['frame'], events['hazard_critical'].get('ego_gap_m', '')
    allowed = info.get('gap_m')
    steps = hidden_steps(run_dir, WATCHED[info.get('watch', 'vehicle')], last - WATCH_S * 10, last)
    share = '%d/%d' % (sum(h for _, h in steps), len(steps))
    if allowed and gap != '' and not allowed[0] <= gap <= allowed[1]:
        return 'BAD', 'the ego was %s when it came' % ('past' if gap < allowed[0] else 'still far away'), gap, share
    if not steps:
        return 'CHECK', 'the hazard was not in view of a front camera', gap, share
    name, why = verdict(steps, last)
    if info.get('light') == 'sun':
        name, why = with_sun(name, why, run_dir, last - WATCH_S * 10, last)
    return name, why, gap, share


def grade(run_dir):
    """{'grade', 'why', ...} of one finished run."""
    with open(os.path.join(run_dir, 'run_info.json'), encoding='utf-8') as fh:
        info = json.load(fh)
    row = {'id': info['id'], 'variant': info.get('variant', ''), 'town': info['town'],
           'lanes': info.get('lanes', 1), 'median_m': info.get('median_m', 0),
           'meet': '%s %s' % tuple(info.get('meet', ('', ''))), 'in_lane_m': '', 'hidden': '',
           'run': os.path.basename(run_dir)}

    events = read_events(run_dir)

    def result(name, why=''):
        lamps = events.get('street_lights_on') or events.get('street_lights_dim') or {}
        if lamps.get('lights') == 0 and info.get('light') != 'sun':
            why = ', '.join(filter(None, [why, 'no street lights here: as dark as unlit']))
        return dict(row, grade=name, why=why)

    if info.get('exit_status'):
        return result('FAILED', 'exit status %s' % info['exit_status'])
    if not os.path.isdir(os.path.join(run_dir, 'meta')):
        return result('FAILED', 'nothing recorded')
    checks = runner.summarize_run(run_dir, os.path.dirname(run_dir))
    row['hidden'] = '%d/%d' % (checks['road_user_hidden'], checks['road_user_steps'])
    if not checks['pass']:
        return result('FAILED', 'glare checks failed')
    if info.get('family') == 'side_road':
        name, why, row['in_lane_m'], row['hidden'] = grade_pull_out(events, info.get('control'), run_dir)
        return result(name, why)
    if info.get('watch'):
        name, why, row['in_lane_m'], row['hidden'] = grade_topic(events, info, run_dir)
        return result(name, why)
    if 'popout_start' not in events:
        return result('FAILED', 'the scenario never started')
    if info.get('control'):
        if 'popout_in_lane' in events:
            return result('BAD', 'a control, but someone entered the lane')
        if 'GlareOnly' not in row['variant'] and 'popout_stayed' not in events:
            return result('CHECK', 'the pedestrian never finished stepping back')
        return result('CONTROL')
    if 'popout_in_lane' not in events:
        return result('BAD', 'the pedestrian never entered the lane')
    row['in_lane_m'] = events['popout_in_lane'].get('adversary_to_ego_m', '')
    if row['in_lane_m'] == '' or row['in_lane_m'] > IN_LANE_M:
        return result('BAD', 'the ego was not close as they entered the lane')
    hidden, seen = checks['road_user_hidden'], checks['road_user_steps']
    if hidden < HIDDEN_STEPS or hidden < HIDDEN_SHARE * seen:
        why = 'the glare hides little'
        if info.get('light') == 'sun':
            why += ' (%.0f%% of the sun in view)' % (
                100 * sun_seen(run_dir, events['popout_start']['frame'], events['popout_in_lane']['frame']))
        return result('CHECK', why)
    last = events['popout_in_lane']['frame']
    late = seen_late(hidden_steps(run_dir, ['road_user_glare.jsonl'], last - LATE_S * 10, last), last)
    return result('CHECK', late) if late else result('GOOD')


def runs_in(folder):
    """{draft id: its finished run folders, oldest first}."""
    found = {}
    for draft in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        parent = os.path.join(folder, draft)
        if not (draft.isdigit() and os.path.isdir(parent)):
            continue
        dirs = [os.path.join(parent, d) for d in os.listdir(parent)]
        dirs = [d for d in dirs if os.path.exists(os.path.join(d, 'run_info.json'))]
        if dirs:
            found[draft] = sorted(dirs, key=lambda d: os.path.getmtime(os.path.join(d, 'run_info.json')))
    return found


def safe_grade(run_dir):
    try:
        return grade(run_dir)
    except Exception as e:      # a half-written run must not stop the batch
        name = os.path.basename(run_dir)
        return {'id': name.split('_')[0], 'grade': 'FAILED', 'why': 'could not be read: %r' % e, 'run': name}


# --- running ------------------------------------------------------------------

def processes():
    """{pid: (parent pid, start time)} of every process (Linux)."""
    table = {}
    for pid in filter(str.isdigit, os.listdir('/proc')):
        try:
            with open('/proc/%s/stat' % pid) as fh:
                fields = fh.read().rsplit(')', 1)[1].split()
        except (OSError, IndexError):
            continue
        table[int(pid)] = (int(fields[1]), fields[19])
    return table


def add_children(root, ours):
    """Add root's descendants, and theirs, to ours {pid: start time}."""
    table = processes()
    parents = {root} | {p for p, start in ours.items() if p in table and table[p][1] == start}
    grew = True
    while grew:
        grew = False
        for pid, (parent, start) in table.items():
            if parent in parents and pid not in parents:
                parents.add(pid)
                ours[pid] = start
                grew = True


def stop_ours(ours):
    """Stop what is left of the processes a run started, CARLA included. The start
    time guards against a pid that now belongs to something else."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        table = processes()
        left = [p for p, start in ours.items() if p in table and table[p][1] == start]
        for pid in left:
            try:
                os.kill(pid, sig)
            except OSError:
                pass
        if left:
            time.sleep(5)


def run_draft(draft, gpu, slot, folder, timeout_s):
    """One run.py run. Returns its folder, or None if it left no finished run."""
    out = os.path.join(folder, draft['id'])
    os.makedirs(out, exist_ok=True)
    before = set(runs_in(folder).get(draft['id'], []))
    glare = ['--glare', '1', '--glare-size', '%g' % draft.get('glare_size', 2)]
    if draft.get('light') == 'sun':              # as the catalogue's day_glare condition
        glare = ['--glare', '0', '--sun', '1', '--sun-offset=%g' % draft['sun_offset']]
    cmd = [sys.executable, os.path.join(HERE, 'run.py'), 'run', draft['id'], *glare, '--headlights', 'scene', '--gpu', str(gpu), '--no-clean', '--out', out,
           '--port', str(FIRST_PORT + 1000 * slot), '--tm-port', str(FIRST_TM_PORT + 1000 * slot)]
    ours, started = {}, time.time()
    running.append(ours)
    with open(os.path.join(folder, 'gpu%d.log' % gpu), 'a') as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=HERE)
        try:
            while proc.poll() is None and time.time() - started < timeout_s:
                add_children(proc.pid, ours)
                time.sleep(3)
            if proc.poll() is None:
                say('GPU %d  %s hung for %d min, stopping it' % (gpu, draft['id'], timeout_s / 60))
        finally:
            add_children(proc.pid, ours)
            stop_ours(ours)
            running.remove(ours)
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    new = [d for d in runs_in(folder).get(draft['id'], []) if d not in before]
    return new[-1] if new else None


def free_gb(gpu):
    try:
        text = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.free',
                                        '--format=csv,noheader,nounits'], universal_newlines=True)
        return float(text.split()[0]) / 1024.0
    except (OSError, ValueError, IndexError, subprocess.CalledProcessError):
        return None


def in_turn(drafts):
    """The drafts ordered so every town gets its first spot, then its second, and so on."""
    spots = {}
    for d in drafts:
        towns = spots.setdefault(d['town'], [])
        spot = int(d['id']) % 100      # the hundreds are the condition
        if spot not in towns:
            towns.append(spot)
    for towns in spots.values():
        towns.sort()
    return sorted(drafts, key=lambda d: (spots[d['town']].index(int(d['id']) % 100), d['town'], -int(d['id'])))


def cmd_run(args):
    for name in ('B2D_DIR', 'CARLA_ROOT'):
        if not os.path.isdir(os.path.expanduser(os.environ.get(name, ''))) or not os.environ.get(name):
            sys.exit('%s is not set to a folder in this window (see README.md).' % name)
    folder = os.path.abspath(os.path.expanduser(args.folder))
    only = [v.strip() for v in args.only.split(',') if v.strip()]
    families = [f.strip().lower() for f in args.family.split(',') if f.strip()]
    drafts = [s for s in runner.load_index() if s.get('family') in families and not s.get('conditions')
              and (not only or any(s['id'].startswith(o) for o in only))]
    if not drafts:
        sys.exit('No %s drafts to run. Write some with custom_scenarios/%s.'
                 % (args.family, ' or '.join(sorted({FAMILIES.get(f, TOPIC_MAKER) for f in families}))))
    os.makedirs(folder, exist_ok=True)

    # The folder belongs to one set of drafts: an id means another place after make_routes.py.
    routes, index = os.path.join(folder, 'routes'), os.path.join(runner.CUSTOM_ROUTES, 'index.json')
    kept = os.path.join(routes, 'index.json')
    if not os.path.exists(kept):
        shutil.copytree(runner.CUSTOM_ROUTES, routes)
    else:
        with open(kept) as a, open(index) as b:
            if json.load(a) != json.load(b):
                sys.exit('%s was made with other drafts (make_routes.py has run since). Use a new folder.' % folder)

    done, bad, tried = {}, {}, {}
    for draft, dirs in runs_in(folder).items():
        g = safe_grade(dirs[-1])
        if g['grade'] != 'FAILED':
            done[draft] = g['grade']
    queue = [d for d in in_turn(drafts) if d['id'] not in done]
    stop_at = time.time() + args.hours * 3600
    gpus = [int(g) for g in args.gpus.split(',')]
    say('%d drafts to run (%d done already) on GPUs %s, starting none after %s'
        % (len(queue), len(done), args.gpus, time.strftime('%H:%M', time.localtime(stop_at))))

    def worker(slot, gpu):
        while time.time() < stop_at:
            free = free_gb(gpu)
            if free is not None and free < args.min_free_gb:
                say('GPU %d  only %.0f GB free, someone is using it; looking again in 5 min' % (gpu, free))
                time.sleep(300)
                continue
            if shutil.disk_usage(folder).free < MIN_DISK_GB * 1e9:
                say('GPU %d  less than %d GB of disk left, stopping' % (gpu, MIN_DISK_GB))
                return
            with lock:
                if not queue:
                    return
                draft = queue.pop(0)
                kind = draft['id'][:3]         # setup and condition
                grades = bad.get(kind, [])
                skip = not draft.get('control') and len(grades) >= GIVE_UP_AFTER and set(grades) == {'BAD'}
            if skip:
                say('GPU %d  %s skipped: the first %d of type %s were all BAD' % (gpu, draft['id'], len(grades), kind))
                continue
            began = time.time()
            say('GPU %d  %s started' % (gpu, draft['name']))
            run_dir = run_draft(draft, gpu, slot, folder, args.timeout * 60)
            g = safe_grade(run_dir) if run_dir else {'grade': 'FAILED', 'why': 'no finished run'}
            with lock:
                tried[draft['id']] = tried.get(draft['id'], 0) + 1
                again = g['grade'] == 'FAILED' and tried[draft['id']] < 2
                if again:
                    queue.append(draft)
                elif g['grade'] != 'FAILED' and not draft.get('control'):
                    bad.setdefault(kind, []).append(g['grade'])
            say('GPU %d  %s %s in %.0f min, hidden %s%s%s; %d left'
                % (gpu, draft['id'], g['grade'], (time.time() - began) / 60, g.get('hidden') or '-',
                   ', ' + g['why'] if g['why'] else '', ', will try again' if again else '', len(queue)))

    threads = [threading.Thread(target=worker, args=(slot, gpu), daemon=True) for slot, gpu in enumerate(gpus)]
    for t in threads:
        t.start()
    try:
        for t in threads:
            while t.is_alive():
                t.join(1)
    except KeyboardInterrupt:
        say('stopping the current runs; the same command carries on from here')
        for ours in list(running):
            stop_ours(dict(ours))
        sys.exit(1)
    cmd_report(args)


# --- report -------------------------------------------------------------------

def cmd_report(args):
    folder = os.path.abspath(os.path.expanduser(args.folder))
    rows = []
    review = os.path.join(folder, 'review')
    os.makedirs(review, exist_ok=True)
    for name in os.listdir(review):               # grades change when a draft is run again
        if name.endswith(('.mp4', '.jsonl')):
            os.remove(os.path.join(review, name))
    for draft, dirs in runs_in(folder).items():
        g = safe_grade(dirs[-1])
        rows.append(g)
        for source, end in (('compare_CAM_FRONT.mp4', '.mp4'), ('scenario_events.jsonl', '_events.jsonl')):
            path = os.path.join(dirs[-1], source)
            if os.path.exists(path):
                shutil.copy(path, os.path.join(review, '%s_%s%s' % (g['grade'], '_'.join(g['run'].split('_')[:3]), end)))
    if not rows:
        sys.exit('No finished runs in %s yet.' % folder)
    order = ['GOOD', 'CHECK', 'BAD', 'CONTROL', 'FAILED']
    rows.sort(key=lambda r: (order.index(r['grade']), r['id']))
    fields = ['grade', 'id', 'variant', 'town', 'lanes', 'median_m', 'meet', 'in_lane_m', 'hidden', 'why', 'run']
    with open(os.path.join(review, 'report.csv'), 'w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print()
    for r in rows:
        print('%-8s %s %-26s %-9s hidden %-8s %s' % (r['grade'], r['id'], r.get('variant', ''), r.get('town', ''),
                                                     r.get('hidden') or '-', r['why']))
    print('\n' + ', '.join('%d %s' % (sum(r['grade'] == g for r in rows), g) for g in order))
    index = os.path.join(folder, 'routes', 'index.json')
    if os.path.exists(index):
        with open(index, encoding='utf-8') as fh:
            drafts = json.load(fh)['scenarios']
        ran = {r['id'] for r in rows}
        families = {d['family'] for d in drafts if d['id'] in ran}
        ids = [d['id'] for d in drafts if d['family'] in families]
        left = [i for i in ids if i not in {r['id'] for r in rows}]
        if left:
            print('%d draft(s) with no finished run (not reached, skipped or crashed): %s' % (len(left), ' '.join(left)))
    print('Videos and report.csv: %s' % review)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd')
    sub.required = True
    r = sub.add_parser('run', help='run every draft that is not done yet')
    r.add_argument('folder', help='where this batch is saved')
    r.add_argument('--family', default='glare_popout',
                   help='which drafts, comma-separated: %s, or topics such as t04,t09 (default %%(default)s)' % ', '.join(FAMILIES))
    r.add_argument('--gpus', default='1', help='comma-separated (default 1)')
    r.add_argument('--only', default='', help='draft ids, or the first digits of a type (94,86; 942 for wet 94s)')
    r.add_argument('--hours', type=float, default=10.0, help='start no run after this long (default 10)')
    r.add_argument('--timeout', type=float, default=40.0, help='minutes before a run counts as hung (40)')
    r.add_argument('--min-free-gb', type=float, default=10.0,
                   help='GPU memory that must be free to start a run; waits otherwise (10)')
    p = sub.add_parser('report', help='grade the runs and collect their videos')
    p.add_argument('folder')
    args = ap.parse_args()
    {'run': cmd_run, 'report': cmd_report}[args.cmd](args)


if __name__ == '__main__':
    main()

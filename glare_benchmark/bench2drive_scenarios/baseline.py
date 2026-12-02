"""Mean, spread and look-alikes over repeated DeepSight runs, glare against no glare.

Run each route several times per condition (run.py run ... --repeat 10), gather
them with pull_run.py, then point this at the pulled folders:

    python baseline.py ~/glare_pulls/*                  # writes ./baseline/
    python baseline.py ~/glare_pulls/94001_* --out ~/baseline_94001

Each route and lighting is its own scenario with its own baseline, so night and
day are never mixed: night runs (headlight glare) are compared with the same
route at night with glare 0, and day runs (--sun: a clear evening, low sun) with
the same sky and no glare drawn (--sun-weather). Every run is lined up on its hazard moment: when the
pedestrian starts to walk, or when the oncoming car swings out to overtake.

It writes:
    summary.txt     per condition: n, mean, std, min, max of each measure, then
                    the no-glare runs ranked by how close they drove to the glare runs
    runs.csv        one row per run, every measure
    stats.csv       the per-condition numbers in summary.txt
    similarity.csv  each no-glare run against the glare runs
    speed_<route>_<night|day>.png   speed around the hazard: each run thin,
                    each condition's mean with a band of one standard deviation

Measures (times in seconds after the hazard moment):
    score, route_pct      Bench2Drive's driving score and route completion
    collided              1 if the run hit anything, else 0
    hazard_s              when the hazard moment came, seconds from the start
    speed_at_hazard       speed then, m/s
    first_brake_s         first step with brake >= 0.5 at or after it (blank: none within 6 s)
    min_speed             lowest speed in the 6 s after it
    stop_s                first time under 0.5 m/s (blank: no stop within 6 s)

A no-glare run is "glare-like" when its speed curve is closer to the glare runs'
mean curve than to the mean of the other no-glare runs (RMS difference, m/s).
"""
import argparse
import csv
import glob
import json
import math
import os
import statistics

HAZARD_EVENTS = ('popout_walk', 'overtake_swing')    # the moment each of our scenarios turns dangerous
WINDOW_S = 6.0                                       # how long after it to look
CURVE = (-2.0, 6.0)                                  # speed curve, seconds around it
STEP_S = 0.1                                         # 10 Hz
BRAKE_ON, STOPPED_MS = 0.5, 0.5
MEASURES = ('score', 'route_pct', 'collided', 'hazard_s', 'speed_at_hazard', 'first_brake_s', 'min_speed', 'stop_s')
# Measures compared between a no-glare run and the glare runs; a missing brake or
# stop counts as the end of the window, so "never braked" is far from "braked at once".
COMPARED = ('collided', 'speed_at_hazard', 'first_brake_s', 'min_speed', 'stop_s')


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as fh:
        return [json.loads(line) for line in fh if line.strip()]


def condition(info):
    """(lighting, label, glare on?) from run_info.json: night, or day when the sun was placed."""
    glare, size, sun = info.get('glare_level', 0), info.get('glare_size', 1), info.get('sun_level', 0)
    if 'sun_altitude' in info:                       # the sky was placed: --sun or --sun-weather
        label = 'sun glare %g' % sun if sun > 0 else 'no glare'
        if glare > 0:
            label += ' + headlight glare %g' % glare
        return 'day', label, sun > 0 or glare > 0
    if glare > 0:
        return 'night', 'headlight glare %g%s' % (glare, '' if size == 1 else ' x%g' % size), True
    return 'night', 'no glare', False


def load_run(folder):
    info = json.load(open(os.path.join(folder, 'run_info.json'), encoding='utf-8'))
    lighting, label, glare_on = condition(info)
    row = {'run': os.path.basename(folder.rstrip('/')), 'route': info.get('name', info.get('id')),
           'lighting': lighting, 'condition': label, 'glare_on': glare_on}

    rec = {}
    res = os.path.join(folder, 'results.json')
    if os.path.exists(res):
        records = json.load(open(res, encoding='utf-8')).get('_checkpoint', {}).get('records', [])
        rec = records[0] if records else {}
    scores = rec.get('scores', {})
    row['score'] = scores.get('score_composed')
    row['route_pct'] = scores.get('score_route')
    row['collided'] = int(any(v for k, v in rec.get('infractions', {}).items() if k.startswith('collisions')))

    with open(os.path.join(folder, 'driving.csv'), encoding='utf-8') as fh:
        drive = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(fh)]
    events = read_jsonl(os.path.join(folder, 'scenario_events.jsonl'))
    hit = ([e for e in events if e['event'] in HAZARD_EVENTS] or
           [e for e in events if e['event'] != 'street_lights_off'])
    t0 = hit[0]['time_s'] if hit else None
    row['hazard_s'] = t0
    row['curve'] = None
    for k in ('speed_at_hazard', 'first_brake_s', 'min_speed', 'stop_s'):
        row[k] = None
    if t0 is None or not drive:
        return row

    def near(t):
        return min(drive, key=lambda r: abs(r['time_s'] - t))

    after = [r for r in drive if t0 - 1e-6 <= r['time_s'] <= t0 + WINDOW_S + 1e-6]
    row['speed_at_hazard'] = near(t0)['speed_ms']
    row['min_speed'] = min(r['speed_ms'] for r in after) if after else None
    brake = [r for r in after if r['brake'] >= BRAKE_ON]
    row['first_brake_s'] = round(brake[0]['time_s'] - t0, 2) if brake else None
    stop = [r for r in after if r['speed_ms'] < STOPPED_MS]
    row['stop_s'] = round(stop[0]['time_s'] - t0, 2) if stop else None

    # Speed on a fixed grid around the hazard; None past the end of the run.
    by_time = {round(r['time_s'], 1): r['speed_ms'] for r in drive}
    n = int(round((CURVE[1] - CURVE[0]) / STEP_S)) + 1
    row['curve'] = [by_time.get(round(t0 + CURVE[0] + i * STEP_S, 1)) for i in range(n)]
    return row


def mean_curve(curves):
    out = []
    for vals in zip(*curves):
        vals = [v for v in vals if v is not None]
        out.append(sum(vals) / len(vals) if vals else None)
    return out


def std_curve(curves):
    out = []
    for vals in zip(*curves):
        vals = [v for v in vals if v is not None]
        out.append(statistics.stdev(vals) if len(vals) > 1 else 0.0)
    return out


def rms(a, b):
    d = [(x - y) ** 2 for x, y in zip(a, b) if x is not None and y is not None]
    return math.sqrt(sum(d) / len(d)) if d else None


def describe(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return dict(n=0, mean=None, std=None, min=None, max=None)
    return dict(n=len(vals), mean=statistics.mean(vals), std=statistics.stdev(vals) if len(vals) > 1 else None,
                min=min(vals), max=max(vals))


def fmt(v, digits=2):
    return '-' if v is None else ('%.*f' % (digits, v))


def filled(run, k):
    v = run[k]
    return WINDOW_S if v is None and k in ('first_brake_s', 'stop_s') else v


def compare(base, glare):
    """Each no-glare run against the glare runs: curve distances and a standardized distance on COMPARED."""
    g_mean = mean_curve([r['curve'] for r in glare if r['curve']])
    spread = {}
    for k in COMPARED:                     # pooled std over both conditions, so the units cancel
        vals = [filled(r, k) for r in base + glare if filled(r, k) is not None]
        spread[k] = statistics.stdev(vals) if len(vals) > 1 and statistics.stdev(vals) > 0 else None
    g_avg = {k: statistics.mean([filled(r, k) for r in glare if filled(r, k) is not None] or [0]) for k in COMPARED}
    rows = []
    for r in base:
        if not r['curve']:
            continue
        others = [o['curve'] for o in base if o is not r and o['curve']]
        to_own = rms(r['curve'], mean_curve(others)) if others else None
        to_glare = rms(r['curve'], g_mean)
        nearest = min(glare, key=lambda g: rms(r['curve'], g['curve']) or 1e9) if glare else None
        z = [((filled(r, k) - g_avg[k]) / spread[k]) ** 2 for k in COMPARED
             if spread[k] and filled(r, k) is not None]
        rows.append({'run': r['run'], 'rms_to_glare_mean': to_glare, 'rms_to_other_no_glare': to_own,
                     'glare_like': None if to_glare is None or to_own is None else to_glare < to_own,
                     'measure_distance': math.sqrt(sum(z)) if z else None,
                     'nearest_glare_run': nearest['run'] if nearest else '',
                     'rms_to_nearest': rms(r['curve'], nearest['curve']) if nearest else None})
    rows.sort(key=lambda x: (x['rms_to_glare_mean'] is None, x['rms_to_glare_mean']))
    return rows


def plot(path, title, conds):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    n = int(round((CURVE[1] - CURVE[0]) / STEP_S)) + 1
    ts = [CURVE[0] + i * STEP_S for i in range(n)]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = ['#3b6fb6', '#d9822b', '#c23b3b', '#5a9e57']
    for (label, runs), color in zip(conds, colors):
        curves = [r['curve'] for r in runs if r['curve']]
        if not curves:
            continue
        for c in curves:
            ax.plot(ts, [math.nan if v is None else v for v in c], color=color, alpha=0.18, lw=0.8)
        m, s = mean_curve(curves), std_curve(curves)
        mm = [math.nan if v is None else v for v in m]
        ax.plot(ts, mm, color=color, lw=2.2, label='%s (n=%d)' % (label, len(curves)))
        ax.fill_between(ts, [a - b for a, b in zip(mm, s)], [a + b for a, b in zip(mm, s)], color=color, alpha=0.15)
    ax.axvline(0, color='0.4', ls='--', lw=1)
    ax.set_xlabel('seconds after the hazard moment')
    ax.set_ylabel('speed (m/s)')
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folders', nargs='+', help='run folders made by pull_run.py')
    ap.add_argument('--out', default='baseline', help='where to write the results (default ./baseline)')
    args = ap.parse_args()

    folders = [f for p in args.folders for f in glob.glob(os.path.expanduser(p))
               if os.path.exists(os.path.join(f, 'driving.csv')) and os.path.exists(os.path.join(f, 'run_info.json'))]
    if not folders:
        raise SystemExit('No pulled runs (folders with driving.csv and run_info.json) in: %s' % ' '.join(args.folders))
    runs = [load_run(f) for f in sorted(folders)]
    os.makedirs(args.out, exist_ok=True)

    with open(os.path.join(args.out, 'runs.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['run', 'route', 'lighting', 'condition'] + list(MEASURES))
        for r in runs:
            w.writerow([r['run'], r['route'], r['lighting'], r['condition']] + [r[k] for k in MEASURES])

    groups = {}
    for r in runs:
        groups.setdefault((r['route'], r['lighting']), {}).setdefault(r['condition'], []).append(r)

    lines, stats_rows, sim_rows = [], [], []
    for (route, lighting), conds in sorted(groups.items()):
        lines += ['=' * 100, '%s, %s' % (route, lighting), '']
        order = sorted(conds, key=lambda c: (conds[c][0]['glare_on'], c))   # no glare first
        lines.append('%-16s' % 'measure' + ''.join('%-36s' % ('%s (%d runs)' % (c, len(conds[c]))) for c in order))
        for k in MEASURES:
            cells = []
            for c in order:
                d = describe([r[k] for r in conds[c]])
                stats_rows.append(dict(route=route, lighting=lighting, condition=c, measure=k, runs=len(conds[c]), **d))
                cells.append('%-36s' % ('%s ± %s  [%s, %s]%s' % (fmt(d['mean']), fmt(d['std']), fmt(d['min']),
                                                                fmt(d['max']),
                                                                '' if d['n'] == len(conds[c]) else '  n=%d' % d['n'])))
            lines.append('%-16s' % k + ''.join(cells))
        lines.append('(mean ± std [min, max]; std needs 2+ runs; n=k: only k runs had a value, '
                     'e.g. braked within %g s)' % WINDOW_S)

        base = [c for c in order if not conds[c][0]['glare_on']]
        drawn = plot(os.path.join(args.out, 'speed_%s_%s.png' % (route, lighting)),
                     '%s, %s: speed around the hazard' % (route, lighting), [(c, conds[c]) for c in order])
        if drawn:
            lines.append('speed plot: speed_%s_%s.png' % (route, lighting))
        if len(base) != 1:
            lines.append('\n(no single no-glare condition here, so no look-alike ranking)')
            continue
        for g in [c for c in order if conds[c][0]['glare_on']]:
            sim = compare(conds[base[0]], conds[g])
            lines += ['', 'No-glare runs closest to "%s" (RMS speed difference over %g to +%g s, m/s; '
                      'glare-like = closer to the glare mean than to the other no-glare runs)' % (g, CURVE[0], CURVE[1]),
                      '  %-70s %8s %8s %6s %8s' % ('no-glare run', 'to glare', 'to own', 'like?', 'measures')]
            for s in sim:
                lines.append('  %-70s %8s %8s %6s %8s' % (s['run'][:70], fmt(s['rms_to_glare_mean']),
                                                          fmt(s['rms_to_other_no_glare']),
                                                          {True: 'yes', False: 'no'}.get(s['glare_like'], '-'),
                                                          fmt(s['measure_distance'])))
                sim_rows.append(dict(route=route, lighting=lighting, glare_condition=g, **s))
            lines.append('  %d of %d no-glare runs are glare-like. "measures" = distance to the glare runs\' means '
                         'over %s, in standard deviations.' % (sum(bool(s['glare_like']) for s in sim), len(sim),
                                                               ', '.join(COMPARED)))
        lines.append('')

    for name, rows in (('stats.csv', stats_rows), ('similarity.csv', sim_rows)):
        with open(os.path.join(args.out, name), 'w', newline='', encoding='utf-8') as fh:
            if rows:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    text = '\n'.join(lines)
    open(os.path.join(args.out, 'summary.txt'), 'w', encoding='utf-8').write(text + '\n')
    print(text)
    print('-> %s' % os.path.abspath(args.out))


if __name__ == '__main__':
    main()

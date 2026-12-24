"""Mean, spread and look-alikes over repeated DeepSight runs, glare against no glare.

Run each route several times per condition (run.py run ... --repeat 10) and gather
them with pull_run.py, which runs this on every repeated run (*_rep*) it holds and
writes <dest>/baseline/. To run it by hand:

    python baseline.py ~/glare_pulls/*_rep*                  # writes ./baseline/
    python baseline.py ~/glare_pulls/94001_* --out ~/baseline_94001

Each route and lighting is its own scenario with its own baseline, so night and
day are never mixed: night runs (headlight glare) are compared with the same
route at night with glare 0, and day runs (--sun: a clear evening, low sun) with
the same sky and no glare drawn (--sun-weather). Every run is lined up on its hazard
moment: when the pedestrian starts to walk, or when the oncoming car swings out.

Similarity is judged on the reaction only: from the hazard moment until every run of
the scenario has stopped, plus 0.5 s (all 6 s if some run never stops). That is when
the glare hides the hazard and DeepSight has to react; what it does after it has
stopped (when it drives off again) is left out.

It writes:
    summary.txt     per condition: n, mean, std, min, max of each measure; the
                    no-glare runs ranked by how close they reacted to the glare runs;
                    and the closest no-glare / glare pairs, with where to look in each video
    pairs.csv       those pairs: run folders, video time of the hazard, brake and stop times
    runs.csv        one row per run, every measure
    stats.csv       the per-condition numbers in summary.txt
    similarity.csv  each no-glare run against the glare runs
    speed_<route>_<night|day>.png   every run thin, each condition's mean ± 1 std
    means_<route>_<night|day>.png   the means only: speed ± 1 std with mean ± std brake
                    and stop times, the share of runs braking, and the share of glare
                    runs with headlights glaring in CAM_FRONT
    pairs_<route>_<night|day>_<glare>.png   no-glare and glare runs paired one-to-one,
                    most similar reaction first, one chart per pair, each labelled
                    with the video time of its hazard

Measures (times in seconds after the hazard moment):
    score, route_pct      Bench2Drive's driving score and route completion
    collided              1 if the run hit anything, else 0
    hazard_s              when the hazard moment came, seconds from the start
    speed_at_hazard       speed then, m/s
    first_brake_s         first step with brake >= 0.5 at or after it (blank: none within 6 s)
    min_speed             lowest speed in the 6 s after it
    stop_s                first time under 0.5 m/s (blank: no stop within 6 s)

A no-glare run is "glare-like" when its reaction is closer to the glare runs' mean
than to the mean of the other no-glare runs (RMS speed difference, m/s).
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import statistics

HAZARD_EVENTS = ('popout_walk', 'overtake_swing', 'crosswalk_walk', 'pullout_start')    # the moment each of our scenarios turns dangerous
WINDOW_S = 6.0                                       # how long after it to look
CURVE = (-2.0, 6.0)                                  # speed curve, seconds around it
STEP_S = 0.1                                         # 10 Hz
REACT_PAD = 0.5                                      # the reaction window runs to the last stop + this
BRAKE_ON, STOPPED_MS = 0.5, 0.5
MEASURES = ('score', 'route_pct', 'collided', 'hazard_s', 'speed_at_hazard', 'first_brake_s', 'min_speed', 'stop_s')
# Measures compared between a no-glare run and the glare runs; a missing brake or
# stop counts as the end of the window, so "never braked" is far from "braked at once".
COMPARED = ('collided', 'speed_at_hazard', 'first_brake_s', 'min_speed', 'stop_s')
COLORS = ['#3b6fb6', '#d9822b', '#c23b3b', '#5a9e57']    # no glare first, then each glare condition
N = int(round((CURVE[1] - CURVE[0]) / STEP_S)) + 1
TS = [round(CURVE[0] + i * STEP_S, 1) for i in range(N)]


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
    row = {'run': os.path.basename(folder.rstrip('/')), 'folder': os.path.abspath(folder),
           'route': info.get('name', info.get('id')), 'lighting': lighting, 'condition': label, 'glare_on': glare_on}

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
    row['video_s'] = None if t0 is None else round(t0 - STEP_S, 1)    # CAM_FRONT.mp4 shows step s at s/10 s
    row['curve'] = row['brake_curve'] = row['glare_curve'] = None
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

    # Speed, brake and glaring headlights on a fixed grid around the hazard; None past the end of the run.
    def on_grid(by_time):
        return [by_time.get(round(t0 + t, 1)) for t in TS]

    row['curve'] = on_grid({round(r['time_s'], 1): r['speed_ms'] for r in drive})
    row['brake_curve'] = on_grid({round(r['time_s'], 1): r['brake'] for r in drive})
    glare = [g for g in read_jsonl(os.path.join(folder, 'glare_log.jsonl')) if g.get('camera') == 'CAM_FRONT']
    if glare and 'frame' in hit[0]:
        f0 = hit[0]['frame']                             # CARLA frame of the hazard moment
        row['glare_curve'] = on_grid({round(t0 + (g['frame'] - f0) * STEP_S, 1): g.get('glaring_headlights', 0)
                                      for g in glare})
    return row


def short(run):
    """'rep05 12-03 16:24' from a run folder name (falls back to its last 30 characters)."""
    m = re.search(r'(rep\d+)_\d{4}(\d\d)(\d\d)-(\d\d)(\d\d)', run)
    return '%s %s-%s %s:%s' % m.groups() if m else run[-30:]


def clock(s):
    """Seconds as m:ss.s, for finding a moment in CAM_FRONT.mp4."""
    return '-' if s is None else '%d:%04.1f' % divmod(s, 60)


def react_window(runs):
    """(start, end) of the reaction, seconds after the hazard: until every run has stopped, plus a margin."""
    stops = [r['stop_s'] for r in runs if r['curve']]
    end = CURVE[1] if not stops or None in stops else min(CURVE[1], max(stops) + REACT_PAD)
    return 0.0, round(end, 1)


def clip(curve, win):
    return [v if v is not None and win[0] - 1e-6 <= t <= win[1] + 1e-6 else None for t, v in zip(TS, curve)]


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


def rms(a, b, win=None):
    if win:
        a, b = clip(a, win), clip(b, win)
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


def diff(a, b, k):
    return None if a[k] is None or b[k] is None else round(b[k] - a[k], 2)


def compare(base, glare, win):
    """Each no-glare run against the glare runs: reaction distances and a standardized distance on COMPARED."""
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
        to_own = rms(r['curve'], mean_curve(others), win) if others else None
        to_glare = rms(r['curve'], g_mean, win)
        nearest = min((g for g in glare if g['curve']), key=lambda g: rms(r['curve'], g['curve'], win) or 1e9,
                      default=None)
        z = [((filled(r, k) - g_avg[k]) / spread[k]) ** 2 for k in COMPARED
             if spread[k] and filled(r, k) is not None]
        rows.append({'run': r['run'], 'rms_to_glare_mean': to_glare, 'rms_to_other_no_glare': to_own,
                     'glare_like': None if to_glare is None or to_own is None else to_glare < to_own,
                     'measure_distance': math.sqrt(sum(z)) if z else None,
                     'nearest_glare_run': nearest['run'] if nearest else '',
                     'rms_to_nearest': rms(r['curve'], nearest['curve'], win) if nearest else None})
    rows.sort(key=lambda x: (x['rms_to_glare_mean'] is None, x['rms_to_glare_mean']))
    return rows


def pair_up(base, glare, win):
    """One-to-one pairs of a no-glare and a glare run, most similar reaction first (greedy on RMS)."""
    cands = []
    for i, b in enumerate(base):
        for j, g in enumerate(glare):
            d = rms(b['curve'], g['curve'], win) if b['curve'] and g['curve'] else None
            if d is not None:
                cands.append((d, i, j))
    used_b, used_g, out = set(), set(), []
    for d, i, j in sorted(cands):
        if i not in used_b and j not in used_g:
            used_b.add(i)
            used_g.add(j)
            out.append((d, base[i], glare[j]))
    return out


# ---------------------------------------------------------------- figures

def pyplot():
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None


def nan(c):
    return [math.nan if v is None else v for v in c]


def ms(d):
    return '%s ± %s s' % (fmt(d['mean']), fmt(d['std'])) if d['n'] else 'none'


def shade(ax, win, label=None):
    ax.axvspan(win[0], win[1], color='0.55', alpha=0.10, lw=0, label=label)
    ax.axvline(0, color='0.4', ls='--', lw=1)


def save(plt, fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def plot(path, title, conds, win):
    plt = pyplot()
    if not plt:
        return False
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for (label, runs), color in zip(conds, COLORS):
        curves = [r['curve'] for r in runs if r['curve']]
        if not curves:
            continue
        for c in curves:
            ax.plot(TS, nan(c), color=color, alpha=0.18, lw=0.8)
        m, s = nan(mean_curve(curves)), std_curve(curves)
        ax.plot(TS, m, color=color, lw=2.2, label='%s (n=%d)' % (label, len(curves)))
        ax.fill_between(TS, [a - b for a, b in zip(m, s)], [a + b for a, b in zip(m, s)], color=color, alpha=0.15)
    shade(ax, win, 'reaction window (compared)')
    ax.set_xlabel('seconds after the hazard moment')
    ax.set_ylabel('speed (m/s)')
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    return save(plt, fig, path)


def plot_means(path, title, conds, win):
    """Each condition's mean speed ± 1 std with mean ± std brake and stop times, the share braking,
    and the share of glare runs with headlights glaring in CAM_FRONT."""
    plt = pyplot()
    if not plt:
        return False
    fig, (ax, bx, gx) = plt.subplots(3, 1, figsize=(10, 7.4), sharex=True,
                                     gridspec_kw=dict(height_ratios=(3, 1.1, 0.8)))
    top = max((v for _, runs in conds for r in runs if r['curve'] for v in r['curve'] if v is not None), default=10)
    notes, glare_drawn = [], False
    for k, ((label, runs), color) in enumerate(zip(conds, COLORS)):
        runs = [r for r in runs if r['curve']]
        if not runs:
            continue
        m, s = nan(mean_curve([r['curve'] for r in runs])), std_curve([r['curve'] for r in runs])
        ax.plot(TS, m, color=color, lw=2.2, label='%s, mean ± 1 std (n=%d)' % (label, len(runs)))
        ax.fill_between(TS, [a - b for a, b in zip(m, s)], [a + b for a, b in zip(m, s)], color=color, alpha=0.18)
        y = top * (1.12 + 0.08 * k)            # mean ± std of the first brake (circle) and the stop (square)
        fb, st = describe([r['first_brake_s'] for r in runs]), describe([r['stop_s'] for r in runs])
        for d, marker in ((fb, 'o'), (st, 's')):
            if d['n']:
                ax.errorbar(d['mean'], y, xerr=d['std'] or 0, fmt=marker, color=color, ms=6, capsize=4, lw=1.4)
        bx.plot(TS, nan(mean_curve([r['brake_curve'] for r in runs])), color=color, lw=1.8)
        glared = [[None if v is None else float(v > 0) for v in r['glare_curve']] for r in runs if r['glare_curve']]
        if glared and runs[0]['glare_on']:
            gx.plot(TS, nan(mean_curve(glared)), color=color, lw=1.8)
            glare_drawn = True
        notes.append('%s: brake %s, stop %s, collided %d/%d' % (label, ms(fb), ms(st),
                                                               sum(r['collided'] for r in runs), len(runs)))
    for a in (ax, bx, gx):
        shade(a, win)
        a.spines[['top', 'right']].set_visible(False)
    ax.axvspan(0, 0, color='0.55', alpha=0.10, label='reaction window, %g to %g s (compared)' % win)
    ax.set_ylim(min(0, ax.get_ylim()[0]), top * (1.2 + 0.08 * len(conds)))
    ax.set_ylabel('speed (m/s)')
    ax.set_title(title)
    ax.legend(frameon=False, loc='lower left', fontsize=9)
    ax.text(0.99, 0.02, '\n'.join(notes + ['● first brake   ■ stop (mean ± std)']), transform=ax.transAxes,
            ha='right', va='bottom', fontsize=8.5, family='monospace',
            bbox=dict(boxstyle='round', fc='white', ec='0.8'))
    bx.set_ylabel('share\nbraking')
    bx.set_ylim(-0.05, 1.05)
    gx.set_ylabel('share with\nglare in view')
    gx.set_ylim(-0.05, 1.05)
    if not glare_drawn:
        gx.text(0.5, 0.5, 'no glare log', transform=gx.transAxes, ha='center', va='center', color='0.5')
    gx.set_xlabel('seconds after the hazard moment')
    return save(plt, fig, path)


def plot_pairs(path, title, pairs, base_label, glare_label, win):
    """One chart per no-glare / glare pair, most similar reaction first, zoomed on the reaction."""
    plt = pyplot()
    if not plt or not pairs:
        return False
    cols = min(5, len(pairs))
    rows = math.ceil(len(pairs) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.5 * cols, 3.1 * rows + 0.9), sharex=True, sharey=True,
                             squeeze=False)
    for ax in axes.flat[len(pairs):]:
        ax.axis('off')
    top = max(v for _, b, g in pairs for r in (b, g) for v in r['curve'] if v is not None)
    for k, (ax, (d, b, g)) in enumerate(zip(axes.flat, pairs)):
        shade(ax, win)
        if g['glare_curve']:                     # a strip along the bottom wherever the glare run's headlights glare
            on = [v is not None and v > 0 for v in g['glare_curve']]
            ax.fill_between(TS, -0.06 * top, 0, where=on, color=COLORS[1], alpha=0.5, lw=0, step='mid')
        for r, color in ((b, COLORS[0]), (g, COLORS[1])):
            ax.plot(TS, nan(r['curve']), color=color, lw=1.7)
            if r['first_brake_s'] is not None:
                ax.axvline(r['first_brake_s'], color=color, lw=1, ls=':')
            if r['stop_s'] is not None:
                ax.plot(r['stop_s'], 0, marker='s', color=color, ms=5, clip_on=False)
        db, dst = diff(b, g, 'first_brake_s'), diff(b, g, 'stop_s')
        ax.set_title('#%d  RMS %.2f m/s\nbrake %s s, stop %s s later with glare'
                     % (k + 1, d, '-' if db is None else '%+.1f' % db, '-' if dst is None else '%+.1f' % dst),
                     fontsize=8.5)
        ax.text(0.98, 0.97, '%s%s  ▶ %s\n%s%s  ▶ %s' % (short(b['run']), ' ✕' if b['collided'] else '',
                                                        clock(b['video_s']), short(g['run']),
                                                        ' ✕' if g['collided'] else '', clock(g['video_s'])),
                transform=ax.transAxes, ha='right', va='top', fontsize=7, family='monospace',
                bbox=dict(boxstyle='round', fc='white', ec='0.85', alpha=0.9))
        ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].set_xlim(-1.0, min(CURVE[1], win[1] + 1.5))
    axes[0, 0].set_ylim(-0.06 * top, top * 1.35)
    for ax in axes[-1]:
        ax.set_xlabel('s after hazard')
    for ax in axes[:, 0]:
        ax.set_ylabel('speed (m/s)')
    fig.suptitle('%s: %s (blue) paired one-to-one with %s (orange), most similar reaction first\n'
                 'grey = reaction window compared; dotted = first brake; square = stopped; orange strip = '
                 'glare run\'s headlights glaring in CAM_FRONT; ✕ = collided; ▶ = hazard in CAM_FRONT.mp4'
                 % (title, base_label, glare_label), fontsize=9.5)
    return save(plt, fig, path)


# ---------------------------------------------------------------- summary

def build(folders, out):
    """The whole baseline for these pulled run folders, written to `out`; returns the summary text."""
    runs = [load_run(f) for f in sorted(folders)]
    os.makedirs(out, exist_ok=True)

    with open(os.path.join(out, 'runs.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['run', 'route', 'lighting', 'condition'] + list(MEASURES))
        for r in runs:
            w.writerow([r['run'], r['route'], r['lighting'], r['condition']] + [r[k] for k in MEASURES])

    groups = {}
    for r in runs:
        groups.setdefault((r['route'], r['lighting']), {}).setdefault(r['condition'], []).append(r)

    lines, stats_rows, sim_rows, pair_rows = [], [], [], []
    for (route, lighting), conds in sorted(groups.items()):
        lines += ['=' * 100, '%s, %s' % (route, lighting), '']
        order = sorted(conds, key=lambda c: (conds[c][0]['glare_on'], c))   # no glare first
        win = react_window([r for c in order for r in conds[c]])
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
        lines.append('reaction window compared below: %g to %g s after the hazard (until every run had stopped, '
                     '+%g s)' % (win[0], win[1], REACT_PAD))

        title = '%s, %s' % (route, lighting)
        for name, fn in (('speed', plot), ('means', plot_means)):
            if fn(os.path.join(out, '%s_%s_%s.png' % (name, route, lighting)), title, [(c, conds[c]) for c in order],
                  win):
                lines.append('%s plot: %s_%s_%s.png' % (name, name, route, lighting))

        base = [c for c in order if not conds[c][0]['glare_on']]
        if len(base) != 1:
            lines.append('\n(no single no-glare condition here, so no look-alike ranking)')
            continue
        for g in [c for c in order if conds[c][0]['glare_on']]:
            sim = compare(conds[base[0]], conds[g], win)
            lines += ['', 'No-glare runs closest to "%s" (RMS speed difference over the reaction window, m/s; '
                      'glare-like = closer to the glare mean than to the other no-glare runs)' % g,
                      '  %-18s %8s %8s %6s %8s  %s' % ('no-glare run', 'to glare', 'to own', 'like?', 'measures',
                                                         'nearest glare run')]
            for s in sim:
                lines.append('  %-18s %8s %8s %6s %8s  %s (%s)' % (
                    short(s['run']), fmt(s['rms_to_glare_mean']), fmt(s['rms_to_other_no_glare']),
                    {True: 'yes', False: 'no'}.get(s['glare_like'], '-'), fmt(s['measure_distance']),
                    short(s['nearest_glare_run']), fmt(s['rms_to_nearest'])))
                sim_rows.append(dict(route=route, lighting=lighting, glare_condition=g, **s))
            lines.append('  %d of %d no-glare runs are glare-like. "measures" = distance to the glare runs\' means '
                         'over %s, in standard deviations.' % (sum(bool(s['glare_like']) for s in sim), len(sim),
                                                               ', '.join(COMPARED)))

            pairs = pair_up(conds[base[0]], conds[g], win)
            tag = re.sub(r'\W+', '_', g).strip('_')
            lines += ['', 'Pairs, most similar reaction first (one-to-one; RMS over the reaction window, m/s; '
                      'brake / stop in s after the hazard; X = collided; video = hazard moment in CAM_FRONT.mp4)',
                      '  %3s %6s  %-20s %-11s %-7s   %-20s %-11s %-7s' % ('#', 'RMS', 'no glare', 'brake/stop', 'video',
                                                                     g[:20], 'brake/stop', 'video')]
            for k, (d, b, gr) in enumerate(pairs, 1):
                lines.append('  %3d %6.2f  %-20s %-11s %-7s   %-20s %-11s %-7s' % (
                    k, d, short(b['run']) + (' X' if b['collided'] else ''),
                    '%s / %s' % (fmt(b['first_brake_s'], 1), fmt(b['stop_s'], 1)), clock(b['video_s']),
                    short(gr['run']) + (' X' if gr['collided'] else ''),
                    '%s / %s' % (fmt(gr['first_brake_s'], 1), fmt(gr['stop_s'], 1)), clock(gr['video_s'])))
                pair_rows.append(dict(route=route, lighting=lighting, glare_condition=g, rank=k, rms_reaction=round(d, 3),
                                      brake_later_s=diff(b, gr, 'first_brake_s'), stop_later_s=diff(b, gr, 'stop_s'),
                                      no_glare_run=b['run'], no_glare_video=clock(b['video_s']),
                                      no_glare_collided=b['collided'], glare_run=gr['run'],
                                      glare_video=clock(gr['video_s']), glare_collided=gr['collided'],
                                      no_glare_folder=b['folder'], glare_folder=gr['folder']))
            if plot_pairs(os.path.join(out, 'pairs_%s_%s_%s.png' % (route, lighting, tag)), title, pairs, base[0], g,
                          win):
                lines.append('  pairs plot: pairs_%s_%s_%s.png' % (route, lighting, tag))
        lines.append('')

    for name, rows in (('stats.csv', stats_rows), ('similarity.csv', sim_rows), ('pairs.csv', pair_rows)):
        with open(os.path.join(out, name), 'w', newline='', encoding='utf-8') as fh:
            if rows:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    text = '\n'.join(lines)
    open(os.path.join(out, 'summary.txt'), 'w', encoding='utf-8').write(text + '\n')
    return text


def usable(paths):
    """The pulled run folders among these paths (globs allowed): those with driving.csv and run_info.json."""
    return [f for p in paths for f in sorted(glob.glob(os.path.expanduser(p)))
            if os.path.exists(os.path.join(f, 'driving.csv')) and os.path.exists(os.path.join(f, 'run_info.json'))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folders', nargs='+', help='run folders made by pull_run.py')
    ap.add_argument('--out', default='baseline', help='where to write the results (default ./baseline)')
    args = ap.parse_args()
    folders = usable(args.folders)
    if not folders:
        raise SystemExit('No pulled runs (folders with driving.csv and run_info.json) in: %s' % ' '.join(args.folders))
    print(build(folders, args.out))
    print('-> %s' % os.path.abspath(args.out))


if __name__ == '__main__':
    main()

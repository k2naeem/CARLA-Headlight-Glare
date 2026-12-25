"""Copy saved scenarios with the street lights dimmed instead of off, to compare the two.

With the lights off the road is nearly black. Dimmed, it can still be seen and the
headlights still glare. Everything else about the scenario stays as it was saved.

    python make_dim_routes.py                         # four T03 ones, one of each kind of place
    python make_dim_routes.py T03-0105 T03-0085       # these ones
    python make_dim_routes.py all                     # every kept one with the lights off

Routes go to routes/dim/ and into routes/index.json, for

    python batch.py run ~/glare_runs/t03_dim --family dim

They are drafts: running this again wipes them. T03-0105 becomes draft 60105 (a second
version, T03-0105v2, 602105). To put a good one in the catalogue in place of the dark one:

    python ../catalogue/catalogue.py keep 60105 --replaces T03-0105
"""
import argparse
import json
import os
import re
import shutil
import sys
import xml.etree.ElementTree as ET

from make_routes import HERE, ROUTES, save_index

FAMILY = 'dim'
CATALOGUE = os.path.join(os.path.dirname(HERE), 'catalogue')
# Two cars in a city, the kerb on a residential street, an object at the edge of town, and
# an open road, where there may be few lights to dim.
EXAMPLES = ('T03-0105', 'T03-0085', 'T03-0053', 'T03-0002')


def saved_scenarios(topic):
    """{id: (its folder, scenario.json)} of the kept scenarios of one topic."""
    found = {}
    folder = os.path.join(CATALOGUE, topic)
    for sid in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        path = os.path.join(folder, sid, 'scenario.json')
        if os.path.exists(path):
            with open(path, encoding='utf-8') as fh:
                entry = json.load(fh)
            if entry['status'] == 'kept':
                found[sid] = (os.path.join(folder, sid), entry)
    return found


def tag_value(tags, name):
    """'2' from the tag 'lanes-2' for name 'lanes', or None."""
    return next((t[len(name) + 1:] for t in tags if t.startswith(name + '-')), None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('ids', nargs='*', default=list(EXAMPLES), help="saved ids, or 'all' (default: four T03 ones)")
    args = ap.parse_args()

    saved = saved_scenarios('T03')
    unlit = [sid for sid, (_, s) in saved.items() if s['params'].get('street_lights') == 'off']
    ids = unlit if args.ids == ['all'] else args.ids
    wrong = [sid for sid in ids if sid not in unlit]
    if wrong or not ids:
        sys.exit('Not a kept T03 scenario with the street lights off: %s' % (', '.join(wrong) or 'none found'))

    out = os.path.join(ROUTES, FAMILY)
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)
    drafts = []
    for sid in ids:
        folder, entry = saved[sid]
        number, version = re.match(r'T03-(\d+)(?:v(\d+))?$', sid).groups()
        draft_id = '60%s%s' % (version or '', number[1:])
        variant = entry['variant'].replace('Dark', '') + 'Dim'
        name = '%s_%s_%s' % (draft_id, variant, entry['town'])
        tree = ET.parse(os.path.join(folder, 'route.xml'))
        for route in tree.getroot().iter('route'):
            route.set('id', draft_id)
            for scenario in route.iter('scenario'):
                scenario.find('street_lights').set('value', 'dim')
        path = os.path.join(out, name + '.xml')
        tree.write(path, encoding='utf-8', xml_declaration=True)
        tags = entry['tags']
        drafts.append({'id': draft_id, 'name': name, 'family': FAMILY, 'topic': 'T03',
                       'scenario': entry['scenario'], 'variant': variant, 'control': 'control' in tags,
                       'condition': tag_value(tags, 'condition') or 'dim', 'town': entry['town'],
                       'file': os.path.relpath(path, ROUTES), 'meet': entry['source'].get('meet') or ['', ''],
                       'sidewalk': 'sidewalk' in tags, 'lanes': int(tag_value(tags, 'lanes') or 1),
                       'sun_offset': entry['conditions'].get('day_glare', {}).get('sun_offset', 0.0),
                       'approach_m': entry.get('approach_m'), 'est_duration_s': entry.get('est_duration_s'),
                       'copy_of': sid,
                       'extra_tags': [t for t in tags if t != 'unlit' and not t.startswith('condition-')]})
        print('   %s  from %s' % (name, sid))
    save_index(FAMILY, drafts)
    print('Saved %d routes to %s' % (len(drafts), out))


if __name__ == '__main__':
    main()

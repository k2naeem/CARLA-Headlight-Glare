# GlareBench catalogue

Scenarios you have watched, liked and saved for good. Each one is a topic
(one hazard story, such as T01 "crosswalk during a left turn") played out at
one place, and it never changes once saved, so every run of it, now or in a
year, is the same test.

## How a scenario gets here

1. **Make drafts** on the GPU machine, from `../custom_scenarios`:
   ```bash
   python make_topic_routes.py T01 T04 # any of T01, T02, T04–T12 and T14
   ```
   ```bash
   python make_side_road_routes.py     # T13: a car pulls out of a side road (71xxx–73xxx)
   ```
   ```bash
   python make_centre_line_routes.py   # T15: a pedestrian waiting on the centre line (61xxx–63xxx)
   ```
   ```bash
   python make_routes.py               # T03 pedestrian steps out, T07 overtake (91xxx–98xxx)
   ```
   Drafts land in `../custom_scenarios/routes/` and may change whenever they
   are regenerated.
2. **Watch a draft** with the NPC driver, from `../bench2drive_scenarios`:
   ```bash
   python batch.py run ~/glare_runs/night1 --family t01,t04
   ```
3. **Keep it** if it is good:
   ```bash
   python catalogue.py keep 99001 --note "walker steps out right in front of the lamps"
   ```
   It is copied to `T01/T01-0001/` (`route.xml` and `scenario.json`) and
   listed in `catalogue.csv`.
4. **Run it** by id or topic, under one or more of its saved conditions:
   ```bash
   python run.py run T01-0001 --condition night_clean,night_glare --driver deepsight --repeat 10
   ```
   ```bash
   python run.py run T01 --condition all
   ```

## What is fixed

| Fixed in the saved files | Where |
|---|---|
| The route and every scenario parameter (place, distances, speeds, the pedestrian's model) | `route.xml` |
| Traffic seed | `scenario.json` `seed` (passed to the leaderboard) |
| Conditions: `night_clean`, `night_glare`, `day_clean`, `day_glare`, each a fixed glare level and size, sun level, sun angle and headlight setting | `scenario.json` `conditions` |
| Sun position, worked out once along the road where the hazard is | `conditions.day_*.sun_azimuth` |
| Split (train or test; Town05 and Town13 default to test), tags, your note | `scenario.json` |
| Where it came from: draft id, file hash, git commit | `scenario.json` `source`, `commit` |

Night and day are separate conditions with their own clean twin, so each
glare run has a no-glare run of exactly the same scenario to compare with
(`baseline.py`).

What still varies is the driver: hazards are timed off the ego, so the
world does the same thing relative to it every run, and `--repeat` measures
how the driver itself differs.

## Changing a saved scenario

Never edit the files in place. Keep a new draft as a new version, which
retires the old one; the old files stay so past results keep their meaning:

```bash
python catalogue.py keep 99007 --replaces T01-0001      # saved as T01-0001v2
```

```bash
python catalogue.py retire T01-0003 --reason "walker clips the kerb"
```

A retired scenario is left out of topic runs (`run.py run T01`) but still
runs by its id.

## Topics

`python catalogue.py topics` lists them. All 15 are coded. T03 (pedestrian
steps out mid-block), T13 (car pulls out of a side road) and T15 (pedestrian
waiting on the centre line) have been run and have scenarios here. The other
twelve have only been tested on stand-ins for CARLA:
`../custom_scenarios/README.md` says how each works.

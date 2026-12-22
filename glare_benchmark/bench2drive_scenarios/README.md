# Bench2Drive scenarios

The Bench2Drive night scenarios worth testing under oncoming headlight glare,
saved one file per route, plus one script that runs them with your glare on
DeepSight's cameras. The leaderboard's NpcAgent drives by default (no model
loaded); `--driver deepsight` lets DeepSight drive.

| File | |
| --- | --- |
| `run.py` | Everything: `extract`, `list`, `check`, `run`, `summary` |
| `batch.py` | Run many drafts unattended on several GPUs (`run`), and grade them and collect their videos (`report`) |
| `glare_agent.py` | The leaderboard agent: NpcAgent drives, the cameras record with glare |
| `check_sun.py` | Checks where CARLA puts the sun, for sun glare (once per CARLA install) |
| `scenarios/` | Made by `run.py extract`: one route file per scenario, by family (kept out of git) |

## Setup on the Ubuntu machine (once)

You need CARLA 0.9.15 with AdditionalMaps (Town12/13), and a Bench2Drive
leaderboard. Use the `bench2drive/` folder of DeepSight's repo: its leaderboard
runs at 10 Hz, as DeepSight will later. Only the code is used, not the model.

```bash
git clone --depth 1 https://github.com/hotdogcheesewhite/DeepSight ~/DeepSight
```

```bash
echo 'export B2D_DIR=$HOME/DeepSight/bench2drive CARLA_ROOT=$HOME/CARLA_0.9.15 GLARE_OUT=$HOME/glare_runs' >> ~/.bashrc
```

Open a new terminal (or `source ~/.bashrc`), activate your CARLA conda env,
then from this folder:

```bash
python run.py extract
```

```bash
python run.py check
```

`check` lists anything missing. Two things it often flags:
- the Python packages CARLA's driver needs: `pip install networkx shapely`
- DeepSight's leaderboard starts CARLA on GPU adapter 4. On a machine with
  fewer GPUs, change `int(4)` to `int(0)` on line 208 of
  `$B2D_DIR/leaderboard/leaderboard/leaderboard_evaluator.py`.

## Run

```bash
python run.py run overtaking --glare 1.0
```

The target is a family, `all`, or route ids like `3410` or `3410,3436`
(`python run.py list` shows them). Options: `--out` (default `$GLARE_OUT`),
`--glare` (0 to 2), `--headlights`, `--sun` (0 to 2, see below), `--sun-weather`, `--gpu`,
`--port`, `--no-strict`.

**Debug view.** Every 10 steps (`--debug-every`, 0 = off) each run saves
`debug/step_<step>.jpg`: the front frame with each lit car drawn where the
glare code places it, labelled with its id, verdict and distance (green =
detected, red = rejected). `glare_debug.jsonl` holds the numbers, including the
camera position the glare code uses next to where the camera should be.

**Only driving vehicles with their headlights on glare.** A vehicle counts as
driving once it has moved faster than 1 m/s during the run. A car waiting at a
light that drove there still glares, a car pulling out of a parking spot
starts glaring when it moves, and a parked car never glares, even if
Bench2Drive has its lights on. A driving vehicle with its low and high beams
off never glares either. Cars, trucks and buses glare from two headlamps,
motorcycles from one, bicycles never.

**Headlights.** Bench2Drive's night traffic mostly drives with its headlights
off, so on its own there is little to glare. `--headlights low` (the default)
switches on low beams for every driving car or motorcycle within 90 m of the
ego, each step, and stops CARLA's Traffic Manager from switching them back
off; `high` adds high beams; `scene` keeps Bench2Drive's lighting. Scenario
vehicles whose scenario sets their lights (role `scenario no lights`, such as
our scenarios' cars) are never switched on, so a car a scenario drives dark
stays dark and does not glare. Each run records the mode in
its folder name, and `headlights.json` counts the driving, parked and lit
cars. Bench2Drive itself turns scenario cars' lights off beyond about 50 m of
the ego, so those light up only when closer; background traffic stays lit to
90 m. Keep Bench2Drive's own files unedited.

**The ego's own headlights.** Bench2Drive turns the ego's low beams on at
night, but on the large maps (Town12, Town13) they barely light the road, so
the road ahead is lit only by other cars. `--ego-lights auto` (the default)
keeps low beams on in Town01 and high beams on the large maps, where they
light the road about as much as low beams do in Town01. `low` or `high` forces
one beam everywhere; `off` leaves Bench2Drive's. `run_info.json` records it.

| Family | Scenarios | Why |
| --- | --- | --- |
| `overtaking` | 6 | Passing a blockage into oncoming traffic whose headlights are the glare |
| `junction_left_turns` | 6 | Yielding to a car its own headlights wash out |
| `other_junctions` | 12 | Other turns with oncoming traffic |
| `crossings` | 8 | Cyclists and pedestrians; glare overlaps them only by chance |
| `controls` | 7 | Highways and merges: little oncoming glare, results should not change |

Each route runs on its own (a crash stops only that route) into its own
folder, so runs never overwrite each other:

```
~/glare_runs/
├── 3410_AccidentTwoWays_Town13_glare1_low_20261103-143530/
│   ├── compare_CAM_FRONT.mp4   clean | glared front camera, the whole route
│   ├── model_view/             the 10 inputs as DeepSight would see them
│   ├── camera/  clean/  meta/  glare_log.jsonl  headlights.json  run.log  run_info.json
└── summary.csv
```

When the routes finish, `run.py` prints one line per run: steps with glaring
headlights on each front camera, missing frames, and PASS/FAIL. A run passes
when every frame got its segmentation and depth, every front frame with
glaring headlights changed, and every front frame without them is identical to
the clean copy. `hidden` counts the steps a pedestrian or cyclist is mostly
washed out by glare, out of the steps one is in view; `hazard` counts the
steps a scenario's hazard vehicle, visible in the clean frame, is hidden by
glare, out of the steps it is visible clean (see `../custom_scenarios`). `python run.py summary <folder>` prints it again for any
folder, including the copy on your Mac.

NpcAgent obeys lights and stops for cars, but ignores pedestrians and cannot
overtake, so on blocked-lane routes it waits until the route times out. It
still sees the oncoming traffic while it waits.

Run inside `tmux` over SSH so a dropped connection does not stop a route.

## Sun glare

`--sun` adds a low sun's glare, on its own or with headlight glare. Without
it, nothing changes: night routes stay dark.

```bash
python run.py run 94001 --glare 0 --sun 1
```

- **The route becomes a clear evening.** `run.py` writes `route_sun.xml` into
  the run folder: a copy of the route whose weather is clear and dry, with
  the sun placed relative to where the route sets off. Bench2Drive applies
  that weather itself, the same along the whole route, so the sun stays
  fixed in the world and the lighting is steady: shadows match it, and its
  street and car lights stay off as in daylight.
- **Where the sun is.** With no angle given, it uses the defaults at the top
  of `run.py`: `SUN_ALTITUDE_DEFAULT = 8` degrees up and
  `SUN_OFFSET_DEFAULT = 0` degrees right of the starting heading, a low sun
  just above the road ahead, where sun-glare crashes happen in real life.
  `--sun-altitude` and `--sun-offset` (negative = left) override them.
- **A baseline to compare against.** `--sun-weather` gives the same clear
  evening and sun with no glare drawn, so a `--sun-weather` run and a
  `--sun 1` run differ only by the glare. (`--sun 0` keeps the route's own
  weather, so a night route stays dark.)
- **What it looks like.** A white sun cut by trees and roofs in front of it,
  a gold blow-out round it that washes out vehicles near the sun, thin
  uneven spikes, haze and a windscreen streak, and a darker rest of the
  frame. `--sun` sets how strong (0.5 mild, 1 the tuned look, 2 harsh) and
  `--glare-size` how wide. Trees, buildings and hills hide the sun; vehicles
  and people in front of it don't switch it off.
- **Records.** Run folders get `_sun<level>` (or `_sunweather`) in their name; `run_info.json`
  has the sun's settings and the azimuth used; `glare_log.jsonl` has a
  `sun` entry per frame, including how `visible` it was.

Once per CARLA install, check the sun lands where the glare is drawn: start
CARLA on its own (port 2000, nothing else running) and run
`python check_sun.py`. Details are in the
[guide](../../DEEPSIGHT_GLARE_SCENARIOS.md#sun-glare).

## Our pop-out-from-glare scenarios

`run.py` also runs the scenarios in `../custom_scenarios` (family
`glare_popout`), once `python ../custom_scenarios/make_routes.py` has written
their routes. See that README.

```bash
python run.py run glare_popout --glare 1.0 --headlights scene
```

## Saved scenarios (the catalogue)

Scenarios saved with `../catalogue/catalogue.py` run by id (`T01-0001`) or
topic (`T01`) under a saved condition, which sets the glare, sun and
headlights for you; the saved traffic seed is passed to the leaderboard.
`all` leaves them out. See [the catalogue](../catalogue/README.md).

```bash
python run.py run T01-0001 --condition night_clean,night_glare --driver deepsight --repeat 10
```

`run_info.json` records the `condition`, so `baseline.py` groups the runs as
usual.

## Copy the videos to your Mac

On the Mac; copies each run's video and the summary, keeping folder names:

```bash
rsync -avm --include='*/' --include='compare_CAM_FRONT.mp4' --include='summary.csv' --exclude='*' <user>@<ubuntu-host>:glare_runs/ ~/glare_runs/
```

## Running DeepSight instead of NpcAgent

`--driver deepsight --checkpoint <model folder>` lets DeepSight drive on the
glared cameras (`glare_qwen_agent.py` at the repo root). Step-by-step guide:
[DEEPSIGHT_GLARE_SCENARIOS.md](../../DEEPSIGHT_GLARE_SCENARIOS.md).

## A baseline over repeated runs

DeepSight drives a little differently each time, so one run per condition can
mislead. `--repeat N` runs each route N times, each in its own folder
(`..._rep01_<date-time>`, `..._rep02_...`). For each scenario, run the glare
condition and its no-glare baseline 10 times each:

```bash
python run.py run 94001 --driver deepsight --glare 0   --repeat 10   # pedestrian, no glare
python run.py run 94001 --driver deepsight --glare 1 --glare-size 2 --repeat 10
python run.py run 98001 --driver deepsight --glare 0   --repeat 10   # motorcycle
python run.py run 98001 --driver deepsight --glare 1 --glare-size 2 --repeat 10
python run.py run 94001 --driver deepsight --glare 0 --sun-weather --repeat 10   # sun: same sky, no glare
python run.py run 94001 --driver deepsight --glare 0 --sun 1 --repeat 10
```

Then gather each scenario's repeats into their own folder. `pull_run.py` sees
the `_rep` runs and builds the baseline in `<dest>/baseline/` by itself:

```bash
python pull_run.py ~/glare_runs/94001_*_rep* --dest ~/glare_pulls/94001_baseline
```

(`python baseline.py <pulled folders> --out <folder>` does the same by hand.)

Each route and lighting is its own scenario with its own baseline: night runs
(headlight glare) against night at glare 0, day runs (sun glare) against the
same evening sky with no glare (`--sun-weather`), so the two kinds of glare are
never compared with each other's baseline. Every run is lined up on its hazard
moment (the pedestrian starts to walk, or the car swings out to overtake). For
each condition it gives the mean, standard deviation, minimum and maximum of the
driving score, route completion, collisions, speed then, time to first brake,
lowest speed and time to stop.

Runs are compared on their reaction only: from the hazard moment until every run
has stopped (+0.5 s), so what DeepSight does after stopping is left out. The
outputs are:

- `means_*.png`: each condition's mean speed ± 1 std, mean ± std brake and stop
  times, the share of runs braking, and the share of glare runs with headlights
  glaring in CAM_FRONT.
- `pairs_*.png` and `pairs.csv`: each no-glare run paired with one glare run,
  most similar reaction first. Each pair is labelled with the time of the hazard
  in each run's `CAM_FRONT.mp4` (▶), so you can review the footage side by side.
- `summary.txt`: the numbers, the no-glare runs ranked by how close they reacted
  to the glare runs (*glare-like*: nearer the glare mean than the other no-glare
  runs' mean), and the pairs table.

`baseline.py`'s docstring lists every output file.

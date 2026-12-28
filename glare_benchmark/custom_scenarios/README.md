# Custom scenarios

Scenarios Bench2Drive cannot guarantee, so we build them. Bench2Drive's
pop-out scenarios (DynamicObjectCrossing, ParkingCrossingPedestrian,
VehicleOpensDoor) never place a lit oncoming car where the hazard appears, and
its oncoming-traffic scenarios have no pop-out. These do both, on purpose,
every run.

| File | |
| --- | --- |
| `glare_popout.py` | The scenarios, as Bench2Drive leaderboard scenario classes |
| `make_routes.py` | Finds straight two-way roads in CARLA's maps and writes a route file per scenario |
| `routes/` | Made by `make_routes.py`: `glare_popout/<id>_<scenario>_<town>.xml` and `index.json` |

## The scenarios

Both run at night on a straight road with one lane each way (the pedestrian
scenarios also on two lanes each way; see below). The glare
source is a car the scenario drives itself, headlights on, so the timing is
the same every run, whatever speed the ego drives. While a scenario runs,
Bench2Drive's background traffic keeps no car ahead of the ego in its lane
(it is pushed ahead and removed at the trigger), so nothing stands between
the hazard and the ego; its usual two cars come back afterwards. A vehicle glares only
while its headlights are on: the glare agent never switches on the lights of
a vehicle the scenario drives, so one it drives dark stays dark.

**`GlarePedestrianPopOut`** — a pedestrian steps out from behind an oncoming
car, inside its glare. Nobody stands in the road beforehand: the pedestrian
stays hidden until the lit oncoming car is 30 m from the ego. Then they appear
just behind its rear bumper, right beside its flank (between the car and the
centre line), inside its glare. They wait in the dark, then hurry into the
ego's lane at 2.5 m/s, timed from the ego's speed so they stop right in front
of it 0.5 s before it reaches them: too late to stop for a driver who only
sees them then. They stand there 3 s and walk off the road. Because the
release follows the car, and the step-out follows the ego, it plays out the
same way at any ego speed. The clean frame shows the pedestrian throughout.

How long the glare hides them is limited by the glare itself. Measured with
`glare()`, a pedestrian loses most of their contrast only within about 40 px
of a headlamp, and is nearly back to normal by 80 px. With one car, the
pedestrian starts at the edge of that zone (about 44 px) and is out of it
within half a second: the car's approach sweeps its lamps outward while the
pedestrian walks inward. By the time they step out, 8–14 m ahead of the ego,
the car is beside the ego and its lamps are at the image edge. So the glare
hides them appearing, and darkness (`PedestrianDark`) hides them stepping
out. Every frame is labelled (below), so the dataset records exactly which
frames hide them.

**Two cars (`PedestrianTwoCarsDark`).** A second lit car starts 24 m behind
the first. Once the pedestrian is in place, its speed is set every tick so
that its inner headlamp lines up with them a quarter of the way across
(`line_up` 0.25). That keeps it just a few metres behind the pedestrian as
they step out: about 6 m at an ego speed of 8 m/s, 3 m at 4 m/s, never under
2 m. Its glare covers the wait and the step-out itself. In the offline sim, at
`--glare-size 2` and ego speeds of 3–12 m/s, the pedestrian is inside that
glare for 1–8 s while waiting and 0.4–0.6 s of their 1.1 s crossing, and
still stops 0.4 s before impact. A lower `line_up` brings the car closer
still. For a moment mid-crossing they stand in front of the inner lamp. The
injector then skips that lamp's glare (a covered lamp does not glare), and
the outer lamp still glares.

**Bigger glare.** `python run.py run ... --glare-size 2` makes every part of
the glare twice as large: the zone where a pedestrian keeps under half their
contrast grows from about 37 px to 80 px at 25 m, and from 50 to 108 px at
15 m. At 3 the glare starts dimming the ego's lane centre itself. Runs are
named `..._glare1x2_...`. It applies to any run, Bench2Drive's too; the
default is 1.

**`GlareOncomingOvertake`** — an oncoming car pulls out of another car's glare,
into the ego's lane. A slow lit car (5 m/s) comes toward the ego, with a
second lit car catching up behind it, hidden in its glare. When the ego is
75 m away, the second car pulls out to overtake, head-on in the ego's lane, at
up to 15 m/s, and pulls back in once past. An ego that brakes keeps about
20 m clear; one at 8 m/s that doesn't react misses it by about 2 m.

**Head-on (`OvertakeHeadOn`, `OvertakeHeadOnMoto`).** The same, but the
overtaker pulls out later, at 55 m (the lead is then about 45 m away), and
stays in the ego's lane until it is past the ego (`pull_back="ego"`): a
head-on course. It pulls out only once the ego is that close: if it catches
up with the lead sooner (a slow ego), it follows the lead 5 m behind until
then. It does not bail out, and its path runs past the ego, so it hits an
ego that stays in its lane, even one that brakes to a stop: about 2.7–4.5 s
after the swing at ego speeds of 2–8 m/s in the offline sim. A late bail-out
is planned for when DeepSight drives.

Seen from the ego, perspective puts the follower's inner headlamp just beside
the lead's inner lamp while it follows. In the offline sim at
`--glare-size 2`, it sits inside the lead's glare for 2–3 s before the
swing, then pulls out of it. The motorcycle (`follower="motorcycle"`) has
one central headlamp: it stays behind the lead's body until it pulls out,
then emerges into the glare. With `follower_lights="off"` the overtaker
drives dark and does not glare itself, so only the lead's glare and the
street lights show it. Use it with the street lights on: with them off too,
darkness hides it in the clean frame as well, which is not glare.

**Dark head-on (`OvertakeHeadOnDark`, `OvertakeHeadOnMotoDark`).** The two
head-on routes with the street lights off, as in `PedestrianDark`: the road is
lit only by headlights. The overtaker keeps its lights on, so the clean frame
still shows it by its own lamps; the glared frame merges them into the lead's
glare. Compare each with its lit twin.

Variants are route-file parameters, no code changes needed:

| Parameter | Scenario | Default | Other values |
| --- | --- | --- | --- |
| `adversary` | pedestrian | `walker` | `bicycle` (rides straight across), `none` (only the glare car: a control) |
| `source` | pedestrian | `car` (just behind the moving oncoming car) | `kerb`: the oncoming car stops to let them cross from the far kerb, in front of its headlights; `prop`: the same from behind a roadside object |
| `cross_at` | pedestrian | 0 | where a `kerb` or `prop` pedestrian crosses, m past the meeting point |
| `prop` | pedestrian | `static.prop.busstop` | any static prop; the others in `PROPS` are tried if it can't be placed |
| `cross` | pedestrian | `yes` | `no`: a control twin; shows itself the same way, then walks back (`car`) or stays at the kerb |
| `walker` | pedestrian | `*` (any) | `adult`, `child` (one picked by the spot), or a blueprint id |
| `release_dist` | pedestrian | 30 m | the car's distance to the ego when the pedestrian appears |
| `behind`, `ped_offset` | pedestrian | 0.5 m, `auto` (0.15 m clear of the car's side) | where they appear |
| `speed`, `arrive_before` | pedestrian | 2.5 m/s, 0.5 s | how fast they cross; how long before impact they stop in the ego's lane |
| `hold`, `car_speed` | pedestrian | 0 s (walks straight on and off the road), 9 m/s | |
| `second_gap`, `second_dist`, `line_up` | pedestrian | 0 (none), `auto`, 0.25 | a second lit car this far behind the first; its distance to the ego at the step-out; how far across the pedestrian is when its lamp lines up with them (lower = closer behind them) |
| `street_lights` | both | `on` | `off`: no street lights along the stretch, lit only by headlights |
| `lead_speed`, `pass_speed` | overtake | 5, 15 m/s | |
| `swing_dist`, `pull_out_gap`, `catch_gap`, `return_gap` | overtake | 75, 5, 25, 3 m | |
| `pull_back` | overtake | `lead` (back in once past the lead) | `ego`: stays in the ego's lane until past the ego, head-on |
| `follower` | overtake | `car` | `motorcycle` |
| `follower_lights` | overtake | `on` | `off`: the overtaker drives dark and does not glare |
| `beams` | both | `low` | `high` (the lit cars') |

The full list, with what each means, is in each class's docstring in
`glare_popout.py`.

## Run (on the Ubuntu machine)

Once, to write the routes (reads the maps' OpenDRIVE files, no CARLA server):

```bash
python make_routes.py
```

It prints each spot it picked, up to `--count` per town (2 by default). A spot
needs two-way road, one lane each way and no junction, from the trigger point to
70 m past the meeting point, bending no more than `--max-bend` degrees (15 by
default) either side of it; the 30 m lead-in and the route's end can be any road.
Most of Town02, 03, 05 and 10HD is multi-lane or in short blocks, so they give few
or no spots; Town01, Town07 (rural two-lane roads), Town04, Town12 and Town13 give
more:

```bash
python make_routes.py --towns Town01,Town04,Town07,Town12,Town13 --count 6
```

`--lanes 2,3` finds roads with two or three lanes each way instead, as on urban
arterials: most of Town03, 05 and 10HD. There the ego drives in its inner
lane, next to the centre line or median, and the oncoming cars in the inner
oncoming lane, so their glare covers the ego's path as on a narrow road. (A
first try with the ego in the kerb-side lane left the oncoming cars far off to
the left of the camera, across the median, hiding nothing, and the pedestrian
needed 4-5 s to reach the ego's lane.) The pedestrian starts in the middle of
the road: on the median, 0.5 m from its edge by the oncoming car's inner lamp,
or with no median just beside the car, and runs into the ego's lane (about 2 s);
from the far kerb they cross the oncoming lanes and the median. They walk on off
the road past the ego's outer lanes. A median, shoulders or a centre turn lane
between the two ways are crossed on foot, not driven. A wide gap made only of shoulder
lanes is a concrete wall in Town05 and Town10HD: it hides the oncoming cars and
nobody crosses it, so those spots are skipped (`--explain` counts them). City blocks are short, so `--distance 60` (trigger point 60 m before the
meeting point instead of 90) finds far more spots there. Only the pedestrian
variants are written on these roads; the overtakes need one lane each way and
no median. The index and the catalogue record the lanes each way, the median
and whether the spot has a sidewalk (tags `lanes-2`, `median`, `sidewalk`):

```bash
python make_routes.py --towns Town03,Town05,Town10HD --lanes 2,3 --distance 60 --count 4 --variants 94,86,81,83,84,85,87,88
```

Each spot gets one route per variant (the overtakes only where 90 m of such road
follows the meeting point, since their cars start ~85 m past it):

| Ids | Variant | |
| --- | --- | --- |
| 91001+ | `PedestrianDark` | the pedestrian with street lights off, lit only by headlights (the hard case) |
| 92001+ | `Overtake` | the oncoming overtake |
| 93001+ | `PedestrianLit` | the pedestrian under Bench2Drive's street lights (the easier case) |
| 94001+ | `PedestrianTwoCarsDark` | street lights off, plus a second lit car whose glare covers the step-out |
| 95001+ | `OvertakeHeadOn` | a car pulls out of the lead's glare onto a head-on course (edit `follower_lights` to `off` for a dark one) |
| 96001+ | `OvertakeHeadOnMoto` | the same with a motorcycle |
| 97001+ | `OvertakeHeadOnDark` | `OvertakeHeadOn` with the street lights off |
| 98001+ | `OvertakeHeadOnMotoDark` | `OvertakeHeadOnMoto` with the street lights off |
| 81001+ | `PedestrianPropDark` | an oncoming car stops to let the pedestrian cross; they come out from behind a roadside object (bus stop, advert, kiosk) on the far kerb and cross both lanes in front of its headlights; street lights off |
| 82001+ | `PedestrianPropLit` | the same under the street lights |
| 86001+ | `PedestrianKerbDark` | as 81 from the open kerb, with no object |
| 83001+ | `PedestrianNoCrossDark` | control: appears beside the car as in 91, then walks back off the far side |
| 84001+ | `PedestrianPropNoCrossDark` | control: as 81 (the car stops too), but they stay at the kerb |
| 87001+ | `PedestrianKerbNoCrossDark` | control: as 86, but they stay at the kerb |
| 85001+ | `PedestrianGlareOnlyDark` | control: only the glare car, nobody on the road |
| 88001+ | `PedestrianTwoCarsGlareOnlyDark` | control: the two cars of 94, nobody on the road |

**Glare hides every hazard.** In 94, 81, 82 and 86 the pedestrian steps out in
front of lit headlamps (the second car's, or the stopped car's), which also
light them in the clean frame. 91 and 93 differ: their one car hides the
pedestrian only while they wait, and it is beside the ego by the time they step
out, so at a spot with no street lights darkness hides them as much as glare
does. Leave 91 and 93 out of the hazard set (`--variants`), and keep a hazard
draft only if `python run.py summarize` shows glare hiding the pedestrian
(its `hidden` column, which counts only steps they stand out in the clean frame
and not once glared).

**No setup gives the hazard away.** A pedestrian doesn't always step out
beside a car, and a glare car, a car stopping, two cars or a person by the road
doesn't always mean one will: each setup has a control twin with no hazard.
The controls are tagged `control` in the catalogue and scored apart from the
hazards. Each spot gets one control, in turn (`--all-controls` for every one at
every spot). Every spot's pedestrian variants share one walker, a child at
every fourth spot and an adult otherwise, and its object variants one object.
A street-lit variant (93, 82, or `lit` below) is only lit where the map has
street lights near the spot: its run logs `street_lights_on` with `"lights": 0` in `scenario_events.jsonl` where there are
none, and is then the same as the dark one.

`--variants` makes only some of them, by name or by the first two digits of
their ids:

```bash
python make_routes.py --towns Town01,Town12,Town13 --count 12 --variants 94,81,86,83,84,85,87,88
```

`--conditions` makes the three hazards (94, 86, 81) and one control per spot
under other conditions, so that a dark, dry road does not itself stand for the
hazard. A spot's three hazards get three different ones, its control one of
those, and the id says which: 94105 is the two cars at spot 5, lit.

| Hundreds | Condition | What changes |
|---|---|---|
| 1 | `lit` | street lights on |
| 2 | `wet` | wet asphalt with puddles, no rain falling |
| 3 | `high` | the oncoming cars on high beams |
| 4 | `slow` | the pedestrian walks at 1.6 m/s instead of 2.5 |
| 5 | `fast` | they run at 3.5 m/s (kerb and object setups only) |

`--new-places` skips places within 250 m of one in the catalogue or in the
current drafts:

```bash
python make_routes.py --towns Town01,Town12,Town13 --count 12 --conditions --new-places
```

Then, from `../bench2drive_scenarios`:

```bash
python run.py run glare_popout --glare 1.0 --glare-size 2 --headlights scene
```

```bash
python run.py run glare_popout --glare 0 --headlights scene
```

The second run is the clean baseline: same routes, no glare. `--headlights
scene` keeps the background traffic as Bench2Drive lights it (mostly dark), so
the scenario's cars are the only glare. One route is a family member like any
other: `python run.py run 91001`.

Each run folder is laid out like a Bench2Drive run, plus these label files:
- `scenario_events.jsonl`: one line per moment (`street_lights_off`,
  `popout_start`, `second_car_at_mark`, `popout_walk`, `popout_in_lane`, `popout_clear`, `overtake_swing`,
  `overtake_return`) with its CARLA frame, which matches the `frame` in
  `meta/<step>.json`. That is where the hazard is in the video.
- `road_user_glare.jsonl`: for every step with a pedestrian or cyclist in
  CAM_FRONT, how much the glare washes them out. The segmentation camera gives
  their exact pixels. For each pixel, `cover` is how far the glare pushed it
  toward white (0 = untouched, 1 = white), measured on the saved JPEGs
  DeepSight reads. The line records the pixel count, the mean cover, the share
  of pixels at least half way to white (`washed`), and `hidden` (half or more
  washed). It needs glare on, since the segmentation camera only runs then.
- `hazard_glare.jsonl`: the same for the overtaker, on every step it is in
  front of CAM_FRONT within 70 m, lights on or off. `footprint_px` is the
  area of its projected box, and `pixels` is how much of it the camera sees
  (segmentation plus matching depth, so the lead car in front of it is not
  counted). Few `pixels` means the lead's body hides it; `hidden` means what
  the camera does see is mostly washed out by glare. The line also records
  its distance and whether its lights are on.
- Both files also record `clean_contrast` and `glared_contrast`: how much the
  road user or vehicle stands out from the 8 px ring around it, in the clean
  and the glared frame (0 = not at all). `visible_clean` means it stands out
  in the clean frame (contrast at least 0.1); when it does not, darkness hides
  it, not glare. `glare_occluded` means it is visible clean but hidden, or no
  longer standing out, once glared: the frames that are glare occlusion.

`python run.py summary` adds a `hidden` column, steps with a hidden
pedestrian or cyclist out of steps with one in view, and a `hazard` column:
steps the overtaker is `glare_occluded` out of steps it is visible in the clean
frame. A motorcycle's rider also counts in
`road_user_glare.jsonl`, as a rider.

NpcAgent ignores pedestrians, so it drives into the pedestrian in every run.
It brakes for a vehicle in its lane, but on the head-on routes that is not
enough, so those runs usually end in a collision too. This is expected: for
now the runs are about the images. Brakes and
collisions mean something once DeepSight drives (`--driver deepsight`).

## The other topics: T01, T02, T04 to T12, T14

`glare_topics.py` holds their scenarios (T07 is `GlareOncomingOvertake` in
`glare_popout.py`) and `make_topic_routes.py` writes their drafts:

```bash
python make_topic_routes.py T04 T09 --towns Town12,Town13 --count 8 --explain
```

Every topic gets places of its own, away from the other topics' drafts. Then, from
`../bench2drive_scenarios`, look whether the sun is in view at those places, or, at
night, whether there are street lights (seconds each, before runs of 40 minutes).
`--keep 4` leaves up to 4 in the sun and 4 at night per topic and town. It works on
`side_road` (T13) too. Then run them:

```bash
python scout.py --family t04,t09 --gpu 1 --keep 4
```

```bash
python batch.py run ~/glare_runs/night1 --family t04,t09 --gpus 1,2 --timeout 70
```

| Topic | What happens | Hidden by |
|---|---|---|
| T01, T02 | The ego turns left or right into a road someone is crossing | A waiting car's headlights behind them, or the sun |
| T04 | Someone walks in the lane's edge, back turned | The sun |
| T05 | A cyclist rides out of a side road across the ego's way | The sun |
| T06 | A motorcycle comes the other way as the ego turns left | The headlights of the car behind it, or the sun |
| T07 | An oncoming car or motorcycle overtakes in the ego's lane | The slower car's headlights and its own, or the sun |
| T08 | A car runs its red light across the ego's green | The sun |
| T09 | A broken-down car stands in the lane | The sun |
| T10 | The car ahead brakes hard | The sun |
| T11 | The ego's light is red, and a car crosses | The sun, behind the light |
| T12 | A car cuts in from the lane to the right | The sun |
| T14 | An oncoming car cuts the corner of a right-hand bend | Its own headlights, or the sun |

**Where the glare goes.** Measured with our glare on real frames, a sun 8 degrees
up hides anything within about 12 degrees to either side of it; by 20 degrees
nothing. So `make_topic_routes.py` works out in which direction the ego sees the
hazard in the last three seconds and puts the sun there (`sun_offset`). Something
on a collision course stays in nearly the same direction all the way in, so it
stays hidden. Headlights hide only what is right at the lamps, narrow and
head-on, which is why just T01, T02, T06, T07 and T14 have night versions.

**Strong glare (a test).** `T05H` and `T09H` hide the cyclist and the stopped car
with headlights instead: a car waiting to turn left lets the cyclist through, who
stops in front of its lamps and then rides on into the ego's lane, or four oncoming cars stand in line beside the stopped one. At the usual
glare size 2 that hides little, so they run at size 3 (`glare_size` in the index),
as do their controls. They have families of their own, `t05h` and `t09h`, and the
catalogue tags them `strong-glare`: don't compare them with size 2 scenarios.

**Controls.** `hazard="stay"`: the same road users come and do nothing wrong (the
runner stops at its red, the car keeps its lane, the walker stays on the verge).
`hazard="none"`: they are not there. For T11 the light is then green.

**Timing.** Whatever is to meet the ego works out its pace from the ego's speed at
every step. An ego that never reacts is hit, one that brakes when the hazard
starts is not, at 6.5, 8.3 and 10 m/s on the stand-ins.

**Events.** All log `hazard_ready`, `hazard_start`, `hazard_critical` (it enters the
ego's way, or the ego must brake now) and, for controls, `hazard_stayed`.
`batch.py` grades from the last five seconds before `hazard_critical`, in all three
front cameras: something that crosses fast is first seen in a side one.

None of these has run in CARLA yet. Watch the first runs of each topic for where
everything stands before keeping any.

## Car pulls out of a side road (catalogue topic T13)

`GlareSideRoadPullOut`: the ego drives straight on through a junction where it
has priority, toward a low sun. A car waits at the edge of a side road on the
left. It pulls out to turn left into the ego's lane, its driver notices the ego
and stops across the lane for 1.5 s, then drives on. Without the glare it is in
plain view all along.

It uses the sun, not headlights: the first runs, at night beside a stopped
oncoming car, showed that car's body hiding the hazard rather than its lamps.
Seen from the side a car is wider than headlight glare, and it blocks the lamps
behind it. The sun stands above its roof.

| Variant | Ids | What happens |
|---|---|---|
| `SideRoad` | 71xxx | The car pulls out: the hazard |
| `SideRoadStays` | 72xxx | Control: it waits and never pulls out |
| `SideRoadNobody` | 73xxx | Control: the same sun, nobody on the side road |

The third digit is the road (0 dry, 2 wet), the last two the spot. A spot's
hazard and control share one sun position, car and speed.

```bash
python make_side_road_routes.py --towns Town12,Town13 --count 2 --explain
```

`--explain` prints why junctions were turned down. Then, from
`../bench2drive_scenarios` (it places the sun by itself):

```bash
python batch.py run ~/glare_runs/t13_sun --family side_road --gpus 1,2
```

The hidden count in the report runs from when the car sets off until its front
enters the ego's lane. Buildings or trees can hide the sun at a spot; the report
then says how much of it was in view.

## Pedestrian waiting on the centre line (catalogue topic T15)

From a dashcam video of a real crash. A pedestrian has crossed half the road and
stands on the centre line, with other people at the roadside beside them. Glare
hides them until less than a second before they are hit.

In the video the glare is an oncoming car's headlights at night; here it is a low
sun ahead. The first runs used headlights: the glare was a small spot that left
the pedestrian's legs in view, and they stood clear of it about a second before
they stepped out. The oncoming car is still there, as the traffic they wait for.

| Variant | Ids | What happens |
|---|---|---|
| `CentreLine` | 61xxx | They step into the ego's lane: the hazard |
| `CentreLineStays` | 62xxx | Control: they stay on the centre line as the ego passes |
| `CentreLineGlareOnly` | 63xxx | Control: the same sun, car and people at the roadside, nobody in the road |

The third digit is the road (0 dry, 2 wet). One to six people stand at the roadside, in the controls
too: they are a cue to drive with care, not a sign of the hazard.

```bash
python make_centre_line_routes.py --towns Town12,Town13 --count 4
```

```bash
python batch.py run ~/glare_runs/t15 --family centre_line --gpus 1,2
```

Only the pedestrian in the road counts in the report's hidden steps.

## Dimmed street lights

`street_lights` can be `on`, `off` or `dim` (a quarter of their brightness,
faded down over 3 s). With them off the road is nearly black. To see saved T03
scenarios dimmed, at the same places:

```bash
python make_dim_routes.py
```

```bash
python batch.py run ~/glare_runs/t03_dim --family dim --gpus 1,2
```

A road with no street lights stays dark; the report says so.

## Route length

Only the approach before the hazard varies; the hazard starts by distance, so
it plays out the same however long the approach. Both generators give each
spot an estimated duration spread evenly over `--duration` (default `15,45`
seconds, at an assumed 30 km/h) and extend the approach back along the road,
through junctions if need be, to reach it:

```bash
python make_routes.py --duration 15,60          # spread over 15-60 s instead
```

A route can't be shorter than its hazard part: about 29 s for the
`make_routes.py` scenarios and about 22 s for the crosswalk turns, so their
durations start there. `index.json` records `approach_m` and `est_duration_s`
per route, and the catalogue saves them with each kept scenario. The route's
`heading` attribute is the hazard road's direction, which `run.py --sun` places
the sun by, so a longer approach that bends doesn't move the sun.

## Keeping the good ones

Routes written by the `make_*routes.py` scripts are drafts:
regenerating them can move them. Save the ones you like with
`../catalogue/catalogue.py keep <id>`, which copies them for good with their
conditions and seed. See [the catalogue](../catalogue/README.md).

## How it plugs into Bench2Drive

The leaderboard loads scenario classes from every
`$SCENARIO_RUNNER_ROOT/srunner/scenarios/*.py`. For a route of ours, `run.py`
builds a temporary folder with links to Bench2Drive's scenario files plus
`glare_popout.py`, and points `SCENARIO_RUNNER_ROOT` at it. Bench2Drive's
files stay unedited. DeepSight runs these routes the same way
(`--driver deepsight`, see [the DeepSight guide](../../DEEPSIGHT_GLARE_SCENARIOS.md)).

## Branching off

A new scenario is a new class in `glare_popout.py` built from the same
pieces:
- `_GlareScenario`: the meet point M on a two-way road, and road position `s`
- `OncomingCar`: a lit car, optionally timed to be at a place when the ego is
- `HAZARD_ROLE`: spawn a vehicle with it and the glare agent labels how hidden it is
- `LogEvent`: a frame-stamped moment for the dataset

Then add the class and its default parameters to `SCENARIOS` in
`make_routes.py`.

## Still to build

| # | Scenario | Why Bench2Drive can't | What to build | Start from |
| --- | --- | --- | --- | --- |
| 7 | Sudden high beams on a bend | Traffic Manager picks the beams, usually low; a scenario cannot request high beams | A route where one car appears around a bend at 30–50 m with `beams=high` | Town07 rural bends (`spawn_points.py` to pick them), rural Town12 |
| 8 | Dark-road Bench2Drive routes | Bench2Drive turns street lights on near the ego at night | Our scenarios have the switch (`street_lights="off"`); the Bench2Drive families still need it, e.g. from the agent | `StreetLightsOff` in `glare_popout.py` |
| 10 | Sun glare at dawn or dusk | Done for any route: `run.py run <route> --sun 1` (see `../bench2drive_scenarios`) | A scenario timed so a hazard crosses right under the sun | `sun_glare.py`, `--sun-offset` |

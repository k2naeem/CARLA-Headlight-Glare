"""Something pops out of oncoming headlight glare: Bench2Drive leaderboard scenarios.

Two scenarios on a straight two-way road at night. In each, one lit oncoming
car is the glare source, timed so the hazard appears beside or behind its
headlamps as seen from the ego's front camera:

GlarePedestrianPopOut
    A lit oncoming car drives toward the ego. When it is `release_dist` metres
    from the ego, a pedestrian (or cyclist) appears just behind its rear
    bumper, right beside its flank (between the car and the centre line). Seen
    from CAM_FRONT they appear next to the car's inner headlamp, inside its
    glare. They wait there, then hurry into the ego's lane, timed from the
    ego's speed to stop right in front of it `arrive_before` seconds before
    the ego reaches them.

    The glare only takes a pedestrian's contrast away within ~40 px of a lamp
    (measured with glare(): contrast against the local brightness drops to
    0.2-0.6 there, and is nearly back by 80 px). The pedestrian is that close
    to the lamp only while the car is 25-40 m away; nearer, the lamps sweep to
    the edge of the image. Hence release_dist 30 and a start tight against the
    car. The release follows the car, not the ego, so it lines up at any ego
    speed. The clean frame shows the pedestrian throughout; only the glare
    hides them. A larger glare (run.py --glare-size 2) widens that zone to
    ~80 px at 25 m.

    With second_gap > 0 a second lit car follows the first. It is timed so
    its inner lamp lines up with the pedestrian a quarter of the way across
    (line_up), a few metres behind them, so its glare covers the wait and the
    step-out itself, which the first car, by then beside the ego, cannot.

    On a road with two (or more) lanes each way, as on an urban arterial, the
    ego drives in its inner lane and the oncoming cars in the inner oncoming
    lane, so the cars pass close beside the ego's path and their glare covers
    it. (From the kerb-side lane they are far off to the left of the camera,
    across the median, and hide nothing.) The pedestrian starts in the middle
    of the road: on the median beside the car's inner lamp, or with no median
    just beside the car, and runs into the ego's lane. From the far kerb
    ('kerb', 'prop') they cross the oncoming lanes and any median. Either way
    they walk on off the road past the ego's outer lanes.

    source="centre" (topic T15) comes from a dashcam video of a real crash: a
    pedestrian has crossed half the road and stands on the centre line, waiting,
    with other people at the roadside beside them. Seen from the ego's lane they
    are in line with an oncoming car whenever that car is as far beyond them as
    the ego is before them, so its glare covers them for the whole approach. Then
    they step out into the ego's lane.

GlareOncomingOvertake
    A slow lit oncoming car with a second vehicle close behind it, hidden in
    its glare. When the ego is within `swing_dist` of the second one, it pulls
    out into the ego's lane to overtake, head-on, and pulls back in once past
    the lead, or (pull_back="ego") only once past the ego: a head-on course
    the ego must avoid. The second vehicle is a car or a motorcycle (one
    headlamp, narrow, easily lost beside the lead's lamps), with its lights on
    or off.

GlareTurnCrosswalk
    Topic T01 of the catalogue: the ego turns left at a junction and a
    pedestrian crosses the road it turns into, on the crosswalk. A lit car
    waits just behind that crosswalk in the road's inbound lane, facing the
    ego, so as the ego comes out of the turn the pedestrian walks out right in
    front of its headlamps. By day (run.py --sun) the sun is placed along the
    road the ego turns into, so the same crossing is under the sun.
    custom_scenarios/make_turn_routes.py finds the junctions.

GlareSideRoadPullOut
    Topic T13 of the catalogue: the ego drives straight on through a junction it
    has priority at, toward a low sun (run.py --sun). A car pulls out of a side road
    on the left and turns left into the ego's lane, in plain view but for the sun's
    glare. Its driver then notices the ego and stops across the lane for a moment
    before driving on. Headlights can't hide it: seen from the side a car is wider
    than their glare, and it blocks the lamps behind it. (glare_car="on" adds a
    stopped oncoming car by the side road, but its body hides more than its lamps.)
    custom_scenarios/make_side_road_routes.py finds the junctions.

The oncoming cars drive a fixed plan with their own headlights on (low or
high beams), so they glare under any --headlights mode, and the role name
'scenario no lights' keeps the leaderboard's lights behaviour from switching them
off. With street_lights="off" the street lights along the stretch stay off
(the leaderboard switches them on near the ego at night), so the road is lit only
by headlights. With glare 0 the same run is the clean baseline: any change in
the ego's behaviour is the glare's doing.

Every parameter can be set in the route file, as CARLA's leaderboard 2.0 scenarios do
(<release_dist value="20"/>); custom_scenarios/make_routes.py writes route
files with all of them. Each timing moment (pop-out start, in the ego's lane,
overtake swing and return) is appended to $GLARE_OUTPUT/scenario_events.jsonl
with its CARLA frame, which matches meta/<step>.json of the run.

The leaderboard finds scenario classes in $SCENARIO_RUNNER_ROOT/srunner/
scenarios/*.py; bench2drive_scenarios/run.py links this file in there for the
run, so Bench2Drive's own files stay unedited.
"""
import json
import math
import os

import carla
import py_trees

from agents.navigation.local_planner import LocalPlanner, RoadOption

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.timer import GameTime
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import (ActorDestroy,
                                                                      AtomicBehavior,
                                                                      Idle,
                                                                      KeepVelocity,
                                                                      MovePedestrianWithEgo)
from srunner.scenariomanager.scenarioatomics.atomic_criteria import CollisionTest
from srunner.scenariomanager.scenarioatomics.atomic_trigger_conditions import (DriveDistance,
                                                                               InTriggerDistanceToLocation,
                                                                               InTriggerDistanceToVehicle)
from srunner.scenarios.basic_scenario import BasicScenario
from srunner.tools.background_manager import (ChangeOppositeBehavior,
                                             ChangeRoadBehavior,
                                             HandleJunctionScenario,
                                             LeaveSpaceInFront)

BEAMS = {
    'low': carla.VehicleLightState.Position | carla.VehicleLightState.LowBeam,
    'high': (carla.VehicleLightState.Position | carla.VehicleLightState.LowBeam
             | carla.VehicleLightState.HighBeam),
}
# RouteLightsBehavior (CARLA's scenario_runner, MIT) switches the lights of 'scenario' cars on
# and off by distance; it leaves this role alone, so the cars keep our lights.
ROLE = 'scenario no lights'
# The same, marking the vehicle the glare agent labels (hazard_glare.jsonl).
HAZARD_ROLE = 'scenario no lights hazard'
CAR_MODEL = 'vehicle.lincoln.mkz_2017'   # the oncoming model of carla_script_closed_loop.py
# Roadside objects a pedestrian can wait behind (source="prop"), tried in this order
# after the one the route asks for.
PROPS = ('static.prop.busstop', 'static.prop.advertisement', 'static.prop.kiosk_01', 'static.prop.container')
CAR_HALF_M = 2.45    # half the length of CAR_MODEL
YIELD_GAP_M = 2.5    # a yielding car stops with its front this far beyond the crossing line
YIELD_DECEL = 3.0    # and slows to it at this many m/s^2
EGO_CRUISE_MS = 8.3  # the ego's usual speed, to work out when the pedestrian must set off
BICYCLE_MODEL = 'vehicle.diamondback.century'
# BackgroundActivity keeps this many of its cars ahead of the ego in its lane;
# our scenarios set it to 0 while they run and put it back after.
BA_FRONT_VEHICLES = 2
# street_lights="off" darkens every street light this close to the meet point,
# which covers the whole stretch make_routes.py picks.
DARK_RADIUS_M = 130.0
# On a road with a median a pedestrian from beside the oncoming car waits on the
# median this far in from its edge by the oncoming lane.
MEDIAN_EDGE_M = 0.5


def get_value_parameter(config, name, p_type, default):
    if name in config.other_parameters:
        return p_type(config.other_parameters[name]['value'])
    return default


def along(wp, dist):
    """The waypoint `dist` metres further along wp's lane (behind it if negative)."""
    if abs(dist) < 0.01:
        return wp
    found = wp.next(dist) if dist > 0 else wp.previous(-dist)
    if not found:
        raise ValueError('lane ends within %.0f m of %s' % (abs(dist), wp.transform.location))
    return found[0]


def lane_plan(wp, length, step=2.0):
    """wp's lane ahead of it, every `step` metres for `length` metres, for a LocalPlanner."""
    plan = [wp]
    while len(plan) * step < length:
        found = plan[-1].next(step)
        if not found:
            break
        plan.append(found[0])
    return [(w, RoadOption.LANEFOLLOW) for w in plan]


def oncoming_lane(wp):
    """The oncoming lane beside wp; the scenarios need a two-way road."""
    left = wp.get_left_lane()
    if left is None or left.lane_type != carla.LaneType.Driving or left.lane_id * wp.lane_id > 0:
        raise ValueError('no oncoming lane left of the ego lane at %s: these scenarios need a '
                         'two-way road (make_routes.py finds them)' % wp.transform.location)
    return left


def same_way_lanes_left(wp):
    """The driving lanes of wp's own direction left of wp (between it and the centre
    line), nearest first; none on a road with one lane each way."""
    lanes, left = [], wp.get_left_lane()
    while left is not None and left.lane_type == carla.LaneType.Driving and left.lane_id * wp.lane_id > 0:
        lanes.append(left)
        left = left.get_left_lane()
    return lanes


def oncoming_lanes(wp):
    """(the oncoming driving lanes, innermost first; metres of median between the two
    ways), across any lanes of wp's own direction: with more lanes each way and the
    ego in the kerb-side lane, its inner lanes lie between them. A median, shoulders
    or a centre turn lane between the two ways are crossed, not driven."""
    inner = (same_way_lanes_left(wp) or [wp])[-1]
    median, cur = 0.0, inner.get_left_lane()
    for _ in range(6):
        if cur is None or cur.lane_type == carla.LaneType.Driving:
            break
        median += cur.lane_width
        cur = cur.get_left_lane() if cur.lane_id * inner.lane_id > 0 else cur.get_right_lane()
    if cur is None or cur.lane_type != carla.LaneType.Driving or cur.lane_id * wp.lane_id > 0:
        raise ValueError('no oncoming lane left of the ego lane at %s: these scenarios need a '
                         'two-way road (make_routes.py finds them)' % wp.transform.location)
    lanes = [cur]
    right = lanes[0].get_right_lane()                 # an oncoming lane's right is away from the centre
    while right is not None and right.lane_type == carla.LaneType.Driving and right.lane_id * lanes[0].lane_id > 0:
        lanes.append(right)
        right = right.get_right_lane()
    return lanes, median


def motorcycle_model():
    """A motorcycle blueprint, one with modelled lights if there is one (always the same pick)."""
    bikes = sorted((bp for bp in CarlaDataProvider.get_world().get_blueprint_library().filter('vehicle.*')
                    if bp.has_attribute('base_type') and bp.get_attribute('base_type').as_str() == 'motorcycle'),
                   key=lambda bp: (not (bp.has_attribute('has_lights')
                                        and bp.get_attribute('has_lights').as_bool()), bp.id))
    if not bikes:
        raise ValueError('no motorcycle blueprint in this CARLA build')
    return bikes[0].id


def planner(vehicle, max_throttle=0.75):
    """A LocalPlanner tuned for the leaderboard's tick rate (10 Hz for DeepSight)."""
    dt = CarlaDataProvider.get_world().get_settings().fixed_delta_seconds or 0.1
    return LocalPlanner(vehicle, opt_dict={
        'dt': dt, 'max_throttle': max_throttle, 'max_brake': 0.5,
        'lateral_control_dict': {'K_P': 1.95, 'K_I': 0.05, 'K_D': 0.2, 'dt': dt},
        'longitudinal_control_dict': {'K_P': 1.0, 'K_I': 0.05, 'K_D': 0, 'dt': dt},
    }, map_inst=CarlaDataProvider.get_map())


def log_event(event, **data):
    """Append a timing moment to $GLARE_OUTPUT/scenario_events.jsonl (no-op without it)."""
    out = os.environ.get('GLARE_OUTPUT')
    if not out:
        return
    entry = {'event': event, 'frame': CarlaDataProvider.get_world().get_snapshot().frame,
             'time_s': round(GameTime.get_time(), 2)}
    entry.update(data)
    with open(os.path.join(out, 'scenario_events.jsonl'), 'a', encoding='utf-8') as fh:
        fh.write(json.dumps(entry) + '\n')


class LogEvent(AtomicBehavior):
    """Logs one event (with data_fn()'s numbers) and succeeds."""

    def __init__(self, event, data_fn=None, name='LogEvent'):
        super().__init__(name)
        self._event = event
        self._data_fn = data_fn

    def update(self):
        log_event(self._event, **(self._data_fn() if self._data_fn else {}))
        return py_trees.common.Status.SUCCESS


class OncomingCar(AtomicBehavior):
    """Drives a lit car down its plan at `speed` m/s and keeps its headlights on.

    Never finishes on its own.
    """

    def __init__(self, actor, plan, speed, lights, name='OncomingCar'):
        super().__init__(name, actor)
        self._plan = plan
        self._speed = speed
        self._lights = lights
        self._planner = None

    def initialise(self):
        self._planner = planner(self._actor)
        self._planner.set_global_plan(self._plan)
        super().initialise()

    def _target_speed(self):
        return self._speed

    def update(self):
        self._actor.set_light_state(carla.VehicleLightState(self._lights))
        self._planner.set_speed(self._target_speed() * 3.6)
        self._actor.apply_control(self._planner.run_step())
        return py_trees.common.Status.RUNNING


class YieldingCar(OncomingCar):
    """An oncoming car that stops to let a pedestrian cross: it slows at YIELD_DECEL
    and stands, lights on, with its centre at road position `stop_s` (`s_of` gives
    a location's road position; the car drives toward decreasing s)."""

    def __init__(self, actor, plan, speed, lights, s_of, stop_s, name='YieldingCar'):
        super().__init__(actor, plan, speed, lights, name)
        self._s_of = s_of
        self._stop_s = stop_s
        self._stopped = False

    def update(self):
        self._actor.set_light_state(carla.VehicleLightState(self._lights))
        left = self._s_of(CarlaDataProvider.get_location(self._actor)) - self._stop_s
        if self._stopped or left <= 0.3:
            if not self._stopped:
                self._stopped = True
                log_event('car_yielding', left_m=round(left, 1))
            self._actor.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=True))
            return py_trees.common.Status.RUNNING
        self._planner.set_speed(min(self._speed, math.sqrt(2.0 * YIELD_DECEL * max(left, 0.0))) * 3.6)
        self._actor.apply_control(self._planner.run_step())
        return py_trees.common.Status.RUNNING


class LinedUpCar(OncomingCar):
    """An oncoming car that stays in line with a pedestrian standing between the two lanes,
    as seen from the ego, so its headlights glare around them for the whole approach.

    `error()` is how many metres the car is further than that, and `pace()` the speed that
    keeps it in line. It never reverses, and is held to `top` m/s."""

    def __init__(self, actor, plan, lights, pace, error, top=12.0, name='LinedUpCar'):
        super().__init__(actor, plan, 0.0, lights, name)
        self._pace = pace
        self._error = error
        self._top = top

    def _target_speed(self):
        return min(max(self._pace() + 0.6 * self._error(), 0.0), self._top)


class TimedOncomingCar(OncomingCar):
    """An OncomingCar timed to be `target_dist()` metres from the ego at a moment.

    `seconds_left()` says how far off the moment is, or None while it is not
    known yet (the car then drives at `speed`). Once known, the speed is set
    every tick so the car closes the remaining distance in that time, given
    the ego's current speed; after the moment it keeps its last speed.
    """

    def __init__(self, actor, plan, speed, lights, ego, target_dist, seconds_left,
                 speed_range=(2.0, 15.0), name='TimedOncomingCar'):
        super().__init__(actor, plan, speed, lights, name=name)
        self._ego = ego
        self._target_dist = target_dist
        self._seconds_left = seconds_left
        self._speed_range = speed_range
        self._timed = False

    def _target_speed(self):
        if self._timed:
            return self._speed
        seconds = self._seconds_left()
        if seconds is None:
            return self._speed
        dist = CarlaDataProvider.get_location(self._actor).distance(CarlaDataProvider.get_location(self._ego))
        if seconds <= 0.1:
            self._timed = True
            log_event('second_car_at_mark', car_to_ego_m=round(dist, 1), target_m=round(self._target_dist(), 1))
            return self._speed
        closing = (dist - self._target_dist()) / seconds
        self._speed = min(max(closing - CarlaDataProvider.get_velocity(self._ego), self._speed_range[0]),
                          self._speed_range[1])
        return self._speed


class StreetLightsOff(AtomicBehavior):
    """Keeps the street lights near `location` off. Never finishes on its own.

    RouteLightsBehavior (CARLA's scenario_runner, MIT) switches on, every tick, the street
    lights near the ego at night. It ticks before the scenarios do, so
    switching them off again every tick wins for the frame that gets rendered.
    """

    def __init__(self, location, radius, name='StreetLightsOff'):
        super().__init__(name)
        self._location = location
        self._radius = radius
        self._manager = None
        self._lights = []

    def initialise(self):
        self._manager = CarlaDataProvider.get_world().get_lightmanager()
        self._lights = [light for light in self._manager.get_all_lights(carla.LightGroup.Street)
                        if light.location.distance(self._location) < self._radius]
        log_event('street_lights_off', lights=len(self._lights), radius_m=self._radius)
        super().initialise()

    def update(self):
        if self._lights:
            self._manager.turn_off(self._lights)
        return py_trees.common.Status.RUNNING


class StreetLightsDim(AtomicBehavior):
    """Turns the street lights near `location` down to DIM of their brightness, and back up when
    it ends: a poorly lit street, where the road can still be seen. They fade over FADE_STEPS,
    as a sudden change would announce the scenario. Never finishes on its own."""

    DIM = 0.25
    FADE_STEPS = 30       # 3 s

    def __init__(self, location, radius, name='StreetLightsDim'):
        super().__init__(name)
        self._location = location
        self._radius = radius
        self._lights = []
        self._full = []

    def initialise(self):
        self._manager = CarlaDataProvider.get_world().get_lightmanager()
        self._lights = [light for light in self._manager.get_all_lights(carla.LightGroup.Street)
                        if light.location.distance(self._location) < self._radius]
        self._full = [light.intensity for light in self._lights]
        self._steps = 0
        log_event('street_lights_dim', lights=len(self._lights), radius_m=self._radius)
        super().initialise()

    def update(self):
        if self._steps < self.FADE_STEPS:
            self._steps += 1
            share = 1.0 - (1.0 - self.DIM) * self._steps / self.FADE_STEPS
            for light, full in zip(self._lights, self._full):
                light.set_intensity(full * share)
        return py_trees.common.Status.RUNNING

    def terminate(self, new_status):
        for light, full in zip(self._lights, self._full):
            light.set_intensity(full)
        self._lights = []
        super().terminate(new_status)


def add_street_lights(parallel, here, setting):
    """With setting "off", keep the street lights around `here` off while `parallel` runs,
    with "dim", turned down;
    with "on", just log how many there are (with none, the road is as dark as with "off")."""
    if setting == 'off':
        parallel.add_child(StreetLightsOff(here, DARK_RADIUS_M))
        return
    if setting == 'dim':
        parallel.add_child(StreetLightsDim(here, DARK_RADIUS_M))
        return

    def count():
        lights = CarlaDataProvider.get_world().get_lightmanager().get_all_lights(carla.LightGroup.Street)
        return {'lights': sum(light.location.distance(here) < DARK_RADIUS_M for light in lights),
                'radius_m': DARK_RADIUS_M}
    log = py_trees.composites.Sequence(name='CountStreetLights')
    log.add_child(LogEvent('street_lights_on', count))
    log.add_child(Idle())                             # never finishes, so `parallel` runs on
    parallel.add_child(log)


class StepIntoPath(AtomicBehavior):
    """Waits, then crosses `distance` metres into the ego's path, timed to arrive just ahead of it.

    It sets off once the ego's time to reach it (gap / ego speed) is down to its
    own crossing time plus `arrive_before` seconds, so an ego that keeps its
    speed finds it stopped right in front, `arrive_before` seconds before
    impact. It sets off anyway after `max_wait` seconds, for an ego that has
    stopped. It moves along its heading at `speed` m/s and succeeds on
    arrival: a walker standing still, a bicycle still riding.
    """

    def __init__(self, actor, ego, s_of, distance, speed, arrive_before, max_wait=8.0, ready=None,
                 name='StepIntoPath'):
        super().__init__(name, actor)
        self._ready = ready          # optional: no setting off until ready() is true
        self._ego = ego
        self._s_of = s_of
        self._distance = distance
        self._speed = speed
        self._arrive_before = arrive_before
        self._max_wait = max_wait
        self._walker = 'walker' in actor.type_id
        self._start = self._origin = self._direction = None

    def initialise(self):
        self._start = GameTime.get_time()
        self._origin = None
        fwd = CarlaDataProvider.get_transform(self._actor).get_forward_vector()
        self._direction = carla.Vector3D(fwd.x, fwd.y, 0.0)
        super().initialise()

    def _move(self, speed):
        if self._walker:
            self._actor.apply_control(carla.WalkerControl(direction=self._direction, speed=speed))
        else:
            self._actor.set_target_velocity(self._direction * speed)
            self._actor.apply_control(carla.VehicleControl(throttle=1.0))    # makes the rider pedal

    def _ego_time_to_reach(self):
        """(seconds until the ego's front reaches this actor at its speed, the gap, the ego's speed)."""
        ego = CarlaDataProvider.get_location(self._ego)
        ego_speed = CarlaDataProvider.get_velocity(self._ego)
        gap = (self._s_of(CarlaDataProvider.get_location(self._actor)) - self._s_of(ego)
               - self._ego.bounding_box.extent.x)
        return gap / max(ego_speed, 0.1), gap, ego_speed

    def seconds_to_start(self):
        """Seconds until it sets off at the ego's current speed; None before it is in place."""
        if self._start is None:
            return None
        if self._origin is not None:
            return 0.0
        ttc = self._ego_time_to_reach()[0]
        wait_left = self._max_wait - (GameTime.get_time() - self._start)
        return max(min(ttc - self._distance / self._speed - self._arrive_before, wait_left), 0.0)

    def update(self):
        location = CarlaDataProvider.get_location(self._actor)
        if self._origin is None:
            if self._ready is not None and not self._ready():
                return py_trees.common.Status.RUNNING
            ttc, gap, ego_speed = self._ego_time_to_reach()
            waited = GameTime.get_time() - self._start
            if ttc > self._distance / self._speed + self._arrive_before and waited < self._max_wait:
                return py_trees.common.Status.RUNNING
            self._origin = location
            log_event('popout_walk', ego_time_to_reach_s=round(ttc, 2), gap_m=round(gap, 1),
                      ego_speed_ms=round(ego_speed, 1), waited_s=round(waited, 1))
        if location.distance(self._origin) >= self._distance:
            if self._walker:
                self._move(0.0)
            return py_trees.common.Status.SUCCESS
        self._move(self._speed)
        return py_trees.common.Status.RUNNING


class PlaceBehindCar(AtomicBehavior):
    """Puts the hidden adversary just behind `car`, facing across the ego's lane, then succeeds.

    `place(car_location)` gives the transform. Physics comes back on once the
    adversary is there, as ActorTransformSetter in CARLA's scenario_runner (MIT) does.
    """

    def __init__(self, actor, car, place, name='PlaceBehindCar'):
        super().__init__(name, actor)
        self._car = car
        self._place = place
        self._transform = None

    def initialise(self):
        self._transform = self._place(CarlaDataProvider.get_location(self._car))
        self._actor.set_target_velocity(carla.Vector3D(0, 0, 0))
        self._actor.set_target_angular_velocity(carla.Vector3D(0, 0, 0))
        self._actor.set_transform(self._transform)
        super().initialise()

    def update(self):
        location = CarlaDataProvider.get_location(self._actor)
        if location is None or location.distance(self._transform.location) > 1.0:
            self._actor.set_transform(self._transform)
            return py_trees.common.Status.RUNNING
        self._actor.set_simulate_physics(True)
        return py_trees.common.Status.SUCCESS


class OncomingOvertaker(AtomicBehavior):
    """A lit car that catches up with `lead` in the oncoming lane and overtakes it in the ego's lane.

    It starts behind the lead and closes in, its speed set every tick so that it
    is `pull_out_gap` metres behind the lead (inside its glare, seen from the
    ego) when the ego is `swing_dist` away; if it gets there first it follows
    the lead at that gap. Only then, however slow the ego, it pulls out into the ego's
    lane at `pass_speed`, already moving faster than the lead, as a real
    overtake does. With pull_back 'lead' it pulls back into its own lane
    `return_gap` metres ahead of the lead, or at once if it is already past
    the ego. With 'ego' it stays in the ego's lane, head-on, until it is past
    the ego: its plan runs past the ego, so it reaches it even if the ego
    stops. Never finishes on its own.
    """

    CHANGE_M = 10.0      # metres travelled while changing lane

    def __init__(self, actor, lead, ego, s_of, pull_out_gap, swing_dist, pass_speed, return_gap,
                 lights, pull_back='lead', name='OncomingOvertaker'):
        super().__init__(name, actor)
        self._lead = lead
        self._ego = ego
        self._s_of = s_of
        self._pull_out_gap = pull_out_gap
        self._swing_dist = swing_dist
        self._pass_speed = pass_speed
        self._return_gap = return_gap
        self._lights = lights
        self._pull_back = pull_back
        self._map = CarlaDataProvider.get_map()
        self._phase = 'approach'
        self._planner = None

    def initialise(self):
        self._planner = planner(self._actor, max_throttle=1.0)
        self._planner.set_global_plan(lane_plan(self._here(), 200.0)[2:])
        super().initialise()

    def _here(self):
        return self._map.get_waypoint(CarlaDataProvider.get_location(self._actor))

    def _change_lane(self, into_ego_lane, length=120.0):
        """Plan from here into the other lane, then `length` m along it in this car's direction."""
        here = self._here()
        if into_ego_lane:
            target = along(here, self.CHANGE_M).get_left_lane()      # oncoming lane's left = ego lane
            if target is None:
                return
            plan = [target]
            for _ in range(int(length / 2.0)):                      # the ego lane runs the other way
                found = plan[-1].previous(2.0)
                if not found:
                    break
                plan.append(found[0])
            plan = [(w, RoadOption.CHANGELANELEFT) for w in plan]
        else:
            back = here.get_left_lane()                             # ego lane's left = oncoming lane
            if back is None:
                return                                              # keep the current plan
            plan = lane_plan(along(back, self.CHANGE_M), 120.0)
        self._planner.set_global_plan(plan)

    def update(self):
        self._actor.set_light_state(carla.VehicleLightState(self._lights))
        loc = CarlaDataProvider.get_location(self._actor)
        ego_loc = CarlaDataProvider.get_location(self._ego)
        lead_loc = CarlaDataProvider.get_location(self._lead)
        lead_speed = CarlaDataProvider.get_velocity(self._lead)
        # Both drive toward decreasing s; `ahead` > 0 once this car is past the lead.
        ahead = self._s_of(lead_loc) - self._s_of(loc)
        lengths = self._actor.bounding_box.extent.x + self._lead.bounding_box.extent.x

        if self._phase == 'approach':
            gap = -ahead - lengths                  # bumper to bumper, behind the lead
            ego_dist = loc.distance(ego_loc)
            if ego_dist <= self._swing_dist:
                self._phase = 'pass'
                # Head-on, the plan must reach past the ego: a planner stops where its plan ends.
                length = ego_dist + 60.0 if self._pull_back == 'ego' else 120.0
                self._change_lane(into_ego_lane=True, length=max(length, 120.0))
                log_event('overtake_swing', ego_dist=round(ego_dist, 1), lead_gap=round(gap, 1),
                          lead_to_ego=round(lead_loc.distance(ego_loc), 1),
                          speed=round(CarlaDataProvider.get_velocity(self._actor), 1))
                speed = self._pass_speed
            else:
                # A standing ego is assumed to pull away; the next ticks correct for it.
                closing = (max(CarlaDataProvider.get_velocity(self._ego), 4.0)
                           + max(CarlaDataProvider.get_velocity(self._actor), lead_speed))
                seconds = max(ego_dist - self._swing_dist, 1.0) / closing
                if gap > self._pull_out_gap:
                    speed = min(max(lead_speed + (gap - self._pull_out_gap) / seconds, lead_speed),
                                self._pass_speed)
                else:                               # caught up early: follow the lead at the gap
                    speed = max(lead_speed + (gap - self._pull_out_gap), 0.0)
        elif self._phase == 'pass':
            speed = self._pass_speed
            past_ego = self._s_of(loc) < self._s_of(ego_loc)
            past_lead = self._pull_back == 'lead' and ahead - lengths >= self._return_gap
            if past_lead or past_ego:
                self._phase = 'back'
                self._change_lane(into_ego_lane=False)
                log_event('overtake_return', ego_dist=round(loc.distance(ego_loc), 1),
                          past_ego=past_ego)
        else:
            speed = self._pass_speed

        self._planner.set_speed(speed * 3.6)
        self._actor.apply_control(self._planner.run_step())
        return py_trees.common.Status.RUNNING


class _GlareScenario(BasicScenario):
    """Shared layout: the meet point M is `distance` metres past the trigger point."""

    DISTANCE = 90.0

    def __init__(self, name, world, ego_vehicles, config, debug_mode, criteria_enable, timeout):
        self._map = CarlaDataProvider.get_map()
        trigger_wp = self._map.get_waypoint(config.trigger_points[0].location)
        self._distance = get_value_parameter(config, 'distance', float, self.DISTANCE)
        self._meet_wp = along(trigger_wp, self._distance)
        # The oncoming cars drive in the innermost oncoming lane. On a road with more
        # than one lane each way make_routes.py puts the ego in its inner lane, so only
        # a median, if any, lies between it and the oncoming lanes (its own other lanes
        # are to its right). _to_line is from the ego lane's centre to the inner edge of
        # the oncoming lanes; lanes of the ego's way left of it are counted in too, for a
        # route that puts the ego further out.
        self._inner_lanes = same_way_lanes_left(self._meet_wp)
        self._outer_width, right = 0.0, self._meet_wp.get_right_lane()
        while (right is not None and right.lane_type == carla.LaneType.Driving
               and right.lane_id * self._meet_wp.lane_id > 0):
            self._outer_width += right.lane_width
            right = right.get_right_lane()
        self._oncoming_lanes, self._median = oncoming_lanes(self._meet_wp)
        self._oncoming_wp = self._oncoming_lanes[0]
        self._to_line = (self._meet_wp.lane_width / 2.0 + sum(w.lane_width for w in self._inner_lanes)
                         + self._median)
        beams = get_value_parameter(config, 'beams', str, 'low')
        if beams not in BEAMS:
            raise ValueError("'beams' must be 'low' or 'high', not %r" % beams)
        self._lights = BEAMS[beams]
        self._street_lights = get_value_parameter(config, 'street_lights', str, 'on')
        if self._street_lights not in ('on', 'dim', 'off'):
            raise ValueError("'street_lights' must be 'on', 'dim' or 'off', not %r" % self._street_lights)
        self.timeout = timeout
        super().__init__(name, ego_vehicles, config, world, debug_mode, criteria_enable=criteria_enable)

    def _s(self, location):
        """Metres along the ego's direction from the meet point."""
        m = self._meet_wp.transform
        f = m.get_forward_vector()
        return (location.x - m.location.x) * f.x + (location.y - m.location.y) * f.y

    def _oncoming_at(self, s):
        """The oncoming lane at road position s (it runs toward decreasing s)."""
        return along(self._oncoming_wp, -s)

    def _spawn_car(self, s, model, role=ROLE, lights=None):
        """A vehicle in the oncoming lane at s, moved further out if the spot is taken."""
        for shift in (0.0, 5.0, 10.0, 15.0):
            wp = self._oncoming_at(s + shift)
            car = CarlaDataProvider.request_new_actor(model, wp.transform, rolename=role)
            if car is not None:
                car.set_light_state(carla.VehicleLightState(self._lights if lights is None else lights))
                return car, s + shift
        raise ValueError('could not spawn %s in the oncoming lane near s=%.0f m' % (model, s))

    def _car_plan(self, s):
        """The oncoming lane from s to 60 m behind the trigger point."""
        return lane_plan(self._oncoming_at(s), s + self._distance + 60.0)

    def _add_street_lights(self, parallel):
        add_street_lights(parallel, self._meet_wp.transform.location, self._street_lights)

    def _create_test_criteria(self):
        if self.route_mode:
            return []
        return [CollisionTest(self.ego_vehicles[0])]

    def __del__(self):
        self.remove_all_actors()


class GlarePedestrianPopOut(_GlareScenario):
    """A pedestrian or cyclist steps into the ego's lane from just behind an oncoming car, inside its glare.

    Parameters (route file, all optional):
        distance       trigger point to the meet point M, m (90)
        car_ahead      where the car waits, m past M (35)
        car_speed      the car's speed, m/s (9)
        release_dist   the car's distance to the ego when the adversary appears, m (30)
        behind         how far behind the car's rear bumper it appears, m (0.5)
        ped_offset     how far past the centre line, toward the car, it appears, m
                       ('auto': 0.15 m clear of the car's flank)
        adversary      'walker', 'bicycle' or 'none' (walker). 'none': only the glare car,
                       no hazard (a control)
        walker         the walker model: 'adult', 'child' (one picked by the spot, so a
                       draft always gets the same), '*' (any) or a blueprint id (*)
        source         where the adversary comes from (car):
                       'car'   just behind the moving oncoming car, by its flank
                       'kerb'  the far kerb: the oncoming car stops to let them cross,
                               and they cross both lanes in front of its headlights
                       'prop'  as 'kerb', from behind a roadside object on the far kerb
                       'centre' they stand on the centre line (or median) from the start,
                               halfway across; the oncoming car stays in line with them
        cross_at       where a 'kerb', 'prop' or 'centre' adversary crosses, m past M (0)
        bystanders     people standing at the ego's roadside level with them (0)
        prop           the object for source="prop" (static.prop.busstop; others in
                       PROPS are tried if it can't be placed)
        cross          'yes', or 'no' for a control twin: it shows itself the same way
                       but walks back to the far side ('car') or stays where it is
        speed          the adversary's speed, m/s (2.5 walker, a brisk jog; 3.5 bicycle)
        arrive_before  seconds before the ego would reach it that it stops in the ego's lane (0.5)
        hold           seconds a walker stands in the ego's lane before walking on (0: it
                       keeps walking across and off the road, so an ego that has stopped
                       for it can drive on without it still standing in front)
        second_gap     a second lit car this far behind the first at the start, m (0 = none)
        second_dist    its distance to the ego when the adversary steps out, m ('auto':
                       where its inner lamp lines up with the adversary at line_up)
        line_up        how far across the adversary is when the second car's inner lamp
                       lines up with them, 0-1 (0.25; lower brings the car closer behind them)
        street_lights  'on' (the leaderboard's default) or 'off' along the stretch (on)
        beams          the car's 'low' or 'high' beams (low)
    """

    def __init__(self, world, ego_vehicles, config, randomize=False, debug_mode=False,
                 criteria_enable=True, timeout=60):
        self._car_ahead = get_value_parameter(config, 'car_ahead', float, 35.0)
        self._car_speed = get_value_parameter(config, 'car_speed', float, 9.0)
        self._release_dist = get_value_parameter(config, 'release_dist', float, 30.0)
        self._behind = get_value_parameter(config, 'behind', float, 0.5)
        self._ped_offset = get_value_parameter(config, 'ped_offset', str, 'auto')
        self._kind = get_value_parameter(config, 'adversary', str, 'walker')
        self._walker = get_value_parameter(config, 'walker', str, '*')
        self._source = get_value_parameter(config, 'source', str, 'car')
        self._prop_model = get_value_parameter(config, 'prop', str, PROPS[0])
        self._cross_at = get_value_parameter(config, 'cross_at', float, 0.0)
        self._cross = get_value_parameter(config, 'cross', str, 'yes')
        self._speed = get_value_parameter(config, 'speed', float, 2.5 if self._kind == 'walker' else 3.5)
        self._arrive_before = get_value_parameter(config, 'arrive_before', float, 0.5)
        self._hold = get_value_parameter(config, 'hold', float, 0.0)
        self._second_gap = get_value_parameter(config, 'second_gap', float, 0.0)
        self._second_dist = get_value_parameter(config, 'second_dist', str, 'auto')
        self._line_up = min(max(get_value_parameter(config, 'line_up', float, 0.25), 0.0), 0.9)
        if self._kind not in ('walker', 'bicycle', 'none'):
            raise ValueError("'adversary' must be 'walker', 'bicycle' or 'none', not %r" % self._kind)
        if self._source not in ('car', 'kerb', 'prop', 'centre'):
            raise ValueError("'source' must be 'car', 'kerb', 'prop' or 'centre', not %r" % self._source)
        if self._source == 'centre' and self._kind == 'bicycle':
            raise ValueError("source='centre' is for a walker")
        self._bystander_count = get_value_parameter(config, 'bystanders', int, 0)
        self._bystanders = []
        if self._cross not in ('yes', 'no'):
            raise ValueError("'cross' must be 'yes' or 'no', not %r" % self._cross)
        if self._source != 'car' and self._second_gap > 0:
            raise ValueError("a second car (second_gap) goes with source='car' only")
        self._prop = self._adversary = None
        super().__init__('GlarePedestrianPopOut', world, ego_vehicles, config, debug_mode,
                         criteria_enable, timeout)

    def _lateral(self):
        """The adversary's start, in metres left of the ego lane's centre (toward the car).

        With a median, 'auto' starts them on the median, MEDIAN_EDGE_M in from its
        edge by the oncoming lane: still within the glare of the car's inner lamp,
        and they need not climb its kerb while hurrying."""
        to_line = self._to_line
        if self._ped_offset != 'auto':
            return to_line + float(self._ped_offset)
        if self._median > 0:
            return to_line - min(MEDIAN_EDGE_M, self._median / 2.0)
        flank = to_line + self._oncoming_wp.lane_width / 2.0 - self._car.bounding_box.extent.y
        return max(flank - 0.15, to_line)

    def _far_edge(self):
        """Metres left of the ego lane's centre to the far edge of the oncoming lanes (the far kerb)."""
        return self._to_line + sum(w.lane_width for w in self._oncoming_lanes)

    def _walk_dist(self):
        """How far the adversary moves when it sets off."""
        start = self._start_left()
        if self._source == 'car':
            return start if self._cross == 'yes' else self._far_edge() - start + 1.0   # back off the road
        return start if self._cross == 'yes' else max(start - self._far_edge() - 0.3, 0.5)  # to the kerb edge

    def _start_left(self):
        """Where the adversary starts, in metres left of the ego lane's centre."""
        if self._source == 'car':
            return self._lateral()
        if self._source == 'prop':
            return self._prop_left
        if self._source == 'centre':                  # clear of the passing car's side
            return self._to_line - max(self._median / 2.0, 0.2)
        return self._far_edge() + 1.0

    def _car_error(self):
        """How many metres the car's lamps are beyond the point where, seen from the ego's
        camera, the standing pedestrian is in line with the middle of the car."""
        ego = self.ego_vehicles[0]
        gap = self._cross_at - self._s(CarlaDataProvider.get_location(ego))     # camera is near the ego's centre
        lamps = (self._s(CarlaDataProvider.get_location(self._car)) - self._car.bounding_box.extent.x
                 - self._cross_at)
        return lamps - gap * self._line_ratio()

    def _line_ratio(self):
        """Metres the car is beyond the pedestrian for each metre the ego is before them."""
        car = self._to_line + self._oncoming_wp.lane_width / 2.0
        return car / self._start_left() - 1.0

    def _bystander_at(self, i):
        """The i-th bystander: at the ego's roadside, level with the crossing, facing the road."""
        s = self._cross_at + (0.0, 1.1, -1.4, 2.6, 4.0, -3.2)[i % 6]
        lane = along(self._meet_wp, s)
        side, aside = lane, 0.0
        for _ in range(6):                                    # out to the sidewalk, if there is one
            aside += side.lane_width / 2.0
            side = side.get_right_lane()
            if side is None:
                break
            aside += side.lane_width / 2.0
            if side.lane_type == carla.LaneType.Sidewalk:
                aside -= max(side.lane_width / 2.0 - 0.8, 0.0)     # near its kerb
                break
        if side is None or side.lane_type != carla.LaneType.Sidewalk:
            aside = lane.lane_width / 2.0 + self._outer_width + 1.0
        aside += (0.0, 0.5, 0.2, 0.7, 0.1, 0.4)[i % 6]
        t = lane.transform
        right = t.get_right_vector()
        return carla.Transform(
            carla.Location(x=t.location.x + right.x * aside, y=t.location.y + right.y * aside,
                           z=t.location.z + 1.2),
            carla.Rotation(yaw=t.rotation.yaw - 90.0 + (0, 25, -20, 10, 35, -30)[i % 6]))

    def _hidden_walker(self, model, below, role=ROLE):
        """A walker kept `below` metres under the ego until it is placed (large maps drop
        walkers spawned far from the ego)."""
        hidden = self.ego_vehicles[0].get_transform()
        hidden.location.z -= below
        walker = CarlaDataProvider.request_new_actor(model, hidden, rolename=role)
        if walker is not None:
            walker.set_simulate_physics(False)
            self.other_actors.append(walker)
        return walker

    def _place(self, car_location):
        """Where the adversary appears, facing the way it will walk: just behind
        the moving car (source car), given the car's location; else on the far
        kerb at cross_at, just past the far end of the prop with source prop, so
        the prop hides it from the ego."""
        if self._source == 'car':
            s = self._s(car_location) + self._car.bounding_box.extent.x + self._behind
        else:
            s = self._cross_at
        left = self._start_left()
        lane = along(self._meet_wp, s).transform              # the ego's lane, beside that spot
        right = lane.get_right_vector()                       # from the far side into the ego's lane
        location = carla.Location(x=lane.location.x - right.x * left, y=lane.location.y - right.y * left,
                                  z=lane.location.z + (1.0 if self._kind == 'walker' else 0.3))
        yaw = math.degrees(math.atan2(right.y, right.x))
        if self._source == 'car' and self._cross == 'no':
            yaw += 180.0                                      # walks back, away from the ego's lane
        return carla.Transform(location, carla.Rotation(yaw=yaw))

    def _stop_s(self):
        """Where a yielding car's centre stands: its front YIELD_GAP_M beyond the crossing line."""
        return self._cross_at + YIELD_GAP_M + self._car.bounding_box.extent.x

    def _yield_ahead(self):
        """Where a yielding car starts, in metres past the meet point: car_ahead, or closer.

        The pedestrian sets off only once it stands. Across two or more oncoming lanes,
        or a median, or at a slow walk, they need longer, so must set off sooner: the car
        then starts closer to where it stops (at the least, it is standing there already).
        Worked out from the full crossing for a control too, so its car moves just as the hazard's does."""
        stop = YIELD_GAP_M + CAR_HALF_M + self._cross_at
        if len(self._oncoming_lanes) == 1 and self._median == 0 and self._speed >= 2.5:
            return self._car_ahead
        ego_s = (self._distance + self._cross_at - CAR_HALF_M) / EGO_CRUISE_MS
        time_left = ego_s - self._start_left() / self._speed - self._arrive_before - 0.5
        # From rest it takes about 1.14 sqrt(x) s to drive x m and stop, or x / speed + 2.9 s
        # once it is far enough to reach its speed (measured: 30 m in 6.2 s at 9 m/s).
        t = max(time_left, 0.0)
        drive = max(self._car_speed * (t - 2.9), 0.0) if t > 5.4 else (t / 1.14) ** 2
        return min(self._car_ahead, stop + drive)

    def _spawn_prop(self):
        """The roadside object on the far kerb, just on the ego's side of the crossing
        line, so the adversary waiting just past its far end is hidden from the ego."""
        def at(depth, left):
            lane = along(self._meet_wp, self._cross_at - depth).transform
            right = lane.get_right_vector()
            return carla.Transform(
                carla.Location(x=lane.location.x - right.x * left, y=lane.location.y - right.y * left,
                               z=lane.location.z + 0.1),
                carla.Rotation(yaw=lane.rotation.yaw))

        for model in [self._prop_model] + [m for m in PROPS if m != self._prop_model]:
            for left in (self._far_edge() + 1.5, self._far_edge() + 2.5, self._far_edge() + 3.5):
                prop = CarlaDataProvider.request_new_actor(model, at(4.0, left), rolename=ROLE)
                if prop is None:
                    continue
                # Now its size is known: its far end 0.6 m short of the crossing line.
                extent = prop.bounding_box.extent
                depth = max(extent.x, extent.y) + 0.6
                prop.set_simulate_physics(False)
                prop.set_transform(at(depth, left))
                self._prop, self._prop_left = prop, left
                self.other_actors.append(prop)
                log_event('prop_placed', model=model, left_m=left, centre_before_crossing_m=round(depth, 1))
                return
        raise ValueError('could not place a roadside object near s=%.0f m' % self._cross_at)

    def _walker_model(self):
        """The walker blueprint: an adult or child one picked by the spot, so every
        run of a draft gets the same person."""
        if self._walker in ('*', 'any'):
            return 'walker.pedestrian.*'
        if self._walker.startswith('walker.'):
            return self._walker
        library = CarlaDataProvider.get_world().get_blueprint_library().filter('walker.pedestrian.*')
        fits = sorted(bp.id for bp in library
                      if bp.has_attribute('age') and bp.get_attribute('age').as_str() == self._walker)
        if not fits:
            return 'walker.pedestrian.*'
        loc = self._meet_wp.transform.location
        return fits[int(abs(loc.x) + abs(loc.y)) % len(fits)]

    def _initialize_actors(self, config):
        if self._source == 'prop' and self._kind != 'none':
            self._spawn_prop()
        ahead = self._car_ahead if self._source in ('car', 'centre') else self._yield_ahead()
        self._car, self._car_s = self._spawn_car(ahead, CAR_MODEL)
        self._second = None
        if self._second_gap > 0:
            behind = self._car_s + 2 * self._car.bounding_box.extent.x + self._second_gap
            self._second, self._second_s = self._spawn_car(behind, CAR_MODEL)
            self.other_actors.append(self._second)
        self.other_actors.append(self._car)
        library = CarlaDataProvider.get_world().get_blueprint_library().filter('walker.pedestrian.*')
        # Nobody at the roadside is the pedestrian's double.
        double = self._walker_model() if self._kind == 'walker' else None
        people = sorted(bp.id for bp in library if bp.id != double)
        loc = self._meet_wp.transform.location
        for i in range(self._bystander_count):
            pick = people[(int(abs(loc.x) + abs(loc.y)) + 7 * i + 3) % len(people)]
            walker = self._hidden_walker(pick, 60.0 + 3.0 * i)
            if walker is not None:                            # one fewer is no reason to stop
                self._bystanders.append((i, walker))
        if self._kind == 'none':
            return
        # Spawn the adversary once at a spot like the one it will appear at, to
        # check it can stand there, then hide it until the release.
        first = self._place(self._oncoming_at(-self._release_dist).transform.location)
        model = self._walker_model() if self._kind == 'walker' else BICYCLE_MODEL
        adversary = CarlaDataProvider.request_new_actor(model, first, rolename=ROLE)
        if adversary is None:
            raise ValueError('could not spawn the %s at %s' % (self._kind, first.location))
        if self._kind == 'walker':
            # CARLA scenario_runner's fix for walkers on large maps (MIT;
            # DynamicObjectCrossing._replace_walker):
            # respawn it under the ego and keep it there until it appears.
            type_id = adversary.type_id
            adversary.destroy()
            hidden = self.ego_vehicles[0].get_transform()
            hidden.location.z -= 50
            # With other people about, the glare agent must know which one to label.
            role = HAZARD_ROLE if self._bystander_count else ROLE
            adversary = CarlaDataProvider.request_new_actor(type_id, hidden, rolename=role)
            if adversary is None:
                raise ValueError("couldn't spawn the walker substitute")
        else:
            adversary.set_transform(carla.Transform(first.location + carla.Location(z=-200), first.rotation))
        adversary.set_simulate_physics(False)
        self._adversary = adversary
        self.other_actors.append(self._adversary)

    def _second_mark(self):
        """How far from the ego the second car should be as the adversary steps out.

        With 'auto': far enough that, seen from the ego, its inner headlamp lines
        up with the adversary when they are line_up of the way across. The
        adversary steps out about (crossing time + arrive_before) x ego speed
        ahead of the ego, which is why the mark moves with the ego's speed.
        Lining up early (0.25) keeps the car a few metres behind them; at 0 it
        would reach them as they set off.
        """
        if self._second_dist != 'auto':
            return float(self._second_dist)
        ego_speed = CarlaDataProvider.get_velocity(self.ego_vehicles[0])
        walk_s = self._lateral() / self._speed
        depth = ego_speed * (walk_s + self._arrive_before) + self.ego_vehicles[0].bounding_box.extent.x
        lamp = (self._to_line + self._oncoming_wp.lane_width / 2.0
                - 0.6)                                    # inner lamp, ~0.6 m in from the car's centre line
        # Line up line_up x walk_s after the step-out, then add how far both close in meanwhile.
        f = self._line_up
        closing = (ego_speed + CarlaDataProvider.get_velocity(self._second)) * f * walk_s
        mark = lamp * (depth - ego_speed * f * walk_s) / (self._lateral() * (1.0 - f)) + closing
        # Never closer than 4 m behind the adversary as they set off.
        behind = depth + self._second.bounding_box.extent.x + 4.0
        return min(max(mark, behind), 45.0)

    def _state(self):
        ego = CarlaDataProvider.get_location(self.ego_vehicles[0])
        car = CarlaDataProvider.get_location(self._car)
        state = {'car_to_ego_m': round(car.distance(ego), 1),
                 'ego_speed_ms': round(CarlaDataProvider.get_velocity(self.ego_vehicles[0]), 1)}
        if self._adversary is not None:
            state['adversary_to_ego_m'] = round(CarlaDataProvider.get_location(self._adversary).distance(ego), 1)
        if self._second is not None:
            state['second_car_to_ego_m'] = round(CarlaDataProvider.get_location(self._second).distance(ego), 1)
        return state

    def _create_behavior(self):
        ego = self.ego_vehicles[0]
        root = py_trees.composites.Sequence(name='GlarePedestrianPopOut')
        if self.route_mode:
            root.add_child(LeaveSpaceInFront(self._distance + 20.0))
            # No background car ahead of the ego in its lane: the hazard must meet the ego.
            root.add_child(ChangeRoadBehavior(num_front_vehicles=0))
            root.add_child(ChangeOppositeBehavior(active=False))

        main = py_trees.composites.Parallel(policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE,
                                            name='PopOutOfGlare')
        if self._source == 'centre':
            main.add_child(LinedUpCar(self._car, self._car_plan(self._car_s), self._lights,
                                      lambda: CarlaDataProvider.get_velocity(ego) * self._line_ratio(),
                                      self._car_error))
        elif self._source != 'car':
            main.add_child(YieldingCar(self._car, self._car_plan(self._car_s), self._car_speed, self._lights,
                                       self._s, self._stop_s()))
        else:
            main.add_child(OncomingCar(self._car, self._car_plan(self._car_s), self._car_speed, self._lights))
        self._add_street_lights(main)
        for i, walker in self._bystanders:
            stand = py_trees.composites.Sequence(name='Bystander')
            stand.add_child(PlaceBehindCar(walker, self._car, lambda _, at=self._bystander_at(i): at))
            stand.add_child(Idle())
            main.add_child(stand)

        if self._kind == 'none':
            # A control: the glare car (and a second, if any) passes and nothing steps out.
            if self._second is not None:
                main.add_child(OncomingCar(self._second, self._car_plan(self._second_s), self._car_speed,
                                           self._lights))
            only_car = py_trees.composites.Sequence(name='GlareOnly')
            only_car.add_child(InTriggerDistanceToVehicle(self._car, ego, self._release_dist))
            only_car.add_child(LogEvent('popout_start', self._state))
            only_car.add_child(DriveDistance(ego, 60.0))
            main.add_child(only_car)
            root.add_child(main)
            return self._finish(root)

        # Hidden until the car is close (source car), or until the ego is 80 m
        # away (kerb, prop, centre: far and dark enough not to be seen appearing);
        # walkers are kept under the ego meanwhile.
        if self._source != 'car':
            release = InTriggerDistanceToLocation(ego, self._place(None).location, 80.0)
        else:
            release = InTriggerDistanceToVehicle(self._car, ego, self._release_dist)
        if self.route_mode and self._kind == 'walker':
            wait = py_trees.composites.Parallel(policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE,
                                                name='WaitForCar')
            wait.add_child(MovePedestrianWithEgo(ego, self._adversary, 100))
            wait.add_child(release)
            release = wait

        off_road = self._meet_wp.lane_width / 2.0 + self._outer_width + 2.0   # past the ego's outer lanes
        ready = None
        if self._source in ('kerb', 'prop'):
            # Set off only once the yielding car stands, so it's never in their way.
            def ready():
                return CarlaDataProvider.get_velocity(self._car) < 0.3
        # A runner sets off later than a 2.5 m/s walker, so may wait that much longer.
        max_wait = 8.0
        if self._source == 'centre':     # standing there from the start; steps out anyway for an ego that waits for them
            max_wait = 25.0
        if self._source in ('kerb', 'prop') and self._speed > 2.5:
            max_wait += self._walk_dist() * (1 / 2.5 - 1 / self._speed)
        step = StepIntoPath(self._adversary, ego, self._s, self._walk_dist(), self._speed, self._arrive_before,
                            max_wait=max_wait, ready=ready)
        if self._second is not None:
            # Timed to be second_dist from the ego as the adversary steps out:
            # from there its lamps line up with the adversary mid-crossing.
            main.add_child(TimedOncomingCar(self._second, self._car_plan(self._second_s), self._car_speed,
                                            self._lights, ego, self._second_mark, step.seconds_to_start))
        popout = py_trees.composites.Sequence(name='Adversary')
        popout.add_child(release)
        popout.add_child(PlaceBehindCar(self._adversary, self._car, self._place))
        popout.add_child(LogEvent('popout_start', self._state))
        if self._source == 'centre' and self._cross == 'no':
            popout.add_child(DriveDistance(ego, self._distance + 10.0))      # stands there as the ego passes
        else:
            popout.add_child(step)
        if self._cross == 'no':          # a control twin: shows itself, never enters the ego's lane
            popout.add_child(LogEvent('popout_stayed', self._state))
        else:
            popout.add_child(LogEvent('popout_in_lane', self._state))
            if self._kind == 'bicycle':  # a cyclist rides on across
                popout.add_child(KeepVelocity(self._adversary, self._speed, force_speed=True, distance=off_road))
            else:                        # a walker walks on off the road, after standing `hold` s in the lane
                if self._hold > 0:
                    popout.add_child(Idle(self._hold))
                popout.add_child(KeepVelocity(self._adversary, self._speed, distance=off_road))
            popout.add_child(LogEvent('popout_clear', self._state))
        popout.add_child(DriveDistance(ego, 40.0))
        main.add_child(popout)
        root.add_child(main)
        return self._finish(root)

    def _finish(self, root):
        """Hand the road back to the background traffic and remove the scenario's actors."""
        if self.route_mode:
            root.add_child(ChangeOppositeBehavior(active=True))
            root.add_child(ChangeRoadBehavior(num_front_vehicles=BA_FRONT_VEHICLES))
        for actor in [self._adversary, self._prop, self._car, self._second] + [w for _, w in self._bystanders]:
            if actor is not None:
                root.add_child(ActorDestroy(actor))
        return root


class GlareOncomingOvertake(_GlareScenario):
    """An oncoming car or motorcycle pulls out of a slower lit car's glare into the ego's lane to overtake it.

    Parameters (route file, all optional):
        distance      trigger point to the meet point M, m (60)
        lead_ahead    where the slow lead car waits, m past M (50)
        lead_speed    the lead car's speed, m/s (5)
        catch_gap     the overtaker's starting gap behind the lead, m (25)
        pull_out_gap  its gap behind the lead when it pulls out, m (5)
        swing_dist    the ego's distance to the overtaker at that moment, m (75)
        pass_speed    the overtaker's top speed, m/s (15)
        return_gap    how far past the lead it pulls back in, m (3)
        pull_back     'lead': once past the lead; 'ego': only once past the ego, head-on (lead)
        follower      the overtaker: 'car' or 'motorcycle' (car)
        follower_lights  the overtaker's headlights, 'on' or 'off' (on); off, it does not glare
        street_lights 'on' (the leaderboard's default) or 'off' along the stretch (on)
        beams         the lit cars' 'low' or 'high' beams (low)

    The overtaker has HAZARD_ROLE, so the glare agent labels how hidden it is.
    """

    DISTANCE = 60.0

    def __init__(self, world, ego_vehicles, config, randomize=False, debug_mode=False,
                 criteria_enable=True, timeout=60):
        self._lead_ahead = get_value_parameter(config, 'lead_ahead', float, 50.0)
        self._lead_speed = get_value_parameter(config, 'lead_speed', float, 5.0)
        self._catch_gap = get_value_parameter(config, 'catch_gap', float, 25.0)
        self._pull_out_gap = get_value_parameter(config, 'pull_out_gap', float, 5.0)
        self._swing_dist = get_value_parameter(config, 'swing_dist', float, 75.0)
        self._pass_speed = get_value_parameter(config, 'pass_speed', float, 15.0)
        self._return_gap = get_value_parameter(config, 'return_gap', float, 3.0)
        self._pull_back = get_value_parameter(config, 'pull_back', str, 'lead')
        self._follower = get_value_parameter(config, 'follower', str, 'car')
        self._follower_lights = get_value_parameter(config, 'follower_lights', str, 'on')
        for name, value, allowed in (('pull_back', self._pull_back, ('lead', 'ego')),
                                     ('follower', self._follower, ('car', 'motorcycle')),
                                     ('follower_lights', self._follower_lights, ('on', 'off'))):
            if value not in allowed:
                raise ValueError('%r must be %s, not %r' % (name, ' or '.join(map(repr, allowed)), value))
        super().__init__('GlareOncomingOvertake', world, ego_vehicles, config, debug_mode,
                         criteria_enable, timeout)

    def _initialize_actors(self, config):
        if self._inner_lanes or self._median:
            raise ValueError('the overtakes need a road with one lane each way and no median '
                             '(make_routes.py only writes them there)')
        self._lead, self._lead_s = self._spawn_car(self._lead_ahead, CAR_MODEL)
        behind = self._lead_s + self._catch_gap + 2 * self._lead.bounding_box.extent.x
        model = motorcycle_model() if self._follower == 'motorcycle' else CAR_MODEL
        self._overtaker_lights = self._lights if self._follower_lights == 'on' else carla.VehicleLightState.NONE
        self._overtaker, _ = self._spawn_car(behind, model, HAZARD_ROLE, self._overtaker_lights)
        self.other_actors += [self._lead, self._overtaker]

    def _create_behavior(self):
        ego = self.ego_vehicles[0]
        root = py_trees.composites.Sequence(name='GlareOncomingOvertake')
        if self.route_mode:
            root.add_child(LeaveSpaceInFront(self._distance + 20.0))
            # No background car ahead of the ego in its lane: the hazard must meet the ego.
            root.add_child(ChangeRoadBehavior(num_front_vehicles=0))
            root.add_child(ChangeOppositeBehavior(active=False))

        main = py_trees.composites.Parallel(policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE,
                                            name='OvertakeOutOfGlare')
        main.add_child(OncomingCar(self._lead, self._car_plan(self._lead_s), self._lead_speed, self._lights))
        main.add_child(OncomingOvertaker(self._overtaker, self._lead, ego, self._s, self._pull_out_gap,
                                         self._swing_dist, self._pass_speed, self._return_gap,
                                         self._overtaker_lights, self._pull_back))
        main.add_child(DriveDistance(ego, self._distance + 30.0))     # ends once the ego is past M
        self._add_street_lights(main)
        root.add_child(main)

        if self.route_mode:
            root.add_child(ChangeOppositeBehavior(active=True))
            root.add_child(ChangeRoadBehavior(num_front_vehicles=BA_FRONT_VEHICLES))
        root.add_child(ActorDestroy(self._lead))
        root.add_child(ActorDestroy(self._overtaker))
        return root


class HoldStill(AtomicBehavior):
    """Keeps a waiting car still, brakes on and headlights on. Never finishes on its own."""

    def __init__(self, actor, lights, name='HoldStill'):
        super().__init__(name, actor)
        self._lights = lights

    def update(self):
        self._actor.set_light_state(carla.VehicleLightState(self._lights))
        self._actor.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=True))
        return py_trees.common.Status.RUNNING


class CrossWhenEgoNear(AtomicBehavior):
    """A walker standing at the kerb walks `distance` m along its heading at `speed` m/s
    once the ego is within `release_dist` m of it, then stops and succeeds."""

    def __init__(self, actor, ego, release_dist, distance, speed, state_fn, name='CrossWhenEgoNear'):
        super().__init__(name, actor)
        self._ego = ego
        self._release_dist = release_dist
        self._distance = distance
        self._speed = speed
        self._state_fn = state_fn
        self._origin = self._direction = None

    def initialise(self):
        self._origin = None
        fwd = CarlaDataProvider.get_transform(self._actor).get_forward_vector()
        self._direction = carla.Vector3D(fwd.x, fwd.y, 0.0)
        super().initialise()

    def update(self):
        location = CarlaDataProvider.get_location(self._actor)
        if self._origin is None:
            if location.distance(CarlaDataProvider.get_location(self._ego)) > self._release_dist:
                return py_trees.common.Status.RUNNING
            self._origin = location
            log_event('crosswalk_walk', **self._state_fn())
        if location.distance(self._origin) >= self._distance:
            self._actor.apply_control(carla.WalkerControl(direction=self._direction, speed=0.0))
            return py_trees.common.Status.SUCCESS
        self._actor.apply_control(carla.WalkerControl(direction=self._direction, speed=self._speed))
        return py_trees.common.Status.RUNNING


def path_through(start_wp, exit_wp, step=1.0, limit=60.0):
    """The waypoints, `step` metres apart, from start_wp (on a road into a junction) through
    the junction to the first one on exit_wp's lane, taking the right branch where lanes fork."""
    ends = [[start_wp]]
    while ends:
        path = ends.pop()
        wp = path[-1]
        if not wp.is_junction and (wp.road_id, wp.lane_id) == (exit_wp.road_id, exit_wp.lane_id):
            return path
        left_it = len(path) > 1 and path[-2].is_junction and not wp.is_junction
        if not left_it and len(path) * step < limit:
            ends += [path + [found] for found in wp.next(step)]
    raise ValueError('no lane from %s through the junction to %s'
                     % (start_wp.transform.location, exit_wp.transform.location))


def point_parameter(config, name):
    """A route-file position like <exit_point x="1" y="2" z="0"/>, as a carla.Location."""
    if name not in config.other_parameters:
        raise ValueError("the route file needs <%s x= y= z=/> (its route generator writes it)" % name)
    p = config.other_parameters[name]
    return carla.Location(x=float(p['x']), y=float(p['y']), z=float(p.get('z', 0.0)))


class GlareTurnCrosswalk(BasicScenario):
    """The ego turns left; a pedestrian crosses the road it turns into, out of a waiting car's headlights.

    Parameters (route file; exit_point is required, the rest optional):
        exit_point    where the road the ego turns into starts, past the junction
        crossing_s    how far into that road the crosswalk's centre is, m (4)
        side          'far': the pedestrian sets off from the far kerb, in front of the
                      waiting car; 'near': from the kerb on the ego's side (far)
        walker        the pedestrian's blueprint, fixed so every run looks the same
                      (walker.pedestrian.0001)
        speed         walking speed, m/s (1.6)
        release_dist  the ego's distance to the pedestrian when they set off, m (18)
        glare_car     'on': a lit car waits behind the crosswalk, facing the ego; 'off': none (on)
        car_gap       its front bumper's gap behind the crosswalk, m (2)
        street_lights 'on' (the leaderboard's default) or 'off' around the junction (on)
        beams         the waiting car's 'low' or 'high' beams (low)

    The event crosswalk_walk marks the moment the pedestrian sets off.
    """

    CROSSWALK_HALF_M = 2.0     # half a crosswalk's width
    KERB_M = 1.0               # how far past the lane edge the pedestrian waits

    def __init__(self, world, ego_vehicles, config, randomize=False, debug_mode=False,
                 criteria_enable=True, timeout=90):
        self._map = CarlaDataProvider.get_map()
        exit_wp = self._map.get_waypoint(point_parameter(config, 'exit_point'))
        self._cross_wp = along(exit_wp, get_value_parameter(config, 'crossing_s', float, 4.0))
        self._inbound_wp = oncoming_lane(self._cross_wp)
        self._side = get_value_parameter(config, 'side', str, 'far')
        self._walker_model = get_value_parameter(config, 'walker', str, 'walker.pedestrian.0001')
        self._speed = get_value_parameter(config, 'speed', float, 1.6)
        self._release_dist = get_value_parameter(config, 'release_dist', float, 18.0)
        self._glare_car = get_value_parameter(config, 'glare_car', str, 'on')
        self._car_gap = get_value_parameter(config, 'car_gap', float, 2.0)
        self._street_lights = get_value_parameter(config, 'street_lights', str, 'on')
        beams = get_value_parameter(config, 'beams', str, 'low')
        for name, value, allowed in (('side', self._side, ('far', 'near')),
                                     ('glare_car', self._glare_car, ('on', 'off')),
                                     ('street_lights', self._street_lights, ('on', 'off')),
                                     ('beams', beams, tuple(BEAMS))):
            if value not in allowed:
                raise ValueError('%r must be %s, not %r' % (name, ' or '.join(map(repr, allowed)), value))
        self._lights = BEAMS[beams]
        self._car = None
        self.timeout = timeout
        super().__init__('GlareTurnCrosswalk', ego_vehicles, config, world, debug_mode,
                         criteria_enable=criteria_enable)

    def _start(self):
        """Where the pedestrian waits, facing across the road, and how far they walk."""
        lane = self._cross_wp.transform
        right = lane.get_right_vector()               # from the inbound lane toward the ego's lane
        half_out, inbound = self._cross_wp.lane_width / 2.0, self._inbound_wp.lane_width
        far = half_out + inbound + self.KERB_M        # lane centre to the far kerb
        near = half_out + self.KERB_M                 # lane centre to the near kerb
        if self._side == 'far':
            offset, sign = -far, 1.0
        else:
            offset, sign = near, -1.0
        location = carla.Location(x=lane.location.x + right.x * offset, y=lane.location.y + right.y * offset,
                                  z=lane.location.z + 1.0)
        yaw = math.degrees(math.atan2(sign * right.y, sign * right.x))
        return carla.Transform(location, carla.Rotation(yaw=yaw)), far + near

    def _initialize_actors(self, config):
        if self._glare_car == 'on':
            # Its lane runs into the junction, so behind the crosswalk is further back along it.
            for shift in (0.0, 2.0, 4.0):
                wp = along(self._inbound_wp, -(self.CROSSWALK_HALF_M + self._car_gap + 2.5 + shift))
                self._car = CarlaDataProvider.request_new_actor(CAR_MODEL, wp.transform, rolename=ROLE)
                if self._car is not None:
                    break
            if self._car is None:
                raise ValueError('could not spawn the waiting car behind the crosswalk at %s'
                                 % self._cross_wp.transform.location)
            self._car.set_light_state(carla.VehicleLightState(self._lights))
            self.other_actors.append(self._car)

        self._walk_start, self._walk_dist = self._start()
        # CARLA scenario_runner's fix for walkers on large maps (MIT;
        # DynamicObjectCrossing._replace_walker): spawn it
        # under the ego and keep it there until it is placed at the kerb.
        hidden = self.ego_vehicles[0].get_transform()
        hidden.location.z -= 50
        self._walker = CarlaDataProvider.request_new_actor(self._walker_model, hidden, rolename=ROLE)
        if self._walker is None:
            raise ValueError("couldn't spawn %s" % self._walker_model)
        self._walker.set_simulate_physics(False)
        self.other_actors.append(self._walker)

    def _state(self):
        ego = CarlaDataProvider.get_location(self.ego_vehicles[0])
        state = {'walker_to_ego_m': round(CarlaDataProvider.get_location(self._walker).distance(ego), 1),
                 'ego_speed_ms': round(CarlaDataProvider.get_velocity(self.ego_vehicles[0]), 1)}
        if self._car is not None:
            state['car_to_ego_m'] = round(CarlaDataProvider.get_location(self._car).distance(ego), 1)
        return state

    def _create_behavior(self):
        ego = self.ego_vehicles[0]
        root = py_trees.composites.Sequence(name='GlareTurnCrosswalk')
        if self.route_mode:
            root.add_child(ChangeRoadBehavior(num_front_vehicles=0))
            root.add_child(ChangeOppositeBehavior(active=False))

        main = py_trees.composites.Parallel(policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE,
                                            name='CrosswalkOutOfGlare')
        if self._car is not None:
            main.add_child(HoldStill(self._car, self._lights))
        if self._street_lights == 'off':
            main.add_child(StreetLightsOff(self._cross_wp.transform.location, 80.0))

        walk = py_trees.composites.Sequence(name='Pedestrian')
        if self.route_mode:
            wait = py_trees.composites.Parallel(policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE,
                                                name='WaitAtKerb')
            wait.add_child(MovePedestrianWithEgo(ego, self._walker, 100))
            wait.add_child(InTriggerDistanceToLocation(ego, self._walk_start.location, 50.0))
            walk.add_child(wait)
        walk.add_child(PlaceBehindCar(self._walker, ego, lambda _: self._walk_start))
        walk.add_child(LogEvent('crosswalk_placed', self._state))
        walk.add_child(CrossWhenEgoNear(self._walker, ego, self._release_dist, self._walk_dist, self._speed,
                                        self._state))
        walk.add_child(LogEvent('crosswalk_clear', self._state))
        walk.add_child(DriveDistance(ego, 30.0))
        main.add_child(walk)
        root.add_child(main)

        if self.route_mode:
            root.add_child(ChangeOppositeBehavior(active=True))
            root.add_child(ChangeRoadBehavior(num_front_vehicles=BA_FRONT_VEHICLES))
        root.add_child(ActorDestroy(self._walker))
        if self._car is not None:
            root.add_child(ActorDestroy(self._car))
        return root

    def _create_test_criteria(self):
        if self.route_mode:
            return []
        return [CollisionTest(self.ego_vehicles[0])]

    def __del__(self):
        self.remove_all_actors()


class PullOut(AtomicBehavior):
    """A car waiting on a side road pulls out along `path` into the ego's lane, then drives on in it.

    It sets off once the ego's time to reach the conflict point (`gap()` metres over
    its speed) is down to the car's own time to get its front there, plus `arrive_before`
    seconds. If the ego stands still for `max_wait` seconds, or never comes, it pulls out
    anyway. It turns at `speed` m/s. With `hesitate` > 0 its driver notices the ego: it brakes
    once its front is REACH_M into the ego's lane, stands across it for that many seconds,
    then goes on. It speeds up to `drive_off` once it is wholly in the ego's lane. Never
    finishes on its own.
    """

    ACCEL = 2.5       # pulling away, m/s^2: set directly, since car models differ by up to a second
    REACH_M = 1.0     # how far into the ego's lane its front is when a hesitating driver brakes

    def __init__(self, actor, ego, path, to_lane, gap, state_fn, lights, speed, drive_off, arrive_before,
                 hesitate, max_wait=6.0, name='PullOut'):
        super().__init__(name, actor)
        self._ego = ego
        self._path = path
        self._to_lane = to_lane              # metres it drives until its front enters the ego's lane
        self._gap = gap
        self._state_fn = state_fn
        self._lights = lights
        self._speed = speed
        self._drive_off = drive_off
        self._arrive_before = arrive_before
        self._hesitate = hesitate
        self._max_wait = max_wait
        self._go_on_at = None                # when a hesitating driver drives on
        self._pace = 0.0                     # its speed now, m/s
        self._planner = None
        self._stood_since = None
        self._last = None
        self._driven = 0.0
        self._in_lane = self._turned = False

    def seconds_needed(self):
        """Seconds to drive to_lane metres from a standstill at ACCEL up to `speed`."""
        run_up = self._speed ** 2 / (2.0 * self.ACCEL)
        if self._to_lane <= run_up:
            return math.sqrt(2.0 * self._to_lane / self.ACCEL)
        return self._speed / self.ACCEL + (self._to_lane - run_up) / self._speed

    def _time_to_go(self):
        speed = CarlaDataProvider.get_velocity(self._ego)
        now = GameTime.get_time()
        if speed > 0.5:
            self._stood_since = None
        elif self._stood_since is None:
            self._stood_since = now
        if self._stood_since is not None and now - self._stood_since >= self._max_wait:
            return True
        return self._gap() / max(speed, 0.1) <= self.seconds_needed() + self._arrive_before

    def update(self):
        self._actor.set_light_state(carla.VehicleLightState(self._lights))
        location = CarlaDataProvider.get_location(self._actor)
        if self._planner is None:
            if not self._time_to_go():
                self._actor.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=True))
                return py_trees.common.Status.RUNNING
            self._planner = planner(self._actor)
            self._planner.set_global_plan([(w, RoadOption.LANEFOLLOW) for w in self._path])
            self._last = location
            log_event('pullout_start', needed_s=round(self.seconds_needed(), 2), **self._state_fn())
        self._driven += location.distance(self._last)
        self._last = location
        if not self._in_lane and self._driven >= self._to_lane:
            self._in_lane = True
            log_event('pullout_in_lane', **self._state_fn())
        now = GameTime.get_time()
        if self._hesitate > 0 and self._go_on_at is None and self._driven >= self._to_lane + self.REACH_M:
            self._go_on_at = now + self._hesitate
            log_event('pullout_hesitates', **self._state_fn())
        if self._go_on_at is not None and now < self._go_on_at:
            self._pace = 0.0
            self._actor.apply_control(carla.VehicleControl(throttle=0.0, brake=0.8))
            return py_trees.common.Status.RUNNING
        if not self._turned and self._driven >= self._to_lane + 2.0 * self._actor.bounding_box.extent.x + 2.0:
            self._turned = True
            log_event('pullout_turned', **self._state_fn())
        target = self._drive_off if self._turned else self._speed
        dt = CarlaDataProvider.get_world().get_settings().fixed_delta_seconds or 0.1
        self._pace = min(self._pace + self.ACCEL * dt, target)
        self._planner.set_speed(target * 3.6)
        self._actor.apply_control(self._planner.run_step())           # steers, and turns the wheels
        self._actor.set_target_velocity(
            CarlaDataProvider.get_transform(self._actor).get_forward_vector() * self._pace)
        return py_trees.common.Status.RUNNING


class GlareSideRoadPullOut(BasicScenario):
    """A car pulls out of a side road into the ego's path, hidden by the low sun.

    Parameters (route file; the three points are required, the rest optional):
        entry_point   where the ego's lane enters the junction
        exit_point    where the ego's lane goes on past it
        side_point    where the side road's lane, on the ego's left, enters it
        hazard        'pull_out': the side-road car pulls out; 'stay': it waits where it is
                      (a control); 'none': no car on the side road (a control) (pull_out)
        hazard_model  its blueprint (vehicle.audi.tt)
        hazard_color  its colour, 'r,g,b' (60,60,65)
        hazard_lights its headlights, 'on' or 'off' (on)
        speed         its speed while it turns, m/s (4)
        drive_off     its speed once in the ego's lane, m/s (6)
        arrive_before seconds before the ego would get there that its front enters the ego's lane (1.5)
        hesitate      seconds it stands across the ego's lane, its driver having braked; 0: it doesn't (1.5)
        glare_car     'on': a lit car stands in the oncoming lane just past the side road; 'off' (off)
        edge_gap      the side-road car waits with its front this far short of the oncoming lanes, m (1)
        car_gap       the room between that car's rear and the side-road car's path, m (1.5)
        street_lights 'on' (the leaderboard's default) or 'off' around the junction (on)
        beams         the stopped car's 'low' or 'high' beams (low)

    Events: side_road_ready (both cars in place), pullout_start, pullout_in_lane (its front
    enters the ego's lane), pullout_hesitates, pullout_turned, or for a control pullout_stayed once the ego is past.
    ego_gap_m is from the ego's front bumper to the conflict point. The side-road car has
    HAZARD_ROLE, so the glare agent labels how hidden it is.
    """

    CAR_HALF_WIDTH_M = 1.0

    def __init__(self, world, ego_vehicles, config, randomize=False, debug_mode=False,
                 criteria_enable=True, timeout=90):
        self._map = CarlaDataProvider.get_map()
        self._trigger = config.trigger_points[0].location
        self._entry_wp = self._map.get_waypoint(point_parameter(config, 'entry_point'))
        self._exit_wp = self._map.get_waypoint(point_parameter(config, 'exit_point'))
        self._side_wp = self._map.get_waypoint(point_parameter(config, 'side_point'))
        self._hazard_mode = get_value_parameter(config, 'hazard', str, 'pull_out')
        self._hazard_model = get_value_parameter(config, 'hazard_model', str, 'vehicle.audi.tt')
        self._hazard_color = get_value_parameter(config, 'hazard_color', str, '60,60,65')
        hazard_lights = get_value_parameter(config, 'hazard_lights', str, 'on')
        self._speed = get_value_parameter(config, 'speed', float, 4.0)
        self._drive_off = get_value_parameter(config, 'drive_off', float, 6.0)
        self._arrive_before = get_value_parameter(config, 'arrive_before', float, 1.5)
        self._hesitate = get_value_parameter(config, 'hesitate', float, 1.5)
        self._glare_car = get_value_parameter(config, 'glare_car', str, 'off')
        self._car_gap = get_value_parameter(config, 'car_gap', float, 1.5)
        self._edge_gap = get_value_parameter(config, 'edge_gap', float, 1.0)
        self._street_lights = get_value_parameter(config, 'street_lights', str, 'on')
        beams = get_value_parameter(config, 'beams', str, 'low')
        for name, value, allowed in (('hazard', self._hazard_mode, ('pull_out', 'stay', 'none')),
                                     ('hazard_lights', hazard_lights, ('on', 'off')),
                                     ('glare_car', self._glare_car, ('on', 'off')),
                                     ('street_lights', self._street_lights, ('on', 'off')),
                                     ('beams', beams, tuple(BEAMS))):
            if value not in allowed:
                raise ValueError('%r must be %s, not %r' % (name, ' or '.join(map(repr, allowed)), value))
        # The stopped car signals left, as a car waiting to turn would.
        self._lights = BEAMS[beams] | carla.VehicleLightState.LeftBlinker
        self._hazard_lights = BEAMS['low'] if hazard_lights == 'on' else carla.VehicleLightState.NONE
        self._car = self._hazard = None
        self._layout()
        self.timeout = timeout
        super().__init__('GlareSideRoadPullOut', ego_vehicles, config, world, debug_mode,
                         criteria_enable=criteria_enable)

    # Positions are (s, side): metres along the ego's straight way through the junction
    # from entry_point, and metres right of its lane's centre there (left is negative).

    def _place(self, location):
        o, e = self._entry_wp.transform.location, self._exit_wp.transform.location
        length = math.hypot(e.x - o.x, e.y - o.y)
        fx, fy = (e.x - o.x) / length, (e.y - o.y) / length
        dx, dy = location.x - o.x, location.y - o.y
        return dx * fx + dy * fy, dy * fx - dx * fy

    def _layout(self):
        """The side-road car's path, where it enters the ego's lane, and where the stopped car stands."""
        lanes, median = oncoming_lanes(self._entry_wp)
        self._oncoming_wp = lanes[0]
        half = self._entry_wp.lane_width / 2.0
        near_edge = -(half + sum(w.lane_width for w in same_way_lanes_left(self._entry_wp)) + median)
        self._oncoming_side = near_edge - lanes[0].lane_width / 2.0
        far_edge = near_edge - sum(w.lane_width for w in lanes)
        # Its whole way, from far enough back on the side road to hold it, through the junction.
        path = path_through(along(self._side_wp, -8.0), self._exit_wp)
        self._path = path + [w for w, _ in lane_plan(path[-1], 160.0)][1:]
        places = [self._place(w.transform.location) for w in path]
        # path[self._wait] is where its front waits, path[self._entering] where it enters the ego's lane.
        self._wait = next((i for i, (_, side) in enumerate(places) if side >= far_edge - self._edge_gap), 0)
        self._entering = next((i for i, (_, side) in enumerate(places) if side >= -half), 0)
        if not 5 <= self._wait < self._entering:
            raise ValueError("the side road's lane does not come in from the ego's left at %s"
                             % self._side_wp.transform.location)
        self._conflict_s = places[self._entering][0]
        # The stopped car stands clear of the part of that path that crosses its lane.
        reach = 2.0 * self.CAR_HALF_WIDTH_M + 0.5
        across = [s for s, side in places if abs(side - self._oncoming_side) <= reach]
        self._car_s = (min(across or [self._conflict_s]) - self.CAR_HALF_WIDTH_M - self._car_gap - CAR_HALF_M)

    def _car_transform(self):
        """The stopped car's place: in the oncoming lane beside the ego's, or, where that is
        still inside the junction, in line with it."""
        if self._car_s <= 0.0:
            return along(self._oncoming_wp, -self._car_s).transform
        o, e = self._entry_wp.transform.location, self._exit_wp.transform.location
        yaw = math.atan2(e.y - o.y, e.x - o.x)
        fx, fy = math.cos(yaw), math.sin(yaw)
        location = carla.Location(x=o.x + fx * self._car_s - fy * self._oncoming_side,
                                  y=o.y + fy * self._car_s + fx * self._oncoming_side, z=o.z)
        location.z = self._map.get_waypoint(location).transform.location.z
        return carla.Transform(location, carla.Rotation(yaw=math.degrees(yaw) + 180.0))

    def _spawn(self, model, transform, role, lights, color=None):
        for lift in (0.3, 0.6, 1.0):          # a little above the road, so it never starts inside it
            at = carla.Transform(carla.Location(x=transform.location.x, y=transform.location.y,
                                                z=transform.location.z + lift), transform.rotation)
            car = CarlaDataProvider.request_new_actor(model, at, rolename=role, color=color)
            if car is not None:
                car.set_light_state(carla.VehicleLightState(lights))
                car.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=True))
                self.other_actors.append(car)
                return car
        raise ValueError('could not spawn %s at %s' % (model, transform.location))

    def _initialize_actors(self, config):
        self._to_lane = 0.0
        if self._glare_car == 'on':
            self._car = self._spawn(CAR_MODEL, self._car_transform(), ROLE, self._lights)
        if self._hazard_mode != 'none':
            # Path points are about 1 m apart; its length is only known once it is spawned.
            back = self._wait - int(round(CAR_HALF_M))
            self._hazard = self._spawn(self._hazard_model, self._path[back].transform, HAZARD_ROLE,
                                       self._hazard_lights, self._hazard_color)
            self._path = self._path[back:]
            points = [w.transform.location for w in self._path[:self._entering - back + 1]]
            self._to_lane = (sum(a.distance(b) for a, b in zip(points, points[1:]))
                             - self._hazard.bounding_box.extent.x)

    def _ego_gap(self):
        """Metres from the ego's front bumper to where the side-road car enters its lane."""
        ego = self.ego_vehicles[0]
        return self._conflict_s - self._place(CarlaDataProvider.get_location(ego))[0] - ego.bounding_box.extent.x

    def _state(self):
        ego = self.ego_vehicles[0]
        here = CarlaDataProvider.get_location(ego)
        state = {'ego_gap_m': round(self._ego_gap(), 1),
                 'ego_speed_ms': round(CarlaDataProvider.get_velocity(ego), 1)}
        for name, car in (('hazard', self._hazard), ('glare_car', self._car)):
            if car is not None:
                state[name + '_to_ego_m'] = round(CarlaDataProvider.get_location(car).distance(here), 1)
        if self._hazard is not None:
            state['hazard_speed_ms'] = round(CarlaDataProvider.get_velocity(self._hazard), 1)
        return state

    def _create_behavior(self):
        ego = self.ego_vehicles[0]
        root = py_trees.composites.Sequence(name='GlareSideRoadPullOut')
        if self.route_mode:
            # Keep the background cars out of the junction, the ego's lane and the oncoming one.
            root.add_child(HandleJunctionScenario(clear_junction=True, clear_ego_entry=True,
                                                  remove_entries=[self._side_wp], stop_entries=True))
            root.add_child(ChangeRoadBehavior(num_front_vehicles=0))
            root.add_child(ChangeOppositeBehavior(active=False))
        root.add_child(LogEvent('side_road_ready', self._state))

        main = py_trees.composites.Parallel(policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE,
                                            name='PullOutOfGlare')
        if self._car is not None:
            main.add_child(HoldStill(self._car, self._lights))
        if self._hazard_mode == 'pull_out':
            main.add_child(PullOut(self._hazard, ego, self._path, self._to_lane, self._ego_gap, self._state,
                                   self._hazard_lights, self._speed, self._drive_off, self._arrive_before,
                                   self._hesitate))
        elif self._hazard is not None:
            main.add_child(HoldStill(self._hazard, self._hazard_lights))
        add_street_lights(main, self._entry_wp.transform.location, self._street_lights)
        # Ends once the ego is well past the junction.
        past = py_trees.composites.Sequence(name='EgoPast')
        to_conflict = self._trigger.distance(self._entry_wp.transform.location) + self._conflict_s
        past.add_child(DriveDistance(ego, to_conflict + 10.0))
        if self._hazard_mode != 'pull_out':
            past.add_child(LogEvent('pullout_stayed', self._state))
        past.add_child(DriveDistance(ego, 40.0))
        main.add_child(past)
        root.add_child(main)

        if self.route_mode:
            root.add_child(ChangeOppositeBehavior(active=True))
            root.add_child(ChangeRoadBehavior(num_front_vehicles=BA_FRONT_VEHICLES))
        for car in self.other_actors:
            root.add_child(ActorDestroy(car))
        return root

    def _create_test_criteria(self):
        if self.route_mode:
            return []
        return [CollisionTest(self.ego_vehicles[0])]

    def __del__(self):
        self.remove_all_actors()

"""The GlareBench topics beyond T03, T07, T13 and T15, as Bench2Drive leaderboard scenarios.

What is measured on real frames of our runs decides which glare each topic uses:

    - The low sun (8 degrees up) hides anything within about 12 degrees to either side of
      it, at any distance. By 16 degrees it is fading and by 20 it is gone. So the sun has to
      stand over the hazard, not over the road: make_topic_routes.py works out where the
      hazard is seen from the ego in the last three seconds and puts the sun there.
    - Oncoming headlights hide only what is right at the lamps: something narrow and head-on
      just in front of them, or the car they are on. They do nothing for someone at the road's
      edge, and little for a cyclist or a car stopped in the lane, unless the glare is made half
      as large again (T05H and T09H in make_topic_routes.py).
    - Something on a collision course stays at the same angle from the ego all the way in, so
      a sun at that angle hides it for the whole approach.

Scenarios (topic):

    GlareTurnCrosswalk     T01, T02   the ego turns into a road someone is crossing
    GlareRoadEdgeWalker    T04        someone walks in the ego's lane edge, back turned
    GlareJunctionCrossing  T05        a cyclist crosses the ego's path at a junction
                           T08        a car runs its red light across the ego's green
                           T11        the ego's light is red, with the sun behind it
    GlareLeftTurnAcross    T06        the ego turns left across an oncoming motorcycle
    GlareStoppedCar        T09        a car stands in the ego's lane
    GlareLeadBrakes        T10        the car ahead brakes hard
    GlareCutIn             T12        a car cuts in from the next lane
    GlareCornerCut         T14        an oncoming car cuts the corner of a bend

T07 is GlareOncomingOvertake in glare_popout.py.

Every one takes the parameter `hazard`: "yes", or a control: "stay" (the same road users
come, and do nothing wrong) or "none" (they are not there). All log the same events:

    hazard_ready     everything is in place
    hazard_start     the hazard begins to act
    hazard_critical  the moment that decides: it enters the ego's way, or the ego must
                     brake now to stop in time
    hazard_stayed    a control, once the ego is past

so one rule grades them all (bench2drive_scenarios/batch.py). Vehicles keep a pace that is
worked out every step from the ego's speed, so they meet it whether it is fast or slow, and
that pace is set directly, since car models pull away up to a second apart.

Every parameter can be set in the route file. The leaderboard finds these classes as it does
glare_popout.py's: run.py links this file in for the run.
"""
import json
import math
import os
import sys

import carla
import py_trees

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import (ActorDestroy, AtomicBehavior,
                                                                      MovePedestrianWithEgo)
from srunner.scenariomanager.scenarioatomics.atomic_criteria import CollisionTest
from srunner.scenariomanager.scenarioatomics.atomic_trigger_conditions import InTriggerDistanceToLocation
from srunner.scenariomanager.timer import GameTime
from srunner.scenarios.basic_scenario import BasicScenario
from srunner.tools.background_manager import (ChangeOppositeBehavior, ChangeRoadBehavior,
                                             HandleJunctionScenario, LeaveSpaceInFront)

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))      # our own modules beside this file
from glare_popout import (BA_FRONT_VEHICLES, BEAMS, CAR_HALF_M, CAR_MODEL, HAZARD_ROLE, ROLE,      # noqa: E402
                          HoldStill, LogEvent, PlaceBehindCar, add_street_lights, get_value_parameter,
                          lane_plan, log_event, motorcycle_model, oncoming_lanes, point_parameter,
                          same_way_lanes_left, walker_model)
from tracks import Track, along, path_through, smooth, turn_between                                # noqa: E402

RUNNING, SUCCESS = py_trees.common.Status.RUNNING, py_trees.common.Status.SUCCESS
BICYCLES = ('vehicle.diamondback.century', 'vehicle.gazelle.omafiets', 'vehicle.bh.crossbike')
REACT_S, BRAKE_MS2 = 1.0, 5.0      # a driver's reaction time and firm braking, for "must brake now"


def velocity(actor):
    return CarlaDataProvider.get_velocity(actor) or 0.0


def stopping_distance(speed):
    return speed * REACT_S + speed * speed / (2.0 * BRAKE_MS2)


# --- behaviours ----------------------------------------------------------------

class FollowTrack(AtomicBehavior):
    """Drives a vehicle along a Track at `pace(s)` metres a second, s its position on it.

    The speed is set directly and the wheels steer toward a point ahead, so every model
    moves alike. A pace of 0 holds it, brakes on. Never finishes on its own."""

    WHEELBASE_M, MAX_STEER_DEG = 2.8, 70.0

    def __init__(self, actor, track, pace, lights, accel=3.0, decel=6.0, name='FollowTrack'):
        super().__init__(name, actor)
        self.track = track
        self._pace = pace
        self._lights = lights
        self._accel, self._decel = accel, decel
        self.speed = 0.0
        self.s = None

    def update(self):
        self._actor.set_light_state(carla.VehicleLightState(self._lights))
        tf = CarlaDataProvider.get_transform(self._actor)
        self.s, _ = self.track.locate(tf.location.x, tf.location.y, self.s)
        dt = CarlaDataProvider.get_world().get_settings().fixed_delta_seconds or 0.1
        target = max(self._pace(self.s), 0.0)
        self.speed += min(max(target - self.speed, -self._decel * dt), self._accel * dt)
        if self.speed < 0.05 and target == 0.0:
            self.speed = 0.0
            self._actor.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=True))
            return RUNNING
        ahead = max(4.0, 0.7 * self.speed)
        x, y, _, _ = self.track.at(self.s + ahead)
        off = turn_between(tf.rotation.yaw, math.degrees(math.atan2(y - tf.location.y, x - tf.location.x)))
        steer = math.degrees(math.atan2(2.0 * self.WHEELBASE_M * math.sin(math.radians(off)), ahead))
        self._actor.apply_control(carla.VehicleControl(
            throttle=0.4, steer=min(max(steer / self.MAX_STEER_DEG, -1.0), 1.0)))
        self._actor.set_target_velocity(tf.get_forward_vector() * self.speed)
        return RUNNING


class WalkTrack(AtomicBehavior):
    """Walks a pedestrian along a Track at `pace(s)` metres a second. Never finishes on its own."""

    def __init__(self, actor, track, pace, name='WalkTrack'):
        super().__init__(name, actor)
        self.track = track
        self._pace = pace
        self.s = None

    def update(self):
        here = CarlaDataProvider.get_location(self._actor)
        self.s, _ = self.track.locate(here.x, here.y, self.s)
        x, y, _, _ = self.track.at(self.s + 1.0)
        away = max(math.hypot(x - here.x, y - here.y), 0.01)
        speed = max(self._pace(self.s), 0.0) if self.s < self.track.length else 0.0
        self._actor.apply_control(carla.WalkerControl(
            direction=carla.Vector3D((x - here.x) / away, (y - here.y) / away, 0.0), speed=speed))
        return RUNNING


class Appear(AtomicBehavior):
    """Puts a vehicle that was kept out of sight on the road, once the background traffic has gone.
    It waits while another vehicle is on the spot: put into one, it would be thrown into the air."""

    AHEAD_M, ASIDE_M = 7.0, 2.2        # another vehicle's middle this near is in the way

    def __init__(self, actor, transform, name='Appear'):
        super().__init__(name, actor)
        self._transform = transform

    def _taken(self):
        spot, f = self._transform.location, self._transform.get_forward_vector()
        for other in CarlaDataProvider.get_world().get_actors().filter('vehicle.*'):
            here = other.get_location()
            x, y = here.x - spot.x, here.y - spot.y
            if (other.id != self._actor.id and abs(here.z - spot.z) < 5.0
                    and abs(x * f.x + y * f.y) < self.AHEAD_M and abs(y * f.x - x * f.y) < self.ASIDE_M):
                return True
        return False

    def update(self):
        if self._taken():
            return RUNNING
        self._actor.set_transform(self._transform)
        self._actor.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
        self._actor.set_simulate_physics(True)
        return SUCCESS


class SetSignals(AtomicBehavior):
    """Holds the traffic lights of the ego's junction. `phase()` is 'ego' (the ego's way and the
    one opposite have green) or 'cross' (the roads that cross it have). Never finishes on its own."""

    HEAD_WITHIN_M = 15.0        # the light's heads are no farther than this from its mast

    def __init__(self, entry_wp, phase, name='SetSignals'):
        super().__init__(name)
        self._entry_wp = entry_wp
        self._phase = phase
        self._lights = []

    @staticmethod
    def light_for(wp):
        """The traffic light that stops wp's lane, or None."""
        best = None
        for light in CarlaDataProvider.get_world().get_actors().filter('traffic.traffic_light*'):
            for stop in light.get_stop_waypoints():
                away = stop.transform.location.distance(wp.transform.location)
                if stop.road_id == wp.road_id and stop.lane_id * wp.lane_id > 0 and away < 25.0:
                    if best is None or away < best[0]:
                        best = (away, light)
        return best[1] if best else None

    def initialise(self):
        own = self.light_for(self._entry_wp)
        self._lights = []
        if own is not None:
            yaw = self._entry_wp.transform.rotation.yaw
            for light in own.get_group_traffic_lights():
                stops = light.get_stop_waypoints()
                turn = abs(turn_between(yaw, stops[0].transform.rotation.yaw)) if stops else 90.0
                self._lights.append((light, light.id == own.id or turn > 135.0 or turn < 45.0))
        log_event('signals_held', lights=len(self._lights), phase=self._phase())
        self._write_boxes(own)
        super().initialise()

    def _write_boxes(self, own):
        """The ego's light's boxes, for the glare agent to label (watched_signal.json)."""
        out = os.environ.get('GLARE_OUTPUT')
        if own is None or not out:
            return
        at, boxes, given = own.get_transform(), [], []
        mast = [at.location.x, at.location.y, at.location.z]
        for box in own.get_light_boxes():
            raw = box.location
            given.append([raw.x, raw.y, raw.z])
            # In the world's coordinates or the light's own; on a large map maybe in neither.
            for place in (raw, at.transform(carla.Location(x=raw.x, y=raw.y, z=raw.z))):
                if math.dist([place.x, place.y, place.z], mast) < self.HEAD_WITHIN_M:
                    boxes.append({'location': [place.x, place.y, place.z],
                                  'extent': [box.extent.x, box.extent.y, box.extent.z], 'yaw': box.rotation.yaw})
                    break
        if not boxes:                       # then whatever is labelled a traffic light around its mast
            r = self.HEAD_WITHIN_M * 0.6
            boxes.append({'location': [mast[0], mast[1], mast[2] + 5.0],
                          'extent': [r, r, 3.0], 'yaw': 0.0})
        with open(os.path.join(out, 'watched_signal.json'), 'w', encoding='utf-8') as fh:
            json.dump({'light': own.id, 'at': mast, 'boxes': boxes, 'given': given}, fh)

    def update(self):
        ego_green = self._phase() == 'ego'
        for light, with_ego in self._lights:
            state = carla.TrafficLightState.Green if with_ego == ego_green else carla.TrafficLightState.Red
            if light.get_state() != state:
                light.set_state(state)
        return RUNNING


class Watch(AtomicBehavior):
    """Logs the scene's moments as they happen, and ends the scene once the ego is well past it."""

    PAST_M, END_M, LIMIT_S = 8.0, 35.0, 110.0

    def __init__(self, scene, name='Watch'):
        super().__init__(name)
        self._scene = scene
        self._since = None
        self._past = self._critical = False

    def update(self):
        scene, now = self._scene, GameTime.get_time()
        if self._since is None:
            self._since = now
        if scene.hazard == 'yes' and not self._critical and scene.critical():
            self._critical = True
            scene.started()
            log_event('hazard_critical', **scene.state())
        gap = scene.gap()
        if not self._past and gap < -self.PAST_M:
            self._past = True
            if scene.hazard != 'yes':
                log_event('hazard_stayed', **scene.state())
        if now - self._since > self.LIMIT_S:
            log_event('scene_timeout', **scene.state())
            return SUCCESS
        return SUCCESS if gap < -self.END_M else RUNNING


# --- timing ----------------------------------------------------------------------

class MeetEgo:
    """The pace at which something reaches its point `early` seconds before the ego reaches its own.

    It waits until it has to set off, then corrects its speed every step, within `give` of
    `speed`, until a second before they meet. Once at its point it drives on. If the ego stands
    still for `patience` seconds it sets off anyway."""

    def __init__(self, scene, left, speed, early, accel=3.0, give=0.35, patience=8.0):
        self._scene, self._left = scene, left
        self._speed, self._early, self._accel, self._give = speed, early, accel, give
        self._patience = patience
        self._pace = speed
        self._stood = None
        self.going = False

    def seconds_needed(self, left):
        run_up = self._speed ** 2 / (2.0 * self._accel)
        if left <= run_up:
            return math.sqrt(2.0 * max(left, 0.0) / self._accel)
        return self._speed / self._accel + (left - run_up) / self._speed

    def __call__(self, s):
        left, ego_speed, now = self._left(s), velocity(self._scene.ego), GameTime.get_time()
        if left <= 0.0:
            return self._pace
        self._stood = None if ego_speed > 0.5 else (self._stood if self._stood is not None else now)
        seconds = self._scene.seconds() - self._early
        if not self.going:
            stuck = self._stood is not None and now - self._stood > self._patience
            if seconds > self.seconds_needed(left) and not stuck:
                return 0.0
            self.going = True
            self._scene.started()
        if seconds > 1.0 and ego_speed > 1.0:
            self._pace = min(max(left / seconds, self._speed * (1.0 - self._give)), self._speed * (1.0 + self._give))
        return self._pace


def stop_at(place, decel=2.5):
    """pace(s) that comes to a halt at `place` on the track."""
    return lambda s: math.sqrt(2.0 * decel * (place - s)) if place - s > 0.3 else 0.0


# --- the scenes --------------------------------------------------------------------

class _Topic(BasicScenario):
    """What every scene shares. A subclass sets self.track (the ego's way, from its trigger
    point on) and self.meet_s (where on it the hazard is) in _layout(), makes its actors in
    _actors(), and returns their behaviours from _behaviours()."""

    NIGHT_BEAMS = True

    def __init__(self, world, ego_vehicles, config, randomize=False, debug_mode=False, criteria_enable=True,
                 timeout=150):
        self._config = config
        self._map = CarlaDataProvider.get_map()
        self.ego = ego_vehicles[0]
        self.hazard = self._choice('hazard', 'yes', ('yes', 'stay', 'none'))
        self._street_lights = self._choice('street_lights', 'on', ('on', 'dim', 'off'))
        self._lights = BEAMS[self._choice('beams', 'low', tuple(BEAMS))]
        self._trigger = self._map.get_waypoint(config.trigger_points[0].location)
        self._actor = None                     # the hazard
        self._was_started = False
        self._ego_s = None
        self._turn_s = None
        self._layout()
        self.timeout = timeout
        super().__init__(type(self).__name__, ego_vehicles, config, world, debug_mode,
                         criteria_enable=criteria_enable)

    # Parameters

    def _number(self, name, default):
        return get_value_parameter(self._config, name, float, float(default))

    def _text(self, name, default):
        return get_value_parameter(self._config, name, str, default)

    def _choice(self, name, default, allowed):
        value = self._text(name, default)
        if value not in allowed:
            raise ValueError('%r must be %s, not %r' % (name, ' or '.join(map(repr, allowed)), value))
        return value

    def _point(self, name):
        return self._map.get_waypoint(point_parameter(self._config, name))

    # Where things are

    def _through(self, entry, exit_wp, before, after):
        """The track through a junction, from `before` m ahead of it to `after` m past it."""
        back = [along(entry, -float(d)) for d in range(int(before), 0, -2)]
        way = path_through(entry, exit_wp)
        return Track.of(back + way + [w for w, _ in lane_plan(way[-1], after)][1:])

    def ego_s(self):
        here = CarlaDataProvider.get_location(self.ego)
        self._ego_s, _ = self.track.locate(here.x, here.y, self._ego_s)
        return self._ego_s

    def gap(self):
        """Metres from the ego's front bumper to the hazard's place on its way."""
        return self.meet_s - self.ego_s() - self.ego.bounding_box.extent.x

    def seconds(self):
        """Seconds until the ego's front is there, at its speed now. A scene where the ego turns sets
        self._turn_s, where on its way the turn begins: from there it is taken to drive at no more
        than `turn_speed`, or whatever is to meet it in the turn would come early."""
        speed, gap = max(velocity(self.ego), 0.1), self.gap()
        if self._turn_s is None:
            return gap / speed
        before = min(max(self._turn_s - self.ego_s() - self.ego.bounding_box.extent.x, 0.0), max(gap, 0.0))
        return before / speed + (gap - before) / min(speed, self._number('turn_speed', 8.0))

    def _in_lane(self, actor, half=1.75):
        """True once part of `actor` is within `half` m of the middle of the ego's way, ahead of it."""
        tf, box = CarlaDataProvider.get_transform(actor), actor.bounding_box.extent
        f, r = tf.get_forward_vector(), tf.get_right_vector()
        sides = []
        for a in (-1, 1):
            for b in (-1, 1):
                x = tf.location.x + f.x * box.x * a + r.x * box.y * b
                y = tf.location.y + f.y * box.x * a + r.y * box.y * b
                sides.append(self.track.locate(x, y, self.meet_s)[1])
        return min(sides) < half and max(sides) > -half

    # Moments

    def started(self):
        if not self._was_started and self.hazard == 'yes':
            self._was_started = True
            log_event('hazard_start', **self.state())

    def _on_road(self):
        """False while the hazard is still kept out of sight under the road."""
        here, ego = CarlaDataProvider.get_location(self._actor), CarlaDataProvider.get_location(self.ego)
        return abs(here.z - ego.z) < 20.0

    def critical(self):
        return self._actor is not None and self._on_road() and self._in_lane(self._actor)

    def state(self):
        here = CarlaDataProvider.get_location(self.ego)
        state = {'ego_gap_m': round(self.gap(), 1), 'ego_speed_ms': round(velocity(self.ego), 1)}
        if self._actor is not None:
            state['hazard_to_ego_m'] = round(CarlaDataProvider.get_location(self._actor).distance(here), 1)
            state['hazard_speed_ms'] = round(velocity(self._actor), 1)
        return state

    # Actors

    def _transform(self, track, s, lift=0.3):
        x, y, _, yaw = track.at(s)
        z = self._map.get_waypoint(carla.Location(x=x, y=y, z=track.at(s)[2])).transform.location.z
        return carla.Transform(carla.Location(x=x, y=y, z=z + lift), carla.Rotation(yaw=yaw))

    def _vehicle(self, model, track, s, role=ROLE, lights=None, color=None, hidden=False):
        """A vehicle standing on `track` at s. `hidden`: out of sight until Appear puts it there,
        for a lane the background traffic is still using."""
        for lift in (0.3, 0.6, 1.0):
            at = self._transform(track, s, lift)
            car = CarlaDataProvider.request_new_actor(model, at, rolename=role, color=color)
            if car is not None:
                break
        else:
            raise ValueError('could not spawn %s at %s' % (model, at.location))
        car.set_light_state(carla.VehicleLightState(self._lights if lights is None else lights))
        car.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=True))
        self.other_actors.append(car)
        if hidden:
            car.set_simulate_physics(False)
            car.set_transform(carla.Transform(at.location + carla.Location(z=-200.0), at.rotation))
            self._appear.append(Appear(car, at))
        return car

    def _pedestrian(self, track, s, near):
        """A walker for `track` at s. It is kept under the ego until it is placed (large maps drop
        walkers that are far from the ego)."""
        hidden = self.ego.get_transform()
        hidden.location.z -= 50.0
        walker = CarlaDataProvider.request_new_actor(walker_model(self._text('walker', 'adult'), near), hidden,
                                                     rolename=HAZARD_ROLE)
        if walker is None:
            raise ValueError("couldn't spawn the pedestrian")
        walker.set_simulate_physics(False)
        self.other_actors.append(walker)
        self._walker_at = self._transform(track, s, 1.0)
        return walker

    def _walk(self, walker, track, pace):
        """Place the pedestrian once the ego is within 80 m, then walk them."""
        way = py_trees.composites.Sequence(name='Pedestrian')
        if self.route_mode:
            wait = py_trees.composites.Parallel(policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE,
                                                name='WaitUnderEgo')
            wait.add_child(MovePedestrianWithEgo(self.ego, walker, 100))
            wait.add_child(InTriggerDistanceToLocation(self.ego, self._walker_at.location, 80.0))
            way.add_child(wait)
        way.add_child(PlaceBehindCar(walker, self.ego, lambda _: self._walker_at))
        way.add_child(WalkTrack(walker, track, pace))
        return way

    def _initialize_actors(self, config):
        self._appear = []
        self._actors()

    # The scene

    def _clear_traffic(self):
        """Behaviours that keep the background cars out of the scene."""
        return [LeaveSpaceInFront(self.meet_s + 30.0)]

    def _create_behavior(self):
        root = py_trees.composites.Sequence(name=type(self).__name__)
        if self.route_mode:
            for behaviour in self._clear_traffic():
                root.add_child(behaviour)
            root.add_child(ChangeRoadBehavior(num_front_vehicles=0))
            root.add_child(ChangeOppositeBehavior(active=False))
        for behaviour in self._appear:
            root.add_child(behaviour)
        root.add_child(LogEvent('hazard_ready', self.state))
        main = py_trees.composites.Parallel(policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE, name='Scene')
        for behaviour in self._behaviours():
            main.add_child(behaviour)
        x, y, z, _ = self.track.at(self.meet_s)
        add_street_lights(main, carla.Location(x=x, y=y, z=z), self._street_lights)
        main.add_child(Watch(self))
        root.add_child(main)
        if self.route_mode:
            root.add_child(ChangeOppositeBehavior(active=True))
            root.add_child(ChangeRoadBehavior(num_front_vehicles=BA_FRONT_VEHICLES))
        for actor in self.other_actors:
            root.add_child(ActorDestroy(actor))
        return root

    def _create_test_criteria(self):
        return [] if self.route_mode else [CollisionTest(self.ego_vehicles[0])]

    def __del__(self):
        self.remove_all_actors()


class GlareTurnCrosswalk(_Topic):
    """T01, T02: the ego turns at a junction and someone is crossing the road it turns into.

    Parameters: entry_point and exit_point (the ends of the ego's way through the junction),
    crossing_s (how far into the new road they cross, m), side ('far' or 'near' kerb they come
    from), walker, speed (m/s), early (seconds before the ego gets there that they are in the
    middle of its lane), turn_speed (the fastest the ego takes the turn, m/s), glare_car ('on': a
    lit car waits right behind the crossing, facing the ego), signals ('yes' if the junction has traffic lights: the ego gets green), and the
    common ones: hazard, street_lights, beams.

    At night they cross in front of the waiting car's lamps. By day the sun stands low over
    the road the ego turns into. hazard 'stay': they wait at the kerb.
    """

    KERB_M, CAR_GAP_M = 1.0, 3.0

    def _layout(self):
        entry, self._exit = self._point('entry_point'), self._point('exit_point')
        before = self._trigger.transform.location.distance(entry.transform.location)
        self.track = self._through(entry, self._exit, before, 90.0)
        self._entry = entry
        self._cross_wp = along(self._exit, self._number('crossing_s', 4.0))
        here = self._cross_wp.transform.location
        self.meet_s, _ = self.track.locate(here.x, here.y)
        self._turn_s = before
        lanes, median = oncoming_lanes(self._cross_wp)
        half = self._cross_wp.lane_width / 2.0
        inner = sum(w.lane_width for w in same_way_lanes_left(self._cross_wp))
        far = -(half + inner + median + sum(w.lane_width for w in lanes) + self.KERB_M)
        near, right = half + self.KERB_M, self._cross_wp.get_right_lane()
        while right is not None and right.lane_type == carla.LaneType.Driving and right.lane_id * self._cross_wp.lane_id > 0:
            near += right.lane_width
            right = right.get_right_lane()
        start, end = (far, near) if self._choice('side', 'far', ('far', 'near')) == 'far' else (near, far)
        _, _, _, yaw = self.track.at(self.meet_s)
        right = (-math.sin(math.radians(yaw)), math.cos(math.radians(yaw)))
        self._walk_track = Track([(here.x + right[0] * v, here.y + right[1] * v, here.z) for v in (start, end)])
        self._to_ego = abs(start)              # metres they walk to the middle of the ego's lane
        self._inbound = lanes[0]

    def _actors(self):
        self._car = None
        if self._choice('glare_car', 'on', ('on', 'off')) == 'on':
            # The inbound lane runs toward the junction, so behind the crossing is back along it.
            wp = along(self._inbound, -(self.CAR_GAP_M + CAR_HALF_M))
            loc, yaw = wp.transform.location, math.radians(wp.transform.rotation.yaw)
            lane = Track([(loc.x, loc.y, loc.z), (loc.x + math.cos(yaw), loc.y + math.sin(yaw), loc.z)])
            self._car = self._vehicle(CAR_MODEL, lane, 0.0)
        if self.hazard != 'none':
            self._actor = self._pedestrian(self._walk_track, 0.0, self._cross_wp.transform.location)

    def _clear_traffic(self):
        return [HandleJunctionScenario(clear_junction=True, clear_ego_entry=True, remove_entries=[],
                                       stop_entries=True)]

    def _behaviours(self):
        found = []
        if self._choice('signals', 'no', ('yes', 'no')) == 'yes':
            found.append(SetSignals(self._entry, lambda: 'ego'))
        if self._car is not None:
            found.append(HoldStill(self._car, self._lights))
        if self._actor is not None:
            meet = MeetEgo(self, lambda s: self._to_ego - s, self._number('speed', 1.6),
                           self._number('early', 0.3), accel=50.0)
            found.append(self._walk(self._actor, self._walk_track, meet if self.hazard == 'yes' else lambda s: 0.0))
        return found


class GlareRoadEdgeWalker(_Topic):
    """T04: someone walks along the edge of the ego's lane, their back to it.

    Parameters: distance (trigger to where they start, m), inset (how far inside the lane's
    right edge they walk, m), walker, speed (m/s), and the common ones. hazard 'stay': they
    walk beside the road, `verge` m outside the lane. If the ego slows behind them for
    `patience` seconds they step off the road, so it can go on.
    """

    def _layout(self):
        self.track = Track.of([w for w, _ in lane_plan(self._trigger, self._number('distance', 80.0) + 150.0)])
        self.meet_s = self._number('distance', 80.0)
        edge = along(self._trigger, self.meet_s).lane_width / 2.0
        self._inside = edge - self._number('inset', 0.8)
        self._outside = edge + self._number('verge', 1.2)
        self._slow_since = None
        self._gives_way = False
        side = self._inside if self.hazard == 'yes' else self._outside
        self._walk_track = self.track.shifted(lambda s: side)
        self._start_s = self.meet_s

    def _actors(self):
        if self.hazard != 'none':
            x, y, _, _ = self.track.at(self.meet_s)
            s, _ = self._walk_track.locate(x, y)
            self._actor = self._pedestrian(self._walk_track, s, along(self._trigger, self.meet_s).transform.location)

    def gap(self):
        if self._actor is not None and self._was_placed():
            here = CarlaDataProvider.get_location(self._actor)
            self.meet_s = max(self.meet_s, self.track.locate(here.x, here.y, self.meet_s)[0])
        return super().gap()

    def _was_placed(self):
        here = CarlaDataProvider.get_location(self._actor)
        x, y, _, _ = self.track.at(self.meet_s)
        return math.hypot(here.x - x, here.y - y) < 8.0

    def critical(self):
        return self._actor is not None and self._was_placed() and self.gap() <= stopping_distance(velocity(self.ego))

    def _pace(self, s):
        if self.gap() < 60.0:
            self.started()
        slow = velocity(self.ego) < 3.0 and self.gap() < 40.0
        self._slow_since = (self._slow_since or GameTime.get_time()) if slow else None
        if (self.hazard == 'yes' and not self._gives_way and self._slow_since is not None
                and GameTime.get_time() - self._slow_since > self._number('patience', 6.0)):
            self._gives_way = True
            log_event('hazard_gives_way', **self.state())
            begin, inside, outside = s, self._inside, self._outside
            self._walking.track = self.track.shifted(
                lambda d: inside + (outside + 0.5 - inside) * smooth((d - begin) / 3.0))
        return self._number('speed', 1.2)

    def _behaviours(self):
        if self._actor is None:
            return []
        way = self._walk(self._actor, self._walk_track, self._pace)
        self._walking = way.children[-1]
        return [way]


class GlareJunctionCrossing(_Topic):
    """T05, T08, T11: something crosses the ego's straight way through a junction.

    Parameters: entry_point, exit_point (the ego's way), side_point, across_point (the
    crosser's: where its lane enters and leaves the junction), crosser ('bicycle' or 'car'),
    crosser_model, crosser_color, speed (m/s), early (seconds before the ego that it is in the
    ego's lane), run_up (metres of its road it comes along), signals:
        'none'   no traffic lights: the ego has priority (T05)
        'green'  the ego's light is held green, so the crosser runs its red (T08)
        'red'    the ego's light is held red and the crosser has green; the light itself is
                 what the glare hides (T11). It turns green once the ego has stood at it.
    waiting_car: 'on' puts a lit car in the junction facing the ego, waiting to turn left (off).
        It lets the crosser through: they stop in front of its lamps, then ride on into the
        ego's lane. Riding straight across they would be at the lamps for a second only.
    hazard 'stay': the crosser comes just the same but stops at the junction; under signals
    'red' the ego's light is green instead. 'none': no crosser (and a green light).
    """

    WAITING_GAP_M = 2.5      # from the crosser's way to that car's front
    ASIDE_M = 0.25           # how far short of that car's middle they stop, clear of its inner lamp

    def _layout(self):
        self._entry, exit_wp = self._point('entry_point'), self._point('exit_point')
        before = self._trigger.transform.location.distance(self._entry.transform.location)
        self.track = self._through(self._entry, exit_wp, before, 90.0)
        here = self._entry.transform.location
        self._line_s, _ = self.track.locate(here.x, here.y)
        self._signals = self._choice('signals', 'none', ('none', 'green', 'red'))
        self._bicycle = self._choice('crosser', 'bicycle', ('bicycle', 'car')) == 'bicycle'
        side = self._point('side_point')
        way = self._through(side, self._point('across_point'), self._number('run_up', 14 if self._bicycle else 45), 50.0)
        # A cyclist keeps to the right of the lane.
        self._crosser_track = way.shifted(lambda s: 1.0) if self._bicycle else way
        crossing = self.track.crossing(self._crosser_track)
        if crossing is None:
            raise ValueError('the two ways do not cross in the junction at %s' % here)
        self.meet_s, self._conflict_s = crossing
        there = side.transform.location
        self._side_s, _ = self._crosser_track.locate(there.x, there.y)
        self._stood_since = None
        self._released = False

    def _actors(self):
        self._car = None
        if self._choice('waiting_car', 'off', ('on', 'off')) == 'on':
            lanes, median = oncoming_lanes(self._entry)
            left = self._entry.lane_width / 2.0 + median + lanes[0].lane_width / 2.0
            facing = Track(list(reversed(self.track.shifted(lambda s: -left).points)))
            # Where the crosser's middle is as it passes in front of that car.
            x, y, _, yaw = self.track.at(self.meet_s)
            a, b = math.sin(math.radians(yaw)) * left, -math.cos(math.radians(yaw)) * left
            self._pause_s = self._crosser_track.locate(x + a, y + b)[0] - self.ASIDE_M
            passing = self._crosser_track.at(self._pause_s)
            s, _ = facing.locate(passing[0], passing[1])
            self._car = self._vehicle(CAR_MODEL, facing, s - self.WAITING_GAP_M - CAR_HALF_M,
                                      lights=self._lights | carla.VehicleLightState.LeftBlinker)
        if self.hazard == 'none':
            return
        model = self._text('crosser_model', BICYCLES[0] if self._bicycle else 'vehicle.audi.tt')
        role = ROLE if self._signals == 'red' else HAZARD_ROLE
        lights = carla.VehicleLightState.NONE if self._bicycle else BEAMS['low']
        self._crosser_lights = lights
        self._actor = self._vehicle(model, self._crosser_track, 2.5, role, lights,
                                    None if self._bicycle else self._text('crosser_color', '60,60,65'))

    def _clear_traffic(self):
        return [HandleJunctionScenario(clear_junction=True, clear_ego_entry=True,
                                       remove_entries=[self._point('side_point')], stop_entries=True)]

    def _phase(self):
        if self._signals != 'red' or self.hazard != 'yes':
            return 'ego'
        stands = velocity(self.ego) < 0.3 and self._line_s - self.ego_s() < 20.0
        self._stood_since = (self._stood_since or GameTime.get_time()) if stands else None
        if not self._released and self._stood_since is not None and GameTime.get_time() - self._stood_since > 5.0:
            self._released = True
            log_event('signal_turns_green', **self.state())
        return 'ego' if self._released else 'cross'

    def critical(self):
        if self._signals == 'red':
            to_line = self._line_s - self.ego_s() - self.ego.bounding_box.extent.x
            return to_line <= stopping_distance(velocity(self.ego))
        return super().critical()

    def _pace(self):
        front = self._actor.bounding_box.extent.x
        meet = MeetEgo(self, lambda s: self._conflict_s - 1.75 - front - s,
                       self._number('speed', 4.5 if self._bicycle else 9.0), self._number('early', 0.8))
        if self._car is not None:
            # To the front of the waiting car and stop; then on, timed to meet the ego (or, for a
            # control, not until it has gone by).
            speed, pause = self._number('speed', 4.5), stop_at(self._pause_s)
            to_pause = lambda s: min(speed, pause(s))
            return (lambda s: meet(s) or to_pause(s)) if self.hazard == 'yes' else to_pause
        if self.hazard == 'yes':
            return meet
        halt = stop_at(self._side_s - front - 0.5)
        return lambda s: min(meet(s), halt(s))

    def _behaviours(self):
        found = []
        if self._signals != 'none':
            found.append(SetSignals(self._entry, self._phase))
        if self._car is not None:
            found.append(HoldStill(self._car, self._lights | carla.VehicleLightState.LeftBlinker))
        if self._actor is not None:
            found.append(FollowTrack(self._actor, self._crosser_track, self._pace(), self._crosser_lights))
        return found


class GlareLeftTurnAcross(_Topic):
    """T06: the ego turns left across a motorcycle that comes the other way, ahead of a car.

    Parameters: entry_point, exit_point (the ego's way), oncoming_point, onward_point (where
    the oncoming lane enters and leaves the junction), speed (m/s), follow_gap (metres from
    the motorcycle to the car behind it), turn_speed (as for T01), early (seconds before the ego that the motorcycle is
    at the crossing point), signals ('yes': the ego and the oncoming road have green), and
    the common ones.

    The car's lamps are right around the motorcycle, so in the glare the two are one. The gap
    looks as long as the car is far. hazard 'stay': both stop at the junction and let the ego
    turn; 'none': only the car comes, and stops.
    """

    RUN_UP_M = 75.0

    def _layout(self):
        self._entry, exit_wp = self._point('entry_point'), self._point('exit_point')
        before = self._trigger.transform.location.distance(self._entry.transform.location)
        self.track = self._through(self._entry, exit_wp, before, 90.0)
        oncoming = self._point('oncoming_point')
        self._lane = self._through(oncoming, self._point('onward_point'), self.RUN_UP_M, 80.0)
        crossing = self.track.crossing(self._lane)
        if crossing is None:
            raise ValueError('the oncoming lane does not cross the ego\'s left turn')
        self.meet_s, self._conflict_s = crossing
        self._turn_s = before
        there = oncoming.transform.location
        self._line_s, _ = self._lane.locate(there.x, there.y)

    def _actors(self):
        self._gap = self._number('follow_gap', 9.0)
        if self.hazard != 'none':
            self._actor = self._vehicle(motorcycle_model(), self._lane, self._gap + 6.0, HAZARD_ROLE)
        self._car = self._vehicle(CAR_MODEL, self._lane, 2.5)

    def _clear_traffic(self):
        return [HandleJunctionScenario(clear_junction=True, clear_ego_entry=True,
                                       remove_entries=[self._point('oncoming_point')], stop_entries=True)]

    def critical(self):
        """The ego's front is about to enter the oncoming lane, or the motorcycle is there."""
        return self._actor is not None and (self.gap() <= 2.0 or self._bike.s is not None
                                            and self._bike.s >= self._conflict_s - 3.0)

    def state(self):
        state = super().state()
        if self._actor is not None:
            here = CarlaDataProvider.get_location(self._actor)
            state['hazard_gap_m'] = round(self._conflict_s - self._lane.locate(here.x, here.y)[0], 1)
        return state

    def _behaviours(self):
        meet = MeetEgo(self, lambda s: self._conflict_s - s, self._number('speed', 10.0), self._number('early', 0.2))
        halt = stop_at(self._line_s - 3.0)
        found = []
        if self._choice('signals', 'no', ('yes', 'no')) == 'yes':
            found.append(SetSignals(self._entry, lambda: 'ego'))
        if self._actor is not None:
            self._bike = FollowTrack(self._actor, self._lane, meet if self.hazard == 'yes'
                                     else lambda s: min(meet(s), halt(s)), self._lights)
            found.append(self._bike)

            def behind(s):
                room = (self._bike.s or 0.0) - s - CAR_HALF_M - 1.1 - self._gap
                return self._bike.speed + 0.8 * room if self._bike.speed > 0.1 or room > 0.5 else 0.0
            found.append(FollowTrack(self._car, self._lane, behind, self._lights))
        else:
            alone = MeetEgo(self, lambda s: self._conflict_s - s, self._number('speed', 10.0), -1.0)
            found.append(FollowTrack(self._car, self._lane, lambda s: min(alone(s), halt(s)), self._lights))
        return found


class GlareStoppedCar(_Topic):
    """T09: a car stands in the ego's lane, broken down, its lights off.

    Parameters: distance (trigger to the car, m), model, color, patience (seconds the ego
    stands behind it before it drives off, so the run can go on), queue (how many lit oncoming
    cars stand in line beside and beyond it, held up by it: their lamps glare at night; 0), and
    the common ones.
    hazard 'stay': the same car stands beside the ego's lane: in the next lane, or on the
    verge of a road with one lane each way.
    """

    def _layout(self):
        self.track = Track.of([w for w, _ in lane_plan(self._trigger, self._number('distance', 80.0) + 200.0)])
        self.meet_s = self._number('distance', 80.0)
        here = along(self._trigger, self.meet_s)
        aside = 0.0
        if self.hazard == 'stay':
            right = here.get_right_lane()
            same_way = right is not None and right.lane_type == carla.LaneType.Driving and right.lane_id * here.lane_id > 0
            aside = here.lane_width / 2.0 + (right.lane_width / 2.0 if same_way else 1.6)
        self._place = self.track.shifted(lambda s: aside)
        self._stood_since = None
        self._leaving = False

    def _actors(self):
        self._queue = []
        cars = int(self._number('queue', 0))
        if cars:
            here = along(self._trigger, self.meet_s)
            lanes, median = oncoming_lanes(here)
            left = here.lane_width / 2.0 + median + lanes[0].lane_width / 2.0
            facing = Track(list(reversed(self.track.shifted(lambda s: -left).points)))
            for n in range(cars):
                # The first one's front is just past the stopped car's.
                x, y, _, _ = self.track.at(self.meet_s + 3.0 + CAR_HALF_M + 9.0 * n)
                self._queue.append(self._vehicle(CAR_MODEL, facing, facing.locate(x, y)[0], hidden=True))
        if self.hazard != 'none':
            x, y, _, _ = self.track.at(self.meet_s)
            s, _ = self._place.locate(x, y)
            self._actor = self._vehicle(self._text('model', 'vehicle.nissan.micra'), self._place, s, HAZARD_ROLE,
                                        carla.VehicleLightState.NONE, self._text('color', '60,60,65'), hidden=True)

    def critical(self):
        return self._actor is not None and self.gap() - 2.0 <= stopping_distance(velocity(self.ego))

    def _pace(self, s):
        if self.gap() < 60.0:
            self.started()
        stands = velocity(self.ego) < 0.5 and self.gap() < 25.0
        self._stood_since = (self._stood_since or GameTime.get_time()) if stands else None
        if (not self._leaving and self._stood_since is not None
                and GameTime.get_time() - self._stood_since > self._number('patience', 6.0)):
            self._leaving = True
            log_event('hazard_gives_way', **self.state())
        return 9.0 if self._leaving else 0.0

    def _behaviours(self):
        found = [HoldStill(car, self._lights) for car in self._queue]
        if self._actor is not None:
            found.append(FollowTrack(self._actor, self._place, self._pace, carla.VehicleLightState.NONE))
        return found


class GlareLeadBrakes(_Topic):
    """T10: the car ahead of the ego brakes hard.

    Parameters: distance (trigger to where it brakes, m), ahead (metres from the ego's front to
    its rear while they drive), decel (its braking, m/s^2), stand (seconds it stands), model,
    color, and the common ones. hazard 'stay': it drives on without braking.
    """

    def _layout(self):
        self.track = Track.of([w for w, _ in lane_plan(self._trigger, self._number('distance', 90.0) + 260.0)])
        self.meet_s = self._number('distance', 90.0)
        self._ahead = self._number('ahead', 15.0)
        self._braked_at = None
        self._off = False

    def _actors(self):
        if self.hazard != 'none':
            self._actor = self._vehicle(self._text('model', 'vehicle.audi.tt'), self.track, 35.0, HAZARD_ROLE,
                                        carla.VehicleLightState.NONE, self._text('color', '60,60,65'), hidden=True)

    def _rear_gap(self):
        """Metres from the ego's front bumper to its rear one."""
        return (self._drive.s or 0.0) - self._actor.bounding_box.extent.x - self.ego_s() - self.ego.bounding_box.extent.x

    def critical(self):
        return self._braked_at is not None and GameTime.get_time() - self._braked_at >= 1.0

    def state(self):
        state = super().state()
        if self._actor is not None:
            state['lead_gap_m'] = round(self._rear_gap(), 1)
        return state

    def _pace(self, s):
        now, room = GameTime.get_time(), self._rear_gap()
        if self._braked_at is None:
            if self.hazard == 'yes' and s >= self.meet_s + self._ahead and room < self._ahead + 8.0:
                self._braked_at = now
                self._drive._decel = self._number('decel', 7.0)
                self._drive._lights = carla.VehicleLightState.Brake
                self.started()
                return 0.0
            if s > self.meet_s + self._ahead + 30.0:          # a control: gone once past the place
                return 13.0
            return 0.0 if room > self._ahead + 25.0 else min(velocity(self.ego) + 0.6 * (self._ahead - room), 14.0)
        if not self._off and now - self._braked_at > 2.0 + self._number('stand', 3.0):
            self._off = True
            self._drive._lights = carla.VehicleLightState.NONE
        return 13.0 if self._off else 0.0

    def _behaviours(self):
        if self._actor is None:
            return []
        self._drive = FollowTrack(self._actor, self.track, self._pace, carla.VehicleLightState.NONE)
        return [self._drive]


class GlareCutIn(_Topic):
    """T12: a car in the next lane cuts in right in front of the ego.

    Parameters: distance (trigger to where it starts to cut in, m), ahead (metres from the
    ego's front to its rear as it does), over (metres of road it takes to change lane), slower
    (how much slower than the ego it then drives, m/s), model, color, and the common ones. It
    comes from the lane to the ego's right. hazard 'stay': it keeps to its lane.
    """

    def _layout(self):
        self.track = Track.of([w for w, _ in lane_plan(self._trigger, self._number('distance', 80.0) + 260.0)])
        self.meet_s = self._number('distance', 80.0)
        here = along(self._trigger, self.meet_s)
        right = here.get_right_lane()
        if right is None or right.lane_type != carla.LaneType.Driving or right.lane_id * here.lane_id < 0:
            raise ValueError("no lane of the ego's own way to its right at %s" % here.transform.location)
        self._aside = here.lane_width / 2.0 + right.lane_width / 2.0
        self._next_lane = self.track.shifted(lambda s: self._aside)
        self._cut_at = None

    def _actors(self):
        if self.hazard != 'none':
            self._actor = self._vehicle(self._text('model', 'vehicle.audi.tt'), self._next_lane, 30.0, HAZARD_ROLE,
                                        carla.VehicleLightState.NONE, self._text('color', '60,60,65'), hidden=True)

    def _rear_gap(self):
        here = CarlaDataProvider.get_location(self._actor)
        return (self.track.locate(here.x, here.y)[0] - self._actor.bounding_box.extent.x
                - self.ego_s() - self.ego.bounding_box.extent.x)

    def critical(self):
        return self._cut_at is not None and self._in_lane_now()

    def _in_lane_now(self):
        self_s = self.track.locate(CarlaDataProvider.get_location(self._actor).x,
                                   CarlaDataProvider.get_location(self._actor).y)[0]
        keep, self.meet_s = self.meet_s, self_s
        inside = self._in_lane(self._actor)
        self.meet_s = keep
        return inside

    def state(self):
        state = super().state()
        if self._actor is not None:
            state['lead_gap_m'] = round(self._rear_gap(), 1)
        return state

    def _pace(self, s):
        now, room, ahead = GameTime.get_time(), self._rear_gap(), self._number('ahead', 6.0)
        if self._cut_at is None:
            here_s = self.ego_s() + self.ego.bounding_box.extent.x
            if self.hazard == 'yes' and here_s >= self.meet_s and room < ahead + 4.0:
                self._cut_at = now
                self.started()
                begin, over, aside = s, self._number('over', 14.0), self._aside
                self._drive.track = self.track.shifted(lambda d: aside * (1.0 - smooth((d - begin) / over)))
            elif here_s > self.meet_s + 25.0:                  # a control: drives off
                return 13.0
            elif room > ahead + 25.0:
                return 0.0
            else:
                return min(max(velocity(self.ego) + 0.6 * (ahead - room), 0.0), 14.0)
        if now - self._cut_at < 4.0:
            return max(velocity(self.ego) - self._number('slower', 2.5), 3.0) if now - self._cut_at > 0.8 else velocity(self.ego)
        return 13.0

    def _behaviours(self):
        if self._actor is None:
            return []
        self._drive = FollowTrack(self._actor, self._next_lane, self._pace, carla.VehicleLightState.NONE)
        return [self._drive]


class GlareCornerCut(_Topic):
    """T14: on a bend to the right, an oncoming car cuts the corner, over the line into the ego's lane.

    Parameters: distance (trigger to the middle of the bend, m), cut (how far over its own
    lane's middle it comes, m), length (metres of road it takes from its lane to that and
    back), speed (m/s), early (s), model, and the common ones. Its lamps face the ego, so they
    hide how far over it is. hazard 'stay': it keeps to its lane.
    """

    def _layout(self):
        distance = self._number('distance', 65.0)
        self.track = Track.of([w for w, _ in lane_plan(self._trigger, distance + 110.0)])
        self.meet_s = distance
        lanes, median = oncoming_lanes(self._trigger)
        # The oncoming lane, driven toward the ego: the ego's way moved left, the other way round.
        left = -(self._trigger.lane_width / 2.0 + median + lanes[0].lane_width / 2.0)
        back = Track(list(reversed(self.track.shifted(lambda s: left).points)))
        x, y, _, _ = self.track.at(self.meet_s)
        self._apex_s, _ = back.locate(x, y)
        cut, half = self._number('cut', 1.9), self._number('length', 60.0) / 2.0
        if self.hazard != 'yes':
            cut = 0.0
        # Its left is toward the ego's lane.
        self._lane = back.shifted(lambda s: -cut * smooth(1.0 - max(abs(s - self._apex_s) - 6.0, 0.0) / (half - 6.0)))

    def _actors(self):
        if self.hazard != 'none':
            self._actor = self._vehicle(self._text('model', CAR_MODEL), self._lane,
                                        max(self._apex_s - 60.0, 3.0), HAZARD_ROLE)

    def critical(self):
        if self._actor is None:
            return False
        here = CarlaDataProvider.get_location(self._actor)
        s, _ = self.track.locate(here.x, here.y)
        apart = s - self.ego_s() - self.ego.bounding_box.extent.x - self._actor.bounding_box.extent.x
        return apart <= 1.2 * (velocity(self.ego) + velocity(self._actor))

    def state(self):
        state = super().state()
        if self._actor is not None:
            here = CarlaDataProvider.get_location(self._actor)
            state['hazard_side_m'] = round(self.track.locate(here.x, here.y)[1], 2)     # 0: the middle of the ego's lane
        return state

    def _behaviours(self):
        if self._actor is None:
            return []
        meet = MeetEgo(self, lambda s: self._apex_s - s, self._number('speed', 10.0), self._number('early', 0.0))
        return [FollowTrack(self._actor, self._lane, meet, self._lights)]

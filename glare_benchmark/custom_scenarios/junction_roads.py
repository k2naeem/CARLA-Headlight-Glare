"""What the route makers need to know about junctions on a CARLA map (make_side_road_routes.py,
make_topic_routes.py). Works on the map alone; no CARLA server."""
import math

LEFT_TURN_DEG = (-120.0, -60.0)    # yaw change of a left turn (CARLA's yaw grows clockwise)
RIGHT_TURN_DEG = (60.0, 120.0)
# OpenDRIVE signal types: traffic light, give way, stop.
LIGHT = '1000001'
SIGNALS = (LIGHT, '205', '206')


def turn_of(a, b):
    return (b - a + 180.0) % 360.0 - 180.0


def leave_junction(wp, forward, step=1.0):
    """The first waypoint out of wp's junction, going forward or back; None if it forks."""
    for _ in range(60):
        if not wp.is_junction:
            return wp
        found = wp.next(step) if forward else wp.previous(step)
        if len(found) != 1:
            return None
        wp = found[0]
    return None


def clear_road(wp, length, forward, step=2.0):
    """The waypoint `length` m along wp's lane if no junction or fork comes first; else None."""
    travelled = 0.0
    while travelled < length:
        found = wp.next(step) if forward else wp.previous(step)
        if len(found) != 1 or found[0].is_junction:
            return None
        wp = found[0]
        travelled += step
    return wp


def has_signal(wp, length, types=SIGNALS):
    """True if one of these signals applies to wp's lane within `length` m ahead."""
    return any(lm.type in types for lm in wp.get_landmarks(length))


def is_edge_lane(carla, wp, left):
    """True if wp is the leftmost (or rightmost) driving lane of its way."""
    beside = wp.get_left_lane() if left else wp.get_right_lane()
    return beside is None or beside.lane_type != carla.LaneType.Driving or beside.lane_id * wp.lane_id < 0


class Crosswalks:
    """The town's crosswalk corners, sorted into 50 m squares so looking near a road is quick."""

    CELL_M = 50.0

    def __init__(self, town_map):
        self._cells, self.corners = {}, 0
        for p in town_map.get_crosswalks():
            self.corners += 1
            self._cells.setdefault(self._cell(p.x, p.y), []).append((p.x, p.y))

    def _cell(self, x, y):
        return int(math.floor(x / self.CELL_M)), int(math.floor(y / self.CELL_M))

    def at_mouth(self, exit_wp):
        """How far along exit_wp's lane the crosswalk at its mouth is centred, or None."""
        t = exit_wp.transform
        f, r = t.get_forward_vector(), t.get_right_vector()
        cx, cy = self._cell(t.location.x, t.location.y)
        near = []
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for x, y in self._cells.get((cx + i, cy + j), ()):
                    dx, dy = x - t.location.x, y - t.location.y
                    s, side = dx * f.x + dy * f.y, dx * r.x + dy * r.y
                    if -6.0 <= s <= 12.0 and abs(side) <= 12.0:
                        near.append(s)
        return sum(near) / len(near) if len(near) >= 2 else None

"""Paths on the road as plain geometry, for the scenarios (glare_popout.py, glare_topics.py)
and their route maker (make_topic_routes.py). Nothing here imports CARLA.

CARLA's axes: x forward, y right, yaw clockwise in degrees, so the vector to the right
of heading (fx, fy) is (-fy, fx).
"""
import math


def turn_between(a, b):
    """Degrees from yaw a to yaw b, -180 to 180; positive is a turn to the right."""
    return (b - a + 180.0) % 360.0 - 180.0


def smooth(t):
    """0 to 1 with a gentle start and end, for t from 0 to 1."""
    t = min(max(t, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


class Track:
    """A line of points to drive or walk along. Positions on it are (s, side): metres
    along it from its start, and metres to the right of it."""

    def __init__(self, points):
        self.points = []
        for p in points:
            p = (float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0)
            if not self.points or math.hypot(p[0] - self.points[-1][0], p[1] - self.points[-1][1]) > 0.05:
                self.points.append(p)
        if len(self.points) < 2:
            raise ValueError('a track needs two points')
        self._s = [0.0]
        for a, b in zip(self.points, self.points[1:]):
            self._s.append(self._s[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        self.length = self._s[-1]

    @classmethod
    def of(cls, waypoints):
        return cls([(w.transform.location.x, w.transform.location.y, w.transform.location.z) for w in waypoints])

    def at(self, s):
        """(x, y, z, yaw) at s; before the start and past the end it runs straight on."""
        i = 0
        while i < len(self._s) - 2 and self._s[i + 1] < s:
            i += 1
        a, b = self.points[i], self.points[i + 1]
        t = (s - self._s[i]) / (self._s[i + 1] - self._s[i])
        z = a[2] + (b[2] - a[2]) * min(max(t, 0.0), 1.0)
        return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, z,
                math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])))

    def locate(self, x, y, near=None, window=30.0):
        """(s, side) of the point of the track closest to (x, y). With `near`, only the
        part within `window` metres of that s is searched."""
        best = None
        last = len(self.points) - 2
        for i, (a, b) in enumerate(zip(self.points, self.points[1:])):
            if near is not None and not (self._s[i + 1] >= near - window and self._s[i] <= near + window):
                continue
            dx, dy = b[0] - a[0], b[1] - a[1]
            length = self._s[i + 1] - self._s[i]
            t = ((x - a[0]) * dx + (y - a[1]) * dy) / (length * length)
            t = max(t, 0.0) if i > 0 else t            # the ends run straight on
            t = min(t, 1.0) if i < last else t
            px, py = a[0] + dx * t, a[1] + dy * t
            away = math.hypot(x - px, y - py)
            if best is None or away < best[0] - 1e-9:
                best = (away, self._s[i] + t * length, ((y - py) * dx - (x - px) * dy) / length)
        if best is None:
            return self.locate(x, y)
        return best[1], best[2]

    def crossing(self, other):
        """(s on this track, s on the other) where they first cross, or None."""
        for i, (a, b) in enumerate(zip(self.points, self.points[1:])):
            rx, ry = b[0] - a[0], b[1] - a[1]
            for j, (c, d) in enumerate(zip(other.points, other.points[1:])):
                qx, qy = d[0] - c[0], d[1] - c[1]
                cross = rx * qy - ry * qx
                if abs(cross) < 1e-9:
                    continue
                t = ((c[0] - a[0]) * qy - (c[1] - a[1]) * qx) / cross
                u = ((c[0] - a[0]) * ry - (c[1] - a[1]) * rx) / cross
                if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
                    return (self._s[i] + t * (self._s[i + 1] - self._s[i]),
                            other._s[j] + u * (other._s[j + 1] - other._s[j]))
        return None

    def shifted(self, right_at, step=1.0):
        """The track moved `right_at(s)` metres to its right (left if negative)."""
        points = []
        for k in range(int(self.length / step) + 1):
            s = k * step
            x, y, z, yaw = self.at(s)
            right = right_at(s)
            points.append((x - math.sin(math.radians(yaw)) * right, y + math.cos(math.radians(yaw)) * right, z))
        return Track(points)


def along(wp, dist):
    """The waypoint `dist` metres further along wp's lane (behind it if negative)."""
    if abs(dist) < 0.01:
        return wp
    found = wp.next(dist) if dist > 0 else wp.previous(-dist)
    if not found:
        raise ValueError('lane ends within %.0f m of %s' % (abs(dist), wp.transform.location))
    return found[0]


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

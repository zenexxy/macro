"""Our own thunder spear, from the coloured number left of the crosshair: how much closer we have to come until it pops.
The number is there once the spear sticks somewhere while we are too far away, gets smaller while we grapple in, and
disappears when the spear pops. As long as a spear sticks there, no skill goes off and M1 does not throw another one
(runs of 2026-12-21 23:51 and 2026-12-22 00:09). About 10 s after it landed the game removes it."""
from .numbers import FASTEST, SURELY, Crosshair

LAG = .02        # a picture is that old when it has been read
KEYS = .10       # from the decision until the backflip lifts us: S twice
SPEED = 280.0    # how fast a spear flies: number on the screen 3.4 s after the click from 753 away, 4.7 s from 1049


def flight(distance, extra=.9):
    """Seconds from the click until the spear has arrived."""
    return extra + min(1300.0, distance or 300.0) / SPEED


class Spear:
    def __init__(self, near=30, wait=.25):
        self.near = near
        self.wait = wait         # hanging around under `near` without getting closer: backflip after that long all the same
        self.both = Crosshair()
        self.clear()

    def clear(self):
        self.both.clear()
        self.lands = -99.0       # when the last one we threw has arrived
        self.away = False        # one is on its way or sticks somewhere
        self._new()

    def _new(self):
        self.known = None        # last number we are certain of: (time, number)
        self.speed = 0.0         # how fast it changes
        self.steady = 0          # certain numbers in a row that fit together
        self.close_at = None     # since when we are under `near`
        self.asked = False       # we already did a backflip because of this number and the spear is still there
        self.path = []           # the certain readings so far

    def fire(self, now, distance=None):
        self.lands, self.away = now + flight(distance), False
        self.forget()

    def look(self, frame, now, falling=0.0):
        """Read the next picture. falling = how fast our height changes, a first guess for the number, too. Returns the
        followed numbers (Crosshair)."""
        both, s = self.both, self.both.spear
        there = both.seen
        both.look(frame, now)
        if both.seen < there:       # that number is history
            self._new()
        if s.at == now and s.good >= 2:
            self.path.append(s.n)
            if not self._real():
                return both
            if self.known is not None:
                passed = now - self.known[0]
                self.steady = self.steady + 1 if abs(s.n - self.known[1]) < 20 + FASTEST * passed else 0
                self.speed += min(.4, 20 * passed) * (max(-500.0, min(400.0, (s.n - self.known[1]) / max(.001, passed))) - self.speed)
            else:
                self.speed = falling
            self.known = now, s.n
        return both

    def _real(self):
        """A real number starts bigger and gets smaller while we come closer. The fire of the spear that just left can
        look like a tiny one that stands still ("3 3 3 3", 10 of 17 missions on 2026-12-23): then the backflip came far
        too early, we thought we were 170 above the ground instead of 1200, and the next skills did nothing."""
        return max(self.path) >= self.near + 10 or self.path[0] - self.path[-1] >= 10

    @property
    def n(self):
        return self.known[1] if self.known else None

    def there(self, now):
        """The number is on the screen: the spear sticks somewhere and has not popped yet. (Fire at the crosshair has the
        same colours, but never makes a number we are certain of.)"""
        return self.known is not None and now - self.known[0] < .5 and self.both.seen >= SURELY and \
            (self.both.gone_since is None or now - self.both.gone_since < .1)

    def left(self, now, distance=None):
        """The counter says that it has just left. From here on we know better when it lands."""
        self.away = True
        self.lands = now + flight(distance, 0)

    def done(self, now):
        """We did the backflip for this one. It pops while the keys go down, so its number may still have been there in the
        last picture. Stays it there, wait until it is really gone next time."""
        self.away = False
        if self.there(now):
            self.asked, self.steady, self.speed, self.close_at = True, 0, 300.0, None    # we go up now
        else:
            self.forget()

    def forget(self):
        """Whatever number was there belongs to the past."""
        self.both.new_spear()
        self._new()

    def flying(self, now):
        """It left and has not arrived yet: no number to go by, and nothing else goes off meanwhile."""
        return self.away and self.both.seen < SURELY and now < self.lands + .4

    def gone(self, now):
        """The number was there and is not any more."""
        return self.both.seen >= SURELY and self.both.missing >= 3 and now - self.both.gone_since > .08

    def popped(self, now):
        """The number went down and then disappeared. (From far away it disappears because the spear is too old or we
        are too far up, which is no reason for a backflip.)"""
        if not self.gone(now) or self.known is None:
            return False
        t, n = self.known
        return n + min(0.0, self.speed) * min(.4, now - t) < 2 * self.near or self.both.spear.below(4 * self.near) > .6

    def soon(self, seconds):
        """The number in that many seconds, from the last ones and how fast they changed. None = not known."""
        return None if self.known is None else self.known[1] + self.speed * seconds

    def over(self, now):
        """Why it is time for the backflip, or None. The player wants it the moment the number is under `near`. Until
        2026-12-23 it waited there for the number to disappear, and the backflip came 0.2 to 0.3 s late."""
        if self.known is not None and self.steady >= 2 and now - self.known[0] < .25:
            passed = now - self.known[0] + LAG      # also when the last pictures could not be read
            if self.soon(passed) < self.near:
                if self.speed < 50:                 # going up, it is not the time yet
                    self.close_at = self.close_at or now
                    # it pops at 0, and we go on falling until the keys are down. Too early once: a bit later this time
                    if self.soon(passed + KEYS) < (-20 if self.asked else 0) or now - self.close_at > self.wait:
                        return "the spear is %.0f away" % max(0, self.soon(passed))
            else:
                self.close_at = None
        if self.popped(now):
            return "the spear popped, its number is gone (last %.0f)" % self.n
        return None

    def time_left(self):
        """Seconds until the number is under `near`, or None when it does not come closer."""
        return None if self.known is None or self.speed > -40 else max(0.0, (self.known[1] - self.near) / -self.speed)

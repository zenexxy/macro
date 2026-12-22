"""How high we are and how fast we fall. The number under the crosshair is hard to read half of the time, but between two
backflips we simply fly like a thrown stone. So calculate that flight and let every clear number correct it."""

GRAVITY = 200.0   # Roblox falls with 196 per second per second
FLIP_UP = 330.0   # speed right after a backflip, measured on the player's flights
FASTEST = 420.0
HOOKS = 200.0     # extra pull while we grapple down
HOOK_REACH = 400  # from higher up the hooks don't get hold of anything


class Height:
    def __init__(self):
        self.clear()

    def clear(self):
        self.h = self.t = None
        self.v = 0.0             # + = going up
        self.read_at = -99.0     # last number that fitted, and what it said
        self.read = 9999.0
        self._odd = []           # numbers that did not fit: (time, height)
        self._seen = []          # the last ones that did, since the last backflip
        self._float_until = -99.0
        self.down_at = None      # since then we should be on the ground
        self.pulled = False      # grappling down right now

    def flip(self):
        self.v = FLIP_UP
        self.pulled = False
        self._seen = []

    def float(self, now, seconds):
        """Skill 5 keeps us where we are for a while."""
        self.v, self._float_until = 0.0, now + seconds

    def at(self, seconds):
        """Height in that many seconds, or None when we don't know anything."""
        return None if self.h is None else self.h + self.v * seconds - self._down() / 2 * seconds ** 2

    def _down(self):
        return GRAVITY + (HOOKS if self.pulled and self.h < HOOK_REACH else 0)

    def sure(self, now):
        """A clear number has just confirmed it."""
        return now - self.read_at < .3

    def step(self, now, height):
        """height = what a number we are certain of says now, None = nothing readable."""
        dt = .1 if self.t is None else max(0.0, min(.5, now - self.t))
        self.t = now
        if self.h is not None and now >= self._float_until:
            self.h = max(0.0, self.h + self.v * dt - self._down() / 2 * dt * dt)
            self.v = max(-FASTEST, self.v - self._down() * dt)
        self.down_at = None if self.h is None or self.h > 0 else self.down_at or now
        if height is None or height > 1299:
            return
        if self.h is not None and now - self.read_at < 1.2 and abs(height - self.h) > 60 + .15 * self.h:
            # far off from how we should fly: believed as soon as the next ones say the same
            self._odd = [(t, h) for t, h in self._odd if now - t < .5 and abs(height - h) < 40 + FASTEST * (now - t)] + [(now, height)]
            if len(self._odd) < 3:
                return
            self._seen = self._odd
        self._odd = []
        self._seen = [(t, h) for t, h in self._seen if now - t < .4] + [(now, height)]
        self.h, self.read, self.read_at = height, height, now
        t0, h0 = self._seen[0]
        if now - t0 > .08:  # how fast we really went since then, brought up to date with the pull since the middle of it
            measured = (height - h0) / (now - t0) - self._down() * (now - t0) / 2
            self._set_speed(self.v + min(1.0, 2 * (now - t0)) * (measured - self.v))

    def _set_speed(self, v):
        self.v = max(-FASTEST, min(FASTEST, v))

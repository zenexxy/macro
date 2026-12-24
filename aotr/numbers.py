"""The two numbers at the crosshair, followed from picture to picture.

One picture alone is often misread: the digits lie on bright titans, and 107 looks nearly like 307. So nothing is decided
from one picture. Every number from 0 to 1299 has a chance, each picture makes the ones that look like it more likely, and
between two pictures a number can only change as fast as we fly. Wrong readings jump around and cancel out."""
import math

import numpy as np

from . import vision

FASTEST = 520.0   # how much a number can change in a second
TRUST = 28.0      # how strongly a picture counts
SMALL = 50.0      # the same on a small window: the soft numbers look more alike, so a small difference says more
SURELY = 4        # pictures in a row with the coloured number until we believe that it is there
BEHIND = 173.0    # a spear pops this far away from us: the white number is that much bigger than the coloured one


class Number:
    """Chances of all numbers. n = the likeliest one, sure = 0..1 how certain it is (that one or right next to it)."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.chance = np.full(1300, 1 / 1300.0)
        self.at = None          # last picture with a number
        self.n, self.sure, self.good = None, 0.0, 0

    def fly(self, now):
        """Time went by: everything the number could have become since."""
        if self.at is None:
            return
        r = int(FASTEST * max(0.0, min(1.0, now - self.at))) + 2
        c = np.cumsum(np.concatenate([np.zeros(r + 1), self.chance, np.zeros(r)]))
        self.chance = (c[2 * r + 1:] - c[:-2 * r - 1]) / (2 * r + 1) + 2e-6

    def see(self, fits, now):
        """fits = for each number how well the picture fits it."""
        self.fly(now)
        self.at = now
        trust = SMALL if vision.small_window() else TRUST
        p = self.chance * np.exp(trust * (fits - fits.max()))
        self.chance = p / p.sum()
        i = int(self.chance.argmax())
        self.n, self.sure = float(i), float(self.chance[max(0, i - 12):i + 13].sum())
        self.good = self.good + 1 if self.sure > .9 else 0

    def below(self, limit):
        """How likely it is that the number is under the limit."""
        return float(self.chance[:int(limit)].sum()) if self.at is not None else 0.0


class Crosshair:
    """Follows both numbers. spear = coloured, left: how much closer we have to come until our spear pops.
    ground = white, right: how far away whatever is under the crosshair is."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.ground = Number()
        self.far_at = -99.0             # the white one said N/A: nothing within 1300
        self.new_spear()

    def new_spear(self):
        self.spear = Number()
        self.seen = 0                   # pictures in a row with the coloured number
        self.first = None               # since when it has been there
        self.gone_since = None          # it was there and is not any more, since then
        self.missing = 0

    def look(self, frame, now):
        left, right, far = vision.crosshair_fits(frame)
        if far:
            self.far_at = now
        if right is not None:
            self.ground.see(right, now)
        if left is not None:
            if self.gone_since is not None and now - self.gone_since > .6:
                self.new_spear()
            self.gone_since, self.missing = None, 0
            self.first = self.first or now
            self.seen += 1
            if right is not None:       # both numbers belong together
                left = left + .06 * self._together(right)
            self.spear.see(left, now)
        elif self.first is not None:
            self.missing += 1
            self.gone_since = self.gone_since or now
            if self.seen < SURELY and self.missing >= 2:   # it was never really there
                self.new_spear()
        return self

    @staticmethod
    def _together(right):
        """For each spear number the best fit of a white number about BEHIND bigger (what is under the crosshair may be a
        titan's head or the ground next to it)."""
        r, wide = np.concatenate([right, np.zeros(260)]), 40
        lo = int(BEHIND) - wide
        return np.lib.stride_tricks.sliding_window_view(r, 2 * wide + 1)[lo:lo + 1300].max(1)

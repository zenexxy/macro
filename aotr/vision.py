"""Everything the macro learns from a screenshot: bar levels, skill cooldowns, titans, screen text."""
import math
import re
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .capture import HIGH, SCREEN
from .config import crop, region_px


# --- bars -----------------------------------------------------------------
def bar_fill(frame, region, spec):
    """Share (0..1) of the bar's columns whose centre pixel has the 'filled' colour."""
    roi = crop(frame, region)
    if roi.size == 0:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    row = hsv[hsv.shape[0] // 2]
    h, s, v = row[:, 0], row[:, 1], row[:, 2]
    hue_ok = np.zeros(len(row), bool)
    for lo, hi in spec["hue"]:
        hue_ok |= (h >= lo) & (h <= hi)
    filled = hue_ok & (s >= spec["min_s"]) & (v >= spec["min_v"])
    # ignore the decorated end caps (5 % each side)
    n = len(filled); a, b = int(n * 0.05), int(n * 0.95)
    return float(filled[a:b].mean()) if b > a else None


def shift_fill(frame):
    """How full the titan shift bar is: 0..1, or None when something covers it. Measured from the left end up to the very
    point of the right end: the last 5 % are inside that point."""
    H, W = frame.shape[:2]
    bar = frame[int(.8535 * H):int(.8625 * H) + 1, round(.332 * W):round(.667 * W)].astype(np.int16)
    purple = np.median(bar[..., 0] - bar[..., 1], axis=0) >= 35   # blue against green: empty is grey, about 0
    # the edge that fits best: purple left of it, grey right of it
    edge = int(np.argmax(np.concatenate([[0], np.cumsum(np.where(purple, 1, -1))])))
    fits = (purple[:edge].sum() + (~purple[edge:]).sum()) / len(purple)
    return min(1.0, edge / len(purple) / .99) if fits > .9 else None


def boost_ready(frame):
    """The gas bar is purple when the boost (double Space) and the backflip can be used, grey while they recharge
    (2.2 s after a boost, 1.2 s after a backflip)."""
    H, W = frame.shape[:2]
    bar = frame[int(.8855 * H):int(.9028 * H), int(.2813 * W):int(.3555 * W)].astype(np.int16)
    return float(np.median(bar[..., 0] - bar[..., 1])) >= 5


def fog_light(frame, up, fov=95):
    """How bright it is 10 degrees below the horizon while we look `up` degrees up: far below us there is only bright fog,
    close to the ground the dark ground itself (boost pictures: high up 182 to 226, low over the ground 153 to 169)."""
    H, W = frame.shape[:2]
    y = int(H / 2 * (1 + math.tan(math.radians(up + 10)) / math.tan(math.radians(fov / 2))))
    if up < 0 or y > .95 * H:
        return None
    rows = frame[y - H // 36:y + H // 36:3]
    return max(float(np.median(rows[:, int(a * W):int(b * W):3].mean(axis=2))) for a, b in ((.05, .25), (.75, .92)))


def gas_left(frame):
    """How much gas is left, 0..1. The used part of the bar is dark, the rest purple or grey. Checked on 19 pictures with
    the number below the bar read by eye (0 % gave 0, 1 % gave .06, 65 % gave .68, 100 % gave .97)."""
    H, W = frame.shape[:2]
    bar = frame[int(.8855 * H):int(.9028 * H), int(.2735 * W):int(.3835 * W)]
    return float((np.median(bar.max(axis=2), axis=0) > 100).mean())


def color_share(frame, region, spec):
    """Share (0..1) of all pixels in the region with the given colour (e.g. the green HQ bar)."""
    roi = crop(frame, region)
    if roi.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hue_ok = np.zeros(h.shape, bool)
    for lo, hi in spec["hue"]:
        hue_ok |= (h >= lo) & (h <= hi)
    return float((hue_ok & (s >= spec["min_s"]) & (v >= spec["min_v"])).mean())


def ammo_fraction(frame, cfg):
    """Spears left (0..1) from the white spear icons right of the skills (8/8 -> ~1, 1/8 -> ~0.15)."""
    roi = crop(frame, cfg["regions"]["ammo_icons"])
    if roi.size == 0:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    share = float(((hsv[..., 2] >= 200) & (hsv[..., 1] <= 40)).mean())
    return min(1.0, share / cfg["combat"].get("ammo_full_share", 0.145))


def spears_left(frame, cfg):
    """How many spears are left, 8 = eight or more: there are always 8 icons, however many we can carry.
    Counts the white icons where they stand on the black bar. (The share of white is no measure for it: on a screen where
    they are drawn a bit softer, 4 spears looked like 3, and skill 5 was left out. 2026-12-23, 43 of 59 times.)"""
    x, y, w, h = cfg["regions"]["ammo_icons"]
    band = crop(frame, [x - .003, y + .56 * h, w + .003, .24 * h])
    if band.size == 0:
        return 8
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    white = ((hsv[..., 2] >= 140) & (hsv[..., 1] <= 50)).mean(axis=0) >= .5
    edges = np.flatnonzero(np.diff(np.concatenate([[0], white.astype(np.int8), [0]])))
    wide = (edges[1::2] - edges[::2]) / (frame.shape[1] / 2560)
    return min(8, int(((wide >= 5) & (wide <= 24)).sum()))


# --- skills ---------------------------------------------------------------
def skill_ready(frame, cfg, slot):
    """True when skill slot (1-5) is off cooldown. On cooldown the whole slot goes black (background 4-5
    instead of 17-21) and shows '57s'; an empty slot has the light background but no icon."""
    r = cfg["regions"]
    x, y, w, h = r["skill_first"]
    roi = crop(frame, [x + (slot - 1) * r["skill_step_x"], y, w, h])
    if roi.size == 0:
        return False
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    inner = gray[int(gray.shape[0] * 0.15):int(gray.shape[0] * 0.75), int(gray.shape[1] * 0.15):int(gray.shape[1] * 0.85)]
    # darkest tenth = the background. (Not the third: the big icon of a meteor skill still covers that much when dimmed)
    back, icon = np.percentile(inner, (10, 97))
    return back >= cfg["combat"].get("skill_ready_min_background", 11) and icon >= 100


# --- the distance number under the crosshair ------------------------------
_NUMBERS = {}


def small_window():
    """Under 1400 lines (1920x1080, laptops, 2560x1440 with the taskbar) the game draws the numbers at the crosshair with
    fewer pixels, and the picture was made bigger. So they are compared with digits made for exactly that size."""
    return SCREEN[0] < .97 * HIGH


def font_pixels(high):
    """How big the game draws the numbers on a window this high: whole pixels, rounded down. Measured on real pictures: 15
    at 1600 lines, 14 at 1440, 13 at 1369 (2026-12-24). So 10 at 1080, 8 at 900, 7 at 768."""
    return max(6, int(14 * high / HIGH + .05))


def _font():
    if "font" not in _NUMBERS:
        import os
        with np.load(os.path.join(os.path.dirname(__file__), "crosshair_font.npz")) as z:
            _NUMBERS["font"] = z["shapes"].astype(np.float32) / 255, [float(s) for s in z["step"]], int(z["left"]), int(z["base"]), int(z["em"])
    return _NUMBERS["font"]


def _drawn(pixels, high, h=24, w=48, fine=4, rim=6):
    """Every number from 0 to 1299 (and N/A first) as the game draws it `pixels` big on a window `high` lines high, as it
    looks in a picture 1440 lines high: (1301, h, w). Without hinting, the digits at parts of pixels, like the game. They
    go through the same filter as the picture, which takes a little out of the middle of an 8."""
    shapes, step, left, base, em = _font()
    up = HIGH / high
    s = pixels * up * fine / em
    small, dx, dy = [], int(left * s) + 1, int(base * s) + 1
    for shape in shapes:            # each character once, its origin at (dx, dy)
        size = int(shape.shape[1] * s) + 3, int(shape.shape[0] * s) + 3
        soft = cv2.GaussianBlur(shape, (0, 0), .5 / s) if s < 1 else shape
        small.append(cv2.warpAffine(soft, np.float32([[s, 0, dx - left * s], [0, s, dy - base * s]]), size, flags=cv2.INTER_LINEAR))
    out, y = np.empty((1301, h, w), np.float32), round((h / 2 + rim + .35 * pixels * up) * fine)
    tall, wide = h + 2 * rim, w + 2 * rim
    for n in range(1301):
        chars = (10, 11, 12) if n == 0 else [int(c) for c in str(n - 1)]
        x, big = wide * fine / 2 - sum(step[c] for c in chars) * s / 2, np.zeros((tall * fine, wide * fine), np.float32)
        for c in chars:
            part, x0, y0 = small[c], round(x) - dx, y - dy
            a, b = max(0, x0), max(0, y0)
            here = big[b:y0 + part.shape[0], a:x0 + part.shape[1]]
            np.maximum(here, part[b - y0:b - y0 + here.shape[0], a - x0:a - x0 + here.shape[1]], out=here)
            x += step[c] * s
        number = cv2.resize(cv2.GaussianBlur(big, (0, 0), .5 * up * fine), (wide, tall), interpolation=cv2.INTER_AREA)
        out[n] = cv2.morphologyEx(number, cv2.MORPH_TOPHAT, np.ones((5, 5), np.uint8))[rim:-rim, rim:-rim]
    return out


def _numbers(pixels=None):
    """Every number from 0 to 1299 (and N/A) drawn in the game's font, ready to compare: (bank, height, width). On a small
    window as big as the game draws them there (pixels, without it what NUMBER_SIZE found out)."""
    key = (pixels or NUMBER_SIZE.pixels, SCREEN[0]) if small_window() else None
    found = _NUMBERS.get(key)
    if found is None:
        import os
        t = _drawn(*key) if key else np.load(os.path.join(os.path.dirname(__file__), "crosshair_numbers.npz"))["templates"]
        m = t.reshape(len(t), -1).astype(np.float32)
        m -= m.mean(1, keepdims=True)
        found = _NUMBERS[key] = m / np.linalg.norm(m, axis=1, keepdims=True), t.shape[1:]
    return found[0], *found[1]


class NumberSize:
    """How big the game draws the numbers at the crosshair and where, compared to how they are saved (size 1, `aside`
    pixels beside the crosshair and `below` it). Both differ from screen to screen, so it finds out by itself.

    The place: measured on 2026-12-22 (beside / below, in a picture 1440 lines high) 18 / 30 in the morning at 2560x1440,
    19 / 32 in the evening at 2538x1428 and at 2538x1383, 16 / 31 to 32 at 2560x1600. Two pixels are enough to lose the
    first digit: 682 was read as 182, so the macro thought that it was about to land and did one backflip after the other
    (23:17). So over several pictures it adds up how well any number fits at each place around the expected one. What lies
    behind the numbers changes, only they stay: 8 pictures were always enough (tried on 80 real ones of those 4 windows).

    The size: until it is sure it also tries other sizes, a few with every picture. A number read at a wrong size fits .59
    at the most (121 pictures, 27 wrong sizes), at the right one mostly .6 to .9.

    Small windows (under 1400 lines) go another way: the size is a whole number of pixels (font_pixels), and one pixel more
    or less already costs a third of the readings. So it compares digits of three sizes over several pictures. The game puts
    the numbers 18 real pixels aside on every screen (17 to 18 on three of them), so further out in the bigger picture."""
    TRY = [.6 * 1.05 ** i for i in range(34)]    # .6 to 3
    REACH, SURE, VOTES, CLEAR = 56, .62, 4, .6
    ASIDE, BELOW = 18, 30       # on 16:9
    AROUND = 6                  # pixels: how far from the expected place to look

    def __init__(self, shape=16 / 9, high=HIGH):
        """shape and high = width / height and height of the window. Whether the game puts the numbers further aside on a
        small window (18 pixels of the screen everywhere) or not is not known yet, so there it looks at both places."""
        self.size, self.sure = 1.0, False
        self.wider = max(0, math.ceil(self.ASIDE * HIGH / max(high, 400)) - self.ASIDE) if high < .97 * HIGH else 0
        self.reach = self.REACH + self.wider
        narrow = max(0.0, min(2.0, (16 / 9 - shape) / (16 / 9 - 1.6)))      # 0 = 16:9, 1 = 16:10
        self.expected = self.aside, self.below = round(self.ASIDE - 2 * narrow), round(self.BELOW + 2 * narrow)
        self.placed = False         # the place is measured
        self.pixels = font_pixels(high) if high < .97 * HIGH else 0     # 0 = the saved digits
        if self.pixels:
            self.aside = self.expected[0] + self.wider
            self._tried = self._pictures = 0
            self.told = False       # it stands in the log what was found
            self._sizes = [self.pixels, self.pixels + 1, max(5, self.pixels - 1)]
            self._begin()
            threading.Thread(target=self._prepare, daemon=True).start()
        self._votes, self._next = [], 0
        self._forget()

    def _forget(self):
        self._sum, self._count, self._last = 0.0, 0, None

    def _prepare(self):
        """Draws the digits in the background (about a second), so that no fight has to wait for them. Not for every size
        a window has for a moment while somebody pulls at its edge."""
        time.sleep(.5)
        if NUMBER_SIZE is not self:
            return
        for bank in (_NUMBERS, _SHORT):
            for key in [k for k in bank if isinstance(k, tuple) and k[1] != SCREEN[0]]:
                bank.pop(key, None)
        for pixels in list(self._sizes):
            _short_bank(pixels)

    def _begin(self):
        self._sums, self._clear, self._seen = np.zeros(len(self._sizes)), 0, None

    def _which(self, part):
        """Small window: how many pixels big are the digits? Adds up how well each size fits, over pictures that differ."""
        look = cv2.resize(part[..., 1], (26, 26), interpolation=cv2.INTER_AREA).astype(np.int16)
        if self._seen is not None and np.abs(look - self._seen).mean() < 2:
            return
        self._seen, self._pictures = look, self._pictures + 1
        fits = []
        for pixels in self._sizes:
            f = _number_places(part, *self.expected, self.AROUND, self.wider, pixels)
            fits.append(0.0 if f is None else float(f.max()))
        if max(fits) >= self.CLEAR:
            self._sums += fits
            self._clear += 1
        elif self._pictures >= 120 and self._clear < 8:     # none of them: the game draws them otherwise here
            self._tried, self._pictures = self._tried + 1, 0
            middle = font_pixels(SCREEN[0]) + (0, 3, -3, 6, 9)[self._tried % 5]
            self._sizes = [max(5, middle + i) for i in (0, 1, -1)]
            self._begin()
            return
        if self._clear < 8:
            return
        best = int(self._sums.argmax())
        lead = (self._sums[best] - np.delete(self._sums, best).max()) / self._clear
        if self._sizes[best] != self.pixels and lead > .02:     # the first one is right on all screens so far
            self.pixels, self.placed = self._sizes[best], False
            self._forget()
        self.sure = bool(self._clear >= 16 and lead > .02 or self._clear >= 60)

    def piece(self, frame, size):
        """The middle of the picture, with the numbers as big as the saved ones."""
        n, r = 2 * self.reach, int(self.reach * size + .5)
        y, x = frame.shape[0] // 2, frame.shape[1] // 2
        if min(y, x) < r:
            return None
        part = frame[y - r:y + r, x - r:x + r]
        return part if r == self.reach else cv2.resize(part, (n, n), interpolation=cv2.INTER_AREA if size > 1 else cv2.INTER_LINEAR)

    def _fit(self, frame, size):
        """How well a number fits at this size, wherever around the expected place it is."""
        part = self.piece(frame, size)
        if part is None:
            return 0.0
        here = _best_number(part, place=(self.aside, self.below))[1]
        if self.placed or here >= self.SURE:
            return here
        fits = _number_places(part, *self.expected, self.AROUND, self.wider)
        return here if fits is None else max(here, float(fits.max()))

    def middle(self, frame):
        if self.pixels:
            part = self.piece(frame, 1.0)
            if part is not None and not self.sure:
                self._which(part)
            if part is not None and not self.placed:
                self._place(part)
            return part
        if not self.sure:
            now = [1.0, self.size] + [self.TRY[(self._next + i) % len(self.TRY)] for i in range(3)]
            self._next += 3
            if self.placed and self._next > 600:    # 200 pictures without one that is clear enough: it is about right
                self.sure = True
            fit, size = max((self._fit(frame, s), s) for s in dict.fromkeys(now))
            if fit >= self.SURE:
                near = [size * (1 + .02 * i) for i in range(-5, 6)] + [1.0]
                fits = {s: self._fit(frame, s) for s in near}
                top = max(fits.values())
                good = [1.0] if fits[1.0] > top - .05 else [s for s in near if fits[s] > top - .04]
                self._vote(float(np.mean(good)))
        part = self.piece(frame, self.size)
        if not self.placed and part is not None:
            self._place(part)
        return part

    def _vote(self, size):
        self._votes = (self._votes + [size])[-self.VOTES:]
        middle, before = float(np.median(self._votes)), self.size
        self.size = 1.0 if abs(middle - 1) < .02 else middle
        self.sure = len(self._votes) == self.VOTES and max(self._votes) / min(self._votes) < 1.08
        if not .97 < self.size / before < 1.03:
            self.placed = False
            self._forget()

    def _place(self, part):
        """One picture more to find the place with."""
        look = cv2.resize(part[..., 1], (26, 26), interpolation=cv2.INTER_AREA).astype(np.int16)
        if self._last is not None and np.abs(look - self._last).mean() < 2:
            return          # the same picture again says nothing new
        fits = _number_places(part, *self.expected, self.AROUND, self.wider)
        if fits is None or fits.max() < .34:
            return
        self._last, self._sum, self._count = look, self._sum + fits, self._count + 1
        if self._count < 8:
            return
        mean, r = self._sum / self._count, self.AROUND
        y, x = divmod(int(mean.argmax()), mean.shape[1])
        rest = mean.copy()
        rest[max(0, y - 2):y + 3, max(0, x - 2):x + 3] = 0
        if mean[y, x] - rest.max() < .04:
            if self._count >= 60:       # nothing clear, e.g. another size: start again
                self._forget()
            return
        near = [(abs(v - r) + abs(u - r), u, v) for v in range(max(0, y - 1), min(2 * r, y + 1) + 1)
                for u in range(max(0, x - 1), min(mean.shape[1] - 1, x + 1) + 1) if mean[v, u] > mean[y, x] - .01]
        if not self.pixels:     # (thin digits fit nearly as well one pixel beside, so there the best place counts)
            _, x, y = min(near)         # as good and closer to what we expect
        self.aside, self.below = self.expected[0] + x - r, self.expected[1] + y - r
        self.placed = self._count >= 24         # until then it can still change its mind


NUMBER_SIZE = NumberSize()


def _looks(light, h, w, floor):
    """The spot where the number should be, and the same a pixel up / down / left / right."""
    out = []
    for dy in (5, 6, 7):
        for dx in (5, 6, 7):
            v = light[dy:dy + h, dx:dx + w].ravel()
            v = v - v.mean()
            out.append(v / (np.linalg.norm(v) + floor))
    return np.stack(out).T


def crosshair_distance(frame, around=None):
    """(distance, certainty 0..1): how far away the thing under the crosshair is. inf for "N/A" (sky, too far).
    It stands right below the crosshair. around = (least, most) it should be, judging by how we fly: that decides between
    numbers that look nearly the same (107 and 307). Works on the whole window or on a piece cut out around its middle."""
    frame = NUMBER_SIZE.middle(frame)
    return (None, 0.0) if frame is None else _best_number(frame, around)


_SHORT = {}


def _short_bank(pixels=None):
    """The same numbers in short: 160 values each say as much as its 1152 pixels. For trying many places at once."""
    key = (pixels or NUMBER_SIZE.pixels, SCREEN[0]) if small_window() else None
    found = _SHORT.get(key)
    if found is None:
        bank = _numbers(pixels)[0]
        _, axes = np.linalg.eigh(bank.T @ bank)
        axes = axes[:, -160:].astype(np.float32)
        found = _SHORT[key] = axes, (bank @ axes).T
    return found


def _white(roi):
    """The white number stands out in every colour. Thin digits on a small window need the darkest one, else a bright
    background hides them."""
    return roi.min(axis=2) if small_window() else roi[..., 1]


def _number_places(part, aside, below, around, wider=0, pixels=None):
    """How well any number fits right of the crosshair, for each place up to `around` pixels from (aside, below), and up
    to `wider` pixels more to the right."""
    _, h, w = _numbers(pixels)
    axes, short = _short_bank(pixels)
    y0, x0 = part.shape[0] // 2 + below - h // 2 - around, part.shape[1] // 2 + aside - w // 2 - around
    roi = part[max(0, y0):y0 + h + 2 * around, max(0, x0):x0 + w + 2 * around + wider]
    if roi.shape[:2] != (h + 2 * around, w + 2 * around + wider):
        return None
    hat = np.minimum(cv2.morphologyEx(_white(roi), cv2.MORPH_TOPHAT, np.ones((5, 5), np.uint8)), 45).astype(np.float32)
    v = np.lib.stride_tricks.sliding_window_view(hat, (h, w)).reshape(-1, h * w)
    v = v - v.mean(1, keepdims=True)
    fits = ((v @ axes) @ short).max(1) / (np.linalg.norm(v, axis=1) + 1e-3)
    return fits.reshape(2 * around + 1, -1)


def _best_number(frame, around=None, place=None):
    bank, h, w = _numbers()
    H, W = frame.shape[:2]
    aside, below = place or (NUMBER_SIZE.aside, NUMBER_SIZE.below)      # centre of the number, seen from the crosshair
    y0, x0 = H // 2 + below - h // 2, W // 2 + aside - w // 2
    roi = frame[y0 - 6:y0 + h + 6, x0 - 6:x0 + w + 6]
    if roi.shape[:2] != (h + 12, w + 12):
        return None, 0.0
    hat = np.minimum(cv2.morphologyEx(_white(roi), cv2.MORPH_TOPHAT, np.ones((5, 5), np.uint8)), 45).astype(np.float32)
    score = (bank @ _looks(hat, h, w, 1e-3)).max(1)
    i = int(score.argmax())
    if around is not None:
        lo = min(1299, max(0, int(around[0]))) + 1
        hi = max(lo, min(1299, int(around[1])) + 1) + 1
        j = lo + int(score[lo:hi].argmax())
        if score[j] > score[i] - .1:
            i = j
    return (float("inf") if i == 0 else float(i - 1)), float(score[i])


# colour of the spear number: how red it is (-.5 = green, 0 = yellow, 1 = red) for how far away it is
_TINT = np.interp(np.arange(1300), (0, 126, 650, 815, 950, 1150), (-.5, -.5, .1, .48, .72, 1.0)).astype(np.float32)


def crosshair_fits(frame):
    """(left, right, far): how well every number from 0 to 1299 fits what stands left and right below the crosshair, or None
    when there is no number. right = white, how far away the thing under the crosshair is. left = coloured (green = near,
    orange, red = far), how much closer we have to come until our thunder spear pops; it is only there while one sticks
    somewhere. far = the right one says N/A (nothing within 1300). Works on the whole window or on a piece cut out around
    its middle. See numbers.py for what to do with it."""
    frame = NUMBER_SIZE.middle(frame)
    if frame is None:
        return None, None, False
    bank, h, w = _numbers()
    H, W = frame.shape[:2]
    y0, x0 = H // 2 + NUMBER_SIZE.below - h // 2 - 6, W // 2 - w // 2 - 6
    out, far, k = [], False, np.ones((5, 5), np.uint8)
    # on a small window the coloured one is only a third as strong. (Not less than .4, or fire looks like a number.)
    floor, least = (12, .40) if small_window() else (40, .36)
    for side in (-NUMBER_SIZE.aside, NUMBER_SIZE.aside):
        roi = frame[y0:y0 + h + 12, x0 + side:x0 + side + w + 12]
        if roi.shape[:2] != (h + 12, w + 12):
            return None, None, False
        b, g, r = cv2.split(roi)
        if side < 0:   # the only thing there that has more green or red than blue
            hat = np.minimum(cv2.morphologyEx(cv2.subtract(cv2.max(g, r), b), cv2.MORPH_TOPHAT, k), 60).astype(np.float32)
            fit = (bank @ _looks(hat, h, w, floor)).max(1)
            if fit.max() < least:
                out.append(None)
                continue
            text = hat > .6 * hat[6:-6, 6:-6].max()
            text[:4] = text[-4:] = False
            red, green, blue = (float(c[text].mean()) for c in (r, g, b))
            tint = (red - green) / max(1.0, max(red, green) - blue)
            out.append(fit[1:] - .12 * np.minimum(1, ((tint - _TINT) / .4) ** 2))
        else:
            hat = np.minimum(cv2.morphologyEx(_white(roi), cv2.MORPH_TOPHAT, k), 45).astype(np.float32)
            fit = (bank @ _looks(hat, h, w, 1e-3)).max(1)
            far = fit[0] == fit.max() and fit[0] >= .4
            out.append(fit[1:] if fit.max() >= .3 and fit[0] < fit.max() else None)
    return out[0], out[1], bool(far)


def spear_count(frame, cfg):
    """A picture of the first digits of "10 / 11" under the spears, only good for same_count()."""
    x, y, w, h = cfg["regions"].get("spear_count", (.6234, .9208, .0110, .0237))
    gray = cv2.cvtColor(crop(frame, [x, y, w, h]), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8))


def same_count(a, b):
    """Does the same number of spears stand there in both pictures? 0.85 and more = yes, up to 0.78 = no. (Measured on
    90 pictures with 0 to 11 spears.) A thrown spear changes it, so this tells whether M1 really threw one."""
    if a is None or b is None or a.shape != b.shape or min(a.shape) < 8:
        return None
    a = a[2:-2, 2:-2] - a[2:-2, 2:-2].mean()
    best = -1.0
    for dy in range(5):
        for dx in range(5):
            c = b[dy:dy + a.shape[0], dx:dx + a.shape[1]]
            c = c - c.mean()
            best = max(best, float((a * c).sum() / math.sqrt(float((a * a).sum() * (c * c).sum()) + 1)))
    return best


def _gold(frame, region):
    hsv = cv2.cvtColor(crop(frame, region), cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (12, 70, 130), (32, 255, 255))


def skip_prompt(frame):
    """Is there the box "SKIP [E]" at the bottom right (cutscenes)? Two long golden lines with black between them."""
    box = cv2.cvtColor(crop(frame, [.888, .924, .096, .054]), cv2.COLOR_BGR2HSV)
    gold = cv2.inRange(box, (10, 70, 85), (34, 255, 255)) > 0
    rows, k = gold.mean(axis=1), max(2, len(gold) // 3)
    return bool(rows[:k].max() > .8 and rows[-k:].max() > .8 and .01 < gold[k:-k].mean() < .3)


def player_form(frame, cfg):
    """'gear', 'titan' or None (no fight HUD). The gold frames around the gas bar and the spears are
    there exactly as long as you wear the gear: gold share 0.16+ on the gear, 0.00 in titan form."""
    r = cfg["regions"]
    share = min(float((_gold(frame, r[name]) > 0).mean()) for name in ("gas_frame", "spear_frame"))
    if share >= 0.08:
        return "gear"
    return "titan" if hud_visible(frame) and share < 0.02 else None


# --- titans ---------------------------------------------------------------
@dataclass
class Titan:
    cx: float      # centre, window fraction
    cy: float
    area: float    # share of the window
    box: tuple = field(default=())
    line: float = 0.0  # how clearly white its outline is (0.7 = barely, real titans mostly 0.9+)
    clump: bool = False  # several titans standing so close together that they share one outline


def washed_out(frame, cfg):
    """A flash / explosion fills the screen with pale colour: titan detection is useless then."""
    small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    c = cfg["combat"]
    pale = (hsv[..., 2] >= c["washout_min_value"]) & (hsv[..., 1] <= c["washout_max_saturation"])
    return float(pale.mean()) > c["washout_max_fraction"]


def damage_numbers(frame, cfg):
    """The game shows big yellow or red numbers where a spear or skill hurts a titan. True while they are on
    screen. Our own body also turns red when a titan has us, so red does not count around it."""
    H, W = frame.shape[:2]
    b, g, r = cv2.split(frame[int(.08 * H):int(.76 * H):2, :int(.83 * W):2])
    yellow = cv2.compare(r, 200, cv2.CMP_GT) & cv2.compare(g, 190, cv2.CMP_GT) & cv2.compare(b, 70, cv2.CMP_LT)
    need = cfg["combat"].get("damage_min_share", .0004) * yellow.size
    if cv2.countNonZero(yellow) > need:
        return True
    red = cv2.compare(r, 180, cv2.CMP_GT) & cv2.compare(g, 60, cv2.CMP_LT) & cv2.compare(b, 60, cv2.CMP_LT)
    h, w = red.shape
    red[int(.4 * h):int(.95 * h), int(.42 * w):int(.8 * w)] = 0
    return need < cv2.countNonZero(red) < .03 * red.size


def find_titans(frame, cfg, around=None):
    """The titans on screen, biggest first. combat.titan_detector picks the method.
    around = (x, y, half width, half height): only search that part of the picture (much faster)."""
    mode = cfg["combat"].get("titan_detector", "highlight")
    if mode == "fog":
        return find_titans_fog(frame, cfg)
    if mode == "outline":
        return find_titans_outline(frame, cfg)
    return find_titans_highlight(frame, cfg, around)


# HUD parts that also have thin light lines: top text, objectives, bars and skills, corner, HQ bar
HUD_BOXES = [(0, 0, 1, .075), (.83, .15, .17, .18), (.26, .76, .48, .24), (.95, .9, .05, .1),
             (.31, 0, .38, .11)]


def find_titans_highlight(frame, cfg, around=None):
    """The game draws every titan with a thin (~2 px) white line around a half see-through white fill,
    also behind walls. So: find thin light lines, take every area they enclose, and keep the ones that
    are lighter than what is right outside the line (houses and trees have edges, but no white fill).
    Needs the full-size picture: the line disappears when the picture is made smaller.
    Measured on the player's recorded mission of 2026-12-21 19:09."""
    c = cfg["combat"]
    H, W = frame.shape[:2]
    top, bottom, left, right = int(.075 * H), int(c.get("highlight_bottom", .93) * H), 0, W
    if around:
        x, y, hw, hh = around
        top, bottom = max(top, int((y - hh) * H)), min(bottom, int((y + hh) * H))
        left, right = max(0, int((x - hw) * W)), min(W, int((x + hw) * W))
        if bottom - top < 40 or right - left < 40:
            return []
    b, g, r = cv2.split(frame[top:bottom, left:right])
    m = cv2.min(cv2.min(b, g), r)
    hat = cv2.morphologyEx(m, cv2.MORPH_TOPHAT, np.ones((7, 7), np.uint8))
    room = cv2.max(cv2.add(cv2.bitwise_not(m), hat), 18)  # how much lighter this spot could still get
    ratio = cv2.divide(hat, room, scale=200)              # 200 = the line is fully white
    solid = cv2.compare(hat, 5, cv2.CMP_GE)
    body = np.zeros_like(m)
    bx, by, bw, bh_ = c.get("own_body_box", [.4, .42, .2, .36])
    sl = (slice(max(0, int(by * H) - top), max(0, int((by + bh_) * H) - top)),
          slice(max(0, int(bx * W) - left), max(0, int((bx + bw) * W) - left)))
    if body[sl].size:
        dark = cv2.compare(cv2.max(cv2.max(b, g), r)[sl], c.get("own_body_max_brightness", 70), cv2.CMP_LT)
        body[sl] = cv2.dilate(dark, np.ones((5, 5), np.uint8))
    # On a smaller screen the thin line is fainter. (Checked with 55 pictures made smaller: at 1080 lines this finds 30 of
    # 37 titans instead of 26, at 768 lines 21 instead of 8, and nothing that is not a titan.)
    faint = SCREEN[0] < .9 * HIGH
    levels, min_outline = c.get("highlight_levels", [.13, .24]), c.get("min_outline", .85) - .1 * faint
    found = []
    for t in levels:
        e = cv2.compare(ratio, int(200 * t * (.7 if faint else 1)), cv2.CMP_GT) & solid
        for x, y, w, bh in HUD_BOXES:
            ya, yb = int(y * H) - top, int((y + bh) * H) - top
            xa, xb = int(x * W) - left, int((x + w) * W) - left
            if yb > 0 and xb > 0:
                e[max(0, ya):yb, max(0, xa):xb] = 0
        e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        clump_edges = e
        walls = e | body  # our own dark character cuts through the line of a titan behind it
        for (x, y, w, bh), area, inside in _enclosed(walls, c.get("highlight_min_px", 90), .6 * W, .6 * H):
            if any(_overlap((x, y, w, bh), o) > .5 for o, _ in found):
                continue
            line = _outline_strength(m, e, body, inside, (x, y, w, bh), area)
            if line >= min_outline and (bh >= .015 * H or line >= 1.1):
                found.append(((x, y, w, bh), line))
    clumps = _clumps(m, clump_edges, body, H, W)
    found = [(b_, l) for b_, l in found if not any(_overlap(b_, k) > .5 for k, _ in clumps)]
    out = []
    px, py, pw, ph = cfg["regions"].get("own_body", [.44, .465, .12, .25])
    for (x, y, w, bh), line in found:
        cx, cy = (x + w / 2 + left) / W, (y + bh / 2 + top) / H
        if bh < .06 * H and px < cx < px + pw and py < cy < py + ph:
            q = (slice(max(0, y - 20), y + bh + 20), slice(max(0, x - 20), x + w + 20))
            glow = cv2.compare(cv2.subtract(b[q], g[q]), 70, cv2.CMP_GT)
            if float(((body[q] | glow) > 0).mean()) > .2:
                continue  # small light bits on our own character: dark clothes, purple glow, halo
        out.append(Titan(cx, cy, w * bh / (W * H), ((x + left) / W, (y + top) / H, w / W, bh / H), line))
    for (x, y, w, bh), line in clumps:
        cx, cy = (x + w / 2 + left) / W, (y + bh / 2 + top) / H
        if bh < .1 * H and px < cx < px + pw and py < cy < py + ph and (body[y:y + bh, x:x + w] > 0).mean() > .25:
            continue  # our own character
        out.append(Titan(cx, cy, w * bh / (W * H),
                         ((x + left) / W, (y + top) / H, w / W, bh / H), line, True))
    out.sort(key=lambda t: t.area, reverse=True)
    return out


def _enclosed(walls, least, widest, highest):
    """[(box, number of pixels, mask of the box)] of every area that the walls enclose, from top to bottom. Labelling the
    whole picture took more than half of the time of find_titans, so: the holes in the walls first, then only those."""
    closed = cv2.copyMakeBorder(walls, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=255)
    contours, tree = cv2.findContours(closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for contour, (_, _, _, parent) in zip(contours, tree[0]):
        if parent < 0:
            continue    # the outside of a wall
        x, y, w, h = cv2.boundingRect(contour)      # with the wall around the hole
        x, y, w, h = x, y, w - 2, h - 2             # without it, and without the border we added
        if w < 7 or h < 9 or w > widest or h > highest:
            continue
        free = cv2.compare(walls[y:y + h, x:x + w], 0, cv2.CMP_EQ)
        n, lab, st, _ = cv2.connectedComponentsWithStats(free, connectivity=4, ltype=cv2.CV_32S)
        full = [i for i in range(1, n) if st[i, 2] == w and st[i, 3] == h]
        if not full:
            continue
        i = max(full, key=lambda i: st[i, 4])
        if st[i, 4] >= least:
            inside = lab == i
            out.append(((x, y, w, h), int(st[i, 4]), inside, x + int(inside[0].argmax())))
    return [a[:3] for a in sorted(out, key=lambda a: (a[0][1], a[3]))]


def heap_below(frame, cfg):
    """Only for a camera that looks steeply down: the heap of titans on the ground, or None. The titans are warmer
    (browner) than the ground, which is most of the picture, and full of thin white lines. Checked on the player's
    recordings of 2026-12-21 21:10 and 22:05, where the outline finder misses the heap right below him."""
    c, (H, W) = cfg["combat"], frame.shape[:2]
    small = cv2.resize(frame, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    top = int(.08 * h)
    lab = cv2.cvtColor(small[top:int(.76 * h)], cv2.COLOR_BGR2LAB)
    warm = lab[..., 2].astype(np.int16) - int(np.median(lab[::3, ::3, 2]))
    mask = cv2.morphologyEx((warm >= c.get("heap_warmer", 6)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab_, st, cen = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    b, g, r = cv2.split(frame)
    light = cv2.min(cv2.min(b, g), r)
    hat = cv2.morphologyEx(light, cv2.MORPH_TOPHAT, np.ones((7, 7), np.uint8))
    lines = cv2.resize(cv2.compare(hat, 25, cv2.CMP_GT), (w, h), interpolation=cv2.INTER_AREA)[top:int(.76 * h)]
    best = None
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in st[i])
        cx, cy = cen[i][0] / w, (cen[i][1] + top) / h
        if area < c.get("heap_min_area", .005) * w * h or not .1 < cx < .82:
            continue  # the edge of the picture: fog, and the list of objectives
        if float(lines[lab_ == i].mean()) < c.get("heap_min_lines", 10):
            continue  # fire, light, a brown path
        if best is None or area > best[0]:
            best = (area, Titan(float(cx), float(cy), area / (w * h), (x / w, (y + top) / h, bw / w, bh / h), 2.0, True))
    return best and best[1]


def skin_below(frame):
    """Camera steeply down: is there anything with the reddish skin of a titan, even only one of them? Finds the small pale
    ones that heap_below misses, while brown paths and grass are not red enough. An explosion counts too, somebody can be
    in it. For the question whether surely nobody is there (133 pictures: 3 titans missed instead of 12)."""
    H, W = frame.shape[:2]
    small = cv2.resize(frame, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    top = int(.1 * h)
    lab = cv2.cvtColor(small[top:int(.76 * h)], cv2.COLOR_BGR2LAB).astype(np.int16)
    red, warm = (lab[..., i] - int(np.median(lab[::3, ::3, i])) for i in (1, 2))
    mask = cv2.morphologyEx(((red >= 3) & (red + warm >= 8)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, _, st, cen = cv2.connectedComponentsWithStats(mask)
    for i in range(1, n):
        cx, cy = cen[i][0] / w, (cen[i][1] + top) / h
        if st[i][4] >= .0012 * w * h and .1 < cx < .8 and not (.43 < cx < .53 and .56 < cy < .74):   # our own back
            return True
    return False


def _clumps(m, e, body, H, W):
    """Titans in a heap share one outer line, and inside it are more lines (arms, legs, glowing cracks), so
    looking for clean enclosed areas misses them. Here: everything inside the OUTER line counts as one."""
    k3 = np.ones((3, 3), np.uint8)
    closed = cv2.morphologyEx(e | body, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    out = []
    for c in cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        if len(c) < .12 * H:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if h < .03 * H or w < .015 * W or w > .5 * W or h > .6 * H:
            continue
        full = np.zeros((h + 24, w + 24), np.uint8)
        cv2.drawContours(full, [c - [[x - 12, y - 12]]], -1, 1, -1)
        full = cv2.morphologyEx(full, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))  # thin lines sticking out
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.erode(full, k3, iterations=3))
        for i in range(1, n):
            a = st[i]
            if a[3] < .025 * H or a[4] < .35 * a[2] * a[3]:
                continue
            box = (int(a[0]) + x - 12, int(a[1]) + y - 12, int(a[2]), int(a[3]))
            line = _clump_outline(m, e, body, lab == i, x - 12, y - 12)
            if line > 0:
                out.append((box, line))
    return out


def _clump_outline(m, e, body, inside, x, y):
    """How clearly this area is a heap of titans: a line nearly all the way round and lighter inside than
    outside. 0 = no. x, y: where the top left corner of the mask lies in the picture."""
    h, w = inside.shape
    xa, ya, xb, yb = max(0, x), max(0, y), min(m.shape[1], x + w), min(m.shape[0], y + h)
    inside = inside[ya - y:yb - y, xa - x:xb - x].astype(np.uint8)
    line, own = (e[ya:yb, xa:xb] > 0).astype(np.uint8), (body[ya:yb, xa:xb] > 0).astype(np.uint8)
    if own[inside > 0].mean() > .5:
        return 0.0
    k3 = np.ones((3, 3), np.uint8)
    rim = (cv2.dilate(inside, k3) - inside > 0) & (cv2.dilate(own, np.ones((9, 9), np.uint8)) == 0)
    if int(rim.sum()) < 60 or float(cv2.dilate(line, np.ones((7, 7), np.uint8))[rim].mean()) < .8:
        return 0.0
    free = ((line | own) == 0).astype(np.uint8)
    inner = ((inside - cv2.erode(inside, k3, iterations=7)) & free).astype(np.float32)
    outer = ((cv2.dilate(inside, k3, iterations=11) - cv2.dilate(inside, k3, iterations=5)) & free).astype(np.float32)
    v = m[ya:yb, xa:xb].astype(np.float32)

    def around(a):
        return cv2.boxFilter(a, -1, (25, 25), normalize=False)
    ni, no = around(inner), around(outer)
    ok = rim & (ni > 8) & (no > 8)
    if int(ok.sum()) < 60:
        return 0.0
    vi, vo = around(v * inner)[ok] / ni[ok], around(v * outer)[ok] / no[ok]
    fill = (vi - vo) / np.maximum(255 - vo, 14)
    good = float((fill > .03).mean())
    if float(np.median(fill)) <= .1 or good <= .7:
        return 0.0
    return .6 + .7 * good


def _overlap(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return ix * iy / float(min(a[2] * a[3], b[2] * b[3]))


def _outline_strength(m, e, body, mask, box, area):
    """0 unless this enclosed area is lighter than the ground right outside its line, nearly all the way
    round; else how white the line itself is."""
    x, y, w, h = box
    p = 9
    xa, ya, xb, yb = max(0, x - p), max(0, y - p), min(m.shape[1], x + w + p), min(m.shape[0], y + h + p)
    k3, k5 = np.ones((3, 3), np.uint8), np.ones((5, 5), np.uint8)
    inside = np.zeros((yb - ya, xb - xa), np.uint8)
    inside[y - ya:y - ya + h, x - xa:x - xa + w] = mask
    near = cv2.dilate(inside, k3, iterations=2)
    rim = (near - inside) > 0
    line = e[ya:yb, xa:xb] > 0
    own = body[ya:yb, xa:xb] > 0
    if not rim.any() or float((line | own)[rim].mean()) <= .75 or float(line[rim].mean()) <= .4:
        return 0.0
    far = cv2.dilate(near, k5)
    outer = ((cv2.dilate(far, k5) - far) & (~(line | own)).astype(np.uint8)).astype(np.float32)
    inner = (inside - cv2.erode(inside, k3, iterations=2) if area > 200 else inside).astype(np.float32)
    v = m[ya:yb, xa:xb].astype(np.float32)

    def around(a):
        return cv2.boxFilter(a, -1, (15, 15), normalize=False)
    ni, no = around(inner), around(outer)
    ok = rim & ~own & (ni > 3) & (no > 3)
    if int(ok.sum()) < 8:
        return 0.0
    vi, vo = around(v * inner)[ok] / ni[ok], around(v * outer)[ok] / no[ok]
    fill = (vi - vo) / np.maximum(255 - vo, 14)
    if float(np.median(fill)) <= .1 or float((fill > .03).mean()) <= .8:
        return 0.0
    # the line itself must be clearly white (snow, grass and branches only make weak, ragged lines)
    edge = (cv2.dilate(inside, k3) - inside > 0) & ~own & (ni > 3) & (no > 3)
    if int(edge.sum()) < 8:
        return 0.0
    peak = cv2.dilate(m[ya:yb, xa:xb], k5).astype(np.float32)[edge]
    mean_in, mean_out = (around(v * inner) / np.maximum(ni, 1))[edge], (around(v * outer) / np.maximum(no, 1))[edge]
    white_in = float(np.median((peak - mean_in) / np.maximum(255 - mean_in, 12)))
    white_out = float(np.median((peak - mean_out) / np.maximum(255 - mean_out, 12)))
    return white_in + white_out


def volume(t, titans):
    """About how many titans this one stands for: 1, or for a clump how much bigger it is than the usual
    titan in this picture (at most 6)."""
    if not t.clump:
        return 1.0
    usual = float(np.median([o.area for o in titans])) if len(titans) > 1 else t.area / 2
    return min(6.0, max(1.0, t.area / max(usual, 1e-6)))


def group_volume(t, titans, reach=.12):
    """How many titans stand around t (itself included)."""
    return sum(volume(o, titans) for o in titans if abs(o.cx - t.cx) < reach and abs(o.cy - t.cy) < reach * 1.5)


def best_group(titans, reach=.12):
    """Where the most titans stand together: (titan in the middle of that group, how many there are).
    The number of titans counts most, then how close they are (bigger on screen), then how far we must turn."""
    best, best_score, best_n = None, -1.0, 0
    for t in titans:
        n = group_volume(t, titans, reach)
        size = max(o.box[3] for o in titans if abs(o.cx - t.cx) < reach and abs(o.cy - t.cy) < reach * 1.5)
        score = n * (.05 + size) ** .7 / (.6 + abs(t.cx - .5))
        if score > best_score:
            best, best_score, best_n = t, score, n
    return best, int(round(best_n))


# The small white diamond the game draws over a titan, always the same size, however far away he is and also through hills.
# (1440 lines high; average of six pictures of 2026-12-22 02:16, when one last titan was left far away.)
_MARK = np.array([
    [22, 20, 23, 26, 24, 32, 38, 42, 36, 29, 22, 19, 22], [18, 18, 21, 22, 37, 39, 108, 58, 49, 34, 24, 21, 18],
    [21, 21, 22, 32, 40, 94, 165, 138, 54, 39, 24, 25, 23], [26, 24, 29, 44, 92, 157, 148, 156, 133, 53, 27, 26, 25],
    [26, 30, 47, 98, 156, 125, 60, 77, 148, 116, 59, 32, 28], [28, 50, 103, 151, 113, 47, 50, 46, 66, 142, 116, 54, 30],
    [41, 83, 140, 169, 74, 46, 55, 45, 49, 114, 160, 88, 41], [37, 67, 121, 170, 89, 52, 47, 52, 51, 130, 136, 76, 37],
    [29, 32, 64, 134, 164, 112, 88, 64, 121, 129, 77, 39, 27], [34, 41, 38, 82, 158, 183, 133, 152, 146, 82, 42, 34, 23]], np.uint8)
MARK_LEAST = .72
MARK_SIZES = (.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5)     # how big it is depends on the screen and a bit on how far away he is


def titan_marks(frame, middle=False):
    """[(x, y)] window fractions of those diamonds, the surest first. About 100 ms, so only for looking around.
    First the middle size over the whole picture, which finds all of them a bit, then the real size right there. (Until
    2026-12-23 only the size of one screen was known, and on another one the last titans were in the picture unseen.)
    middle = also where our own character and the crosshair number are (titan form, 480 pictures: 149 found there,
    145 diamonds and 4 small outlines of titans)."""
    H, W = frame.shape[:2]
    y0, y1 = int(.075 * H), int(.76 * H)
    b, g, r = cv2.split(frame[y0:y1])
    pale = cv2.min(cv2.min(b, g), r)  # white in a world of fire and red fog: only white has much of all three colours
    marks = {s: cv2.resize(_MARK, None, fx=s * H / 1440, fy=s * H / 1440, interpolation=cv2.INTER_LINEAR if s * H >= 1440 else cv2.INTER_AREA)
             for s in MARK_SIZES}
    like = cv2.matchTemplate(pale, marks[1.2], cv2.TM_CCOEFF_NORMED)
    ys, xs = np.where((like >= .6) & (like == cv2.dilate(like, np.ones((9, 9), np.uint8))))
    h, w = marks[1.2].shape
    edge, out = int(6 * H / 1440) + 1, []
    for i in np.argsort(-like[ys, xs])[:120]:
        x0, top = max(0, xs[i] - edge), max(0, ys[i] - edge)
        patch, best = pale[top:ys[i] + h + edge, x0:xs[i] + w + edge], (0, None)
        for s, mark in marks.items():
            if patch.shape[0] >= mark.shape[0] and patch.shape[1] >= mark.shape[1]:
                _, fit, _, at = cv2.minMaxLoc(cv2.matchTemplate(patch, mark, cv2.TM_CCOEFF_NORMED))
                if fit > best[0]:
                    best = fit, s, at
        fit, s, at = best if best[1] else (0, 1.0, (0, 0))
        if fit < (MARK_LEAST if s == 1.0 else .8):      # the letters of the objectives look like bigger ones up to .78
            continue
        mark = marks[s]
        mh, mw = mark.shape
        part = patch[at[1]:at[1] + mh, at[0]:at[0] + mw].astype(np.float32)
        ring, inside = part[mark > 110].mean(), part[int(.55 * mh):int(.75 * mh) + 1, int(.42 * mw):int(.6 * mw) + 1].mean()
        fx, fy = (x0 + at[0] + mw / 2) / W, (top + at[1] + mh / 2 + y0) / H
        if ring - inside < 30:
            continue
        if fx > .8 and fy < .34 or not middle and .43 < fx < .57 and .47 < fy < .77:  # objectives; our own character and the crosshair number
            continue
        out.append((fit, fx, fy))
    return [(x, y) for _, x, y in sorted(out, reverse=True)]


def find_titans_fog(frame, cfg):
    """Titans seen through the fog are flat, PALE (low-saturation) silhouettes on a more saturated
    background. A pixel counts when its saturation is clearly below the saturation of its surroundings
    and it is bright enough. Thin streaks (edges, speed lines) are dropped by shape. Biggest first."""
    c = cfg["combat"]
    H, W = frame.shape[:2]
    small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    S = hsv[..., 1].astype(np.int16)
    V = hsv[..., 2].astype(np.int16)
    tiny = cv2.resize(hsv[..., 1], (160, 90), interpolation=cv2.INTER_AREA)
    surround = cv2.dilate(cv2.medianBlur(tiny, 9), np.ones((5, 5), np.uint8))
    surround = cv2.resize(surround, (640, 360)).astype(np.int16)
    mask = (((surround - S) > c["titan_sat_drop"]) & (V > c["titan_min_value"])).astype(np.uint8) * 255
    # only the search area; blank out the objectives panel and our own character in the middle
    keep = np.zeros_like(mask)
    x0, y0, x1, y1 = region_px(mask.shape, cfg["regions"]["titan_search"])
    keep[y0:y1, x0:x1] = 255
    for name in ("objectives", "player_area"):
        ox0, oy0, ox1, oy1 = region_px(mask.shape, cfg["regions"][name])
        keep[oy0:oy1, ox0:ox1] = 0
    mask &= keep
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask)
    total = mask.shape[0] * mask.shape[1]
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        a = area / total
        if not (c["titan_min_area_fraction"] <= a <= c["titan_max_area_fraction"]):
            continue
        solidity = area / float(w * h)
        aspect = max(w, h) / max(1, min(w, h))
        if solidity < c["titan_min_solidity"] or aspect > c["titan_max_aspect"]:
            continue  # a streak or an outline, not a body
        out.append(Titan(cents[i][0] / 640, cents[i][1] / 360, a, (x / 640, y / 360, w / 640, h / 360)))
    out.sort(key=lambda t: t.area, reverse=True)
    return out


def find_titans_outline(frame, cfg):
    """Titans drawn with a glowing WHITE OUTLINE (seen through walls, no fog): white rim pixels,
    holes filled, and the inside must NOT be white itself (that's what tells them from white plaster,
    snow and windows), but lighter than just outside (the pale fill). Measured on the 16:44 run."""
    c = cfg["combat"]
    W, H = 1280, 720
    sm = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
    V = hsv[..., 2]
    white = ((V >= c.get("outline_min_value", 225)) & (hsv[..., 1] <= c.get("outline_max_saturation", 35))).astype(np.uint8) * 255
    keep = np.zeros_like(white)
    x0, y0, x1, y1 = region_px(white.shape, cfg["regions"]["titan_search"])
    keep[y0:y1, x0:x1] = 255
    for name in ("objectives", "player_area"):
        ox0, oy0, ox1, oy1 = region_px(white.shape, cfg["regions"][name])
        keep[oy0:oy1, ox0:ox1] = 0
    white &= keep
    closed = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    outside = 255 - closed
    cv2.floodFill(outside, np.zeros((H + 2, W + 2), np.uint8), (0, 0), 0)
    filled = closed | outside  # outlines with their holes filled
    n, lab, st, cen = cv2.connectedComponentsWithStats(filled)
    k5, k7 = np.ones((5, 5), np.uint8), np.ones((7, 7), np.uint8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < c.get("outline_min_area_px", 40) or a > 0.05 * W * H:
            continue
        pad = 6
        xa, ya, xb, yb = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
        comp = (lab[ya:yb, xa:xb] == i).astype(np.uint8)
        inner = cv2.erode(comp, k5)
        ring = cv2.dilate(comp, k7) - comp
        if inner.sum() > 0:
            wsub = white[ya:yb, xa:xb]
            inner_white = float((wsub[inner > 0] > 0).mean())
            vsub = V[ya:yb, xa:xb].astype(np.float32)
            lift = float(vsub[inner > 0].mean() - vsub[ring > 0].mean())
            if inner_white > c.get("outline_max_inner_white", 0.15) or lift < c.get("outline_min_lift", 8):
                continue
        elif a > 80:
            continue  # a solid white patch, not an outline
        out.append(Titan(cen[i][0] / W, cen[i][1] / H, a / (W * H), (x / W, y / H, w / W, h / H)))
    out.sort(key=lambda t: t.area, reverse=True)
    return out


# --- text (OCR) -----------------------------------------------------------
class Reader:
    def __init__(self, cfg):
        import os, shutil
        # Tesseract's own multithreading makes it SLOWER when two reads overlap (background screen
        # check + a click), sometimes 50x: one thread per read is fastest here
        os.environ.setdefault("OMP_THREAD_LIMIT", "1")
        import pytesseract
        self.t = pytesseract
        cmd = cfg["ocr"].get("tesseract_cmd")
        if cmd and not os.path.exists(cmd):
            cmd = ""  # configured path is wrong: search instead
        if not cmd and not shutil.which("tesseract"):
            for p in (r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                      r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                      os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
                      os.path.expandvars(r"%LOCALAPPDATA%\Tesseract-OCR\tesseract.exe")):
                if os.path.exists(p):
                    cmd = p
                    break
        if cmd:
            pytesseract.pytesseract.tesseract_cmd = cmd
        pytesseract.get_tesseract_version()  # fails right here (not mid-run) when Tesseract is missing
        self.upscale = cfg["ocr"]["upscale"]
        self.max_ocr_width = cfg["ocr"].get("max_ocr_width", 1400)

    def words(self, frame, region):
        """[(WORD, cx, cy)] with centres as WINDOW fractions."""
        return [w for part in self.word_passes(frame, region) for w in part]

    def word_passes(self, frame, region):
        """The same words, one OCR pass at a time (a caller that already found what it needs stops early)."""
        x0, y0, x1, y1 = region_px(frame.shape, region)
        roi = frame[y0:y1, x0:x1]
        if roi.size == 0:
            return
        # the game's text is gold / white on dark panels: brightest channel -> Otsu -> dark text on white
        v = roi.max(axis=2)
        # small regions get upscaled for small text; big ones are capped (OCR time grows with pixels)
        scale = max(1.0, min(self.upscale, self.max_ocr_width / max(1, v.shape[1])))
        if scale != 1.0:
            v = cv2.resize(v, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        _, b = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        seen = set()
        # gold text on dark panels, then dark text on gold buttons (RETRY, CREATE)
        for img, psm in ((255 - b, 6), (255 - b, 11), (b, 11)):
            out = []
            d = self.t.image_to_data(img, config=f"--psm {psm}", output_type=self.t.Output.DICT)
            for i, w in enumerate(d["text"]):
                w = re.sub(r"[^A-Za-z0-9/()%\[\]]", "", w).upper()
                if len(w) < 2 or float(d["conf"][i]) < 30:
                    continue
                cx = x0 + (d["left"][i] + d["width"][i] / 2) / scale
                cy = y0 + (d["top"][i] + d["height"][i] / 2) / scale
                key = (w, round(cx / 8), round(cy / 8))
                if key not in seen:
                    seen.add(key)
                    out.append((w, cx / frame.shape[1], cy / frame.shape[0]))
            yield out

    def buttons(self, frame):
        """The game's gold buttons (BACK, CREATE, RETRY, ...): found by colour, each read on its own.
        [(TEXT, cx, cy)] with centres as window fractions."""
        H, W = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, (15, 110, 170), (32, 255, 255))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        n, _, st, _ = cv2.connectedComponentsWithStats(m)
        out = []
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if w > 0.03 * W and 0.017 * H < h < 0.085 * H and w / h > 2 and a / (w * h) > 0.5:
                roi = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
                roi = cv2.resize(roi, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                _, b = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                txt = re.sub(r"[^A-Z0-9/() ]", "", self.t.image_to_string(b, config="--psm 7").upper()).strip()
                if txt:
                    out.append((txt, (x + w / 2) / W, (y + h / 2) / H))
        return out

    def text(self, frame, region):
        return " ".join(w for w, _, _ in self.words(frame, region))

    def find(self, frame, region, word):
        """Centre of the first word that contains ``word`` (fuzzy on OCR slips), or None."""
        word = word.upper()
        for txt, cx, cy in self.buttons(frame):
            if any(word in w or _close(word, w) for w in txt.split()):
                return cx, cy
        for w, cx, cy in self.words(frame, region):
            if word in w or _close(word, w):
                return cx, cy
        return None


def _close(a, b):
    """Allow one OCR slip per 5 letters (ABERRANT vs ABERRAMT)."""
    if abs(len(a) - len(b)) > 1 or len(a) < 5:
        return False
    import difflib
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.85


# --- which screen are we on -------------------------------------------------
# (screen, region, keywords, how many different keywords must be seen)
SCREENS = [
    ("ROBLOX_MENU", "menu_center", ["RESUME", "RESPAWN", "PEOPLE", "GALLERY", "MUTE", "INVITE"], 2),
    ("MISSION_END", "end_panel", ["MISSION", "COMPLETED", "FAILED", "STATS", "RETRY"], 2),
    ("LOADING", "loading_text", ["LOADING"], 1),
    ("IN_MISSION", "objectives", ["OBJECTIVES"], 1),
    ("SERVER_PICK", "server_cards", ["LOBBY", "TRADE"], 2),
    ("TITLE", "title_menu", ["CUSTOMIZATION", "AFK", "ZONE", "CODES", "FRIENDS"], 2),
    ("MODIFIERS", "menu_center", ["MODIFIERS"], 1),
    ("DIFFICULTY", "menu_center", ["DIFFICULTY", "CREATE", "REWARDS"], 1),
    ("MODE", "menu_center", ["BREACH", "SKIRMISH", "RANDOM", "MAPS", "SHIGANSHINA", "TROST", "OUTSKIRTS"], 1),
    ("CATEGORY", "menu_center", ["RAIDS", "WAVES", "MISSIONS", "STRATEGIC"], 2),
    ("LOBBY", "play_button", ["PLAY", "START"], 1),
    ("LOBBY_TAB", "top_tabs", ["QUESTS", "EQUIPMENT", "INVENTORY", "MARKET", "RANKINGS", "REGIMENT", "BATTLEPASS"], 2),
]


def _hit(key, words):
    return any(key == w or (len(key) >= 5 and key in w) or _close(key, w) for w in words)


def hud_visible(frame):
    """The fight HUD (health + middle bar) is on screen: we're in a mission. Pure colour, ~1 ms.
    Verified on the recording: middle bar 0.7-0.98 in every mission frame, 0 on every menu / cutscene / end."""
    if "health_bar" not in _BARS:
        return False
    best = max(bar_fill(frame, _REGIONS["health_bar"], _BARS["health_bar"]) or 0,
               bar_fill(frame, _REGIONS["middle_bar"], _BARS["middle_bar"]) or 0)
    # an end panel that stands higher leaves the place of the health bar free, and a red sky there looks like a full bar
    return best >= 0.4 and not _end_raised(frame)


# the three gold buttons of the end panel (LEAVE, MODIFIERS, RETRY): left and right edge
END_BUTTONS = ((.3425, .4425), (.45, .55), (.5575, .6575))
RETRY_POINT, LEAVE_POINT = (.6075, .7833), (.3925, .7833)
# With an injury there is a HEAL button below the panel, and all of it stands .027 higher (2026-12-25 05:10: RETRY was not
# found and the macro stopped). The usual place comes first, then a bit higher each time
END_HIGHER = (0, .009, .018, .027, .036, .045, .054)


def _end_at(frame, up):
    """Do the three gold buttons of the end panel stand this much higher than usual?"""
    gold = 0
    for i, (a, b) in enumerate(END_BUTTONS):
        gold += .75 < float((_gold(frame, [a + .006, .769 - up, b - a - .012, .028]) > 0).mean()) < .96
        if gold < i:        # two of the three are needed
            return False
    panel = crop(frame, [.31, .745 - up, .38, .012]).max(axis=2)  # dark panel right above them, not fire
    return float(np.percentile(panel, 90)) <= 110


def _end_raised(frame):
    """Does the end panel stand higher than usual? This is asked for every picture of a fight, so first only one thin
    line, which goes through the buttons at every height of END_HIGHER (0.02 ms)."""
    line = _gold(frame, [END_BUTTONS[0][0], .759, END_BUTTONS[2][1] - END_BUTTONS[0][0], .003])
    return float((line > 0).mean()) > .25 and any(_end_at(frame, up) for up in END_HIGHER[1:])


def end_higher(frame):
    """How much higher than usual the panel after a mission stands (0 = the usual place), None = it is not there."""
    return None if hud_visible(frame) else next((up for up in END_HIGHER if _end_at(frame, up)), None)


def end_point(frame, point):
    """Where RETRY_POINT or LEAVE_POINT is on this picture."""
    return point[0], point[1] - (end_higher(frame) or 0)


def heal_button(frame):
    """Centre of the HEAL button below the end panel (only there with an injury, and then the panel stands higher), or None."""
    up = end_higher(frame)
    if not up:
        return None
    gold = float((_gold(frame, [.3064, .836 - up, .0872, .028]) > 0).mean())
    return (.35, .8495 - up) if .7 < gold < .97 else None


def end_screen(frame):
    """The panel after a mission, by colour only (1 ms, no OCR, which missed the buttons on some pictures).
    None = not there, "ready" = RETRY can be pressed, "starting" = it was pressed: green STARTING (4s).
    A button turns dark while the cursor is on it, so two gold ones are enough. On 615 saved pictures never wrong."""
    up = end_higher(frame)
    if up is None:
        return None
    retry = cv2.cvtColor(crop(frame, [END_BUTTONS[2][0], .766 - up, .1, .034]), cv2.COLOR_BGR2HSV)
    return "starting" if float((cv2.inRange(retry, (40, 80, 80), (90, 255, 255)) > 0).mean()) > .04 else "ready"


def mission_loaded(frame, cfg):
    """Everything of the fight HUD is there and no longer fading in: bars, gear frames and the OBJECTIVES title."""
    if not hud_visible(frame) or player_form(frame, cfg) != "gear":
        return False
    return float((_gold(frame, [.845, .165, .15, .03]) > 0).mean()) > .14


def identify(frame, reader, prefer=()):
    """Name of the current screen (see SCREENS) or 'UNKNOWN'. Screens in ``prefer`` are checked first.
    The HUD colour check answers IN_MISSION without any OCR; OCR stops at the first pass that is enough."""
    if hud_visible(frame):
        return "IN_MISSION"
    order = [s for p in prefer for s in SCREENS if s[0] == p] + [s for s in SCREENS if s[0] not in prefer]
    words, passes = {}, {}
    for name, region, keys, need in order:
        if region not in words:
            words[region], passes[region] = set(), reader.word_passes(frame, cfg_region(region))
        while True:
            if sum(_hit(k, words[region]) for k in keys) >= need:
                return name
            part = next(passes[region], None)
            if part is None:
                break
            words[region].update(w for w, _, _ in part)
    return "UNKNOWN"


_REGIONS = {}
_BARS = {}


def set_regions(cfg):
    _REGIONS.update(cfg["regions"])
    _BARS.update(cfg.get("bars", {}))


def cfg_region(name):
    return _REGIONS[name]

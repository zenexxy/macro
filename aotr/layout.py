"""Any shape of window: turn what Roblox shows into the 16:9 picture that all the other files are made for.

On a window that is not 16:9 (laptops with 16:10 or 3:2, very wide screens) the game shows more or less of the world to the
sides and draws its bars, buttons and panels in another size and place. So every picture is put together anew here: the world
in the middle, then the bars, the objectives and the buttons, each in the size and place it has on 16:9. A click goes the
other way round. Where the bars and panels really are is measured: the bars by their gold frames, the panels by their gold
buttons, the other menu pages by their words. Until then it uses how the game did it on a 2560x1600 screen (the one picture
of 2026-12-22 07:57): bars grow with the root of the window's area and keep to the bottom, objectives grow with the width.
"""
import math
import os
import time

import cv2
import numpy as np

from . import log

W, H = 2560, 1440           # the picture everything is made for
WIDE = W / H
# parts of that picture (x0, y0, x1, y1)
BARS = (652, 1110, 1908, 1440)
GOALS = (2048, 195, 2560, 432)
SKIP = (2240, 1296, 2560, 1440)     # "SKIP [E]" during a cutscene
CORNER = (1920, 990, 2560, 1440)    # PLAY in the lobby
TABS = (0, 0, 1860, 172)            # GEAR UP, QUESTS, ... in the lobby
# the rows of gold buttons: centres in x, width, height of the row
ROWS = {"difficulty": ((.3137, .4113, .509), .0883, .8056), "room": ((.4014, .5, .5986), .0883, .8056),
        "end": ((.3922, .5, .6078), .1, .7833), "dialog": ((.4527, .5473), .0742, None),
        "mode": ((.4113,), .0883, .8056), "modifiers": ((.5,), .0883, .8056)}
# pages without such buttons: where their words stand, and which part of the picture they are in
WORDS = {"lobby": ((("PLAY", .874, .853),), "corner"),
         "tab": ((("QUESTS", .129, .078), ("EQUIPMENT", .215, .078), ("INVENTORY", .315, .078), ("MARKET", .406, .077),
                  ("RANKINGS", .49, .077), ("REGIMENT", .576, .077), ("BATTLEPASS", .669, .077)), "tabs"),
         "cards": ((("MISSIONS", .22, .35), ("RAIDS", .409, .331), ("WAVES", .596, .35), ("JOIN", .78, .351)), "page"),
         "server": ((("LOBBY", .409, .404), ("TRADE", .591, .404)), "page"),
         "title": ((("CUSTOMIZATION", .5, .639), ("ZONE", .519, .713), ("CODES", .5, .785), ("FRIENDS", .5, .859),
                    ("SETTINGS", .5, .933)), "page")}


def same_size(window):
    """The picture as it would be on a screen 1440 lines high."""
    h, w = window.shape[:2]
    return window if h == H else cv2.resize(window, (round(w * H / h), H), interpolation=cv2.INTER_LINEAR if h < H else cv2.INTER_AREA)


class Map:
    """From the 16:9 picture to the window: x * m + x0, y * m + y0 (both in pixels)."""

    def __init__(self, m, x0, y0):
        self.m, self.x0, self.y0 = m, x0, y0

    @classmethod
    def about(cls, m, here, there):
        """m times as big, and the point `here` of the picture is the point `there` of the window."""
        return cls(m, there[0] - m * here[0], there[1] - m * here[1])

    def point(self, x, y):
        return self.x0 + self.m * x, self.y0 + self.m * y

    def put(self, picture, window, area=(0, 0, W, H)):
        """Fill that area of the picture from the window; black where the window has ended."""
        m, x0, y0 = self.m, self.x0, self.y0
        h, w = window.shape[:2]
        ax, ay, bx, by = area
        cx, cy = max(ax, math.ceil(-x0 / m)), max(ay, math.ceil(-y0 / m))
        dx, dy = min(bx, math.floor((w - x0) / m)), min(by, math.floor((h - y0) / m))
        if (cx, cy, dx, dy) != (ax, ay, bx, by):
            picture[ay:by, ax:bx] = 0
        if dx <= cx or dy <= cy:
            return
        x, y, u, v = round(x0 + m * cx), round(y0 + m * cy), round(x0 + m * dx), round(y0 + m * dy)
        part, spot = window[max(0, y):min(h, v), max(0, x):min(w, u)], picture[cy:dy, cx:dx]
        # linear is 4 times as fast, but leaves out pixels when the picture gets much smaller
        done = cv2.resize(part, (dx - cx, dy - cy), dst=spot, interpolation=cv2.INTER_AREA if m > 1.3 else cv2.INTER_LINEAR)
        if done is not spot:
            spot[:] = done


def _grown(area, k, anchor):
    """The area made k times as big about a point."""
    (ax, ay, bx, by), (x, y) = area, anchor
    return (max(0, int(x + (ax - x) * k)), max(0, int(y + (ay - y) * k)),
            min(W, math.ceil(x + (bx - x) * k)), min(H, math.ceil(y + (by - y) * k)))


_marks = None


def _gold_marks():
    """How the gold frames look on 16:9: {"bars": (picture, (x, y) of its corner), "goals": ...}."""
    global _marks
    if _marks is None:
        data = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gold_frames.npz"))
        _marks = {k: (data[k], tuple(int(v) for v in data[k + "_at"])) for k in ("bars", "goals")}
    return _marks


def gold(window):
    return cv2.inRange(cv2.cvtColor(window, cv2.COLOR_BGR2HSV), (12, 70, 130), (32, 255, 255))


def framed(picture):
    """Are the gold frames of the bars at their place? On another shape of window the colour of the bars alone is not
    enough: a red card of the menu can be right there."""
    mark, (x, y) = _gold_marks()["bars"]
    h, w = mark.shape
    there = cv2.dilate(gold(picture[y:y + h:2, x:x + w:2]), np.ones((3, 3), np.uint8))
    return float((there[mark[::2, ::2] > 200] > 0).mean()) > .45


class Layout:
    def __init__(self):
        self.size = None            # (width, height) of the window
        self.window = None          # the last picture of it, as it is
        self.plain = True           # 16:9: nothing to do
        self.note = None            # called with one line of text for the log
        self._fix((W, H))

    def _fix(self, size):
        """A window of another size: what we know about it without having looked."""
        w, h = self.size = size
        self.plain = abs(w / h / WIDE - 1) < .01
        self.world = Map.about(h / H, (W / 2, H / 2), (w / 2, h / 2))
        self.grown = k = math.sqrt(w * h / (W * H))
        self.bars = Map.about(k, (W / 2, H), (w / 2, h))
        self.goals = Map.about(min(1.01 * w / W, h / H), (W, 228), (w, 228 * h / H))
        self.corner = Map.about(k, (W, H), (w, h))
        self.tabs = Map.about(k, (0, 0), (0, 0))
        self.page = Map.about(k, (W / 2, H / 2), (w / 2, h / 2))
        self.found = {}             # what was measured: {"bars": how well it fits, ...}
        self._agreed = set()        # ... and a second look a bit later found it at the same place
        self._there = {}            # when it was last seen
        self._looks = {}
        self._kept = set()
        self._looked = {}
        self._parts = [(self.world, (0, 0, W, H))]

    # -- the picture ---------------------------------------------------------------
    def picture(self, window, fight=False):
        """The 16:9 picture. fight = we are in a mission, so without bars and panels it shows the world."""
        size = window.shape[1], window.shape[0]
        from . import vision
        if size != self.size:
            if self.window is not None and self.note:
                self.note("the Roblox window is %dx%d now" % size)
            self._fix(size)
            vision.NUMBER_SIZE = vision.NumberSize(size[0] / size[1], size[1])  # the numbers at the crosshair: size and place
        self.window = window
        if self.plain:
            return same_size(window)
        out = np.zeros((H, W, 3), np.uint8)
        self.bars.put(out, window, BARS)
        bars = vision.hud_visible(out) and framed(out)
        if self._due("bars", bars, fight):
            fit, found = self._find("bars", window)
            if fit >= .5:
                before, self.bars = self.bars, found
                self.bars.put(out, window, BARS)
                bars = vision.hud_visible(out) and framed(out)
                if bars:
                    self._tell("bars", fit, before, 3)
                    self.keep("mission")
                else:           # something else that is gold
                    self.bars = before
        if bars:
            if self._due("goals", True, fight):
                fit, found = self._find("goals", window)
                if fit >= .5:
                    before, title = self.goals, _gold_marks()["goals"][1]
                    off = [abs(a - b) for a, b in zip(found.point(*title), before.point(*title))]
                    if max(off) >= 8 * before.m:    # else as expected; the lines below the title fit better that way
                        self.goals = found
                    self._tell("goals", fit, before, 8)
            return self._put_together(out, window, self.world, self._mission_parts())
        page = self.buttons(window)
        if page is not None:
            self.page = page
            self.keep("panel")
        elif fight:
            return self._put_together(out, window, self.world, self._mission_parts() + [(self.corner, SKIP)])
        return self._put_together(out, window, self.page, [] if page else [(self.tabs, TABS), (self.corner, CORNER)])

    def _mission_parts(self):
        """Where the game draws them bigger than on 16:9, they have to be covered there too."""
        k, g = max(1, self.bars.m / self.world.m), max(1, self.goals.m / self.world.m)
        return [(self.bars, _grown(BARS, k, (W / 2, H))), (self.goals, _grown(GOALS, g, (W, 228)))]

    def _put_together(self, out, window, whole, parts):
        whole.put(out, window)
        for part, area in parts:
            part.put(out, window, area)
        self._parts = [(whole, (0, 0, W, H))] + parts
        return out

    def point(self, fx, fy):
        """A place in the last picture (share of width and height) -> pixels in the window."""
        if self.plain:
            return fx * self.size[0], fy * self.size[1]
        x, y = fx * W, fy * H
        for part, (ax, ay, bx, by) in reversed(self._parts):
            if ax <= x <= bx and ay <= y <= by:
                break
        x, y = part.point(x, y)
        return min(max(x, 1), self.size[0] - 2), min(max(y, 1), self.size[1] - 2)

    def keep(self, name):
        """One picture of every page as it really is goes to logs/frames, to check the sizes and places used here."""
        if not self.plain and name not in self._kept:
            self._kept.add(name)
            log.save_frame(self.window, "screen_" + name, ext="jpg", keep=2)

    # -- measuring -----------------------------------------------------------------
    def _due(self, what, there, fight):
        """Time to measure? It takes up to half a second, so only until it worked: at most 3 times while the thing is
        there, now and then and less and less often while nothing is seen. Found once is not enough: while a mission loads,
        the bars still slide to their place (2026-12-23: measured 15 pixels off, no bar could be read for 15 minutes). So
        a second look has to agree, and what is gone for 5 seconds in a mission is looked for again."""
        now = time.monotonic()
        if there:
            self._there[what] = now
        elif what in self.found:
            if not fight or now - self._there.get(what, now) < 5:
                return False
            del self.found[what]
            self._agreed.discard(what)
            self._looked[what] = -99.0, 1.0, 0
            self._looks[what] = 0
        at, wait, tries = self._looked.get(what, (-99.0, 0.0, 0))
        if what in self._agreed or now - at < wait or there and tries >= 3:
            return False
        self._looked[what] = now, 3.0 if there else min(20.0, 2 * max(wait, .5)), tries + there
        return True

    def _find(self, what, window):
        """Look for the gold frames of the bars or of the objectives, in every size: (how well they fit, Map)."""
        mark, corner = _gold_marks()[what]
        return _match(gold(window), mark, corner, getattr(self, what), self.world.m)

    def _tell(self, what, fit, before, near):
        """It was found. near = as many pixels (16:9) may lie between two looks at the same place."""
        now, again = getattr(self, what), what in self.found
        (x, y), (u, v) = (m.point(*_gold_marks()[what][1]) for m in (now, before))
        self.found[what], self._there[what] = fit, time.monotonic()
        self._looks[what] = looks = self._looks.get(what, 0) + 1
        if again and max(abs(x - u), abs(y - v)) <= near * now.m or looks >= 6:
            self._agreed.add(what)
            return
        self._looked[what] = time.monotonic(), 1.5, 0
        if self.note:
            self.note("%s on this screen: %.1f %% of the size on 16:9, %+.0f %+.0f pixels from where they were %s (fits %.2f)"
                      % ("bars" if what == "bars" else "objectives", 100 * now.m / self.world.m, x - u, y - v,
                         "a moment ago" if again else "expected", fit))

    def buttons(self, window):
        """Where the panel is, by its row of gold buttons, or None."""
        step = 2 if window.shape[0] >= 1000 else 1
        mask = gold(window[::step, ::step])
        k = self.grown / step
        found = []
        for line in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(line)
            if .5 * 190 * k < w < 1.8 * 256 * k and 2.8 < w / h < 9 and cv2.contourArea(line) > .85 * w * h:
                found.append(((x + w / 2) * step, (y + h / 2) * step - step + 1, w * step))
        best = None
        for _, y, _ in found:
            row = [f for f in found if abs(f[1] - y) < 6 * self.grown]
            for name, (places, wide, high) in ROWS.items():
                m = self._row(row, places, wide, high, y)
                if m and (best is None or m[0] < best[0]):
                    best = m
        return best and best[1]

    def _row(self, row, places, wide, high, y):
        """(how far off, Map) when these buttons are the ones at those places, or None."""
        w, h = self.size
        k = float(np.median([f[2] for f in row])) / (wide * W)
        if len(row) > len(places) or len(row) < max(1, len(places) - 1) or not .5 < k / self.grown < 1.8:
            return None
        if any(abs(f[2] / (wide * W) / k - 1) > .06 for f in row):
            return None
        xs = [(p - .5) * W for p in places]
        near = [min(xs, key=lambda p: abs(p * k + w / 2 - f[0])) for f in row]
        if len(set(near)) < len(row):
            return None
        if len(row) > 1:        # the distances tell the size better than the width of a button
            a, b = max(zip(near, row)), min(zip(near, row))
            k = (a[1][0] - b[1][0]) / (a[0] - b[0])
            if abs(np.median([f[2] for f in row]) / (wide * W) / k - 1) > .05 or not .5 < k / self.grown < 1.8:
                return None
        elif places[0] == .5 and abs(k / self.page.m - 1) > .05:    # one button in the middle could be anything
            return None
        off = max(abs(p * k + w / 2 - f[0]) for p, f in zip(near, row)) / k
        if off > 10:
            return None
        off += 100 * abs(float(np.median([f[2] for f in row])) / (wide * W) / k - 1)
        if high is None:        # a question stands higher or lower, but its middle is the middle of the window
            return off + 5, Map.about(k, (W / 2, H / 2), (w / 2, h / 2))
        shift = abs(h / 2 + (high - .5) * H * k - y) / k
        return (off + shift / 20, Map.about(k, (W / 2, high * H), (w / 2, y))) if shift < .1 * H else None

    def words(self, reader):
        """The menu page is none that we know, or its buttons do nothing: find the words of all pages, wherever they are,
        and measure where they stand. Takes a few seconds. Returns the names of the pages found."""
        out = []
        if self.plain or self.window is None:
            return out
        w, h = self.size
        for name, (places, part) in WORDS.items():
            guess = getattr(self, part)
            xs, ys = [p[1] * W for p in places], [p[2] * H for p in places]
            x0, y0 = guess.point(min(xs), min(ys))
            x1, y1 = guess.point(max(xs), max(ys))
            dx, dy = .1 * w, .09 * h
            box = [max(0, x0 - dx) / w, max(0, y0 - dy) / h, 0, 0]
            box[2], box[3] = min(w, x1 + dx) / w - box[0], min(h, y1 + dy) / h - box[1]
            seen = {}
            for words in reader.word_passes(self.window, box):
                for word, x, y in words:
                    for text, px, py in places:
                        if word == text or len(text) > 5 and text in word:
                            seen.setdefault(text, (px * W, py * H, x * w, y * h))
                if len(seen) >= min(3, len(places)):
                    break
            found = self._from_words(list(seen.values()), guess, 1 if len(places) == 1 else 2)
            if found:
                setattr(self, part, found)
                out.append(name)
                if self.note:
                    self.note("page %s measured by its words: %.1f %% of the size on 16:9" % (name, 100 * found.m / self.world.m))
        return out

    def _from_words(self, seen, guess, need):
        if len(seen) < need:
            return None
        a = np.array(seen, float)
        here, there = a[:, :2].mean(axis=0), a[:, 2:].mean(axis=0)
        d, e = a[:, :2] - here, a[:, 2:] - there
        spread = float((d * d).sum())
        m = float((d * e).sum()) / spread if spread > 150 ** 2 else guess.m
        if not .5 < m / self.grown < 1.8 or np.abs(e - m * d).max() > 25 * m:
            return None
        return Map.about(m, here, there)


def _match(mask, mark, corner, guess, unit):
    """Find the mark (a picture of gold frames) in the gold of the window: (how well it fits, Map). First roughly in all
    sizes from .6 to 1.7 times 16:9, then exactly around the best."""
    h, w = mask.shape
    best = (-1.0, guess)
    small = max(1, round(4 * unit))
    rough = cv2.resize(mask, (w // small, h // small), interpolation=cv2.INTER_AREA)
    rough = cv2.GaussianBlur(rough, (3, 3), 0)

    def attempt(where, m, scale, x0=0, y0=0):
        size = round(mark.shape[1] * m / scale), round(mark.shape[0] * m / scale)
        if min(size) < 4 or size[0] > where.shape[1] or size[1] > where.shape[0]:
            return None
        t = cv2.resize(mark, size, interpolation=cv2.INTER_AREA if m < scale else cv2.INTER_LINEAR)
        if scale > 1:
            t = cv2.GaussianBlur(t, (3, 3), 0)
        fit, at = cv2.minMaxLoc(cv2.matchTemplate(where, t, cv2.TM_CCOEFF_NORMED))[1::2]
        return fit, m, (at[0] + x0) * scale, (at[1] + y0) * scale
    tries = [attempt(rough, unit * .6 * 1.02 ** i, small) for i in range(54)]
    tries = [t for t in tries if t]
    if not tries:
        return best
    _, m, x, y = max(tries)
    edge = 3 * small
    x0, y0 = max(0, int(x - edge)), max(0, int(y - edge))
    around = mask[y0:int(y + mark.shape[0] * m * 1.03) + 2 * edge, x0:int(x + mark.shape[1] * m * 1.03) + 2 * edge]
    around = cv2.GaussianBlur(around, (3, 3), 0)
    tries = [attempt(around, m * (1 + .002 * i), 1, x0, y0) for i in range(-12, 13)]
    tries = [t for t in tries if t]
    if not tries:
        return best
    fit, m, x, y = max(tries)
    return fit, Map.about(m, corner, (x, y))

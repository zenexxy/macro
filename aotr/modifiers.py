"""The list of modifiers in the room of a mission: which ones are on, and switching them until it is as wanted.
Places and colours are from the recording of 2026-12-21 14:10 (2560x1440), where all of them can be seen."""
import difflib
import json
import re
import time

import cv2
import numpy as np

from . import log

PLAYED = log.ROOT / "logs" / "mission.json"
# in the order of the game
NAMES = ("NO PERKS", "NO SKILLS", "NO MEMORIES", "NIGHTMARE", "ODDBALL", "INJURY PRONE", "CHRONIC INJURIES", "FOG",
         "GLASS CANNON", "TIME TRIAL", "FATIGUE", "EVOLUTION", "BORING", "SIMPLE", "PRIMITIVE")
TOP, BOTTOM = 631, 1116        # the part of the panel that shows the list (pixels of the 2560x1440 picture)
LEFT, RIGHT = (782, 796), (867, 881)    # the left and the right edge of the boxes
BOX = 90                       # height of a box. From one to the next it is 104.5
NAME = (890, 1440)             # from where to where the names stand
CLICK_X, WHEEL = 950 / 2560, (1485 / 2560, .6)   # a click on the name; the wheel turns the list only with the cursor on it
NOTCH = 100                    # one notch of the wheel moves the list by this many pixels of the screen
SECONDS, PASSES = 80, 4        # longer or more often than this it does not try


def wanted(cfg):
    """The modifiers that should be on, or None = leave them as they are."""
    chosen = cfg["mission"].get("modifiers")
    return None if chosen is None else {n for n in NAMES if n in chosen}


def chosen(cfg):
    """What was chosen for the mission in the window: [difficulty, modifiers or None]."""
    want = wanted(cfg)
    return [cfg["mission"].get("difficulty", ""), want if want is None else sorted(want)]


def played():
    """What was chosen when the macro last made a mission in the menu, or None. Something else is chosen now = after the
    mission that is running it goes through the menu once instead of pressing RETRY."""
    try:
        with open(PLAYED, encoding="utf-8") as f:
            level, mods = json.load(f)
        return [level, mods]
    except (OSError, ValueError, TypeError):
        return None


def keep_played(what):
    try:
        PLAYED.parent.mkdir(exist_ok=True)
        with open(PLAYED, "w", encoding="utf-8") as f:
            json.dump(what, f)
    except OSError:
        pass


def _name(text):
    """Which modifier this is, or None. Give or take what the reading gets wrong."""
    text = re.sub(r"[^A-Z]", "", text.upper())
    fits = sorted(((difflib.SequenceMatcher(None, n.replace(" ", ""), text).ratio(), n) for n in NAMES), reverse=True)
    return fits[0][1] if fits[0][0] >= .75 and fits[0][0] - fits[1][0] >= .08 else None


def boxes(frame):
    """Upper edges of the boxes that can be seen completely, from top to bottom."""
    v = frame[TOP:BOTTOM].max(axis=2)
    edge = (v[:, slice(*LEFT)].max(axis=1) > 90) & (v[:, slice(*RIGHT)].max(axis=1) > 90)
    ends = np.flatnonzero(np.diff(np.concatenate([[0], edge.astype(np.int8), [0]])))
    return [int(a) + TOP for a, b in zip(ends[::2], ends[1::2]) if abs(b - a - BOX) <= 7]


def ticked(frame, y):
    """Is there a tick in the box? A gold one covers a tenth of it."""
    inside = frame[y + 18:y + BOX - 18, LEFT[1] + 8:RIGHT[0] - 8].max(axis=2)
    return float((inside > 100).mean()) > .05


def rows(reader, frame):
    """[(name or None, upper edge of its box, is it on?)] of what can be seen of the list."""
    out = []
    for y in boxes(frame):
        line = frame[y + 2:y + 52, slice(*NAME)].max(axis=2)
        _, line = cv2.threshold(line, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        line = cv2.copyMakeBorder(255 - line, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
        out.append((_name(reader.t.image_to_string(line, config="--psm 7")), y, ticked(frame, y)))
    return out


class Modifiers:
    """Goes through the list from the top to the bottom, clicks what is not as wanted, and goes back up to see that it all
    stayed that way: one modifier may switch another one off. Every step() looks first and does one thing."""

    def __init__(self, menu):
        self.menu = menu
        self.begin()

    def begin(self):
        """A new room."""
        self.done = False           # the list is as wanted, or it can't be done
        self.opened = 0             # how often MODIFIERS was clicked in this room
        self.since = None
        self._turn(-1)
        self.passes = 0
        self.notch = 0              # how far one notch of the wheel moves the list in our picture

    def _turn(self, way):
        self.way = way              # -1 = down the list, 1 = up
        self.seen, self.clicked, self.changed = {}, {}, False
        self.before, self.still = None, 0      # the rows before the wheel was turned, and how often nothing moved since

    def step(self, frame):
        """True = nothing left to do here."""
        menu, want = self.menu, wanted(self.menu.cfg)
        now = time.monotonic()
        if self.since is None:
            self.since = now
            high = abs(menu.inp.capture.to_screen(.5, .7)[1] - menu.inp.capture.to_screen(.5, .5)[1])
            self.notch = NOTCH * .2 * frame.shape[0] / max(high, 1)
            menu.log.info("menu: modifiers wanted: %s", ", ".join(n for n in NAMES if n in (want or ())) or "none")
        if self.done or want is None:
            return True
        if now - self.since > SECONDS:
            return self._over("this takes too long")
        found = rows(menu.reader, frame)
        for name, y, on in found:
            if name is None:
                continue
            self.seen[name] = on
            if on != (name in want) and self.clicked.get(name, 0) < 2:
                self.clicked[name] = self.clicked.get(name, 0) + 1
                self.changed, self.before = True, None
                menu._click("modifier %s %s" % (name, "off" if on else "on"), (CLICK_X, (y + BOX / 2) / frame.shape[0]), .5)
                return False
        self._wheel({name: y for name, y, _ in found if name})
        return self._pass_over(want) if self.still >= 2 else False

    def _wheel(self, places):
        """Turn the list on by about three rows, so that nothing is skipped. It counts when it does not move any more."""
        menu = self.menu
        if self.before:
            moved = [abs(y - self.before[0][n]) for n, y in places.items() if n in self.before[0]]
            if moved and max(moved) > 5:
                self.notch = max(self.notch, max(moved) / self.before[1])    # less only means that the list ended
                self.still = 0
            elif moved or not places:
                self.still += 1
            else:
                self.still = 0      # all others than before
        notches = max(1, int(310 / self.notch))
        self.before = places, notches
        if self.still < 2:
            menu.inp.point_at(*WHEEL)
            menu.safety.sleep(.1)
            menu.inp.scroll(self.way * notches, pause=.03)
            menu.safety.sleep(.45)

    def _pass_over(self, want):
        self.passes += 1
        wrong = [n for n in NAMES if self.seen.get(n, n not in want) != (n in want)]
        unseen = [n for n in NAMES if n not in self.seen]
        if self.passes < PASSES and (self.changed or wrong or unseen):
            self._turn(-self.way)
            return False
        if wrong or unseen or self.changed:
            switched = [n for n in NAMES if n in self.clicked] if self.changed and not wrong else []
            return self._over(" and ".join(t % ", ".join(x) for t, x in (
                ("not switched: %s", wrong), ("not found: %s", unseen), ("do not stay as wanted: %s", switched)) if x))
        self.done = True
        self.menu.log.info("menu: modifiers are as wanted")
        return True

    def _over(self, why):
        self.done = True
        self.menu.log.warning("menu: modifiers: %s -> going on with them as they are", why)
        return True

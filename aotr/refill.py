"""Out of thunder spears: back to where the mission began and refill there (the player, 2026-12-22 20:59). On Outskirts that
is a platform of bricks on top of the high wall, with two rows of gas bottles. Close to them the game shows
"REFILLS: 3 / 3 [R]"; after one R the spears come back by themselves, in about 6 seconds.

The way there, seen from the fight:
1. after a backflip look around until the mountains tell which way we look (compass.py), so the start is behind them,
2. boost back. The game shows a black sign with two gold bottles for the nearest station, through everything and from far
   away. The bigger it is, the nearer. The stations out in the field have one too, but far lower than the wall,
3. the last boost so steep that we come down on the wall, then grapple down,
4. walk to the sign until the label is there, press R and wait until the spears are back,
5. begin again as at the start of a mission: boosts straight ahead, two backflips, fight.
Without mountains to be seen (dark sky after the transformation) it goes to the nearest station instead, and fights on there."""
import math
import time
from pathlib import Path

import cv2
import numpy as np

from . import compass, log, vision
from .calibrate import focal

LOOKS = Path(__file__).with_name("refill.npz")
SIGN = 27.5                     # how big the sign is, in the units of the number under the crosshair
SIGN_MOST = 148                 # pixels: it does not get any bigger, so from here on it is only "very near"
FLYING = 95                     # field of view while we fly
LEVEL = math.radians(-6)        # looking around on foot: a little up, so that a small number means a wall and not the ground
UP = 10                         # degrees that we look up to find the mountains
_looks = {}


def _alike(value, box, name):
    """How much a dark box of the picture looks like the sign or the label: 1 = the same, below .5 = something else."""
    if not _looks:
        with np.load(LOOKS) as f:
            for key in ("sign", "label"):
                a = f[key].astype(np.float32)
                _looks[key] = (a - a.mean()) / a.std()
    x, y, w, h = box
    want = _looks[name]
    size = (24, 24) if name == "sign" else (132, 20)
    a = cv2.resize(value[y:y + h, x:x + w], size, interpolation=cv2.INTER_AREA)[:, :want.shape[1]].astype(np.float32)
    spread = a.std()
    return float(((a - a.mean()) / spread * want).mean()) if spread > 8 else 0.0


def _boxes(frame, limit):
    b, g, r = cv2.split(frame)
    value = cv2.max(cv2.max(b, g), r)
    _, _, st, _ = cv2.connectedComponentsWithStats(cv2.compare(value, limit, cv2.CMP_LT))
    return value, st


def find_sign(frame):
    """(x, y, width in pixels) of the sign over a refill station, x and y in window fractions, or None. Checked on 900
    pictures of the player's missions: right every time it said something, down to 12 pixels (about 1,500 away)."""
    H, W = frame.shape[:2]
    best = None
    for limit in (38, 60):
        value, st = _boxes(frame, limit)
        w, h, area = st[:, 2], st[:, 3], st[:, 4]
        for i in np.where((w >= 9) & (w <= 170) & (h >= 9) & (h <= 170) & (w < 1.25 * h) & (h < 1.25 * w) & (area > .4 * w * h))[0]:
            box = tuple(int(q) for q in st[i, :4])
            like = _alike(value, box, "sign")
            if like > .76 and (best is None or like > best[0]):
                best = like, (box[0] + box[2] / 2) / W, (box[1] + box[3] / 2) / H, box[2]
        if best:
            break
    return best and best[1:]


def find_label(frame):
    """(x, y) of the label "REFILLS: 3 / 3 [R]" in window fractions, or None. It is only there where R works."""
    H, W = frame.shape[:2]
    value, st = _boxes(frame, 45)
    w, h, area = st[:, 2], st[:, 3], st[:, 4]
    best = None
    for i in np.where((w > .04 * W) & (w < .5 * W) & (w > 5.5 * h) & (w < 7.6 * h) & (area > .6 * w * h))[0]:
        box = tuple(int(q) for q in st[i, :4])
        like = _alike(value, box, "label")
        if like > .6 and (best is None or like > best[0]):
            best = like, (box[0] + box[2] / 2) / W, (box[1] + box[3] / 2) / H
    return best and best[1:]


class Refill:
    """fight = the Combat it belongs to: that one knows how to turn, boost, flip, grapple and read the numbers."""

    def __init__(self, fight):
        self.f = fight
        self.log = fight.log
        self.stage = None           # turn, fly, land, look, fill. None = not on the way to a refill
        self.not_before = -99.0     # it went wrong: fight on with the skills until then

    def wanted(self, spears, now):
        """No spears, none on its way or sticking somewhere, and no skill ready for a moment either."""
        f = self.f
        return spears is not None and spears < .06 and f.c.get("refill", True) and now > self.not_before and f._beat is None \
            and not f._shift_due and f._gas_gone is None and f.kills.left != 0 \
            and not f._spear.there(now) and not f._spear.flying(now) \
            and now - f._fired_at > f.c.get("refill_after_seconds", 3)

    def go(self, frame, spears, now):
        """One step. None = not on the way to a refill, fight on."""
        if self.stage is None:
            if not self.wanted(spears, now):
                return None
            self._begin(now)
        f = self.f
        if f._shift_due:
            return self._stop("the shift bar is full", 5)
        if f._gas_gone is not None and now - f._gas_gone > 1 and self.stage in ("turn", "fly"):
            return self._stop("no gas left", 30)
        if now - self.since > f.c.get("refill_give_up_seconds", 90):
            return self._stop("it takes too long", 60)
        if spears is not None and spears > .5 and self.stage != "fill":
            return self._stop("there are spears again", 0)
        f.safety.progress()
        return getattr(self, "_" + self.stage)(frame, spears, now)

    # -- the parts of the way --------------------------------------------------
    def _begin(self, now):
        f = self.f
        self.since, self.stage = now, "turn"
        self.turns = self.boosts = self.walks = self.runs = self.climbs = self.presses = 0
        self.home = False           # we know which way the start is, and go there
        self.sign = None            # the station we go to: dict(at, yaw, away, up) as seen from where we are now
        self.other = None           # the last sign of a station that is not the one at the start
        self.high = f._up.at(0) if f._up.h is not None else 200.0   # about how high we are above the ground
        x, z = f._spot[0], f._spot[1] + len(f.c.get("gather_route") or [0]) * f.c.get("refill_boost_length", 600)
        self.way = math.atan2(-x, -z)       # where the start is from here, and about how far: the boosts at the start took us
        self.left = max(600.0, math.hypot(x, z))    # that far, and what the fight moved us since then is known roughly
        self.level = self.measured = True   # between two boosts: looked ahead, and at the numbers
        self.speed = 0.0
        self.filled = 0.0
        f._stop_moving()
        f._hunt = None
        self.log.info("out of thunder spears -> back to the start for a refill (about %.0f away)", self.left)

    def _stop(self, why, wait):
        f = self.f
        self.log.info("  no refill: %s -> fighting on", why)
        self.stage, self.not_before = None, time.monotonic() + wait
        f._stop_moving()
        f._up.clear()
        f._camera_down()
        f._fired_at = f._below_at = time.monotonic()
        return "refill"

    def _keep(self, frame, name):
        log.save_frame(frame, "refill_" + name, ext="jpg", keep=4)

    def _turn(self, frame, spears, now):
        """High up right after a backflip: which way do we look?"""
        f = self.f
        up = now - max(f._flipped_at, f._boosted_at)
        if up > 1.6 and self.turns == 0 or up > 2.6:    # not enough time left up here
            if not f._gas_ok:
                f.safety.sleep(.02)
                return "refill"
            if f._standing(now):
                return f._boost_up("  on the ground: up first", f.c.get("escape_degrees", 65))
            return f._hop("up, to see which way it is")
        if up < .35:
            f.safety.sleep(.02)
            return "refill"
        if abs(f._pitch + math.radians(UP)) > .02:
            f._look_at_pitch(-math.radians(UP))
            f.safety.sleep(.12)
            return "refill"
        name = f.c.get("compass")
        seen = compass.get(name).look_up(frame, UP) if name and name != "gate" else None
        if seen is not None:
            f._yaw = math.radians(seen[0] - f.c.get("start_degrees", 0))
            f._pitch = math.radians(seen[1])
            self.home, self.stage = True, "fly"
            self.log.info("  we look %.0f degrees to the right of the way we came -> turning around", math.degrees(f._yaw))
            self._keep(frame, "turn")
            return "refill"
        self._see(frame, now)
        self.turns += 1
        if self.turns > 5:
            self._keep(frame, "lost")
            if self.other is None:
                return self._stop("can't tell which way it is", 15)
            self.sign, self.stage = self.other, "fly"
            self.log.info("  the mountains can't be recognized -> to the station whose sign we see, %.0f away", self.sign["away"])
            return "refill"
        f._turn(math.radians(80), 0)
        f.safety.sleep(.12)
        return "refill"

    def _see(self, frame, now, view=FLYING):
        """Look for the sign and remember where it is. True = the one we go to is on the picture."""
        found = find_sign(frame)
        if found is None:
            return False
        x, y, width = found
        f = self.f
        far = 720 / math.tan(math.radians(view / 2))
        yaw, down = f._direction(x, y, far)
        away = SIGN * far / width
        s = dict(at=now, yaw=yaw, away=away * math.cos(down), up=-away * math.sin(down), near=width >= SIGN_MOST, view=view)
        if self.home and (self.sign is None or self.sign.get("guess")):
            # the stations in the field stand on the ground, the start is up on the wall
            aside = abs(math.atan2(math.sin(yaw - self.way), math.cos(yaw - self.way)))
            height = self.high + s["up"]
            fits = aside < math.radians(60) and (height > f.c.get("refill_sign_height", 230) or s["away"] > .7 * self.left and self.boosts > 1)
            if self.other is None or abs(self.other["away"] - s["away"]) > 250:
                self.log.info("  a refill sign %.0f away, %.0f degrees beside the way back, about %.0f above the ground -> %s",
                              s["away"], math.degrees(aside), height, "that is ours" if fits else "another station")
            if not fits:
                self.other = s
                return False
        elif not self.home and self.sign is None:
            self.other = s
            return False
        self.sign = s
        self.left = s["away"]
        return True

    def _steep(self):
        """How many degrees up the next boost has to go: it brings us about 250 * cos ahead per second and lasts until the
        gas bar is ready again, so close to the wall it has to be steep. Higher than the sign in any case."""
        f = self.f
        rise = f.c.get("refill_height", 620) - self.high
        if self.sign is not None:
            over = self.sign["up"] + f.c.get("refill_over", 130)
            rise = max(over, min(rise, over + 150) if self.home else -999)
        need = math.degrees(math.asin(max(-.2, min(1.0, (rise + 70) / 480))))
        ahead = math.degrees(math.acos(max(0.0, min(1.0, self.left / 560)))) if self.sign is not None else 0
        return max(15, min(80, max(need, ahead)))

    def _boosted(self, now):
        """Is a boost of ours carrying us?"""
        return self.boosts > 0 and now - self.f._boosted_at < 5

    def _fly(self, frame, spears, now):
        """Boost after boost. Between them look at the sign, or for it."""
        f = self.f
        since, flown = now - f._boosted_at, self._boosted(now)
        if flown and since < f.c.get("boost_hold_seconds", 1.0):    # the boost pushes to where we look
            self._see(frame, now)
            f._walk()
            f.safety.sleep(.03)
            return "refill"
        if flown and not self.level:
            self.level = True
            self._look_ahead()
            return "refill"
        guess = self.sign is not None and self.sign.get("guess")
        if self._see(frame, now):
            if flown:
                f._turn_to(self.sign["yaw"])
        elif flown and self.home and not self.measured and (self.sign is None or guess and self._away(now) > 330):
            self.measured = True
            self._measure()
            return "refill"
        if self._over(now):
            self._keep(frame, "over")
            self.log.info("  %s -> grappling down", "no sign and no wall seen, but it should be here" if self.sign is None else
                          "the %s is in reach (%.0f below us, %.0f ahead)" % ("wall" if guess else "sign", -self.sign["up"], self._away(now)))
            self.stage, self.landing, self.hooked = "land", now, -99.0
            self.tried = False
            f._up.clear()
            f._ground_since = f._dist = None    # what we saw under us before does not count any more
            return "refill"
        if not f._gas_ok or self.sign and flown and self.sign["up"] < -450 and since < 6:   # or far too high: sink first
            f._walk()
            f.safety.sleep(.02)
            return "refill"
        if self.boosts >= f.c.get("refill_boosts", 11):
            return self._stop("the station does not come nearer", 60)
        up = self._steep()
        self.boosts += 1
        f._turn_to(self.sign["yaw"] if self.sign else self.way)
        self._keep(frame, "boost%d" % self.boosts)
        self.level = self.measured = False
        self.speed = 235 * math.cos(math.radians(up))
        did = f._boost("  boost %d back, %.0f degrees up (%.0f to go%s)" % (
            self.boosts, up, self.left, ", the %s is %.0f %s us" % ("top" if guess else "sign", abs(self.sign["up"]),
            "above" if self.sign["up"] > 0 else "below") if self.sign else ""), up)
        rise = 480 * math.sin(math.radians(up)) - 70
        self.high = max(20.0, self.high + rise)
        if self.sign:       # where it will be when the next one is due, until we see it again
            self.sign.update(up=self.sign["up"] - rise, at=now)
        else:
            self.left -= self.speed * 2.4
        return did and "refill"

    def _look_ahead(self):
        """Level, or at the sign when it is far below or above us."""
        f, s = self.f, self.sign
        f._turn_to(s["yaw"] if s else self.way)
        f._look_at_pitch(max(math.radians(-60), min(math.radians(60), math.atan2(-s["up"], max(1.0, self.left)))) if s else 0.0)
        f.safety.sleep(.08)

    def _away(self, now):
        s = self.sign
        return s["away"] - self.speed * (now - s["at"])

    def _over(self, now):
        """Can we grapple down now and come out on the wall?"""
        s = self.sign
        if s is None:
            return self.left < -300
        away, up = self._away(now), s["up"]
        return up < -20 and (away < 60 or s["near"] and away < 130) \
            or up < -.65 * away and math.hypot(away, up) < self.f.c.get("refill_reach", 420)

    def _measure(self):
        """No sign to be seen, so: how high are we (straight down), and where does the wall begin (a look down ahead)? The
        numbers under the crosshair tell. Takes up to a second, while the gas bar fills up again."""
        f = self.f
        f._camera_down()
        f._spear.clear()
        f._up.clear()
        begin = time.monotonic()
        f.safety.sleep(.03)
        ground = f._spear.both.ground
        f._watch_numbers(lambda t: ground.good >= 1 and t - begin > .15, .65)
        if ground.at is None or ground.sure < .6:
            self._look_ahead()
            return
        high, wall = ground.n, f.c.get("wall_height", 480)
        if self.boosts > 1 and high < self.high - .6 * wall and self.left < 1500:     # suddenly a lot less: the wall is below us
            self.high = high + wall
            self._wall_at(0.0, high)
            return
        self.high = high
        down = math.radians(35)
        f._look_at_pitch(down)
        f._dist, begin = None, time.monotonic()
        f.safety.sleep(.03)
        f._watch_numbers(lambda t: f._dist is not None and f._dist_at > begin + .04, .3)
        if f._dist is not None and f._dist < .8 * high / math.sin(down) and self.left < 1800:
            self._wall_at(f._dist * math.cos(down) + 60, high - wall)
        self._look_ahead()

    def _wall_at(self, away, above):
        """The numbers say where the wall is: as good as a sign up there, until we see the real one."""
        self.left = away
        self.sign = dict(at=time.monotonic(), yaw=self.way, away=away, up=-above, near=False, guess=True)
        self.log.info("  no sign, but the wall is %.0f ahead and its top %.0f %s us", away, abs(above), "below" if above > 0 else "above")

    def _land(self, frame, spears, now):
        """Grapple to the station, or straight down when we are over it."""
        f = self.f
        label = find_label(frame)
        if label is not None or f._standing(now) or now - self.landing > 6:
            f._stop_moving()
            self._keep(frame, "landed")
            self.log.info("  down after %.1f s%s", now - self.landing, "" if label or f._standing(now) else " (not sure that we stand)")
            self.stage, self.around, self.tilt, self.walls = "look", 0, 0, {}
            f._look_at_pitch(LEVEL)
            if label is None:
                f._turn_to(self.way)
            f.safety.sleep(.3)
            return "refill"
        seen, s = self._see(frame, now), self.sign
        if s and s.get("guess") and self.hooked < 0 and f._pull_since is None and not self.tried:   # one try where it should be
            self.tried, seen = True, True
            s.update(away=max(1.0, self._away(now)), at=now)
        if seen and s["away"] > 40 and s["up"] < -.4 * s["away"] and f._pull_since is None \
                and math.hypot(s["away"], s["up"]) < f.c.get("refill_reach", 420):
            f._turn_to(s["yaw"])                    # the sign floats a bit above the ground there
            f._look_at_pitch(math.atan2(-s["up"] + 15, s["away"]))
            f.safety.sleep(.04)
            f._pull()
            self.hooked = now
            return "refill"
        if seen and s["away"] > 80 and s["up"] > -.35 * s["away"]:      # too low already to come down there
            f._stop_moving()
            self.stage, self.level = "fly", True
            return "refill"
        if now - self.hooked < .6:      # on our way there. Then once more, from nearer it is more exact
            f._watch_numbers(lambda t: None, .05)
            return "refill"
        if self.hooked > 0:
            self.hooked = -99.0
            f._let_go_hooks()
            if s["away"] > 40:
                f._look_at_pitch(min(math.radians(70), math.atan2(-s["up"], max(1.0, s["away"]))))
                f.safety.sleep(.05)
                return "refill"
        if f._pitch < math.radians(78):
            f._camera_down()
            f.safety.sleep(.03)
        if f._dist is not None and f._dist < f.c.get("refill_reach", 420) or f._pull_since is not None:
            f._pull()
        f._watch_numbers(lambda t: f._standing(t) or None)
        return "refill"

    def _look(self, frame, spears, now):
        """On foot: turn around until the label or the sign is there, and walk to the sign."""
        f = self.f
        where = find_label(frame)
        if where is not None:
            self._keep(frame, "label")
            self.log.info("  the gas bottles are here -> pressing %s", f.k["reload"])
            f._stop_moving()
            self.stage, self.pressed = "fill", -99.0
            return "refill"
        seen = self._see(frame, now, 70)
        if not seen and self.around < 4:
            if self.tilt == 0 and f._dist is not None and now - f._dist_at < .1 and f._dist < 500:
                self.walls[round(math.degrees(f._yaw - self.way) / 90) % 4] = f._dist     # 0 = the way we came, 2 = back
            self.around += 1
            f._turn(math.radians(90), 0)
            f.safety.sleep(.15)
            return "refill"
        if not seen:                # straight above or below us?
            self.tilt += 1
            if self.tilt <= 2:
                f._look_at_pitch(math.radians(-65 if self.tilt == 1 else 50))
                self.around = 0
                f.safety.sleep(.15)
                return "refill"
            self.tilt, self.around = 0, 0
            f._look_at_pitch(LEVEL)
            ahead, behind = self.walls.get(0), self.walls.get(2)
            self.walls = {}
            if self.home and self.climbs < 3 and (ahead is None) != (behind is None):   # at the foot of the wall, on this
                self.climbs += 1                                                        # side or on the other one
                self.way += 0 if behind is None else math.pi
                self.high, self.stage, self.level, self.measured = 20.0, "fly", True, True
                self.log.info("  at the foot of the wall, it is %s us -> up again", "ahead of" if ahead else "behind")
                self._wall_at((ahead or behind) + 60, -f.c.get("wall_height", 480))
                self._keep(frame, "foot")
                return "refill"
            self.runs += 1
            if self.runs > 2:
                self._keep(frame, "nothing")
                return self._stop("no gas bottles to be found here", 60)
            f._turn_to(self.way + math.radians(90 if self.runs == 2 else -90))  # along the wall to one side, then the other
            self._steps(11 if self.runs == 1 else 22)
            return "refill"
        s = self.sign
        if s["up"] > 250 or s["away"] > 700 or s["up"] < -250:  # down at the foot of the wall, or beside it: from the air
            self.log.info("  the sign is %.0f away and %.0f above us -> up again", s["away"], s["up"])
            self._keep(frame, "missed")
            self.high, self.stage, self.level, self.measured = 20.0, "fly", True, True
            return "refill"
        self.walks += 1
        if self.walks > 12:
            return self._stop("can't get to the gas bottles", 60)
        f._turn_to(s["yaw"])
        f._look_at_pitch(LEVEL)
        self._steps(max(.4, min(2.5, s["away"] / 45)))
        self.around = self.tilt = 0
        return "refill"

    def _steps(self, seconds):
        """Ahead for a moment, but stop as soon as the label is there (or the fight is over)."""
        f = self.f
        f._walk()
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            f.safety.sleep(.15)
            frame = f.inp.capture.grab()
            if frame is None or vision.player_form(frame, f.cfg) is None or find_label(frame) is not None:
                break
        f._stop_moving()

    def _fill(self, frame, spears, now):
        """One R, then the spears come back one after the other. Press again only when nothing happens."""
        f = self.f
        spears = spears or 0.0
        if spears >= .95 or spears > .8 and self.filled > .2 and now - self.pressed > 1.2:     # full can look like .9
            self.log.info("  refilled after %.0f s -> on as at the start", now - self.since)
            return self._again(now)
        if spears > self.filled + .04:
            self.filled, self.pressed = spears, now     # it is coming
        elif now - self.pressed > 2.0:
            if self.presses >= 5:
                if self.filled > .2:
                    return self._again(now)
                self._keep(frame, "no_R")
                return self._stop("%s does nothing here, there may be none left" % f.k["reload"], 999)      # not again in this mission
            if self.presses:        # a step closer
                where = find_label(frame)
                if where is not None:
                    f._turn_to(f._direction(where[0], where[1], focal(1440))[0])
                f._walk()
                f.safety.sleep(.25)
                f._stop_moving()
            self.presses += 1
            self.pressed = time.monotonic()
            f.inp.tap(f.k["reload"], hold=.05)
        f.safety.sleep(.08)
        return "refill"

    def _again(self, now):
        """The same as at the start of the mission: boosts straight ahead, two backflips, then fight."""
        f = self.f
        self.stage = None
        f._opening = True
        if self.home:
            f._gather, f._gathered = None, False
        f._up.clear()
        f._spear.clear()
        f._idle = f._empty = f._fails = 0
        f._flipped_at = f._fired_at = now
        if not self.home:       # a station in the field: the titans are here
            return f._boost_up("  up again", f.c.get("escape_degrees", 65))
        f._look_at_pitch(0)
        return "refill"

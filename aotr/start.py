"""Every mission begins the same way, before anything else is done (the player, 2026-12-22 01:03):
1. shift lock on (after every RETRY the game starts with it off),
2. zoomed out all the way,
3. how far does the camera turn per mouse unit,
4. look the way the boosts should go. We spawn at another spot of the platform and turned by up to 35 degrees each
   time, so the mountains around the map tell where we look (compass.py)."""
import json
import math
import time

import cv2

from . import calibrate, compass, log

REMEMBER = log.ROOT / "logs" / "camera.json"       # the last camera measurement on this PC
LOCK_UNITS = 300   # how far the mouse moves for the shift lock test: about 19 degrees
STILL = .012       # this share of the picture changed: the camera turned (real pictures: .004 or less when it stands still,
                   # .018 or more when it turned by half a degree)


def _sky(frame):
    """The part above our character, tiny and grey: enough to see whether the camera still turns."""
    H = frame.shape[0]
    grey = cv2.cvtColor(frame[H // 12:H // 2:2, ::2], cv2.COLOR_BGR2GRAY)
    return cv2.resize(grey, (320, 75), interpolation=cv2.INTER_AREA)


def _differ(a, b):
    return float((cv2.absdiff(a, b) > 6).mean()) > STILL


class Start:
    def __init__(self, cfg, cap, inp, safety):
        self.cfg, self.cap, self.inp, self.safety = cfg, cap, inp, safety
        self.c = cfg["combat"]
        self.log = log.get()
        self._turned = None         # degrees that LOCK_UNITS turned us
        self._lag = .05             # seconds until a turn of the camera is completely on the screen
        self._locked = False        # the camera does follow the mouse
        self._remember()

    def _remember(self):
        """Start from what was measured last on this PC. config.json has the value of one PC and one display scaling: on
        2026-12-22 23:17 the measurement failed, and everything was turned a third too little."""
        try:
            with open(REMEMBER) as f:
                x, y = (float(v) for v in json.load(f))
        except (OSError, ValueError, TypeError):
            return
        if .05 < x < 50 and .85 < y / x < 1.15:
            self.c["mouse_units_per_pixel"], self.c["mouse_units_per_pixel_y"] = x, y

    def prepare(self, fresh):
        """fresh = a new mission has just been loaded, so we stand on the start platform."""
        self._shift_lock(fresh)
        self._zoom_out()
        self._measure()
        self._face_the_map(fresh)
        frame = self.cap.grab()
        if frame is not None:
            log.save_frame(frame, "start", ext="jpg", keep=30)

    # -- waiting for the picture -----------------------------------------------
    def _catch_up(self, before=None, patience=1.5):
        """The first picture that shows the turn just made and stands still. before = the picture before the turn, None =
        only wait until nothing moves. Slow PCs, and every PC while a mission still loads, show a turn late. Looking
        after a fixed .15 s they saw the old picture and turned once more: 4 to 25 degrees off the line.
        patience = how long to wait for a turn that does not show at all."""
        began = changed = time.monotonic()
        first = last = None if before is None else _sky(before)
        patience = max(patience, 2.5 * self._lag)
        moved = began if before is None else None       # since when the turn shows
        while True:
            self.safety.sleep(.03)
            frame, now = self.cap.grab(), time.monotonic()
            if frame is None:
                return None
            sky = _sky(frame)
            if last is None or _differ(last, sky):
                changed = now
            if moved is None and _differ(first, sky):
                moved = now
            last = sky
            if moved is None:
                if now - began > patience:
                    return frame
                continue
            late = self._lag if before is None else changed - began
            still = now - changed >= max(.07, .6 * late)
            if still or now - moved > max(.4, 3 * late):    # or there is always something moving
                if still and before is not None:
                    self._lag = max(late, .7 * self._lag)
                return frame

    # -- 1. shift lock ---------------------------------------------------------
    def _follows(self, patience=1.0):
        """Does the camera turn with the mouse? True = shift lock is on."""
        for _ in range(3):
            a = self._catch_up()
            self.inp.move_relative(LOCK_UNITS, 0, max_units=LOCK_UNITS)
            b = None if a is None else self._catch_up(a, patience)
            self.inp.move_relative(-LOCK_UNITS, 0, max_units=LOCK_UNITS)
            if a is None or b is None or a.shape != b.shape or not _differ(_sky(a), _sky(b)):
                return False
            self._catch_up(b, patience)
            t = compass.turned(a, b)
            if t is None or t[0] > -1.5:
                break       # else it turned the other way: that was the end of an earlier test, shown late
        if t is not None and abs(t[0]) < 1.5:
            return False
        if t is not None and t[0] > 4:
            self._turned = t[0]
            return True
        H = a.shape[0]  # too little to see to tell the angle: does the upper half change at all?
        diff = cv2.absdiff(a[H // 12:H // 2, ::4], b[H // 12:H // 2, ::4]).max(axis=2)
        return float((diff > 12).mean()) > .3

    def _shift_lock(self, fresh=False):
        """Checked before and after every press of the key, so it never gets switched off by mistake."""
        self._turned, self._locked = None, False
        for presses in range(5):
            if self._follows(1.0 if presses or not fresh else .3):  # a new mission starts with it off
                self.log.info("shift lock is on%s", " now" if presses else "")
                self._locked = True
                self.log.info("the picture is %.2f s behind the mouse", self._lag)
                return True
            if presses < 4:
                self.log.info("shift lock is off -> switching it on")
                self.inp.tap(self.cfg["keys"]["lock"])
                self.safety.sleep(.3)
        self.log.warning("the camera does not follow the mouse, even after pressing the shift lock key")
        if fresh:   # too little to see to tell. A mission begins with it off, so one press more and it is on
            self.inp.tap(self.cfg["keys"]["lock"])
            self.safety.sleep(.3)
        return False

    # -- 2. zoom ---------------------------------------------------------------
    def _zoom_out(self):
        notches = self.c.get("zoom_out_notches", 25)
        if notches:
            before = self.cap.grab()
            self.inp.scroll(-notches)
            self.safety.sleep(.1)
            self._catch_up(before, .3)
            self.log.info("zoomed out")

    # -- 3. mouse units per pixel ----------------------------------------------
    def _known(self):
        x, y = self.c["mouse_units_per_pixel"], self.c.get("mouse_units_per_pixel_y")
        # until 2026-12-22 a failed measurement could save a third too much here: every boost went too steeply up
        return x, y if y and .85 < y / x < 1.15 else x * calibrate.UP_DOWN

    def _measure(self):
        """Every aim depends on it. The turn of the shift lock test is enough as long as it says about the same as last
        time; else measure carefully."""
        quick, known = self._quick(), self._known()
        apart = lambda a, b: max(max(x / y, y / x) for x, y in zip(a, b))
        r = quick
        if r is None or apart(r, known) > 1.15:
            r = self._careful() or self._careful()      # the first one can fail, e.g. while the game still loads
            if r is not None and apart(r, known) > 1.4 and not (quick and apart(r, quick) < 1.15):
                # moving clouds and titans can fool it (2026-12-22 00:09: 2.3 instead of 0.85). Your mouse speed rarely changes
                self.log.info("  %.2f / %.2f is far from the last time (%.2f / %.2f): measuring again", *r, *known)
                again = self._careful()
                r = again if again is not None and apart(again, r) < 1.15 else None
            if r is None and quick and apart(quick, known) < 2:
                r = quick                               # better than an old value
        self.c["mouse_units_per_pixel"], self.c["mouse_units_per_pixel_y"] = r or known
        if r is None:
            self.log.warning("could not measure the camera (is shift lock on?) - using %.3f / %.3f", *known)
            return
        self.log.info("camera measured: %.3f mouse units per pixel left/right, %.3f up/down", *r)
        try:
            REMEMBER.parent.mkdir(exist_ok=True)
            with open(REMEMBER, "w") as f:
                json.dump([round(float(v), 4) for v in r], f)
        except OSError:
            pass

    def _quick(self):
        """Left/right from the shift lock test; up/down always has the same proportion to it."""
        if self._turned is None:
            return None
        frame, (x, y) = self.cap.grab(), self._known()
        if frame is None:
            return None
        now = LOCK_UNITS / (math.radians(self._turned) * calibrate.focal(frame.shape[0]))
        return now, y * now / x

    def _careful(self):
        settle = min(1.0, max(.15, 1.5 * self._lag))
        return calibrate.measure(self.cap, self.inp, self.safety, say=lambda m: self.log.info("  %s", m), settle=settle)

    # -- 4. direction ----------------------------------------------------------
    def _turn(self, right, down, patience=1.5):
        """Turn and wait until it can be seen. patience = less when it may be impossible to turn any further."""
        frame = self.cap.grab()
        f = calibrate.focal(1440 if frame is None else frame.shape[0])
        x, y = self._known()
        self.inp.move_relative(math.radians(right) * f * x, math.radians(down) * f * y, max_units=3000, pause=.002)
        if frame is not None:
            self._catch_up(frame, patience if self._locked else .3)

    def _face_the_map(self, fresh):
        """Turn until the mountains are where they should be. When they can't be recognized, look a little to both sides:
        gas tanks or a wall can stand in front of them."""
        name = self.c.get("compass")
        if not name:
            return
        want, here = self.c.get("start_degrees", 0), 0.0    # here = how far we have turned since the first picture
        there, sure = None, False                           # the right direction, measured like here
        guess = None                                        # Shiganshina: the gate was probably there
        sides = [-25, 25, -50, 50] if fresh else []
        leveled = False
        for _ in range(16):
            frame = self.cap.grab()
            # a new mission starts 4 degrees up and never turned far away: everything else is a mistake
            seen = compass.get(name).look(frame, 8 if fresh else 16) if frame is not None else None
            if seen and (not fresh or compass.SPAWN[0] < seen[0] - here < compass.SPAWN[1]):
                right, down, score, certain = seen
                target = here + want - right
                if certain or there is not None and abs(target - there) < 2.5:  # not so clear, but twice the same
                    there, sure = target, True
                    if abs(right - want) < 1 and abs(down) < 1:
                        self.log.info("looking the right way (%.1f degrees off, %.0f %% sure)", right - want, 100 * score)
                        return
                    self.log.info("we look %.0f degrees too far to the %s and %.0f too far %s -> turning back",
                                  abs(right - want), "right" if right > want else "left", abs(down), "down" if down > 0 else "up")
                    self._turn(want - right, -down)
                    here = target
                    continue
                if not sure and there is None:
                    self.log.info("these could be the mountains (%.0f %% sure): looking there", 100 * score)
                    there = target
                    if name == "gate" and guess is None and -6 < target < 30:   # we always start looking nearly at it
                        guess = target
                    self._turn(want - right, -down)
                    here = target
                    continue
            if sure:    # recognized before, only from here something is in the way
                if abs(there - here) > .1:
                    self._turn(there - here, 0)
                self.log.info("looking the right way (as far as we turned)")
                return
            there = None
            if not sides:
                if leveled or not fresh:
                    break
                self.log.info("nothing we know -> levelling the camera")   # it may look far up or down
                self._turn(-here, 100, .5)
                self._turn(0, 100, .5)
                self._turn(0, -80)
                here, leveled, sides = 0.0, True, [-25, 25, -50, 50] if name != "gate" else [10]
                continue
            side = sides.pop(0)
            self._turn(side - here, 0)
            here = side
        if guess is not None:
            self._turn(guess - here, 0)
            self.log.info("the gate was probably %.0f degrees to the right -> that way", guess)
            return
        if here:
            self._turn(-here, 0)
        frame = self.cap.grab()
        if frame is not None:
            log.save_frame(frame, "fail_direction", ext="jpg", keep=10)
        best = getattr(compass.get(name), "best", None)
        if best:
            self.log.info("  the best guess was %.0f to the right, %.0f down (%.0f %% sure, %.0f %% more than the next one)",
                          best[0], best[1], 100 * best[2], 100 * best[3])
        self.log.warning("the mountains don't tell which way we look -> starting straight ahead, looking again in the air")

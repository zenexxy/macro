"""Every mission begins the same way, before anything else is done (the player, 2026-12-22 01:03):
1. shift lock on (after every RETRY the game starts with it off),
2. zoomed out all the way,
3. how far does the camera turn per mouse unit,
4. look the way the boosts should go. We spawn at another spot of the platform and turned by up to 35 degrees each
   time, so the mountains around the map tell where we look (compass.py)."""
import math

import cv2

from . import calibrate, compass, log

LOCK_UNITS = 300   # how far the mouse moves for the shift lock test: about 19 degrees


class Start:
    def __init__(self, cfg, cap, inp, safety):
        self.cfg, self.cap, self.inp, self.safety = cfg, cap, inp, safety
        self.c = cfg["combat"]
        self.log = log.get()
        self._turned = None         # degrees that LOCK_UNITS turned us
        self._maps = {}

    def prepare(self, fresh):
        """fresh = a new mission has just been loaded, so we stand on the start platform."""
        self._shift_lock()
        self._zoom_out()
        self._measure()
        self._face_the_map(fresh)
        frame = self.cap.grab()
        if frame is not None:
            log.save_frame(frame, "start", ext="jpg", keep=30)

    # -- 1. shift lock ---------------------------------------------------------
    def _follows(self):
        """Does the camera turn with the mouse? True = shift lock is on."""
        a = self.cap.grab()
        self.inp.move_relative(LOCK_UNITS, 0, max_units=LOCK_UNITS)
        self.safety.sleep(.15)
        b = self.cap.grab()
        self.inp.move_relative(-LOCK_UNITS, 0, max_units=LOCK_UNITS)
        self.safety.sleep(.15)
        if a is None or b is None or a.shape != b.shape:
            return False
        t = compass.turned(a, b)
        if t is not None and abs(t[0]) < 1.5:
            return False
        if t is not None and t[0] > 4:
            self._turned = t[0]
            return True
        H = a.shape[0]  # too little to see to tell the angle: does the upper half change at all?
        diff = cv2.absdiff(a[H // 12:H // 2, ::4], b[H // 12:H // 2, ::4]).max(axis=2)
        return float((diff > 12).mean()) > .3

    def _shift_lock(self):
        """Checked before and after every press of the key, so it never gets switched off by mistake."""
        self._turned = None
        for presses in range(5):
            if self._follows():
                self.log.info("shift lock is on%s", " now" if presses else "")
                return True
            if presses < 4:
                self.log.info("shift lock is off -> switching it on")
                self.inp.tap(self.cfg["keys"]["lock"])
                self.safety.sleep(.3)
        self.log.warning("the camera does not follow the mouse, even after pressing the shift lock key")
        return False

    # -- 2. zoom ---------------------------------------------------------------
    def _zoom_out(self):
        notches = self.c.get("zoom_out_notches", 25)
        if notches:
            self.inp.scroll(-notches)
            self.safety.sleep(.3)
            self.log.info("zoomed out")

    # -- 3. mouse units per pixel ----------------------------------------------
    def _known(self):
        x = self.c["mouse_units_per_pixel"]
        return x, self.c.get("mouse_units_per_pixel_y") or x / .77

    def _measure(self):
        """Every aim depends on it. The turn of the shift lock test is enough as long as it says about the same as last
        time; else measure carefully."""
        r, known = self._quick(), self._known()
        apart = lambda a, b: max(max(x / y, y / x) for x, y in zip(a, b))
        if r is None or apart(r, known) > 1.15:
            r = self._careful()
            if r is not None and apart(r, known) > 1.4:
                # moving clouds and titans can fool it (2026-12-22 00:09: 2.3 instead of 0.85). Your mouse speed rarely changes
                self.log.info("  %.2f / %.2f is far from the last time (%.2f / %.2f): measuring again", *r, *known)
                again = self._careful()
                r = again if again is not None and apart(again, r) < 1.15 else None
        if r is None:
            self.log.warning("could not measure the camera (is shift lock on?) - using %.3f / %.3f", *known)
        else:
            self.c["mouse_units_per_pixel"], self.c["mouse_units_per_pixel_y"] = r
            self.log.info("camera measured: %.3f mouse units per pixel left/right, %.3f up/down", *r)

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
        return calibrate.measure(self.cap, self.inp, self.safety, say=lambda m: self.log.info("  %s", m), settle=.15)

    # -- 4. direction ----------------------------------------------------------
    def _turn(self, right, down):
        frame = self.cap.grab()
        f = calibrate.focal(1440 if frame is None else frame.shape[0])
        x, y = self._known()
        self.inp.move_relative(math.radians(right) * f * x, math.radians(down) * f * y, max_units=3000, pause=.002)
        self.safety.sleep(.15)

    def _face_the_map(self, fresh):
        name = self.c.get("compass")
        if not name:
            return
        if name not in self._maps:
            self._maps[name] = compass.Compass(name)
        want = self.c.get("start_degrees", 0)
        circle = 0          # 60 degrees each, when we look at nothing we know
        for _ in range(12):
            frame = self.cap.grab()
            seen = self._maps[name].look(frame) if frame is not None else None
            if seen is None:
                if not fresh or circle == 6:
                    break
                circle += 1
                self._turn(60, 0)
                continue
            right, down, score = seen
            if abs(right - want) < 1 and abs(down) < 1:
                self.log.info("looking the right way (%.1f degrees off, %.0f %% sure)", right - want, 100 * score)
                return
            self.log.info("we look %.0f degrees too far to the %s and %.0f too far %s -> turning back",
                          abs(right - want), "right" if right > want else "left", abs(down), "down" if down > 0 else "up")
            self._turn(want - right, -down)
        self.log.warning("the mountains don't tell which way we look -> starting straight ahead")

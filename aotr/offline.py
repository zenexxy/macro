"""The connection is gone: Roblox itself puts a box in the middle of the window ("Disconnected ... please reconnect
(Error Code: 277)", with the buttons Leave and Reconnect). The game's bars stay on screen behind it, so without this the
macro would go on fighting a frozen picture. Nothing but the picture is read, as everywhere.
A dark box floating in the middle is found by colour (under 1 ms) and then read. In case the box looks different one
day, the middle is also read every 15 seconds in the background."""
import re
import threading
import time

import cv2
import numpy as np

from . import log, vision
from .capture import HIGH, SCREEN

WORDS = ("DISCONNECTED", "RECONNECT", "CONNECTION", "ERROR", "CODE", "TELEPORT", "KICKED")  # two of them = the box
BUTTONS = ("RECONNECT", "RETRY", "OK")      # the one to press; Leave / Cancel would close the game
OTHER_BUTTONS = ("LEAVE", "CANCEL", "CLOSE", "EXIT")
# Not a bad connection: kicked (267, 268), logged in on another device (264, 273), security check (272).
# Then the macro does not come back by itself, you decide.
STAY_OUT = {"264", "267", "268", "272", "273"}


class Offline:
    def __init__(self, cfg, reader):
        self.cfg, self.reader = cfg, reader
        self.log = log.get()
        self.last = None            # what the box says: {text, code, stay_out, button}, None = connected
        self._read_at = time.monotonic()
        self._wait = 0.0            # a dark box that is not Roblox's is read less and less often
        self._thread, self._hint = None, False

    # -- finding the box ---------------------------------------------------------
    @staticmethod
    def _middle(shape):
        """(x0, y0, x1, y1) of the part of the window the box is in. It has the same size in pixels in every window,
        so on a smaller screen, whose pictures are made bigger, it is bigger."""
        H, W = shape[:2]
        k = max(1, HIGH / SCREEN[0])
        w, h = min(.9 * W, max(760 * k, .3 * W)), min(.9 * H, max(520 * k, .36 * H))
        return int((W - w) / 2), int((H - h) / 2), int((W + w) / 2), int((H + h) / 2)

    def box(self, frame):
        """Window fractions [x, y, w, h] of a plain dark box floating in the middle, or None."""
        H, W = frame.shape[:2]
        spot = frame[H // 2 - 50:H // 2 + 50:2, W // 2 - 150:W // 2 + 150:2].reshape(-1, 3).astype(np.int16)
        colour = np.median(spot, axis=0)
        if not 12 <= colour.max() <= 110 or colour.max() - colour.min() > 18:
            return None
        if (np.abs(spot - colour).max(axis=1) <= 6).mean() < .45:
            return None
        x0, y0, x1, y1 = self._middle(frame.shape)
        low, high = np.clip(colour - 7, 0, 255), np.clip(colour + 7, 0, 255)
        plain = cv2.inRange(frame[y0:y1, x0:x1], low, high)
        plain = cv2.morphologyEx(plain, cv2.MORPH_CLOSE, np.ones((9, 41), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(plain)
        if n < 2:
            return None
        x, y, w, h, area = st[1 + int(np.argmax(st[1:, 4]))]
        floating = x > 3 and y > 3 and x + w < x1 - x0 - 3 and y + h < y1 - y0 - 3
        if not floating or w < 240 or h < 90 or area < .55 * w * h:
            return None
        return [float(v) for v in ((x0 + x) / W, (y0 + y) / H, w / W, h / H)]

    # -- reading it --------------------------------------------------------------
    def _find(self, frame, box):
        H, W = frame.shape[:2]
        if box is None:
            x0, y0, x1, y1 = self._middle(frame.shape)
            box = [x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H]
        words = self.reader.words(frame, box)
        said = [w for w, _, _ in words]
        if sum(vision._hit(k, said) for k in WORDS) < 2:
            return None
        text = " ".join(dict.fromkeys(said))
        code = re.search(r"CODE\W*(\d{3})\b", text) or re.search(r"\b(2[5-9]\d|5\d\d|7[67]\d)\b", text)
        code = code.group(1) if code else None
        stay_out = code in STAY_OUT or vision._hit("KICKED", said) or "SAME" in said and vision._hit("ACCOUNT", said)
        return dict(text=text, code=code, stay_out=bool(stay_out), button=self._button(frame, box, words))

    def _button(self, frame, box, words):
        """Centre of Reconnect (or Retry / OK). The message says "please reconnect" too, so the word has to stand alone
        in its line or next to Leave."""
        H, W = frame.shape[:2]
        for name in BUTTONS:
            same = (lambda w: w == name) if len(name) < 5 else (lambda w: name in w or vision._close(name, w))
            at = [(cy, cx) for w, cx, cy in words if same(w) and not any(
                abs(cy - y) * H < 12 and not same(o) and not vision._hit(o, OTHER_BUTTONS) for o, _, y in words)]
            if at:
                return max(at)[1], max(at)[0]
        # the filled (white) button on its own
        x0, y0, x1, y1 = vision.region_px(frame.shape, box)
        light = (frame[y0:y1, x0:x1].min(axis=2) > 150).astype(np.uint8)
        light = cv2.morphologyEx(light, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        for x, y, w, h, a in cv2.connectedComponentsWithStats(light)[2][1:]:
            if w > 60 and 20 < h < 110 and w > 1.6 * h and a > .7 * w * h:
                part = [(x0 + x) / W, (y0 + y) / H, w / W, h / H]
                said = [t for t, _, _ in self.reader.words(frame, part)]
                if any(vision._hit(name, said) for name in BUTTONS):
                    return part[0] + part[2] / 2, part[1] + part[3] / 2
        return None

    def read(self, frame, box=None):
        self.last = self._find(frame, box)
        self._read_at = time.monotonic()
        self._wait = 0 if self.last else min(20, 2 * self._wait or 2)
        return self.last

    # -- every picture -----------------------------------------------------------
    def check(self, frame):
        """What Roblox's box says, or None when it is not there. Costs nearly nothing while connected."""
        if not self.cfg["mission"].get("rejoin", True):
            return None
        box, age = self.box(frame), time.monotonic() - self._read_at
        if self.last:
            return self.last if age < 1.5 else self.read(frame, box)
        if self._hint or box and age > self._wait:
            self._hint = False
            return self.read(frame, box)
        if box is None:
            self._wait = 0
        if age > self.cfg["mission"].get("rejoin_look_seconds", 15):
            self._read_at = time.monotonic()
            self._look_behind(frame)
        return None

    def _look_behind(self, frame):
        """Read the middle without holding up the fight."""
        if self._thread is not None and self._thread.is_alive():
            return

        def job(f=frame.copy()):
            try:
                self._hint = self._find(f, None) is not None
            except Exception as exc:
                self.log.warning("connection check failed: %s", exc)
        self._thread = threading.Thread(target=job, daemon=True)
        self._thread.start()

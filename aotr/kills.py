"""The kill counter of the game: "Slay Titans [48/49]" under OBJECTIVES, read in the background about once a second."""
import re
import threading
import time

import cv2

from . import log, vision

LINE = [.856, .222, .134, .021]    # the first line under OBJECTIVES
SECOND = .0397      # the next line is that much further down
SLIPS = str.maketrans({"I": "1", "L": "1", "|": "1", "O": "0", "S": "5", "B": "8", "Z": "2"})


def parse(text):
    """(killed, all) out of what was read, or None."""
    m = re.search(r"([0-9ILOSBZ]{1,3})\s*/\s*([0-9ILOSBZ]{1,3})\s*[\])|]?\s*$", text.upper().strip())
    if not m:
        return None
    a, b = (int(g.translate(SLIPS)) for g in m.groups())
    return (a, b) if 0 < b < 400 and a <= b else None


def read(line, high, tesseract, slay=False):
    """line = that part of the picture, high = how many lines the whole picture has. The white letters black on white.
    slay = it only counts when it says "Slay Titans"; other goals can stand there too."""
    pale = line.min(axis=2)
    k = 2 * 1440 / high
    pale = cv2.resize(pale, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    text = cv2.copyMakeBorder(255 - cv2.inRange(pale, 150, 255), 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
    text = tesseract.image_to_string(text, config="--psm 7")
    return parse(text) if not slay or re.search(r"[S5][LI1|]\s?[AR4][YV]", text.upper()) else None


class Kills:
    def __init__(self, reader=None):
        self.reader = reader
        self.log = log.get()
        self._thread = None
        self.reset()

    def defend(self):
        """Shiganshina, second part: the first line is "Defend HQ [2/5]" now. Only when that is done, "Slay Titans [66/72]"
        appears below it; until then nobody knows how many are left."""
        self.reset()
        self.second = True

    def reset(self):
        """A new mission."""
        self.second = False
        self.done = self.all = None     # killed so far, and how many there are
        self.changed_at = None          # when the last kill was counted
        self._maybe = None
        self._new, self._asked_at = [], -99.0
        self._text, self._sure = None, False    # how the line looked when it was read last, and whether that was clear
        self._mission = object()        # what was read in the mission before does not count

    @property
    def left(self):
        """How many are still alive, or None when it could not be read yet."""
        return None if self.done is None else self.all - self.done

    def idle(self, now):
        """Seconds since the last kill (0 = not known)."""
        return now - self.changed_at if self.changed_at is not None else 0.0

    def look(self, frame, every=1.0):
        """Call it with every picture; it reads one now and then."""
        now = time.monotonic()
        while self._new:
            mission, seen = self._new.pop(0)
            if mission is self._mission:
                self._take(seen, now)
        if self.reader is None or now - self._asked_at < every or self._thread is not None and self._thread.is_alive():
            return
        self._asked_at = now
        # only the line itself is copied: the job must not wait for or hold on to a whole picture
        line = vision.crop(frame, [LINE[0], LINE[1] + SECOND * self.second] + LINE[2:]).copy()
        text = cv2.inRange(line, (150, 150, 150), (255, 255, 255))
        if self._sure and self._text.shape == text.shape and cv2.countNonZero(cv2.absdiff(text, self._text)) <= 4:
            return  # still the same: starting Tesseract is the most expensive thing we do
        self._text, self._sure = text, False
        high = frame.shape[0]

        def job(mission=self._mission, slay=self.second):
            try:
                self._new.append((mission, read(line, high, self.reader.t, slay)))
            except Exception as exc:
                self.log.warning("kill counter: %s", exc)
        self._thread = threading.Thread(target=job, daemon=True)
        self._thread.start()

    def _take(self, seen, now):
        """The number of titans never changes during a mission and the kills only go up; everything else is misread."""
        if seen is None:
            return
        done, total = seen
        if total != self.all:
            if self._maybe is None or self._maybe[1] != total:
                self._maybe = seen
                return
            self.all, self.done, self.changed_at, self._maybe = total, done, now, None
        else:
            if done > self.done:
                self.done, self.changed_at = done, now
            self._sure = done == self.done

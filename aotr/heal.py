"""An injury after the mission (more damage taken, slower health): HEAL below the end panel, HEAL in the list INJURIES, YES to
the question, and back to the end panel. It costs a bit of gold.
Only the button below the end panel (2026-12-25 05:10) and a picture of the list were ever seen, not how the list goes away.
So everything here has a limit, and runner.py joins the game again when the end panel does not come back."""
import time

from . import log, vision
from .menu import NOWHERE, _like, dialog

SECONDS, QUIET = 45, 12         # for all of it, and without anything we know on the screen
MOST = {"HEAL": 3, "HEAL in the list": 6, "YES": 4, "NO": 2, "the way back": 4}     # clicks
NOT_OURS = "LEAVE", "LOBBY", "MENU", "TUTORIAL", "ROBUX", "GEMS"      # a question with one of these gets a NO
BACK = "BACK", "CLOSE", "EXIT", "DONE", "CONTINUE"


def button(found, *words):
    """Centre of the first gold button with one of the words, or None. found = Reader.buttons. The letters often cut a
    button in two (HE + AL), so neighbours in a row are put together."""
    found = sorted(found, key=lambda b: (round(b[2], 2), b[1]))
    for i, (text, x, y) in enumerate(found):
        if text in words:
            return float(x), float(y)
        for more, x2, y2 in found[i + 1:]:
            if text + more in words and abs(y2 - y) < .01 and 0 < x2 - x < .08:
                return float(x + x2) / 2, float(y)
    return None


class Heal:
    def __init__(self, cfg, inp, safety, reader):
        self.cfg, self.inp, self.safety, self.reader = cfg, inp, safety, reader
        self.log = log.get()
        self.missed, self.off = 0, False
        self.begin()

    def begin(self):
        self.since = self.seen = time.monotonic()   # seen = something we know was there
        self.at = self.since - 2.5      # the first click after 1.5 s: until then the rewards fade in
        self.clicks, self.gone, self.saved = {}, 0, set()

    def wanted(self, frame):
        return self.cfg["mission"].get("heal", True) and not self.off and vision.heal_button(frame) is not None

    def pause(self, seconds):
        self.since, self.seen = self.since + seconds, self.seen + seconds

    def step(self, frame):
        """One look and at most one click. None = not done yet, "healed", "no" = still injured, but the end panel is there,
        "lost" = the end panel did not come back."""
        said = self._step(frame)
        if said == "healed":
            self.missed = 0
            self.log.info("heal: the injury is healed (%.0f s)", time.monotonic() - self.since)
        elif said:
            self.missed += 1
            self.off = said == "lost" or self.missed >= 2
            self._save(frame, "over")
            self.log.warning("heal: it did not work%s%s", ", and the end panel is gone" if said == "lost" else "",
                             " -> no more healing until the next START" if self.off else "")
        return said

    def _step(self, frame):
        now = time.monotonic()
        y = dialog(frame)
        if y is not None:
            self.seen = now
            return self._question(frame, (.4527, y), (.5473, y)) if now - self.at > 1.5 else self._late(now)
        end = vision.end_screen(frame)
        if end:
            self.seen = now
            point = vision.heal_button(frame)
            if end == "starting":
                return "no"
            if point is None:       # a few looks: it is dark for a moment when it was clicked
                self.gone += 1
                return None if self.gone < 4 else "healed" if self.clicks else "no"
            self.gone = 0
            if self.clicks.get("NO"):       # asked again it would be the same question
                return "no"
            if now - self.at > 4:   # the list or the question needs a moment
                return self._click("HEAL", point, frame) or self._late(now)
            return self._late(now)
        self.gone = 0
        if now - self.at < 1.5:
            return self._late(now)
        found = self.reader.buttons(frame)
        for what, words in (("YES", ("YES",)), ("HEAL in the list", ("HEAL",)), ("the way back", BACK)):
            point = button(found, *words)
            if point and self.clicks.get(what, 0) < MOST[what]:
                self.seen = now
                if what == "YES":
                    return self._question(frame, button(found, "NO"), point)
                return self._click(what, point, frame)
        self._save(frame, "unknown")
        return self._late(now)

    def _late(self, now):
        if now - self.since < SECONDS and now - self.seen < QUIET:
            return None
        return "lost"

    def _question(self, frame, no, yes):
        words = [w for w, _, _ in self.reader.words(frame, [.3, .34, .4, max(.06, yes[1] - .02 - .34)])]
        self.log.info("heal: question: %s", " ".join(words))
        ours = not any(_like(k, w) for k in NOT_OURS for w in words if len(w) > 3)
        if not ours or self.clicks.get("YES", 0) >= MOST["YES"]:     # or YES does nothing, for example without enough gold
            return self._click("NO", no, frame) if no else "lost"
        return self._click("YES", yes, frame)

    def _click(self, what, point, frame):
        n = self.clicks.get(what, 0) + 1
        if n > MOST[what]:
            return "no" if what == "HEAL" else "lost"
        self._save(frame, what.split()[-1])
        self.clicks[what] = n
        self.log.info("heal: %s%s", what, "" if n == 1 else " again (%d)" % n)
        if self.inp.click_at(*point, sure=True) is False:
            self.log.info("shift lock holds the cursor in the middle -> switching it off for the click")
            self.inp.tap(self.cfg["keys"]["lock"])
            self.safety.sleep(.3)
            self.inp.click_at(*point)
        self.at = time.monotonic()
        self.safety.sleep(.25)
        self.inp.point_at(*NOWHERE)     # a button is dark while the cursor is on it
        return None

    def _save(self, frame, name):
        """One picture of everything new: the list and the question were never recorded."""
        if name not in self.saved:
            self.saved.add(name)
            log.save_frame(frame, "heal_" + name, ext="jpg", keep=6)

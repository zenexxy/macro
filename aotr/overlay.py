"""The strip over the game: what the macro is doing right now, how long it runs and what the missions gave.

The macro's own pictures of the screen show the strip too. So it only stands at the top in the middle (SPOT), the one place
nothing is ever read from (checked with 25 readers on 167 pictures of 2026-12-24), and nothing in it is gold, because gold is
how the macro finds buttons and bars. Clicks go through it, and Roblox stays in front.

Only looks at the macro (its log and its state), never tells it anything.
"""
import logging
import re
import sys
import threading
import time
import tkinter as tk
from tkinter import font as tkfont

from . import rewards

IS_WINDOWS = sys.platform == "win32"
SPOT = .15, .85, .045       # left, right and lower end of the place it may use, as shares of the window
BACK, TEXT, FAINT = "#14161b", "#f1f3f5", "#8f96a6"
GOING, STOPPED = "#51cf66", "#ff6b6b"

# -- what it is doing ------------------------------------------------------------
# (line of the log, what the strip says, for how many seconds unless something else comes first)
SAYS = [(re.compile(p), text, seconds) for p, text, seconds in (
    (r"started - ", "Starting", 5),
    (r"Roblox is \d+x|screen: \S+ Hz", "Looking at your screen", 5),
    (r"the new mission is loaded", "Mission loaded", 5),
    # the start of a mission
    (r"shift lock is off", "Turning shift lock on", 8),
    (r"shift lock is on", "Shift lock is on, zooming out", 8),
    (r"the camera does not follow the mouse", "Shift lock not seen, going on", 8),
    (r"zoomed out", "Measuring the camera", 25),
    (r"camera measured|could not measure the camera", "Looking for the direction", 15),
    (r"we look \d+ degrees|these could be the mountains", "Turning the camera", 8),
    (r"nothing we know", "Levelling the camera", 8),
    (r"looking the right way", "Looking the right way", 2),
    (r"the gate was probably|the mountains don't tell", "Starting straight ahead", 2),
    # the way to the titans
    (r"gathering: ", "Gathering the titans", 2),
    (r"boost (\d+) of (\d+) to them", r"Boost \1 to more titans", 2),
    (r"boost (\d+) of (\d+)", r"Boost \1 of \2", 2.5),
    (r"the boost did not go off", "Boosting again", 1.5),
    (r"in the air: we look", "Correcting the direction", 1.5),
    (r"backflip: (\d) of (\d) after", r"Backflip \1 of \2", 1.5),
    (r"gathering done", "Titans gathered, looking down", 1.5),
    # the fight
    (r"spear \(M1\)", "Throwing a spear", 1.5),
    (r"the spear is on its way", "Spear is flying", 1),
    (r"M1 did not throw", "Throwing the spear again", 1.5),
    (r"skill (\w+) did not go off", r"Skill \1 did not go off", 1.5),
    (r"skill (\w+) ", r"Using skill \1", 1.5),
    (r"backflip: up, to transform", "Backflip, then transforming", 1.5),
    (r"backflip", "Backflip", 1.2),
    (r"on the ground|down on the ground", "On the ground, boosting up", 1.5),
    (r"nobody left below us", "Looking for more titans", 2),
    (r".*none in sight -> looking for them", "Looking for the last titans", 2),
    (r"there is one, ", "Found a titan", 1.5),
    (r"it is near -> waiting", "Waiting for a titan", 3),
    (r"boost towards it|it is near, but", "Boosting to a titan", 2),
    (r"no gas left", "Out of gas, on the ground", 3),
    (r"a titan holds us", "Grabbed, breaking free", 3),
    (r"free again", "Free again", 1.5),
    # the transformation
    (r"shift bar .* saving the shift", "Saving the titan form", 3),
    (r"shift bar .*(?:pressing|transforming)", "Transforming", 2),
    (r"the transformation did not start", "Transforming, once more", 2),
    (r"it started ", "Waiting for the titan form", 3),
    (r"no titan form after", "No titan form, going on", 2),
    (r"now in titan form", "In titan form", 2),
    (r"now back on the gear", "Back on the gear", 2),
    (r"Colossal: .*?move (\w+) with", r"Titan skill \1", 2.5),
    (r"skipping the cutscene", "Skipping the cutscene", 3),
    # between the missions
    (r"mission over", "Mission over", 3),
    (r"clicked RETRY", "Pressing RETRY", 3),
    (r"RETRY pressed", "Waiting for the next mission", 6),
    (r"heal: ", "Healing the injury", 3),
    (r"retry \d+ of \d+ is due|another difficulty or other", "Leaving to the menu", 5),
    (r"menu: page ", "In the menu", 2),
    (r"menu: back in the game", "Connected again", 3),
    (r"menu: (?:CREATE|START)\b", "Starting the mission", 6),
    (r"menu: (?:map|game mode|difficulty|OBJECTIVES|REWARDS)", "Choosing the mission", 4),
    (r"menu: (?:modifier|MODIFIERS)", "Setting the modifiers", 4),
    (r"menu: Reconnect", "Reconnecting", 8),
    (r"menu: ", "Going through the menu", 3),
    (r"the connection is gone", "Connection lost, rejoining", 10),
    (r"mission not done after", "Took too long, joining again", 10),
    (r"opening the game", "Opening the game again", 30),
    (r"failure \d+/\d+", "Got stuck, trying again", 4),
)]
# what it says when no line of the log is fresh: from what the fight did last (Combat.last_action) ...
FIGHT = {"hover": "Looking down, waiting", "pull": "Grappling down to the titans", "rise": "Flying up",
         "gather": "Flying across the map", "no_hud": "Waiting for the game", "washed_out": "Blinded, waiting",
         "shift": "Transforming", "shifting": "Waiting for the titan form", "titan_wait": "Titan form, waiting",
         "titan_attack": "Titan form, fighting", "aim": "Titan form, walking", "hunt": "Looking for the last titans",
         "search": "Looking for titans", "grabbed": "Grabbed, breaking free", "wait": "Waiting", "wall": "Climbing a wall",
         "fly": "Flying to the titans", "move": "Flying to the titans", "explore": "Flying to the titans", "launch": "Boosting up",
         "boost": "Boosting", "backflip": "Backflip", "attack": "Attacking"}
# ... or from the screen it is on (Runner.state)
SCREEN = {"MISSION_END": "Mission over", "LOADING": "Loading the mission", "MENU": "In the menu", "HEAL": "Healing the injury"}
LOADS, NO_MISSION = "Waiting for the mission to load", "Waiting for a mission"


class Doing(logging.Handler):
    """Listens to the log of the macro and says in a few words what is going on."""

    def __init__(self, totals):
        super().__init__(logging.INFO)
        self.totals = totals
        self.last = "Starting", time.monotonic() + 5

    def emit(self, record):
        try:
            line = record.getMessage().strip()
            self.totals.heard(line)
            for pattern, text, seconds in SAYS:
                m = pattern.match(line)
                if m:
                    self.last = m.expand(text), time.monotonic() + seconds
                    return
        except Exception:       # the macro never stumbles over its own strip
            pass

    def text(self, runner):
        said, until = self.last
        if runner is None or time.monotonic() < until:
            return said
        if runner.state != "IN_MISSION":
            return SCREEN.get(runner.state, NO_MISSION)
        if runner._new_mission:
            return LOADS
        return FIGHT.get(runner.combat.last_action, "Fighting")


# -- what the missions gave --------------------------------------------------------
class Totals:
    """Everything since START. The end panel is read twice in the background (rewards.py for the amounts, runner.py for the
    log), so the results come in a moment after the mission and from several threads."""
    NAMES = {"Gold": "gold", "Gems": "gems", "Scroll": "scrolls", rewards.FRAGMENT: "fragments",
             "Legendary perk": "legendary", "Mythical perk": "mythical"}

    def __init__(self):
        self.lock = threading.Lock()
        self.results = {}       # run -> "completed" or "failed"
        self.given_up = 0       # missions that took too long: the macro left them, so they have no end panel
        self.got = dict.fromkeys(self.NAMES.values(), 0)
        self.unread = set()     # what had an amount that could not be read: it is at least what we show
        self.rough = set()      # what has a guess in it: it is about what we show
        self.over = {}          # run -> when it was over
        self.read = set()       # the runs whose rewards were read

    def heard(self, line):
        """A line of the log."""
        m = re.match(r"run (\d+) finished: (.*)", line)
        if m:
            self.result(int(m[1]), "FAIL" in m[2], "COMPL" in m[2])
        elif line.startswith("mission not done after"):
            with self.lock:
                self.given_up += 1
        else:
            m = re.match(r"mission over: run (\d+)", line)
            if m:
                with self.lock:
                    self.over[int(m[1])] = time.monotonic()

    def result(self, run, failed, completed):
        if failed or completed:
            with self.lock:
                self.results[run] = "failed" if failed or self.results.get(run) == "failed" else "completed"

    def add(self, run, found, facts):
        """What rewards.py read on the end panel (Rewards.on_read)."""
        self.result(run, facts.get("failed"), facts.get("completed"))
        with self.lock:
            if found:
                self.read.add(run)
            for r in found:
                name = self.NAMES.get(r["name"])
                if name is None:
                    continue
                if r["amount"] is not None:
                    self.got[name] += r["amount"]
                    continue
                if r.get("about"):
                    self.got[name] += r["about"]
                    self.rough.add(name)
                    continue
                self.unread.add(name)
                self.got[name] += name not in ("gold", "gems")      # of the others there is at least one

    def cells(self, runs, seconds, patience=60):
        """[(title, value)] in the order of the strip. The last ones are left out first when there is no room.
        "+" = at least that much, "~" = about that much. patience = seconds that reading a panel may take."""
        with self.lock:
            ends, now = list(self.results.values()), time.monotonic()
            missed = any(run not in self.read and now - at > patience for run, at in self.over.items())

            def much(name):
                least = missed or name in self.unread
                return "~" * (name in self.rough and not least) + short(self.got[name]) + "+" * least
            return [("RUNTIME", clock(seconds)), ("MISSIONS", str(runs + self.given_up)),
                    ("COMPLETED", str(ends.count("completed"))), ("FAILED", str(ends.count("failed") + self.given_up)),
                    ("GOLD", much("gold")), ("SCROLLS", much("scrolls")), ("FRAGMENTS", much("fragments")),
                    ("MYTHICAL PERKS", much("mythical")), ("LEGENDARY PERKS", much("legendary")), ("GEMS", much("gems"))]

    def summary(self, runs):
        """One line for the window when the macro has stopped, or None when there was no mission."""
        cells = dict(self.cells(runs, 0, patience=0))
        if cells["MISSIONS"] == "0":
            return None
        gave = ", ".join(f"{title.lower()} {value}" for title, value in list(cells.items())[4:])
        return "Missions {MISSIONS}: completed {COMPLETED}, failed {FAILED}. Got: ".format(**cells) + gave


def short(n):
    """950 -> 950, 72579 -> 72,579, 8765432 -> 8.77M."""
    return f"{n:,}" if n < 1e6 else f"{n / 1e6:.2f}M" if n < 1e8 else f"{n / 1e6:.0f}M" if n < 1e9 else f"{n / 1e9:.2f}B"


def clock(seconds):
    s = int(seconds)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


# -- the strip -----------------------------------------------------------------------
class Strip:
    """The window without a frame. Belongs to the thread of the macro's window, like everything of tkinter."""

    def __init__(self, root):
        self.top = t = tk.Toplevel(root, bg=BACK)
        t.withdraw()
        t.title("AOTR Macro overlay")
        t.overrideredirect(True)
        t.attributes("-topmost", True)
        self.small, self.big = (tkfont.Font(t, family="Segoe UI", weight="bold") for _ in range(2))
        self.cells = []             # [title, its text, value, its text, left edge]
        self.widths = []            # of the cells. They only grow, so that nothing jumps about when a number changes
        self.rect = self.place = None
        self.shown = False

    def _click_through(self):
        """Clicks go to the game below, and it never becomes the window in front (then the macro would pause)."""
        import ctypes
        u, hwnd = ctypes.windll.user32, int(self.top.wm_frame(), 16)
        # LAYERED, TRANSPARENT, NOACTIVATE, TOOLWINDOW (= not in the taskbar)
        u.SetWindowLongW(hwnd, -20, u.GetWindowLongW(hwnd, -20) | 0x80000 | 0x20 | 0x08000000 | 0x80)
        u.SetLayeredWindowAttributes(hwnd, 0, 220, 2)       # a bit see-through. Without this call it is not drawn at all

    def _fit(self, high):
        """The size of the letters for a window that is so many pixels high."""
        room, big = int(SPOT[2] * high), max(9, round(.0165 * high))
        while True:
            self.big.configure(size=-big)
            self.small.configure(size=-max(7, round(.62 * big)))
            self.lines = self.small.metrics("linespace"), self.big.metrics("linespace")
            if sum(self.lines) <= room or big <= 8:
                break
            big -= 1
        self.high, self.gap = min(room, sum(self.lines) + 2), round(1.1 * big)
        texts = [text for _, text, _ in SAYS] + list(FIGHT.values()) + list(SCREEN.values()) + [LOADS, NO_MISSION]
        self.widths = [max(self.big.measure(text) for text in texts)]

    def show(self, rect, doing, colour, cells):
        """rect = the inside of the Roblox window on the screen (left, top, width, height)."""
        if rect != self.rect:
            self._fit(rect[3])
            self.rect, self.place = rect, None
        x, y, w, _ = rect
        room, left, used = int((SPOT[1] - SPOT[0]) * w), self.gap // 2, 0
        for i, (title, value) in enumerate([("\u25cf NOW", doing)] + cells):
            if i == len(self.widths):
                self.widths.append(0)
            self.widths[i] = max(self.widths[i], self.small.measure(title), self.big.measure(value))
            if used and left + self.widths[i] + self.gap // 2 > room:
                break               # no room: the last ones are left out
            self._cell(i, title, value, left, colour if i == 0 else FAINT)
            left, used = left + self.widths[i] + self.gap, i + 1
        for cell in self.cells[used:]:
            if cell[4] is not None:
                cell[0].place_forget(), cell[2].place_forget()
                cell[4] = None
        wide = min(room, left - self.gap // 2)
        if self.place != (wide, self.high):
            self.place = wide, self.high
            self.top.geometry("%dx%d+%d+%d" % (wide, self.high, x + (w - wide) // 2, y))
        if not self.shown:
            self.shown = True
            self.top.deiconify()
            if IS_WINDOWS:
                self._click_through()
            self.top.attributes("-topmost", True)

    def _cell(self, i, title, value, left, colour):
        if i == len(self.cells):
            made = [tk.Label(self.top, bg=BACK, fg=TEXT, font=f, bd=0, padx=0, pady=0, anchor="w") for f in (self.small, self.big)]
            self.cells.append([made[0], None, made[1], None, None])
        cell = self.cells[i]
        if cell[1] != (title, colour):
            cell[1] = title, colour
            cell[0].configure(text=title, fg=colour)
        if cell[3] != value:
            cell[3] = value
            cell[2].configure(text=value)
        if cell[4] != (left, self.lines):
            cell[4] = left, self.lines
            cell[0].place(x=left, y=1)
            cell[2].place(x=left, y=self.lines[0])

    def hide(self):
        if self.shown:
            self.shown = False
            self.top.withdraw()

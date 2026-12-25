"""AOTR Macro - window with Start / Stop (double-click "AOTR Macro.exe").

Start (or its key while in Roblox) runs the same farm as ``py main.py run``; Stop or its key ends it. While it runs, a strip
over the game says what it is doing (aotr/overlay.py).
The macro still only looks at the screen and presses keys like you would.
"""
import json
import os
import queue
import re
import sys
import threading
import time
import traceback
import logging
import tkinter as tk
from tkinter import messagebox
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

try:
    import cv2  # noqa: F401
    import mss  # noqa: F401
    import numpy  # noqa: F401
    import pytesseract  # noqa: F401
except ImportError as exc:  # pyw has no console: say it in a box
    r = tk.Tk(); r.withdraw()
    messagebox.showerror("AOTR Macro", f"A package is missing: {exc.name}\n\nOpen cmd in this folder and run:\n"
                         "py -m pip install -r requirements.txt")
    sys.exit(1)

from aotr import capture, config, log, modifiers, overlay, rewards, sendlogs, update, vision, widgets  # noqa: E402
from aotr.inputs import SCAN  # noqa: E402
from aotr.menu import DIFFICULTIES  # noqa: E402
from aotr.safety import VK  # noqa: E402

IS_WINDOWS = sys.platform == "win32"
PAGES = "Home", "Fight", "Mission", "Discord", "Settings"
NUMBERS = "Missions", "Time", "Failed", "Gold", "Gems", "Legendary perks"
BUSY, TROUBLE = ("Starting", "Stopping"), ("Rejoining", "Waiting for a mission")    # states with an orange dot
KEYS = {"start_key": ("Start key", "f6"), "stop_key": ("Stop key", "f12")}      # in config.json -> name, what it is at first
NO_SLOT, COMBO_LENGTH = "–", 5
ONE_ROUTE = "Only one"      # shown when the macro has no routes to choose from
# key in config.json -> its name in the window and the slots to choose from (1 on the gear is the transformation)
COMBOS = {"combat_skills": ("Skill combo", "2345"), "titan_skills": ("Titan combo", "1234")}
RANGES = ("Close", "Medium", "Long")    # from where each skill of the skill combo is used (keys.combo_ranges)
# What the window tells about a run: (line of the log, what is shown, colour). The log file keeps every detail.
ACTIVITY = [(re.compile(p), text, level) for p, text, level in (
    (r"started - ", "Started", ""),
    (r"no Roblox window", "Waiting for Roblox", "~"),
    (r"Roblox is (\d+x\d+), display scaling (\d+) %", r"Fitted to your screen: \1, scaling \2 %", ""),
    (r"Roblox is not in front", "Paused: click into Roblox to go on", "~"),
    (r"Roblox is in front again", "Going on", ""),
    (r"waiting - set up", "Waiting for a mission", ""),
    (r"the new mission is loaded -> starting run (\d+)", r"Run \1 started", ""),
    (r"mission over: run (\d+)", r"Run \1 done", ""),
    (r"RETRY pressed \((\d+) of (\d+) until the menu\)", r"Retry \1 (at \2 it leaves to the menu)", ""),
    (r"heal: the injury is healed", "Injury healed", ""),
    (r"heal: it did not work", "The injury could not be healed, going on", "~"),
    (r"retry (\d+) of \d+ is due", r"Retry \1: leaving to the menu", ""),
    (r"another difficulty or other modifiers", "Another mission was chosen: leaving to the menu", ""),
    (r"menu: modifiers: ", "Not every modifier could be set, going on", "~"),
    (r"menu: the list of modifiers does not open", "The modifiers did not open, going on without", "~"),
    (r"back at the start \(died\?\)", "Died, going again", "~"),
    (r"the connection is gone", "Connection lost, rejoining", "~"),
    (r"menu: back in the game", "Connected again", ""),
    (r"mission not done after", "Mission took too long, joining again", "~"),
    (r"this mission takes too long", "Can't restart the mission: Roblox links don't work here", "~"),
    (r"STOPPED: Roblox did not open", "Stopped: Roblox did not open again", "!"),
    (r"failure \d+/\d+", "Got stuck, trying again", "~"),
    (r"STOPPED: (?:Stop button|stop key pressed)$", "Stopped", ""),
    (r"STOPPED: \d+ failures in a row", "Stopped: got stuck too often", "!"),
    (r"STOPPED: could not get from the menu", "Stopped: could not start the mission from the menu", "!"),
    (r"STOPPED: (.+)", r"Stopped: \1", "~"),
    (r"finished: (\d+) runs", r"Runs done: \1", ""),
    (r"webhook not sent: (.+)", r"Webhook not sent: \1", "~"),
    (r"error in state ", "Something went wrong, going on", "~"),
    (r"crashed", "The macro crashed. The details are in the logs folder.", "!"),
)]


def activity(message, error=False):
    """A line of the log in short for the window ("!" = red, "~" = orange), or None when it is only for the log file."""
    for pattern, text, level in ACTIVITY:
        m = pattern.match(message)
        if m:
            return level + "\x00" + m.expand(text)
    return "!\x00" + message if error else None


class QueueHandler(logging.Handler):
    def __init__(self, q):
        super().__init__()
        self.q = q

    def emit(self, record):
        try:
            line = activity(record.getMessage(), record.levelno >= logging.ERROR)
            if line:
                self.q.put_nowait(line)
        except Exception:
            pass


class App:
    def __init__(self, root):
        self.root = root
        self.logq = queue.Queue()
        self.worker = None
        self.runner = None
        self.safety = None
        self.found = None           # a newer version on GitHub
        self.updating = False
        self.stop_wanted = False    # STOP pressed before there was anything to stop yet
        self.started_at = None
        self.cfg = config.load()
        self.choosing = None        # "start_key" or "stop_key" while waiting for a key to be pressed
        self.keys_from = 0.0        # no key starts the macro before this moment: it was just chosen
        self.totals = self.doing = None     # of the strip over the game, new with every START
        self.strip = None
        self.strip_until = None     # after a stop: when the strip goes away
        self.strip_failed = False
        self.last_seen = None       # (window of Roblox, runs, seconds) of the last picture
        self.go_from = 0.0          # no click on START / STOP counts before this moment: the button just changed
        self._build()
        self._load_settings()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        if IS_WINDOWS:
            threading.Thread(target=self._watch_start_key, daemon=True).start()
        self.root.after(200, self._poll)
        self.root.after(1500, lambda: self._look_for_update(quiet=True))

    # ------------------------------------------------------------------ layout
    def _build(self):
        r = self.root
        r.withdraw()
        r.title("AOTR Macro")
        r.configure(bg=widgets.BG)
        look = self.look = widgets.Look(r)
        px, w = look.px, widgets
        room = r.winfo_screenwidth() - px(20), r.winfo_screenheight() - px(90)
        r.geometry("%dx%d" % (min(px(880), room[0]), min(px(660), room[1])))
        r.minsize(min(px(700), room[0]), min(px(460), room[1]))

        # on the left: the pages, and on every page the status and START / STOP
        side = tk.Frame(r, bg=w.SIDE, width=px(204))
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        self.vars = {"status": tk.StringVar(value="Ready")}
        self.keys_var = tk.StringVar()
        tk.Label(side, textvariable=self.keys_var, bg=w.SIDE, fg=w.MUTED, font=look.font(13)).pack(side="bottom", pady=(px(8), px(14)))
        self.go_btn = w.Button(side, look, "Start", self.go_clicked, "go", px(180), 58, 17)
        self.go_btn.pack(side="bottom")
        state = tk.Frame(side, bg=w.SIDE)
        state.pack(side="bottom", fill="x", padx=px(24), pady=(0, px(10)))
        self.dots = [w.Dot(state, look)]
        self.dots[0].pack(side="left", padx=(0, px(10)))
        tk.Label(state, textvariable=self.vars["status"], bg=w.SIDE, fg=w.TEXT, font=look.font(14, True), bd=0).pack(side="left")
        tk.Frame(side, bg=w.SIDE, height=px(14)).pack()
        self.navs = {}
        for name in PAGES:
            self.navs[name] = w.Nav(side, look, name, px(180), lambda name=name: self.show_page(name))
            self.navs[name].pack(pady=(0, px(3)))

        # what happened last, below every page but Home, where the list is
        main = tk.Frame(r, bg=w.BG)
        main.pack(side="left", fill="both", expand=True)
        self.note_var = tk.StringVar()
        self.note = tk.Label(main, textvariable=self.note_var, bg=w.BG, fg=w.MUTED, font=look.font(13), anchor="w", justify="left")
        self.note.bind("<Configure>", lambda e: self.note.configure(wraplength=max(px(100), e.width - px(4))))
        self.pages = {name: tk.Frame(main, bg=w.BG, padx=px(30), pady=px(22)) if name == "Home" else w.Page(main, look) for name in PAGES}
        self.page = None
        self.steppers = []

        def part(name, title=None, line=True):
            """A group of settings, with a thin line above it unless it is the first one."""
            page = self.pages[name].inside
            if line:
                tk.Frame(page, bg=w.RULE, height=max(1, px(1))).pack(fill="x", pady=px(14))
            if title:
                tk.Label(page, text=title, bg=w.BG, fg=w.TEXT, font=look.font(15, True), bd=0).pack(anchor="w", pady=(0, px(9)))
            return page

        def row(page, name, hint=None):
            """A setting: its name on the left. What is returned is the place for the control on the right."""
            f = tk.Frame(page, bg=w.BG)
            f.pack(fill="x", pady=px(4))
            right = tk.Frame(f, bg=w.BG)
            right.pack(side="right", padx=(px(16), 0))
            left = tk.Frame(f, bg=w.BG)
            left.pack(side="left", fill="x", expand=True)
            made = [tk.Label(left, text=name, bg=w.BG, fg=w.TEXT, font=look.font(15), bd=0, pady=0)]
            if hint:
                made.append(tk.Label(left, text=hint, bg=w.BG, fg=w.MUTED, font=look.font(12.5), bd=0, pady=0))
            for label in made:
                label.pack(anchor="w")
            right.labels = made
            return right

        def switch(page, name, var, command, hint=None):
            right = row(page, name, hint)
            made = w.Switch(right, look, var, command)
            made.pack(pady=px(5))
            for label in right.labels:      # a click on the name does the same
                label.bind("<ButtonRelease-1>", lambda _e: made.invoke())
            return made

        def number(page, name, hint, var, low, high, step, show):
            made = w.Stepper(row(page, name, hint), look, var, low, high, step, show,
                             lambda: self.changed(f"{name}: {show(var.get())}"))
            made.pack()
            self.steppers.append(made)

        def pick(page, name, hint, var, values, command):
            made = w.Pick(row(page, name, hint), look, var, values, command)
            made.pack()
            return made

        def small(page, text, **pack):
            tk.Label(page, text=text, bg=w.BG, fg=w.MUTED, font=look.font(13), bd=0, justify="left").pack(anchor="w", **pack)

        # -- Home
        home = self.pages["Home"]
        now = tk.Frame(home, bg=w.BG)
        now.pack(fill="x")
        self.dots.append(w.Dot(now, look))
        self.dots[1].pack(side="left", padx=(0, px(13)))
        tk.Label(now, textvariable=self.vars["status"], bg=w.BG, fg=w.TEXT, font=look.font(27, True), bd=0).pack(side="left")
        self.numbers = w.Numbers(home, look, NUMBERS)
        self.numbers.pack(fill="x", pady=(px(18), px(20)))
        self.numbers.show(["0", "0:00:00", "0", "0", "0", "0"])
        tk.Label(home, text="What happened", bg=w.BG, fg=w.TEXT, font=look.font(15, True), bd=0).pack(anchor="w", pady=(0, px(8)))
        lines = tk.Frame(home, bg=w.BG)
        lines.pack(fill="both", expand=True)
        self.text = tk.Text(lines, height=4, width=20, bg=w.BG, fg=w.TEXT, relief="flat", bd=0, highlightthickness=0, wrap="word", cursor="",
                            font=look.font(14.5), spacing3=px(6), padx=0, pady=0, selectbackground=w.ON, tabs=(px(76),), takefocus=0)
        bar = w.Bar(lines, look, self.text.yview)
        self.text.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.text.pack(side="left", fill="both", expand=True)
        for tag, colour in (("time", w.MUTED), ("hint", w.MUTED), ("warn", w.ORANGE), ("err", w.RED)):
            self.text.tag_configure(tag, foreground=colour)
        self.text.tag_configure("line", lmargin2=px(76))
        self.text.insert("end", "Nothing yet. Open Roblox, go into the mission and press Start.", "hint")
        self.text.configure(state="disabled")
        self.empty = True       # only the hint is in there

        # -- Fight
        page = part("Fight", line=False)
        self.macro_var, self.route_var = tk.StringVar(), tk.StringVar()
        self.shift_var, self.gather_var = tk.IntVar(), tk.BooleanVar()
        self.macro_box = pick(page, "Macro", None, self.macro_var, config.macros(self.cfg), self.choose_macro)
        self.route_box = pick(page, "Route", "How it flies to gather the titans", self.route_var, [ONE_ROUTE], self.choose_route)
        self.gather_box = switch(page, "Gather titans first", self.gather_var,
                                 lambda: self.changed("Gather titans first: " + ("on" if self.gather_var.get() else "off")))
        self.combo_vars, self.tiles = {}, {}
        self.range_vars = [tk.StringVar(value=NO_SLOT) for _ in range(COMBO_LENGTH)]
        for key, (label, slots) in COMBOS.items():
            page = part("Fight", label)
            line = tk.Frame(page, bg=w.BG)
            line.pack(anchor="w")
            self.combo_vars[key] = [tk.StringVar(value=NO_SLOT) for _ in range(COMBO_LENGTH)]
            self.tiles[key] = []
            for i, var in enumerate(self.combo_vars[key]):
                more = (self.range_vars[i], RANGES, self.choose_range) if key == "combat_skills" else ()
                self.tiles[key].append(w.Tile(line, look, var, slots, NO_SLOT, lambda key=key, i=i: self.choose_combo(key, i), *more))
                self.tiles[key][-1].pack(side="left", padx=(0, px(8)))
            if key == "combat_skills":
                small(page, "Used from left to right, then again. Close: right above the titans. Long: from high up.", pady=(px(8), 0))
        number(part("Fight"), "Transform at", "How full the shift bar has to be", self.shift_var, 10, 100, 5, lambda n: f"{n} %")

        # -- Mission: what the macro chooses in the menu
        self.difficulty_var, self.first_var, self.own_var = tk.StringVar(), tk.BooleanVar(), tk.BooleanVar()
        page = part("Mission", "Difficulty", line=False)
        levels = w.Flow(page, look)
        levels.pack(fill="x")
        for name in DIFFICULTIES:
            levels.add(w.Chip(levels, look, name.title(), self.difficulty_var, name.title(), self.choose_mission))
        page = part("Mission")
        switch(page, "Choose the modifiers", self.own_var, self.choose_mission, "Off: they stay as they are in the game")
        self.mod_place = tk.Frame(page, bg=w.BG, height=1)
        self.mod_place.pack(fill="x")
        self.mod_flow = w.Flow(self.mod_place, look)
        self.mod_vars = {}
        for name in modifiers.NAMES:
            self.mod_vars[name] = tk.BooleanVar()
            self.mod_flow.add(w.Chip(self.mod_flow, look, name.title(), self.mod_vars[name], None, lambda name=name: self.choose_mission(name)))
        page = part("Mission")
        switch(page, "Set up the first mission too", self.first_var, self.choose_mission, "Then Start also works in the lobby")
        small(page, "The macro sets this in the menu. A change counts after the mission that is running.", pady=(px(16), 0))

        # -- Discord. The link is a password of sorts: never shown, never in config.json or the log
        page = part("Discord", "Webhook link", line=False)
        self.webhook_var = tk.StringVar(value=rewards.link())
        line = tk.Frame(page, bg=w.BG)
        line.pack(fill="x")
        w.Button(line, look, "Test", self.test_webhook, high=40).pack(side="right", padx=(px(10), 0))
        self.link_field = w.Field(line, look, self.webhook_var, self.save_link, show="\u2022")
        self.link_field.pack(side="left", fill="x", expand=True)
        small(page, "Sends your rewards after every mission. Leave it empty to turn it off.", pady=(px(8), 0))
        self.logs_btn = w.Button(row(part("Discord"), "Send the logs", "The last runs as one file, to the same channel"), look, "Send logs", self.send_logs)
        self.logs_btn.pack()

        # -- Settings
        self.runs_var, self.menu_var, self.long_var = tk.IntVar(), tk.IntVar(), tk.DoubleVar()
        page = part("Settings", line=False)
        number(page, "Menu at retry", "Leaves to the menu and starts the mission again there", self.menu_var, 0, 1000, 1, lambda n: str(n or "Never"))
        number(page, "Restart after", "When a mission takes longer than this", self.long_var, 0, 60, 1, lambda n: f"{n:g} min" if n else "Never")
        number(page, "Stop after", "This many missions", self.runs_var, 0, 10000, 10, lambda n: str(n or "Never"))
        page = part("Settings")
        self.key_btns = {}
        for key, (label, _) in KEYS.items():
            self.key_btns[key] = w.Button(row(page, label, "Click, then press the new key" if key == "start_key" else None),
                                          look, "", lambda key=key: self.choose_key(key), wide=px(136))
            self.key_btns[key].pack()
        self.strip_var, self.frames_var = tk.BooleanVar(), tk.BooleanVar()
        switch(page, "Status over the game", self.strip_var, self.choose_strip)
        page = part("Settings")
        switch(page, "Save debug pictures", self.frames_var,
               lambda: self.changed("Debug pictures " + ("on" if self.frames_var.get() else "off")), "Helps to find mistakes. Leave it off on a slow PC")
        tools = w.Flow(page, look, 8)
        tools.pack(fill="x", pady=(px(8), 0))
        for text, command in (("Open logs", self.open_logs), ("Test picture", self.test_picture), ("Calibrate", self.calibrate)):
            tools.add(w.Button(tools, look, text, command))
        self.rec_btn = tools.add(w.Button(tools, look, "Record", self.toggle_record))
        self.update_btn = w.Button(row(part("Settings"), f"Version {update.installed()}"), look, "Check for updates", self.update_clicked)
        self.update_btn.pack()

        self.vars["status"].trace_add("write", lambda *_: self._show_state())
        self._show_state()
        r.bind("<KeyPress>", self._key_pressed, add="+")
        self.show_page("Home")
        r.update_idletasks()
        w.dark_title(r)
        r.deiconify()
        try:    # up to version 1.1.0 an access key for GitHub could be saved here, nothing needs it any more
            (ROOT / "github_key.txt").unlink(missing_ok=True)
        except OSError:
            pass

    def show_page(self, name):
        if name != self.page:
            if self.page:
                self.pages[self.page].pack_forget()
                self.navs[self.page].set(current=False)
            self.page = name
            self.navs[name].set(current=True)
            self.note.pack_forget()
            if name != "Home":
                self.note.pack(side="bottom", fill="x", padx=self.look.px(30), pady=(self.look.px(6), self.look.px(12)))
            self.pages[name].pack(side="top", fill="both", expand=True)
            self.look.page = None if name == "Home" else self.pages[name]
            if self.look.page:
                self.look.page.canvas.yview_moveto(0)

    def _show_state(self, colour=None):
        """The dot in front of the status, on the left and on Home."""
        status = self.vars["status"].get()
        colour = colour or (widgets.ORANGE if status in BUSY + TROUBLE else widgets.GREEN if self.runner else widgets.MUTED)
        for dot in self.dots:
            dot.set(colour)

    # ----------------------------------------------------------------- updates
    def update_clicked(self):
        """First click looks for a newer version, the second one gets it."""
        if self.updating:
            return
        if not self.found:
            self.say("Looking for a new version...")
            return self._look_for_update()
        if self.worker and self.worker.is_alive():
            return self.say("Stop the macro first.", "warn")
        if not self.save_settings(quiet=True):
            return
        self.updating = True    # START does nothing until it is over
        self.update_btn.set("Updating...", off=True)
        self.say(f"Getting version {self.found['version']}. The window opens again by itself.")
        self._in_background(lambda: update.install(self.found), self._updated)

    def _look_for_update(self, quiet=False):
        self.update_btn.set(off=True)

        def done(found, problem):
            self.update_btn.set(off=False)
            self.found = found
            self.navs["Settings"].set(news=bool(found))
            if found:
                self.update_btn.set(f"Update to {found['version']}", "go")
                news = next((line.strip(" *-") for line in found["notes"].splitlines() if line.strip(" *-") and line[0] != "#"), "")
                self.say(f"Version {found['version']} is out" + (f": {news[:120]}" if news else "")
                         + ". Settings > Update.", "warn")
            elif not quiet:
                self.say(f"No update: {problem}" if problem else "You have the newest version.", "warn" if problem else None)
        self._in_background(update.newest, done)

    def _in_background(self, job, done):
        """done(result, what went wrong) is called in the window's own thread."""
        def run():
            result = problem = None
            try:
                result = job()
            except update.UpdateError as exc:
                problem = exc
            except Exception as exc:
                problem = f"{type(exc).__name__}: {exc}"
            self.root.after(0, lambda: done(result, problem))
        threading.Thread(target=run, daemon=True).start()

    def _updated(self, _result, problem):
        if problem is None:
            try:
                update.restart()
            except OSError:
                return self.say("Updated. Please close this window and open it again.", "warn")
            return self.root.destroy()
        self.updating = False
        self.update_btn.set(f"Update to {self.found['version']}", off=False)
        self.say(f"Not updated: {problem}. Nothing was changed.", "err")

    # ---------------------------------------------------------------- settings
    def choose_macro(self):
        """Another macro in the dropdown: keep the settings of the old one, load those of the new one."""
        name = self.macro_var.get()
        if name == self.cfg.get("macro"):
            return
        if not self.save_settings(quiet=True):
            self.macro_var.set(self.cfg.get("macro", ""))
            return
        config.use_macro(self.cfg, name)
        self._write_config(self.cfg)
        self._load_settings()
        self.say(f"Macro: {name}")

    def choose_route(self):
        """Another route in the dropdown: save it right away, a running macro flies it from the next mission on."""
        if self.route_var.get() != self.cfg["combat"].get("route") and self.save_settings(quiet=True):
            self.say(f"Route: {self.route_var.get()}")

    def choose_mission(self, name=None):
        """Difficulty, modifiers or the first mission were changed: save it right away. A running macro makes the new mission
        after the one that is running. name = the modifier that was clicked."""
        self._show_modifiers()
        before = modifiers.chosen(self.cfg)
        if not self.save_settings(quiet=True):
            return
        level, mods = now = modifiers.chosen(self.cfg)
        if now != before and modifiers.played() is None:
            modifiers.keep_played(before)
        if name == "NO SKILLS" and name in (mods or []):
            return self.say("No Skills: the macro fights with skills, so it can't win like that", "warn")
        self.say(f"Mission: {level.title()}" + ("" if mods is None else f", {len(mods) or 'no'} modifier{'' if len(mods) == 1 else 's'}")
                 + (", from the next mission on" if self.runner and now != self.runner._played else ""))

    def _show_modifiers(self):
        """The modifiers are only there when they are chosen here."""
        if self.own_var.get():
            self.mod_flow.pack(fill="x", pady=(self.look.px(8), 0))
        else:
            self.mod_flow.pack_forget()
            self.mod_place.configure(height=1)

    def changed(self, what):
        """A number or a switch was changed: save it right away, a running macro uses it from now on."""
        if self.save_settings(quiet=True):
            self.say(what)

    def _typed(self):
        """What is being typed right now counts, also without a click next to it."""
        for stepper in self.steppers:
            stepper.commit()
        if self.link_field.typing:
            self.save_link()

    def save_link(self):
        """The link of the webhook, on its own: one that is only half typed must not stop the other settings from being saved."""
        text = self.webhook_var.get().strip()
        if text == rewards.link():
            return True
        if not rewards.save_link(text):
            self.say("That is not a Discord webhook link", "warn")
            return False
        self.say("Webhook link saved" if text else "Webhook turned off")
        return True

    def _combo(self, key):
        return [v.get() for v in self.combo_vars[key] if v.get() != NO_SLOT]

    def choose_combo(self, key, place):
        """A slot of a combo was changed: save it right away, a running macro uses it from now on."""
        if key == "combat_skills":      # the range belongs to the skill, so it moves with it to the new place
            slot = self.combo_vars[key][place].get()
            self.range_vars[place].set(NO_SLOT if slot == NO_SLOT else config.usual_range(self.cfg["keys"], slot).title())
        if self.save_settings(quiet=True):
            self._load_settings()  # closes gaps
            self.say("Combo saved")

    def _ranges(self):
        """The range of each skill in the combo. "" for one that was just added: it gets the usual one."""
        return [var.get().lower() if var.get() in RANGES else ""
                for slot, var in zip(self.combo_vars["combat_skills"], self.range_vars) if slot.get() != NO_SLOT]

    def _keep_ranges(self, keys):
        """Into the settings: the range at each place, and for each skill the one chosen last."""
        keys["combo_ranges"] = self._ranges()
        keys["skill_ranges"] = {**(keys.get("skill_ranges") or {}),
                                **{slot: chosen for slot, chosen in zip(keys["combat_skills"], keys["combo_ranges"]) if chosen}}

    def choose_range(self):
        """The range of a skill was changed: save it right away, a running macro uses it from now on."""
        if self.save_settings(quiet=True):
            self.say("Range saved")

    @staticmethod
    def _write_config(cfg):
        with open(ROOT / "config.json", "w", encoding="utf-8") as fh:
            json.dump(cfg, fh, indent=2, ensure_ascii=False)

    def _load_settings(self):
        self.macro_var.set(self.cfg.get("macro", ""))
        routes = list(config.routes(self.cfg))
        self.route_var.set(self.cfg["combat"].get("route", "") if routes else ONE_ROUTE)
        self.route_box.set(routes or [ONE_ROUTE], off=not routes)
        self.shift_var.set(int(round(self.cfg["combat"]["shift_at_fraction"] * 100)))
        self.runs_var.set(int(self.cfg["mission"]["max_runs"]))
        self.menu_var.set(int(self.cfg["mission"].get("menu_after_retries", 0)))
        self.long_var.set(float(self.cfg["mission"].get("restart_minutes", 0)))
        self.difficulty_var.set(str(self.cfg["mission"].get("difficulty", "")).title())
        self.first_var.set(bool(self.cfg["mission"].get("auto_menus", False)))
        want = modifiers.wanted(self.cfg)
        self.own_var.set(want is not None)
        for name, var in self.mod_vars.items():
            var.set(name in (want or ()))
        self._show_modifiers()
        self.frames_var.set(bool(self.cfg["safety"].get("save_debug_frames", True)))
        self.strip_var.set(self._strip_wanted())
        self._show_keys()
        self.gather_var.set(bool(self.cfg["combat"].get("gather", True)))
        for key, boxes in self.combo_vars.items():
            combo = [str(x) for x in self.cfg["keys"].get(key, [])]
            for i, var in enumerate(boxes):
                var.set(combo[i] if i < len(combo) else NO_SLOT)
        for i, var in enumerate(self.range_vars):
            used = i < len(self.cfg["keys"]["combat_skills"])
            var.set(config.skill_range(self.cfg["keys"], i).title() if used else NO_SLOT)
        for tiles in self.tiles.values():
            for i, tile in enumerate(tiles):
                tile.show(first=not any(t.free for t in tiles[:i]))
        self.gather_box.switch_off(self.cfg["mission"]["map"] != "OUTSKIRTS")

    def save_settings(self, quiet=False):
        for stepper in self.steppers:
            stepper.commit(tell=False)      # a number that is being typed counts too
        try:
            shift = max(10, min(100, int(self.shift_var.get())))
            runs = max(0, int(self.runs_var.get()))
            menu = max(0, int(self.menu_var.get()))
            minutes = max(0.0, float(self.long_var.get()))
        except (tk.TclError, ValueError):
            messagebox.showwarning("AOTR Macro", "Please enter numbers only.")
            return False
        cfg = config.load()  # re-read: keep any hand edits to config.json
        cfg["combat"]["shift_at_fraction"] = shift / 100
        mission = {"max_runs": runs, "menu_after_retries": menu, "restart_minutes": minutes, "difficulty": self.difficulty_var.get().upper(),
                   "auto_menus": bool(self.first_var.get()),
                   "modifiers": [n for n, var in self.mod_vars.items() if var.get()] if self.own_var.get() else None}
        cfg["mission"].update(mission)
        cfg["safety"]["save_debug_frames"] = bool(self.frames_var.get())
        cfg["combat"]["gather"] = bool(self.gather_var.get())
        config.use_route(cfg, self.route_var.get())
        for key in COMBOS:
            cfg["keys"][key] = self._combo(key)
        self._keep_ranges(cfg["keys"])
        config.remember_macro(cfg)
        self._write_config(cfg)
        self.cfg = cfg
        if self.runner:  # the running macro picks these up straight away
            self.runner.cfg["combat"]["shift_at_fraction"] = shift / 100
            self.runner.cfg["mission"].update(mission)
            self.runner.cfg["safety"]["save_debug_frames"] = log.PICTURES[0] = bool(self.frames_var.get())
            self.runner.cfg["combat"]["gather"] = bool(self.gather_var.get())
            config.use_route(self.runner.cfg, self.route_var.get())
            for key in COMBOS:
                self.runner.cfg["keys"][key] = self._combo(key)
            self._keep_ranges(self.runner.cfg["keys"])
        if not quiet:
            self.say("Settings saved")
        return True

    # ------------------------------------------------------- keys and overlay
    def _key(self, key):
        """The name of the key that starts or stops the macro."""
        name = str(self.cfg["safety"].get(key, "")).lower()
        return name if name in VK else KEYS[key][1]

    def _show_keys(self):
        for key, button in self.key_btns.items():
            button.set("Press a key..." if key == self.choosing else self._key(key).upper())
        self.keys_var.set(f"{self._key('start_key').upper()} starts, {self._key('stop_key').upper()} stops")

    def choose_key(self, key):
        """The button of a key: the next key that is pressed is the new one. Escape or a second click = as it was."""
        self.choosing = None if self.choosing == key else key
        self._show_keys()
        if self.choosing:
            self.root.focus_set()   # a space would press the button again

    def _key_pressed(self, event):
        key = self.choosing
        if key is None:
            return None
        self.keys_from = time.monotonic() + .5
        name = next((n for n, number in VK.items() if number == event.keycode), None)
        other = next(k for k in KEYS if k != key)
        if event.keysym == "Escape":
            self.choosing = None
        elif name is None or name in SCAN:
            self.say("The macro presses that key itself, take another one" if name else "That key does not work here, take another one", "warn")
        elif name == self._key(other):
            self.say(f"{name.upper()} is the {KEYS[other][0].lower()} already", "warn")
        else:
            self.choosing = None
            self._keep_safety(key, name)
            if key == "stop_key" and self.safety:
                self.safety.use_key(name)   # the running macro too
            self.say(f"{KEYS[key][0]}: {name.upper()}")
        self._show_keys()
        return "break"

    def choose_strip(self):
        self._keep_safety("overlay", bool(self.strip_var.get()))
        self.say("Status over the game: " + ("on" if self.strip_var.get() else "off"))

    def _strip_wanted(self):
        return bool(self.cfg["safety"].get("overlay", True))

    def _keep_safety(self, key, value):
        """Save only this one setting."""
        cfg = config.load()
        cfg["safety"][key] = self.cfg["safety"][key] = value
        self._write_config(cfg)

    def _draw_strip(self):
        """What the macro is doing and what it got, over the game. Only while Roblox is in front."""
        rn = self.runner
        if rn is not None:
            self.last_seen = rn.cap.hwnd, rn.runs, time.monotonic() - self.started_at
        if self.doing is None or self.last_seen is None or not IS_WINDOWS or not self._strip_wanted() \
                or self.strip_until is not None and time.monotonic() > self.strip_until:
            return self.strip and self.strip.hide()
        hwnd, runs, seconds = self.last_seen
        rect = capture.client_rect(hwnd) if capture.roblox_in_front(hwnd) else (0, 0, 0, 0)
        if rect[3] < 400:
            return self.strip and self.strip.hide()
        if self.strip is None:
            self.strip = overlay.Strip(self.root)
        self.strip.show(rect, self.doing.text(rn), overlay.STOPPED if rn is None else overlay.GOING, self.totals.cells(runs, seconds))

    # ------------------------------------------------------------- start/stop
    def _watch_start_key(self):
        import ctypes
        get = ctypes.windll.user32.GetAsyncKeyState
        was = False
        while True:
            down = bool(get(VK[self._key("start_key")]) & 0x8000)
            if down and not was and self.choosing is None and time.monotonic() > self.keys_from:
                self.root.after(0, lambda: self.start(from_hotkey=True))
            was = down
            time.sleep(0.05)

    def go_clicked(self):
        """START and STOP are one button. Right after it changed no click counts: the second click of a double-click would
        stop the macro again, or start it again after a stop. The stop key always works."""
        if time.monotonic() < self.go_from:
            return
        if self.worker and self.worker.is_alive():
            self.stop()
        else:
            self.start()

    def _show_go(self, text, kind, off=False):
        self.go_from = time.monotonic() + .8
        self.go_btn.set(text, kind, off)

    def start(self, from_hotkey=False):
        if self.updating or self.worker and self.worker.is_alive():
            return
        self._typed()
        if not self.save_settings(quiet=True):
            return
        hwnd = capture.find_roblox()
        if hwnd is None:
            self.say("No Roblox window found. Open Roblox first (not minimised).", "err")
            return
        if not from_hotkey:
            self._focus_roblox(hwnd)
        self._show_go("Stop", "stop")
        self.macro_box.set(off=True)
        self.vars["status"].set("Starting")
        self.started_at = time.monotonic()
        self.stop_wanted = False
        self.totals = overlay.Totals()
        self.doing = overlay.Doing(self.totals)
        self.last_seen = self.strip_until = None
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def _focus_roblox(self, hwnd):
        if not IS_WINDOWS:
            return
        import ctypes
        u = ctypes.windll.user32
        if u.IsIconic(hwnd):
            u.ShowWindow(hwnd, 9)  # restore
        u.SetForegroundWindow(hwnd)

    def _run(self):
        lg = None
        try:
            cfg = config.load()
            vision.set_regions(cfg)
            qh = QueueHandler(self.logq)
            lg = log.setup(cfg["safety"]["log_dir"], extra_handlers=[qh, self.doing])
            from aotr.inputs import Input
            from aotr.runner import Runner
            from aotr.safety import EmergencyStop, Safety
            try:
                reader = vision.Reader(cfg)
            except Exception:
                lg.error("Tesseract (the text reader) was not found. Install it (winget install "
                         "UB-Mannheim.TesseractOCR) or put the path of tesseract.exe in config.json -> ocr.tesseract_cmd")
                return
            cap = capture.WindowCapture()
            if not cap.refresh():
                lg.error("No Roblox window found.")
                return
            self.safety = Safety(self._key("stop_key"))
            if self.stop_wanted:
                self.safety.request_stop("Stop button")
            inp = Input(self.safety, cap)
            runner = Runner(cfg, cap, inp, self.safety, reader)
            runner.rewards.on_read = self.totals.add
            self.runner = runner
            try:
                self.safety.sleep(1.0)  # let Roblox come to the front
            except EmergencyStop:
                return
            runner.run()
        except Exception as exc:
            msg = "".join(traceback.format_exception(exc))
            (lg or logging.getLogger("aotr")).error("crashed: %s", msg)
        finally:
            self.root.after(0, self._stopped)

    def stop(self):
        self.stop_wanted = True
        safety = self.safety
        if safety:
            safety.request_stop("Stop button")
        self._show_go("Stopping", "stop", off=True)
        self.vars["status"].set("Stopping")

    def _stopped(self):
        self.runner_last = self.runner
        why = getattr(self.safety, "reason", "")
        if self.runner is not None:
            self.last_seen = self.runner.cap.hwnd, self.runner.runs, time.monotonic() - self.started_at
            told = self.totals.summary(self.runner.runs)
            if told:
                self.say(told)
        self.doing.last = (activity(f"STOPPED: {why}") or "").split("\x00")[-1] or "Stopped", 0
        if why in ("Stop button", "stop key pressed"):
            self.strip_until = time.monotonic() + 15    # you stopped it: out of the way soon. By itself: it stays there
        self.runner = None
        self.safety = None
        self._show_go("Start", "go")
        self.macro_box.set(off=False)
        self.vars["status"].set("Stopped")
        if why and why not in ("Stop button", "stop key pressed"):
            self._show_state(widgets.RED)   # it stopped by itself

    # ------------------------------------------------------------------ tools
    def test_picture(self):
        if self.worker and self.worker.is_alive():
            self.say("Stop the macro first.", "warn")
            return
        hwnd = capture.find_roblox()
        if hwnd is None:
            self.say("No Roblox window found.", "err")
            return
        self._focus_roblox(hwnd)
        self.say("Taking a test picture in 2 s...")

        def job():
            try:
                time.sleep(2)
                cfg = config.load()
                vision.set_regions(cfg)
                from main import describe
                try:
                    reader = vision.Reader(cfg)
                except Exception:
                    reader = None
                cap = capture.WindowCapture()
                frame = cap.grab()
                if frame is None:
                    self.logq.put("!\x00Could not take a picture of Roblox.")
                    return
                lines, out = describe(frame, cfg, reader)
                log.save_frame(frame, "raw")
                reg = log.save_frame(out, "regions")
                log.flush()
                (reg.parent / (reg.stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
                self.logq.put("\x00Test picture saved")
            except Exception as exc:
                self.logq.put(f"!\x00Test picture failed: {exc}")
        threading.Thread(target=job, daemon=True).start()

    def test_webhook(self):
        """Save the link and send a short message to it."""
        if not self.webhook_var.get().strip():
            self.say("Paste a webhook link first", "warn")
            return
        if not self.save_link() or not self.save_settings(quiet=True):
            return
        url = rewards.link()

        def job():
            why = rewards.send(url, {"username": "AOTR Macro", "content": "The webhook works. Your rewards will show up here."})
            self.logq.put(f"~\x00Webhook not sent: {why}" if why else "\x00Webhook works")
        threading.Thread(target=job, daemon=True).start()

    def send_logs(self):
        """The newest logs and pictures as one file to the webhook, also while the macro runs."""
        if not self.webhook_var.get().strip():
            self.say("Paste a webhook link first", "warn")
            return
        if not self.save_link() or not self.save_settings(quiet=True):
            return
        self.logs_btn.set(off=True)
        self.say("Sending the logs...")
        about = f"Screen {self.root.winfo_screenwidth()}x{self.root.winfo_screenheight()}"

        def done(result, problem):
            what, problem = result or (None, problem)
            self.logs_btn.set(off=False)
            self.say(f"Logs not sent: {problem}" if problem else f"Logs sent: {what}", "warn" if problem else "")
        self._in_background(lambda: sendlogs.send(about), done)

    def calibrate(self):
        """Measure the mouse sensitivity in game and save it (combat.mouse_units_per_pixel)."""
        if self.worker and self.worker.is_alive():
            self.say("Stop the macro first.", "warn")
            return
        hwnd = capture.find_roblox()
        if hwnd is None:
            self.say("No Roblox window found.", "err")
            return
        self._focus_roblox(hwnd)
        self.say("Calibrating: be in a mission, stand still")

        def job():
            from aotr.inputs import Input, RobloxNotInFront
            from aotr.safety import EmergencyStop, Safety
            from aotr.start import Start
            safety = Safety(self._key("stop_key"))
            try:
                time.sleep(2)
                cap = capture.WindowCapture()
                cap.refresh()
                inp = Input(safety, cap)
                r = Start(config.load(), cap, inp, safety).calibrate()
                if r is None:
                    self.logq.put("!\x00Calibration failed. Turn shift lock on, look at the sky, try again")
                    return
                cfg = config.load()
                cfg["combat"]["mouse_units_per_pixel"], cfg["combat"]["mouse_units_per_pixel_y"] = (round(v, 4) for v in r)
                with open(ROOT / "config.json", "w", encoding="utf-8") as fh:
                    json.dump(cfg, fh, indent=2)
                (ROOT / "logs" / "camera.json").unlink(missing_ok=True)     # what START remembers: this is newer
                self.cfg = cfg
                self.logq.put("\x00Calibrated")
            except RobloxNotInFront:
                self.logq.put("!\x00Calibration stopped: Roblox was not in front.")
            except EmergencyStop:
                self.logq.put("~\x00Calibration stopped.")
            except Exception as exc:
                self.logq.put(f"!\x00Calibration failed: {exc}")
            finally:
                safety.request_stop("calibration done")
        threading.Thread(target=job, daemon=True).start()

    def toggle_record(self):
        """Save a picture of Roblox every 2 s while you play yourself (training pictures for the titan finder)."""
        if getattr(self, "_rec_stop", None) is not None:
            self._rec_stop.set()
            return
        if capture.find_roblox() is None:
            self.say("No Roblox window found.", "err")
            return
        stop = self._rec_stop = threading.Event()
        folder = ROOT / "logs" / "record" / time.strftime("%Y%m%d_%H%M%S")
        folder.mkdir(parents=True, exist_ok=True)
        self._name_record("Stop recording")
        self.say("Recording while you play")
        limit = 300

        def job():
            import cv2
            n = 0
            try:
                cap = capture.WindowCapture()
                cap.refresh()
                while not stop.is_set() and n < limit:
                    if capture.roblox_in_front(cap.hwnd):  # only Roblox, never other windows on top
                        frame = cap.grab()
                        if frame is not None:
                            cv2.imwrite(str(folder / f"{n:04d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                            n += 1
                    stop.wait(2.0)
            except Exception as exc:
                self.logq.put(f"!\x00Recording failed: {exc}")
            finally:
                self.logq.put(f"\x00Recording saved, {n} pictures")
                self.root.after(0, self._record_stopped)
        threading.Thread(target=job, daemon=True).start()

    def _record_stopped(self):
        self._rec_stop = None
        self._name_record("Record")

    def _name_record(self, text):
        self.rec_btn.set(text)
        self.rec_btn.master.lay(self.rec_btn.master.winfo_width())

    def open_logs(self):
        d = ROOT / self.cfg["safety"].get("log_dir", "logs")
        d.mkdir(exist_ok=True)
        if IS_WINDOWS:
            os.startfile(d)
        else:
            self.say(str(d))

    # ------------------------------------------------------------------- loop
    def say(self, msg, level=""):
        self.logq.put(("!" if level == "err" else "~" if level == "warn" else "") + "\x00" + msg)

    def _append(self, line):
        """A line into the list on Home, the newest one on top."""
        tag = ""
        if "\x00" in line:
            flag, line = line.split("\x00", 1)
            tag = {"!": "err", "~": "warn"}.get(flag, "")
            self.note_var.set(line)
            self.note.configure(fg={"err": widgets.RED, "warn": widgets.ORANGE}.get(tag, widgets.MUTED))
        self.text.configure(state="normal")
        if self.empty:
            self.empty = False
            self.text.delete("1.0", "end")
        self.text.insert("1.0", time.strftime("%H:%M:%S"), ("time", "line"), "\t" + line + "\n", (tag, "line"))
        if int(self.text.index("end-1c").split(".")[0]) > 2000:
            self.text.delete("1500.0", "end")
        self.text.configure(state="disabled")

    def _poll(self):
        try:
            while True:
                self._append(self.logq.get_nowait())
        except queue.Empty:
            pass
        rn = self.runner
        if rn is not None:
            from aotr.runner import ACTIVE_STATES
            waiting = not rn.cfg["mission"].get("auto_menus") and rn.state not in ACTIVE_STATES
            status = {"IN_MISSION": "Fighting", "MISSION_END": "Mission done", "LOADING": "Loading",
                      "MENU": "In the menu", "HEAL": "Healing"}.get(rn.state, "Waiting for a mission" if waiting else "Running")
            if rn.state == "MENU" and rn.menu.lost:
                status = "Rejoining"
            elif rn.state == "IN_MISSION" and rn.combat.last_action in ("shift", "shifting"):
                status = "Transforming"
            if self.vars["status"].get() != "Stopping":
                self.vars["status"].set(status)
        for job in (self._draw_strip, self._show_numbers):
            try:
                job()
            except Exception as exc:    # the window goes on without it
                if not self.strip_failed:
                    self.strip_failed = True
                    logging.getLogger("aotr").warning("overlay: %s: %s", type(exc).__name__, exc)
        self.root.after(250, self._poll)

    def _show_numbers(self):
        """The same numbers as in the strip over the game."""
        if self.last_seen is None:
            return
        _hwnd, runs, seconds = self.last_seen
        cells, most = dict(self.totals.cells(runs, seconds)), self.cfg["mission"]["max_runs"]
        self.numbers.show([f"{runs} / {most}" if most else cells["MISSIONS"], cells["RUNTIME"], cells["FAILED"], cells["GOLD"],
                           cells["GEMS"], cells["LEGENDARY PERKS"]])

    def on_close(self):
        self._typed()
        if self.worker and self.worker.is_alive():
            self.stop()
            self.worker.join(timeout=3)
        self.root.destroy()


def main():
    root = tk.Tk()
    try:
        App(root)
        root.mainloop()
    except Exception:
        crash = ROOT / "logs" / "gui_crash.txt"
        crash.parent.mkdir(exist_ok=True)
        crash.write_text(traceback.format_exc(), encoding="utf-8")
        messagebox.showerror("AOTR Macro", f"The window crashed. Details saved in {crash}")


if __name__ == "__main__":
    main()

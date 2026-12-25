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
from tkinter import messagebox, ttk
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

from aotr import capture, config, log, modifiers, overlay, rewards, sendlogs, update, vision  # noqa: E402
from aotr.inputs import SCAN  # noqa: E402
from aotr.menu import DIFFICULTIES  # noqa: E402
from aotr.safety import VK  # noqa: E402

IS_WINDOWS = sys.platform == "win32"
ACCENT, BG, PANEL, FG, MUTED = "#e0a526", "#16181d", "#20232b", "#e8e8e8", "#8b90a0"
GREEN, RED = "#2f9e44", "#c92a2a"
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
        self._build()
        self._load_settings()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        if IS_WINDOWS:
            threading.Thread(target=self._watch_start_key, daemon=True).start()
        self.root.after(200, self._poll)
        self.say("Ready")
        self.root.after(1500, lambda: self._look_for_update(quiet=True))

    # ------------------------------------------------------------------ layout
    def _build(self):
        r = self.root
        r.title("AOTR Macro")
        r.configure(bg=BG)
        r.minsize(480, 520)
        st = ttk.Style(r)
        st.theme_use("clam")
        st.configure(".", background=BG, foreground=FG, fieldbackground=PANEL, font=("Segoe UI", 10))
        st.configure("Panel.TFrame", background=PANEL)
        st.configure("Panel.TLabel", background=PANEL, foreground=FG)
        st.configure("Muted.TLabel", background=PANEL, foreground=MUTED, font=("Segoe UI", 9))
        st.configure("Value.TLabel", background=PANEL, foreground=FG, font=("Segoe UI", 11, "bold"))
        st.configure("Title.TLabel", background=BG, foreground=ACCENT, font=("Segoe UI", 18, "bold"))
        st.configure("Sub.TLabel", background=BG, foreground=MUTED, font=("Segoe UI", 9))
        st.configure("TCheckbutton", background=PANEL, foreground=FG)
        st.map("TCheckbutton", background=[("active", PANEL)], foreground=[("disabled", "#5c6170")])
        st.configure("TButton", background="#2c303a", foreground=FG, borderwidth=0, padding=6)
        st.map("TButton", background=[("active", "#3a3f4b"), ("disabled", "#23262e")],
               foreground=[("disabled", "#5c6170")])
        st.configure("TCombobox", fieldbackground="#2c303a", background="#3a3f4b", foreground=FG,
                     arrowcolor=FG, bordercolor=PANEL, padding=5)
        st.map("TCombobox", background=[("active", "#4a505e"), ("readonly", "#3a3f4b")], fieldbackground=[("disabled", "#23262e"), ("readonly", "#2c303a")],
               foreground=[("disabled", "#5c6170"), ("readonly", FG)],
               selectbackground=[("readonly", "#2c303a")], selectforeground=[("readonly", FG)])
        for opt, col in (("background", "#2c303a"), ("foreground", FG),
                         ("selectBackground", ACCENT), ("selectForeground", BG)):
            r.option_add(f"*TCombobox*Listbox.{opt}", col)
        st.configure("TNotebook", background=BG, borderwidth=0, bordercolor=BG, lightcolor=BG, darkcolor=BG, tabmargins=0)
        st.configure("TNotebook.Tab", background=PANEL, foreground=MUTED, borderwidth=0, bordercolor=BG, lightcolor=PANEL,
                     darkcolor=PANEL, focuscolor=PANEL, padding=(18, 7), font=("Segoe UI", 10, "bold"))
        st.map("TNotebook.Tab", background=[("selected", "#2c303a")], foreground=[("selected", ACCENT)],
               lightcolor=[("selected", "#2c303a")], padding=[("selected", (18, 7))], expand=[("selected", (0, 0, 0, 0))])

        head = ttk.Frame(r)
        head.pack(fill="x", padx=16, pady=(14, 6))
        ttk.Label(head, text="AOTR Macro", style="Title.TLabel").pack(anchor="w")
        self.keys_var = tk.StringVar()
        ttk.Label(head, textvariable=self.keys_var, style="Sub.TLabel").pack(anchor="w")

        btns = tk.Frame(r, bg=BG)
        btns.pack(fill="x", padx=16, pady=4)
        self.start_btn = tk.Button(btns, text="▶  START", command=self.start, bg=GREEN, fg="white",
                                   activebackground="#37b24d", activeforeground="white", relief="flat",
                                   font=("Segoe UI", 13, "bold"), height=2, cursor="hand2")
        self.start_btn.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.stop_btn = tk.Button(btns, text="■  STOP", command=self.stop, bg="#3a3f4b", fg="#9aa0ad",
                                  activebackground="#e03131", activeforeground="white", relief="flat",
                                  font=("Segoe UI", 13, "bold"), height=2, state="disabled")
        self.stop_btn.pack(side="left", fill="x", expand=True, padx=(6, 0))

        # what happened last, below the tabs: visible on every one of them
        self.note_var = tk.StringVar()
        self.note = ttk.Label(r, textvariable=self.note_var, style="Sub.TLabel")
        self.note.pack(side="bottom", anchor="w", padx=16, pady=(2, 10))
        self.tabs = ttk.Notebook(r)
        self.tabs.pack(fill="both", expand=True, padx=16, pady=(4, 0))
        home, macro, room, hook, sett = (ttk.Frame(self.tabs) for _ in range(5))
        for page, text in ((home, "Home"), (macro, "Macro"), (room, "Mission"), (hook, "Webhook"), (sett, "Settings")):
            self.tabs.add(page, text=text)

        def panel(page, pady=4):
            f = ttk.Frame(page, style="Panel.TFrame", padding=(12, 8))
            f.pack(fill="x", pady=pady)
            return f

        def number(f, row, text, var, low, high, step):
            ttk.Label(f, text=text, style="Panel.TLabel").grid(row=row, column=0, sticky="w", pady=3)
            tk.Spinbox(f, from_=low, to=high, increment=step, textvariable=var, width=6, bg="#2c303a", fg=FG,
                       buttonbackground="#2c303a", relief="flat", insertbackground=FG).grid(row=row, column=1, sticky="w", padx=8)

        def save_button(page):
            ttk.Button(page, text="Save", command=self.save_settings).pack(anchor="e", pady=4)

        # -- Home
        # status
        stat = ttk.Frame(home, style="Panel.TFrame", padding=(12, 8))
        stat.pack(fill="x", padx=0, pady=(8, 4))
        self.vars = {k: tk.StringVar(value=v) for k, v in (("status", "Idle"), ("runs", "-"), ("time", "-"))}
        for col, (label, key) in enumerate((("Status", "status"), ("Runs", "runs"), ("Time", "time"))):
            ttk.Label(stat, text=label, style="Muted.TLabel").grid(row=0, column=col, sticky="w", padx=6)
            ttk.Label(stat, textvariable=self.vars[key], style="Value.TLabel").grid(row=1, column=col, sticky="w", padx=6)
        for c, width in enumerate((200, 110, 90)):  # nothing moves when a text gets longer
            stat.columnconfigure(c, weight=1, minsize=width)

        # log
        logf = ttk.Frame(home, style="Panel.TFrame", padding=(8, 8))
        logf.pack(fill="both", expand=True, pady=(4, 0))
        self.text = tk.Text(logf, height=11, width=54, bg="#111317", fg="#c9ccd4", relief="flat", wrap="word",
                            font=("Consolas", 9), state="disabled", insertbackground=FG)
        sb = ttk.Scrollbar(logf, command=self.text.yview)
        self.text.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.text.pack(side="left", fill="both", expand=True)
        self.text.tag_configure("warn", foreground="#ffa94d")
        self.text.tag_configure("err", foreground="#ff6b6b")

        # -- Macro
        pick = ttk.Frame(macro, style="Panel.TFrame", padding=(12, 8))
        pick.pack(fill="x", pady=(8, 4))
        ttk.Label(pick, text="Macro", style="Panel.TLabel").grid(row=0, column=0, sticky="w")
        self.macro_var = tk.StringVar()
        self.macro_box = ttk.Combobox(pick, textvariable=self.macro_var, state="readonly", width=26,
                                      values=config.macros(self.cfg), font=("Segoe UI", 11, "bold"))
        self.macro_box.grid(row=0, column=1, sticky="ew", padx=(12, 0))
        self.macro_box.bind("<<ComboboxSelected>>", self.choose_macro)
        ttk.Label(pick, text="Route", style="Panel.TLabel").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.route_var = tk.StringVar()
        self.route_box = ttk.Combobox(pick, textvariable=self.route_var, state="readonly", width=26, font=("Segoe UI", 11))
        self.route_box.grid(row=1, column=1, sticky="ew", padx=(12, 0), pady=(6, 0))
        self.route_box.bind("<<ComboboxSelected>>", self.choose_route)
        pick.columnconfigure(1, weight=1)

        # combos
        comb = ttk.Frame(macro, style="Panel.TFrame", padding=(12, 8))
        comb.pack(fill="x", pady=4)
        self.combo_vars = {}

        def boxes(row, label, values, chosen):
            """One row of the panel: a dropdown for each place in the combo."""
            ttk.Label(comb, text=label, style="Panel.TLabel").grid(row=row, column=0, sticky="w", pady=3)
            made = []
            for i in range(COMBO_LENGTH):
                var = tk.StringVar(value=NO_SLOT)
                box = ttk.Combobox(comb, textvariable=var, state="readonly", width=7, values=values)
                box.grid(row=row, column=i + 1, padx=(8 if i == 0 else 3, 0))
                box.bind("<<ComboboxSelected>>", chosen)
                made.append((var, box))
            return made

        for i in range(COMBO_LENGTH):
            ttk.Label(comb, text=str(i + 1), style="Muted.TLabel").grid(row=0, column=i + 1, padx=(8 if i == 0 else 3, 0))
        for row, (key, (label, slots)) in zip((1, 3), COMBOS.items()):
            self.combo_vars[key] = [var for var, _box in boxes(row, label, [NO_SLOT, *slots], self.choose_combo)]
        self.range_boxes = boxes(2, "Range", RANGES, self.choose_range)
        ttk.Label(comb, text="Range is for the skill above it. Close: right above the titans. Long: from high up.",
                  style="Muted.TLabel").grid(row=4, column=0, columnspan=COMBO_LENGTH + 1, sticky="w", pady=(6, 0))
        fight = panel(macro)
        self.shift_var, self.gather_var = tk.IntVar(), tk.BooleanVar()
        number(fight, 0, "Transform at (%)", self.shift_var, 10, 100, 5)
        self.gather_box = ttk.Checkbutton(fight, text="Gather titans first", variable=self.gather_var)
        self.gather_box.grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 0))
        save_button(macro)

        # -- Mission: what the macro chooses in the menu. Saved right away
        level = panel(room, (8, 4))
        self.difficulty_var, self.first_var, self.own_var = tk.StringVar(), tk.BooleanVar(), tk.BooleanVar()
        ttk.Label(level, text="Difficulty", style="Panel.TLabel").grid(row=0, column=0, sticky="w", pady=3)
        self.difficulty_box = ttk.Combobox(level, textvariable=self.difficulty_var, state="readonly", width=12,
                                           values=[d.title() for d in DIFFICULTIES])
        self.difficulty_box.grid(row=0, column=1, sticky="w", padx=8)
        self.difficulty_box.bind("<<ComboboxSelected>>", self.choose_mission)
        ttk.Checkbutton(level, text="Set up the first mission too (START in the lobby)", variable=self.first_var,
                        command=self.choose_mission).grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 0))
        mods = panel(room)
        ttk.Checkbutton(mods, text="Choose the modifiers", variable=self.own_var,
                        command=self.choose_mission).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 6))
        self.mod_boxes = {}
        for i, name in enumerate(modifiers.NAMES):
            var = tk.BooleanVar()
            box = ttk.Checkbutton(mods, text=name.title(), variable=var, command=lambda name=name: self.choose_mission(name=name))
            box.grid(row=1 + i % 5, column=i // 5, sticky="w", padx=(16 if i < 5 else 0, 0), pady=1)
            self.mod_boxes[name] = var, box
        for c in range(3):
            mods.columnconfigure(c, weight=1)
        ttk.Label(room, text="The macro sets this in the menu. A change counts after the mission that is running.",
                  style="Sub.TLabel").pack(anchor="w", pady=(4, 0))

        # -- Webhook. The link is a password of sorts: never shown, never in config.json or the log
        link = panel(hook, (8, 4))
        ttk.Label(link, text="Discord webhook link", style="Panel.TLabel").pack(anchor="w")
        self.webhook_var = tk.StringVar(value=rewards.link())
        tk.Entry(link, textvariable=self.webhook_var, show="\u2022", bg="#2c303a", fg=FG, relief="flat",
                 insertbackground=FG).pack(fill="x", pady=(6, 8), ipady=5)
        ttk.Label(link, text="Sends your rewards after every run. Leave it empty to turn it off.", style="Muted.TLabel").pack(anchor="w")
        row = ttk.Frame(hook)
        row.pack(anchor="e", pady=4)
        ttk.Button(row, text="Test", command=self.test_webhook).pack(side="left", padx=(0, 6))
        ttk.Button(row, text="Save", command=self.save_settings).pack(side="left")
        logs = panel(hook)
        ttk.Label(logs, text="Send the logs of the last runs as one file", style="Panel.TLabel").pack(side="left")
        self.logs_btn = ttk.Button(logs, text="Send logs", command=self.send_logs)
        self.logs_btn.pack(side="right")

        # -- Settings
        runs = panel(sett, (8, 4))
        self.runs_var, self.menu_var, self.long_var = tk.IntVar(), tk.IntVar(), tk.DoubleVar()
        number(runs, 0, "Stop after (runs, 0 = never)", self.runs_var, 0, 10000, 10)
        number(runs, 1, "Leave to menu at retry (0 = never)", self.menu_var, 0, 1000, 1)
        number(runs, 2, "Restart a mission after (minutes, 0 = never)", self.long_var, 0, 60, 1)
        save_button(sett)
        keys = panel(sett)
        self.key_btns = {}
        for i, (key, (label, _)) in enumerate(KEYS.items()):
            ttk.Label(keys, text=label, style="Panel.TLabel").grid(row=0, column=2 * i, sticky="w", padx=(0 if i == 0 else 20, 8))
            self.key_btns[key] = ttk.Button(keys, width=12, command=lambda key=key: self.choose_key(key))
            self.key_btns[key].grid(row=0, column=2 * i + 1, sticky="w")
        self.strip_var = tk.BooleanVar()
        ttk.Checkbutton(keys, text="Show the overlay in the game", variable=self.strip_var,
                        command=self.choose_strip).grid(row=1, column=0, columnspan=4, sticky="w", pady=(6, 0))
        self.root.bind("<KeyPress>", self._key_pressed, add="+")
        tools = panel(sett)
        self.frames_var = tk.BooleanVar()
        ttk.Checkbutton(tools, text="Save debug pictures", variable=self.frames_var).grid(row=0, column=0, columnspan=4, sticky="w")
        self.rec_btn = ttk.Button(tools, text="Record", command=self.toggle_record)
        for i, button in enumerate((ttk.Button(tools, text="Open logs", command=self.open_logs),
                                    ttk.Button(tools, text="Test picture", command=self.test_picture),
                                    ttk.Button(tools, text="Calibrate", command=self.calibrate), self.rec_btn)):
            button.grid(row=1, column=i, sticky="ew", padx=(0 if i == 0 else 4, 0), pady=(6, 0))
            tools.columnconfigure(i, weight=1, uniform="tools")
        news = panel(sett)
        ttk.Label(news, text=f"Version {update.installed()}", style="Panel.TLabel").pack(side="left")
        self.update_btn = ttk.Button(news, text="Check for updates", command=self.update_clicked)
        self.update_btn.pack(side="right")
        try:    # up to version 1.1.0 an access key for GitHub could be saved here, nothing needs it any more
            (ROOT / "github_key.txt").unlink(missing_ok=True)
        except OSError:
            pass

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
        self.update_btn.configure(text="Updating...", state="disabled")
        self.say(f"Getting version {self.found['version']}. The window opens again by itself.")
        self._in_background(lambda: update.install(self.found), self._updated)

    def _look_for_update(self, quiet=False):
        self.update_btn.configure(state="disabled")

        def done(found, problem):
            self.update_btn.configure(state="normal")
            self.found = found
            if found:
                self.update_btn.configure(text=f"Update to {found['version']}")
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
        self.update_btn.configure(text=f"Update to {self.found['version']}", state="normal")
        self.say(f"Not updated: {problem}. Nothing was changed.", "err")

    # ---------------------------------------------------------------- settings
    def choose_macro(self, _event=None):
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
        self.macro_box.selection_clear()
        self.say(f"Macro: {name}")

    def choose_route(self, _event=None):
        """Another route in the dropdown: save it right away, a running macro flies it from the next mission on."""
        self.route_box.selection_clear()
        if self.route_var.get() != self.cfg["combat"].get("route") and self.save_settings(quiet=True):
            self.say(f"Route: {self.route_var.get()}")

    def choose_mission(self, _event=None, name=None):
        """Difficulty, modifiers or the first mission were changed: save it right away. A running macro makes the new mission
        after the one that is running. name = the modifier that was clicked."""
        self.difficulty_box.selection_clear()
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
        for _var, box in self.mod_boxes.values():
            box.configure(state="normal" if self.own_var.get() else "disabled")

    def _combo(self, key):
        return [v.get() for v in self.combo_vars[key] if v.get() != NO_SLOT]

    def choose_combo(self, event):
        """A slot of a combo was changed: save it right away, a running macro uses it from now on."""
        event.widget.selection_clear()
        for slot, (var, _box) in zip(self.combo_vars["combat_skills"], self.range_boxes):
            if str(event.widget.cget("textvariable")) == str(slot):
                # the range belongs to the skill, so it moves with it to the new place
                var.set(NO_SLOT if slot.get() == NO_SLOT else config.usual_range(self.cfg["keys"], slot.get()).title())
        if self.save_settings(quiet=True):
            self._load_settings()  # closes gaps
            self.say("Combo saved")

    def _ranges(self):
        """The range of each skill in the combo. "" for one that was just added: it gets the usual one."""
        return [var.get().lower() if var.get() in RANGES else ""
                for slot, (var, _box) in zip(self.combo_vars["combat_skills"], self.range_boxes) if slot.get() != NO_SLOT]

    def _keep_ranges(self, keys):
        """Into the settings: the range at each place, and for each skill the one chosen last."""
        keys["combo_ranges"] = self._ranges()
        keys["skill_ranges"] = {**(keys.get("skill_ranges") or {}),
                                **{slot: chosen for slot, chosen in zip(keys["combat_skills"], keys["combo_ranges"]) if chosen}}

    def choose_range(self, event):
        """The range of a skill was changed: save it right away, a running macro uses it from now on."""
        event.widget.selection_clear()
        if self.save_settings(quiet=True):
            self.say("Range saved")

    @staticmethod
    def _write_config(cfg):
        with open(ROOT / "config.json", "w", encoding="utf-8") as fh:
            json.dump(cfg, fh, indent=2, ensure_ascii=False)

    def _load_settings(self):
        self.macro_var.set(self.cfg.get("macro", ""))
        routes = list(config.routes(self.cfg))
        self.route_box.configure(values=routes, state="readonly" if routes else "disabled")
        self.route_var.set(self.cfg["combat"].get("route", "") if routes else ONE_ROUTE)
        self.shift_var.set(int(round(self.cfg["combat"]["shift_at_fraction"] * 100)))
        self.runs_var.set(int(self.cfg["mission"]["max_runs"]))
        self.menu_var.set(int(self.cfg["mission"].get("menu_after_retries", 0)))
        self.long_var.set("%g" % self.cfg["mission"].get("restart_minutes", 0))
        self.difficulty_var.set(str(self.cfg["mission"].get("difficulty", "")).title())
        self.first_var.set(bool(self.cfg["mission"].get("auto_menus", False)))
        want = modifiers.wanted(self.cfg)
        self.own_var.set(want is not None)
        for name, (var, _box) in self.mod_boxes.items():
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
        for i, (var, box) in enumerate(self.range_boxes):
            used = i < len(self.cfg["keys"]["combat_skills"])
            var.set(config.skill_range(self.cfg["keys"], i).title() if used else NO_SLOT)
            box.configure(state="readonly" if used else "disabled")
        self.gather_box.configure(state="normal" if self.cfg["mission"]["map"] == "OUTSKIRTS" else "disabled")

    def save_settings(self, quiet=False):
        try:
            shift = max(10, min(100, int(self.shift_var.get())))
            runs = max(0, int(self.runs_var.get()))
            menu = max(0, int(self.menu_var.get()))
            minutes = max(0.0, float(self.long_var.get()))
        except (tk.TclError, ValueError):
            messagebox.showwarning("AOTR Macro", "Please enter numbers only.")
            return False
        if not rewards.save_link(self.webhook_var.get()):
            messagebox.showwarning("AOTR Macro", "That is not a Discord webhook link.")
            return False
        cfg = config.load()  # re-read: keep any hand edits to config.json
        cfg["combat"]["shift_at_fraction"] = shift / 100
        mission = {"max_runs": runs, "menu_after_retries": menu, "restart_minutes": minutes, "difficulty": self.difficulty_var.get().upper(),
                   "auto_menus": bool(self.first_var.get()),
                   "modifiers": [n for n, (var, _box) in self.mod_boxes.items() if var.get()] if self.own_var.get() else None}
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
            button.configure(text="Press a key..." if key == self.choosing else self._key(key).upper())
        self.keys_var.set(f"{self._key('start_key').upper()} starts  ·  {self._key('stop_key').upper()} stops")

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
        self.say("Overlay on" if self.strip_var.get() else "Overlay off")

    def _strip_wanted(self):
        return bool(self.cfg["safety"].get("overlay", True))

    def _keep_safety(self, key, value):
        """Save this one setting right away. The other boxes of the window wait for their Save button."""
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

    def start(self, from_hotkey=False):
        if self.updating or self.worker and self.worker.is_alive():
            return
        if not self.save_settings(quiet=True):
            return
        hwnd = capture.find_roblox()
        if hwnd is None:
            self.say("No Roblox window found. Open Roblox first (not minimised).", "err")
            return
        if not from_hotkey:
            self._focus_roblox(hwnd)
        self.start_btn.configure(state="disabled", bg="#2b5f36")
        self.stop_btn.configure(state="normal", bg=RED, fg="white", cursor="hand2")
        self.macro_box.configure(state="disabled")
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
        self.start_btn.configure(state="normal", bg=GREEN)
        self.macro_box.configure(state="readonly")
        self.stop_btn.configure(state="disabled", bg="#3a3f4b", fg="#9aa0ad", cursor="")
        self.vars["status"].set("Stopped")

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
        if not self.save_settings(quiet=True):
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
        if not self.save_settings(quiet=True):
            return
        self.logs_btn.configure(state="disabled")
        self.say("Sending the logs...")
        about = f"Screen {self.root.winfo_screenwidth()}x{self.root.winfo_screenheight()}"

        def done(result, problem):
            what, problem = result or (None, problem)
            self.logs_btn.configure(state="normal")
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
        self.rec_btn.configure(text="Stop recording")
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
        self.rec_btn.configure(text="Record")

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
        tag = ""
        if "\x00" in line:
            flag, line = line.split("\x00", 1)
            tag = {"!": "err", "~": "warn"}.get(flag, "")
            self.note_var.set(line)
            self.note.configure(foreground={"err": "#ff6b6b", "warn": "#ffa94d"}.get(tag, MUTED))
            line = time.strftime("%H:%M:%S ") + line
        self.text.configure(state="normal")
        self.text.insert("end", line + "\n", tag)
        if int(self.text.index("end-1c").split(".")[0]) > 2000:
            self.text.delete("1.0", "500.0")
        self.text.configure(state="disabled")
        self.text.see("end")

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
                      "MENU": "In the menu"}.get(rn.state, "Waiting for a mission" if waiting else "Running")
            if rn.state == "MENU" and rn.menu.lost:
                status = "Rejoining"
            elif rn.state == "IN_MISSION" and rn.combat.last_action in ("shift", "shifting"):
                status = "Transforming"
            if self.vars["status"].get() != "Stopping":
                self.vars["status"].set(status)
            most = rn.cfg["mission"]["max_runs"]
            self.vars["runs"].set(f"{rn.runs} / {most}" if most else str(rn.runs))
            secs = int(time.monotonic() - self.started_at)
            self.vars["time"].set(f"{secs // 3600}:{secs // 60 % 60:02d}:{secs % 60:02d}")
        try:
            self._draw_strip()
        except Exception as exc:    # the window goes on without it
            if not self.strip_failed:
                self.strip_failed = True
                logging.getLogger("aotr").warning("overlay: %s: %s", type(exc).__name__, exc)
        self.root.after(250, self._poll)

    def on_close(self):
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

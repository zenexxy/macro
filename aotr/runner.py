"""The farm loop: a state machine driven by what is on screen.
Every screen has a timeout; a stuck screen gets one recovery try (Esc / Back) and counts as a failure.
After ``max_consecutive_failures`` in a row the macro stops safely instead of guessing."""
import threading
import time

from . import capture, log, modifiers, rejoin, retries, rewards, vision
from .combat import Combat
from .heal import Heal
from .inputs import RobloxNotInFront
from .menu import Menu
from .offline import Offline
from .rewards import Rewards
from .safety import EmergencyStop
from .start import Start


# States the macro acts in when you set the mission up yourself (mission.auto_menus false)
ACTIVE_STATES = {"IN_MISSION", "MISSION_END", "LOADING"}
OUTSIDE = 3, 8      # a page outside the mission has to be read this often in a row, over this many seconds, to end a fight
EMPTY = 5, 2, 15    # 0 spears have to be read this often in a row, over this many seconds, and later in the mission than this


class Runner:
    def __init__(self, cfg, cap, inp, safety, reader):
        self.cfg, self.cap, self.inp, self.safety, self.reader = cfg, cap, inp, safety, reader
        self.combat = Combat(cfg, inp, safety)
        self.combat.kills.reader = reader
        self.rewards = Rewards(reader)   # what every run gave, to a Discord webhook
        self.start = Start(cfg, cap, inp, safety)
        self.log = log.get()
        self.state = "UNKNOWN"
        self.state_since = time.monotonic()
        self.runs = 0
        self.failures = 0
        self.last_identify = 0.0
        self._id_thread = None
        self._id_result = None
        self.started_at = time.monotonic()
        self._mission_stats = {}
        self._last_report = 0.0
        self._last_snapshot = 0.0
        self._calibrate_next = cfg["combat"].get("auto_calibrate", True)
        self._new_mission = True    # wait until it is completely loaded before doing anything
        self._fresh = False         # this mission was loaded while we watched: we stand on the start platform
        self._loaded_since = None   # everything of the HUD is there since then
        self._reloading = None      # RETRY was pressed: when. Until the new mission is there only its HUD matters
        self._counted_end = None
        self._ended = False         # this mission is over and counted, and the next one is not there yet
        self._outside = []          # when a page outside the mission was read in the middle of a fight
        self._retry = {"clicks": 0, "at": -99.0, "starting": False}
        self.retries = retries.load()   # RETRYs since the last LEAVE. A rejoin in between does not count as one
        self._played = modifiers.played() or modifiers.chosen(cfg)     # difficulty and modifiers of the mission that is running
        self.offline = Offline(cfg, reader)
        self.menu = Menu(cfg, inp, safety, reader, self.offline)
        self.heal = Heal(cfg, inp, safety, reader)
        self._after_heal = "MISSION_END"    # where it goes on: RETRY, or LEAVE and through the menu
        self._menu_tries = 0
        self._fitted = False
        self._measured = False      # how fast pictures of this screen come, once for the log
        self._mission_since = None  # when this mission started
        self._no_spears = None      # 0 spears are read since: [when, pictures in a row]
        self._ran_out = False       # the spears ran out in this mission before the titan form
        self._joins = 0             # how often the game was opened anew in a row

    # ---------------------------------------------------------------------------
    def run(self):
        self.log.info("started - %s stops everything", self.cfg["safety"]["stop_key"].upper())
        log.PICTURES[0] = self.cfg["safety"].get("save_debug_frames", True)
        try:
            while not self._enough():
                self.safety.check()
                frame = self.cap.grab()
                if frame is None:
                    self.log.warning("no Roblox window - waiting")
                    self.safety.sleep(2); continue
                try:
                    if not self._fitted:
                        self._see_screen()
                        continue
                    self.step(frame)
                    if getattr(self, "_paused", False):
                        self._paused = False
                        self.log.info("Roblox is in front again - going on")
                except RobloxNotInFront:
                    self.inp.release_all()
                    self.combat._stop_moving()
                    if not getattr(self, "_paused", False):
                        self._paused = True
                        self.log.info("Roblox is not in front - paused (click into Roblox to go on)")
                    self.safety.progress()
                    self.safety.sleep(1)
                    if self._mission_since is not None:
                        self._mission_since += 1    # a pause does not count
                    self._no_spears = None
                    continue
                except EmergencyStop:
                    raise
                except Exception as exc:  # one bad tick never ends the run
                    self.log.exception("error in state %s: %s", self.state, exc)
                    self._fail(frame, f"exception {exc}")
                if self.safety.stalled_for() > self.cfg["safety"]["stall_seconds"]:
                    self._fail(frame, "nothing happened for a long time")
                    self.safety.progress()
        except EmergencyStop as e:
            self.log.info("STOPPED: %s", e)
        finally:
            self.inp.release_all()
            self._late_rewards()
            self.rewards.wait(8)
            log.flush()
            self.log.info("finished: %d runs", self.runs)

    def _see_screen(self):
        """Once, as soon as Roblox is in front: which screen this is. Everything fits itself to it (layout.py)."""
        hwnd = getattr(self.cap, "hwnd", None)
        if hwnd and capture.IS_WINDOWS:
            if not capture.roblox_in_front(hwnd):
                raise RobloxNotInFront()
            self.cap.layout.note = self.log.info
            self.log.info("Roblox is %dx%d, display scaling %d %%", *self.cap.rect[2:], capture.scaling(hwnd))
            if not self._measured:
                self._measured = True
                speeds = self.cap.speeds()
                self.log.info("screen: %s Hz, %s", capture.refresh_rate() or "?", "speed unknown" if speeds is None else
                              "%.0f pictures a second in the middle (%.0f the other way, %.2f the same)" % speeds)
        self._fitted = True

    # ---------------------------------------------------------------------------
    def step(self, frame):
        now = time.monotonic()
        if self.state != "MENU" and self.offline.check(frame):
            self._lost(frame)
        if self.state == "MENU":
            return self._through_menu(frame)
        if self.state == "HEAL":
            return self._healing(frame)
        if self.state == "IN_MISSION":
            # OCR takes seconds: while fighting, the screen check runs in the background
            # so the fight never waits for it
            screen = vision.end_screen(frame) and "MISSION_END" or self._identify_background(frame)
        elif vision.end_screen(frame):
            screen = "MISSION_END"
        elif self._reloading is not None and now - self._reloading < self.cfg["mission"].get("reload_seconds", 90):
            # between RETRY and the new mission: reading text takes seconds, the bars of the new mission are enough
            screen = "IN_MISSION" if vision.hud_visible(frame) else None
        else:
            screen = vision.identify(frame, self.reader, prefer=self._likely_next())
        if screen == "MISSION_END" and self.state == "IN_MISSION" and vision.hud_visible(frame):
            screen = None  # words that looked like it, but we are still fighting
        if screen and screen != "UNKNOWN" and screen != self.state:
            self._enter(screen)
        if not self.cfg["mission"].get("auto_menus", False) and self.state not in ACTIVE_STATES:
            # You set up the mission yourself: outside a mission the macro only watches.
            if not getattr(self, "_told_waiting", False):
                self.log.info("waiting - set up the mission and press Start; the macro takes over in the mission")
                self._told_waiting = True
            if self.state != "UNKNOWN":
                self._count_retries(0)      # you are in the menu yourself
            self.safety.progress()  # waiting for you is not a stall
            self.safety.sleep(1.0)
            return
        self._told_waiting = False
        if self.state not in ACTIVE_STATES and self.state != "UNKNOWN":
            self.menu.begin()
            return self._enter("MENU")
        timeout = self.cfg["timeouts_seconds"].get(self.state, 30)
        if now - self.state_since > timeout:
            self._fail(frame, f"{self.state} took longer than {timeout} s")
            self._recover()
            self._enter("UNKNOWN")
            return
        handler = getattr(self, "on_" + self.state.lower(), None)
        if handler:
            handler(frame)
        else:
            self.safety.sleep(0.3)

    def _count_retries(self, n):
        if n != self.retries:
            self.retries = n
            retries.save(n)

    def _lost(self, frame):
        """The connection is gone, whatever we were doing: rejoin, and through the menu into the same mission again."""
        self.log.warning("the connection is gone: %s", self.offline.last["text"])
        log.save_frame(frame, "offline", ext="jpg", keep=10)
        self.inp.release_all()
        self.combat._stop_moving()
        self.combat.reset()
        self._calibrate_next = self.cfg["combat"].get("auto_calibrate", True)
        self._new_mission, self._loaded_since, self._reloading, self._mission_since = True, None, None, None
        self._menu_tries = self._joins = 0
        self.menu.begin(out=True)
        self._enter("MENU")

    def _through_menu(self, frame):
        """After enough RETRYs: LEAVE, and through the menu into the same mission again (menu.py). Also after rejoining."""
        said = self.menu.step(frame)
        now = time.monotonic()
        if said == "done":
            self._menu_tries = self._joins = 0
            every = self.cfg["mission"].get("menu_after_retries", 0)
            if self.retries >= every:
                self._count_retries(0)
            elif self.retries:
                self.log.info("rejoined, that does not count: %d of %d RETRYs until the menu", self.retries, every)
            if self.menu.started and self.menu.made:
                self._played = self.menu.made
                modifiers.keep_played(self._played)
            self._ok()
            self._ended = False
            self._reloading = now if self.menu.started else None
            self.state_since = now
            self._enter("IN_MISSION")
        elif said == "stuck" and self.menu.rejoining and self._joins < 3 and rejoin.possible():
            log.save_frame(frame, "fail_MENU")
            self.log.warning("joining does not go on -> opening the game once more")
            self._join_again()
        elif said == "stuck":
            self._menu_tries += 1
            log.save_frame(frame, "fail_MENU")
            if self._menu_tries >= 3:
                self.safety.request_stop("could not get from the menu into the mission - stopped for a human to look")
                self.safety.check()
            self.log.warning("the menu does not go on -> from the top (try %d of 3)", self._menu_tries + 1)
            self.menu.begin(out=self.menu.in_menu and self.menu.seen != "end")
        elif said:
            log.save_frame(frame, "fail_MENU")
            self.safety.request_stop(said)
            self.safety.check()

    def _watch_spears(self, frame):
        """Did the thunder spears run out before the titan form? Such a mission is hardly ever done after
        restart_no_spears_seconds (_too_long), also when dying brought them back: 355 missions, 2026-12-25.
        In titan form 0 is read too, and so it is while a page of Roblox darkens the game, but then the white icons are still
        counted. So only on the gear, and only when both ways to read them say 0."""
        c, now = self.combat, time.monotonic()
        if self._ran_out or self._mission_since is None or c._shifted:
            return
        times, seconds, begin = EMPTY
        spears = c.last_hud.get("spears")
        if spears is None or spears >= .06 or now - self._mission_since < begin or \
                vision.player_form(frame, self.cfg) != "gear" or vision.spears_left(frame, self.cfg):
            self._no_spears = None
            return
        self._no_spears = self._no_spears or [now, 0]
        self._no_spears[1] += 1
        if self._no_spears[1] >= times and now - self._no_spears[0] >= seconds:
            self._ran_out = True
            bar, left = c.last_hud.get("shift"), c.kills.left
            self.log.info("the spears ran out after %.0f s (shift bar %s, %s titans left)", self._no_spears[0] - self._mission_since,
                          "?" if bar is None else f"{bar:.0%}", "?" if left is None else left)

    def _too_long(self, frame):
        """The mission is not done after restart_minutes. Not while the bars are hidden or every titan is dead: then it
        is just about to end. (But not hidden for more than a minute: then they can't be read, 2026-12-23 11:03.)
        After restart_no_spears_seconds already when the spears ran out before the titan form."""
        mission = self.cfg["mission"]
        minutes, early = mission.get("restart_minutes", 0), mission.get("restart_no_spears_seconds", 0)
        if not minutes or self._mission_since is None:
            return False
        gone = time.monotonic() - self._mission_since
        over = gone - 60 * minutes
        if over < 0:
            if not self._ran_out or not early or gone < early or not vision.hud_visible(frame) or self.combat.kills.left == 0:
                return False
        elif over < 60 and not vision.hud_visible(frame) or over < 30 and self.combat.kills.left == 0:
            return False
        if rejoin.possible():
            return True
        self.log.warning("this mission takes too long, but Roblox links don't work on this computer, so it goes on")
        self._mission_since = None
        return False

    def _restart(self, frame):
        """There is no reset in the game: leave it, join again, and through the menu into the same mission."""
        if not capture.roblox_in_front(self.cap.hwnd):
            raise RobloxNotInFront()
        k, minutes = self.combat.kills, (time.monotonic() - self._mission_since) / 60
        early = minutes < self.cfg["mission"].get("restart_minutes", 0)
        self.log.warning("mission not done after %.1f minutes%s (%s titans killed) -> leaving the game and joining again", minutes,
                         " and the spears had run out" if early else "", "?" if k.left is None else "%d of %d" % (k.done, k.all))
        log.save_frame(frame, "fail_too_long", ext="jpg", keep=20)
        self._joins = 0
        self._join_again()

    def _join_again(self):
        """Close Roblox, open the game with a link, and let the menu do the rest (SELECT under slot A, PLAY, ...)."""
        self.inp.release_all()
        self.combat._stop_moving()
        self.combat.reset()
        self._calibrate_next = self.cfg["combat"].get("auto_calibrate", True)
        self._new_mission, self._loaded_since, self._reloading, self._mission_since = True, None, None, None
        self._menu_tries, self._fitted = 0, False   # the new window can have another size
        place = self.cfg["mission"].get("place_id") or rejoin.PLACE
        while True:
            self._joins += 1
            if self.cap.hwnd and not rejoin.leave(self.cap.hwnd, self.safety):
                self.log.warning("  the Roblox window is still there")
            self.log.info("opening the game (try %d of 3)", self._joins)
            if rejoin.join(place, self._joins - 1, self.cap, self.safety):
                break
            if self._joins >= 3:
                self.safety.request_stop("Roblox did not open again - stopped for a human to look")
                self.safety.check()
        self.menu.begin(out=True, joining=True)
        self._enter("MENU")

    def _likely_next(self):
        return {"MISSION_END": ("MISSION_END", "LOADING"), "LOADING": ("LOADING",),
                "UNKNOWN": ("MISSION_END", "LOADING")}.get(self.state, ())

    def _identify_background(self, frame):
        """Start a screen check on this frame if none is running; return the last finished result."""
        if vision.hud_visible(frame):
            self._outside = []
            return None     # still fighting, nothing to read
        result, self._id_result = self._id_result, None
        if result is not None:
            result = result[1] if result[0] == self.state_since else None  # not from the mission before
        if self._id_thread is None or not self._id_thread.is_alive():
            def job(f=frame.copy(), since=self.state_since):
                try:
                    self._id_result = since, vision.identify(f, self.reader, prefer=("MISSION_END", "LOADING"))
                except Exception as exc:
                    self.log.warning("screen check failed: %s", exc)
            self._id_thread = threading.Thread(target=job, daemon=True)
            self._id_thread.start()
        return self._sure(result) if result else None

    def _sure(self, screen):
        """In the explosion of the transformation one misread word looked like the lobby (2026-12-24 16:31), and the RETRYs
        were counted from the beginning again. The lobby stays, an explosion doesn't: so read it a few times."""
        if screen in ACTIVE_STATES or screen == "UNKNOWN":
            self._outside = []
            return screen
        self._outside.append(time.monotonic())
        times, seconds = OUTSIDE
        return screen if len(self._outside) >= times and self._outside[-1] - self._outside[0] >= seconds else None

    def _enter(self, state):
        self.log.info("screen: %s -> %s", self.state, state)
        self.state, self.state_since, self._outside = state, time.monotonic(), []
        self.cap.fight = state == "IN_MISSION"
        self.safety.progress()

    def _fail(self, frame, why):
        self.failures += 1
        self.log.warning("failure %d/%d: %s", self.failures, self.cfg["safety"]["max_consecutive_failures"], why)
        if frame is not None:
            log.save_frame(frame, f"fail_{self.state}")
        if self.failures >= self.cfg["safety"]["max_consecutive_failures"]:
            self.safety.request_stop(f"{self.failures} failures in a row - stopped for a human to look")
            self.safety.check()

    def _ok(self):
        self.failures = 0

    def _recover(self):
        """Back to a known screen without guessing: press a visible BACK button if there is one.
        (No blind Esc: on the title screen Esc opens Roblox's own menu.)"""
        self.inp.release_all()
        frame = self.cap.grab()
        if frame is not None:
            for txt, cx, cy in self.reader.buttons(frame):
                if "BACK" in txt:
                    self.inp.click_at(cx, cy)
                    break
        self.safety.sleep(1.0)

    def _click_word(self, frame, region, word):
        pos = self.reader.find(frame, self.cfg["regions"][region], word)
        if pos is None:
            return False
        self.inp.click_at(*pos)
        self.safety.sleep(1.0)
        return True

    def on_loading(self, frame):
        self.combat.reset()
        self._calibrate_next = self.cfg["combat"].get("auto_calibrate", True)
        self._new_mission, self._loaded_since = True, None
        if self._reloading is None and not self.cfg["mission"].get("auto_menus", False):
            self._reloading = time.monotonic()
        self.safety.sleep(.3)

    # --- mission -------------------------------------------------------------------
    def on_in_mission(self, frame):
        self._ok()
        if self._new_mission and not self._loaded(frame):
            return "loading"
        if self._calibrate_next and vision.player_form(frame, self.cfg) == "gear":
            self._calibrate_next = False
            self.start.prepare(self._fresh)
            self.combat.faced = self.start.faced
            return "calibrate"
        if self._too_long(frame):
            return self._restart(frame)
        result = self.combat.tick(frame)
        self._watch_spears(frame)
        if self.combat.respawned:   # Shiganshina: died and back at the start, so find the gate again
            self.combat.respawned, self._calibrate_next, self._fresh = False, True, True
            self.combat._yaw = self.combat._pitch = 0.0
        self._mission_report(frame, result)
        self.safety.sleep(self.cfg["combat"]["tick_seconds"])
        return result

    def _loaded(self, frame):
        """After RETRY the bars fade in while the game still loads. Start when bars, gear and OBJECTIVES have all been
        there for loaded_seconds (at START in a running mission: half a second)."""
        now, reloading = time.monotonic(), self._reloading is not None or self._ended
        self._no_spears, self._ran_out = None, False
        # Not while the end panel is there: it flickers after the click on RETRY, and the red sky behind it looks like a full
        # health bar without gear. That was taken for a titan, and the mission counted twice (2026-12-24 20:47)
        if vision.player_form(frame, self.cfg) == "titan" and not reloading:
            self._new_mission, self._mission_since = False, now  # you pressed START as a titan
            return True
        there = vision.mission_loaded(frame, self.cfg)
        self._loaded_since = (self._loaded_since or now) if there else None
        need = self.cfg["mission"].get("loaded_seconds", 2.0) if reloading else .5
        if there and now - self._loaded_since >= need or now - self.state_since > 20:
            if reloading:
                self.log.info("the new mission is loaded -> starting run %d", self.runs + 1)
            self._fresh = reloading
            self._new_mission, self._ended, self._reloading, self._loaded_since = False, False, None, None
            self._mission_since = now
            return True
        if not there:
            self.combat.skip_cutscene(frame)
        self.safety.progress()
        self.safety.sleep(0.1)
        return False

    def _mission_report(self, frame, action):
        """Every few seconds: one log line of what the fight looks like, and now and then a picture,
        so the combat can be tuned from the log afterwards."""
        st = self._mission_stats
        st[action] = st.get(action, 0) + 1
        st["_titans"] = st.get("_titans", 0) + self.combat.last_titans
        st["_ticks"] = st.get("_ticks", 0) + 1
        now = time.monotonic()
        sc = self.cfg["safety"]
        if now - self._last_report >= sc.get("mission_report_seconds", 10):
            hud = self.combat.last_hud
            bars = " ".join(f"{k} {'-' if v is None else f'{v:.0%}'}" for k, v in hud.items())
            acts = ", ".join(f"{k} {v}" for k, v in st.items() if not k.startswith("_"))
            presses = self.inp.presses - getattr(self, "_presses_at_report", 0)
            self._presses_at_report = self.inp.presses
            self.log.info("fight (%s): %s | titans/tick %.1f | %s | %d key presses | so far: %d spears, %d skills, %d backflips, %d walls | distance %s | killed %s",
                          self.combat.phase.lower(), bars, st["_titans"] / st["_ticks"], acts, presses,
                          self.combat._shots["spears"], self.combat._shots["skills"],
                          self.combat._shots["backflips"], self.combat._shots["walls"], self.combat._dist,
                          "?" if self.combat.kills.left is None else "%d of %d" % (self.combat.kills.done, self.combat.kills.all))
            self._mission_stats, self._last_report = {}, now
        every = sc.get("mission_snapshot_seconds", 60)
        if every and sc.get("save_debug_frames") and now - self._last_snapshot >= every:
            log.save_frame(frame, "mission", ext="jpg", keep=sc.get("mission_snapshots_kept", 40))
            self._last_snapshot = now

    def _enough(self):
        """All the runs you asked for are done. max_runs 0 = never."""
        most = self.cfg["mission"]["max_runs"]
        return most > 0 and self.runs >= most

    def _report_rewards(self, frame=None, wait=False):
        """Read and send what this run gave (rewards.py). wait = the panel only just appeared: let it finish first."""
        if not self.rewards.wanted():
            return
        if wait:
            self.safety.sleep(1.5)
            frame = self.cap.grab()
        seen = [f for f in (frame, self._retry.pop("panel", None), self._retry.pop("unhealed", None)) if f is not None]
        if seen:
            self.rewards.report(max(seen, key=lambda f: len(rewards.boxes(f))), self.runs, time.monotonic() - self.started_at)

    def _late_rewards(self):
        """The last end panel went away before its rewards were read (2026-12-24 18:15: STARTING was never seen, and at
        STOP on the panel): take the last picture of it."""
        if "panel" in self._retry:
            self._report_rewards()

    def on_mission_end(self, frame):
        """Press RETRY until the button says STARTING, then wait for the next mission."""
        now, r = time.monotonic(), self._retry
        if self._counted_end is not None and self._new_mission:
            pass  # the same end again: the bars flickered while RETRY counted down (02:12: one run counted twice)
        elif self._counted_end != self.state_since:  # once per mission
            self._counted_end, self._ended = self.state_since, True
            self.inp.release_all()
            self.combat.reset()
            self._calibrate_next = self.cfg["combat"].get("auto_calibrate", True)
            self._new_mission, self._loaded_since = True, None
            self._late_rewards()
            self.runs += 1
            r = self._retry = {"clicks": 0, "at": -99.0, "starting": False, "panel": frame}
            self.log.info("mission over: run %d", self.runs)
            if self._enough():
                self._report_rewards(wait=True)
                return  # that was the last one you asked for: no RETRY
            every = self.cfg["mission"].get("menu_after_retries", 0)
            # at the 10th retry LEAVE instead of RETRY, not one mission later (the player, 2026-12-23: "it doesn't leave at retry 10")
            other = modifiers.chosen(self.cfg) != self._played
            if every and self.retries + 1 >= every or other:
                self._report_rewards(wait=True)
                self.log.info("run %d finished: %s", self.runs, self.reader.text(frame, self.cfg["regions"]["end_panel"]))
                if other:
                    self.log.info("another difficulty or other modifiers were chosen -> LEAVE, and through the menu into that mission")
                else:
                    self.log.info("retry %d of %d is due -> LEAVE, back to the menu and into the same mission again", min(self.retries + 1, every), every)
                self._count_retries(0)
                if self.heal.wanted(self._whole_panel(frame)):
                    self._heal_first("MENU")
                else:
                    self._leave()
                return
        button = vision.end_screen(frame)
        if button and "panel" in r:
            r["panel"] = frame      # until its rewards are read
        if button == "starting":
            self._reloading = now
            if not r["starting"]:
                r["starting"] = True
                self._count_retries(self.retries + 1)
                self._ok()
                every = self.cfg["mission"].get("menu_after_retries", 0)
                self.log.info("RETRY pressed%s, the next mission starts in a few seconds",
                              " (%d of %d until the menu)" % (self.retries, every) if every else "")
                log.save_frame(frame, "retry", ext="jpg", keep=10)
                self._report_rewards(frame)
                self.log.info("run %d finished: %s", self.runs, self.reader.text(frame, self.cfg["regions"]["end_panel"]))
            self.safety.progress()
            self.safety.sleep(.2)
        elif button == "ready":
            if not r["clicks"] and not r.get("healed") and self.heal.wanted(frame):
                return self._heal_first("MISSION_END")
            if now - r["at"] > 3:  # it needs a moment to answer, and a second click would take it back
                self._press_retry(frame, r)
            self.safety.sleep(.2)
        elif r["starting"] or r["clicks"] and now - r["at"] > 1:  # the panel is gone: on to the next mission
            self._reloading = now
            self._late_rewards()
            self._enter("LOADING")
        elif now - self.state_since > 5 and now - r["at"] > 3:  # another panel than we know: read the text
            r["at"] = now
            found = self._click_word(frame, "end_panel", "RETRY")
            self.log.info("the end panel looks different, RETRY %s", "found by its text" if found else "not found")
            if found:
                r["clicks"] += 1
        else:
            self.safety.sleep(.1)

    def _leave(self):
        """LEAVE, and through the menu into the same mission again."""
        self._menu_tries = 0
        self.menu.begin()
        self._enter("MENU")

    def _whole_panel(self, frame):
        """The mission was over by its text already: give the buttons of the end panel up to 2 s to fade in."""
        for _ in range(8):
            if vision.end_screen(frame):
                break
            self.safety.sleep(.25)
            new = self.cap.grab()
            frame = frame if new is None else new
        return frame

    def _heal_first(self, then):
        """We are injured: HEAL (heal.py), then go on with RETRY or LEAVE."""
        self._retry["healed"], self._after_heal = True, then
        self.log.info("heal: we are injured")
        self.heal.begin()
        self._enter("HEAL")

    def _healing(self, frame):
        if capture.IS_WINDOWS and not capture.roblox_in_front(self.cap.hwnd):
            self.heal.pause(1)
            raise RobloxNotInFront()
        r = self._retry
        if "panel" in r and not self.heal.clicks and vision.end_screen(frame):
            r["panel"] = r["unhealed"] = frame      # the rewards, before anything covers them
        said = self.heal.step(frame)
        self.safety.progress()
        if said is None:
            self.safety.sleep(.3)
        elif said == "lost" and rejoin.possible():
            self._late_rewards()
            self._joins = 0
            self._join_again()
        elif self._after_heal == "MENU":
            self._leave()
        else:
            self._enter("MISSION_END")      # it is counted already, so this only presses RETRY

    def _press_retry(self, frame, r):
        r["at"], r["clicks"] = time.monotonic(), r["clicks"] + 1
        if r["clicks"] in (1, 4):
            log.save_frame(frame, "end", ext="jpg", keep=10)
        point = vision.end_point(frame, vision.RETRY_POINT)
        if self.inp.click_at(*point, sure=True) is False:
            self.log.info("shift lock holds the cursor in the middle -> switching it off for the click")
            self.inp.tap(self.cfg["keys"]["lock"])
            self.safety.sleep(.3)
            self.inp.click_at(*point)
        self.log.info("clicked RETRY%s", "" if r["clicks"] == 1 else " again (%d)" % r["clicks"])


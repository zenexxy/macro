"""The fight, one short tick at a time (a tick never waits long, so the aim keeps following the titan).

Copied from how the game is played by hand (recordings of 2026-12-21). Outskirts Skirmish: fly across the
map so that the titans follow, fight them in one pile, transform at a full bar, stomp the crowd.
Shiganshina Breach (since 2026-12-22 the same way, compass "gate"): boosts over the wall at the gate, where all titans of
the first part stand, the same fight until they are dead, cutscene, then on the roof of the headquarters transform at
once, jump off towards the titans and stomp until all five waves are dead.
The older way to fight (hover false), from one titan to the next:
  on the gear:   launch into the sky -> pick one titan and stay on it -> grapple there with W held
                 -> dive at it, fire while the distance number is in range -> backflip away before it can hit
  after the cutscene (HQ bar on screen): shift (skill 1) -> titan form: walk at them, hit, titan skills

Behind a wall: the outline of a titan shines through walls, but the number under the crosshair is the distance
to the first thing in the way. A titan that looks far away (small) with a tiny number = there is a wall."""
import math
import random
import time

import numpy as np

from . import compass, config, gate, log, vision
from .calibrate import UP_DOWN, focal
from .height import Height
from .kills import Kills
from .numbers import BEHIND
from .spear import Spear, flight

UP_LIMIT = math.radians(80)  # Roblox stops the camera here, looking up or down


class Combat:
    def __init__(self, cfg, inp, safety):
        self.cfg, self.inp, self.safety = cfg, inp, safety
        self.c = cfg["combat"]
        self.k = cfg["keys"]
        self.log = log.get()
        self.last_hud = {}
        self.last_titans = 0
        self.last_action = ""
        self._f = focal(1440)
        self._ratio = 16 / 9
        self.kills = Kills()        # the runner gives it the text reader
        self.reset()

    def reset(self):
        """New mission: back to the first part (clear the titans, keep the shift for later)."""
        self.phase = "CLEAR"
        self.form = "gear"
        self._hq_hits = 0
        self._told_saving = False
        self.shift_pressed_at = -99.0
        self.no_target_turns = 0
        self._pitch = 0.0           # where the camera looks: radians, + = down
        self._launch_next = not self.c.get("hover", False)  # a mission starts with a launch (not on open maps)
        self._gas_ok = True         # the gas bar is grey while the boost / backflip recharges
        self._boosted_at = -99.0
        self._dist_sure = 0.0
        self._low = 0               # pictures in a row that say we are too low
        self._hops = 0              # flips in a row that did not get us up
        self._up = Height()         # how high we are and how fast we fall
        self._ground_said = -99.0, 9999.0  # last certain white number: (time, number)
        self._ground = 0            # pictures in a row that say we stand on the ground
        self._ground_since = None   # since when they do
        self._rising = None         # (until when, degrees up): boosting up out of the fight, the camera has to stay up
        self._beat = None           # open map: what we just used and wait for: {key, at, quiet, popped}
        self._spear = Spear(self.c.get("spear_near", 30), self.c.get("near_seconds", .25))  # our own spear: the left number at the crosshair
        self._idle = 0              # backflips in a row without a spear or a skill in between
        self._rate = 30.0           # pictures a second while following the numbers
        self._empty = 0             # spears and skills in a row with no titan below us and no damage
        self._fails = 0             # times in a row a skill did not go off
        self._pull_since = None     # the hook is held since then
        self._closer = {}           # a skill that did not go off: from how far away it is tried now
        self._opening = True        # open map: the first thing after the two backflips is one spear
        self._close_at = -99.0      # last press of the close skill (2)
        self._combo_at = {"combat_skills": 0, "titan_skills": 0}  # which slot of each combo comes next
        self._place = 0             # the place in the gear combo of the skill whose turn it is
        self._pressed = None        # last skill: {which, at, key, time, tries}
        self._try = None            # last boost / flip: (when, for how long the gas bar stays grey after it)
        self._no_effect = 0         # boosts / flips in a row that did nothing
        self._grab = None           # a titan holds us: {since, keys, pics, pic_at, flip_at}
        self._odd_form = None       # titan form seen without the shift key, since then
        self._odd_gear = None       # the gear seen in titan form: since when, and that picture
        self._blank_since = None    # the fight HUD is gone since then (cutscene, dead, black screen)
        self._seen_hud = False
        self._sure = 0              # pictures in a row with the crosshair on our close titan
        self._seen_at = -99.0       # last time the crosshair was on a close titan
        self._shots = {"spears": 0, "skills": 0, "backflips": 0, "walls": 0}
        self._yaw = 0.0             # where the camera looks left/right: radians since the mission started
        self._lock = None           # the one titan we go for: {yaw, pitch, size, seen, since}
        self._skip = []             # directions to leave alone for a while: (yaw, until)
        self._dist = None           # last good distance number, and when it was read
        self._dist_at = -99.0
        self._wall_seen = 0         # pictures in a row with a wall between us and the titan
        self._wall_hits = 0         # pictures in a row with something close in front of us
        self._wall_tries = 0
        self._flipped_at = -99.0
        self._spot = [0.0, 0.0]     # see _moved
        self._fired_at = -99.0
        self._skill_at = -99.0
        self._near_at = -99.0       # last time we were right above the titans
        self._blast_at = -99.0      # last time damage numbers were on the screen
        self._launched_at = -99.0
        self._above = []            # (time, how far above the titan's head, measured with the number), newest last
        self._flips = 0             # backflips since the last shot
        self._open_shots = []       # (time, distance) of shots that did no damage so far
        self._misses = 0            # times in a row that a few shots did nothing
        self._hold_fire = -99.0
        self._range = self.c.get("spear_max_distance", 300)  # fire only when the number is at most this
        self._gather = None         # gathering: {stage, leg, flown, ...}, see _gather_on()
        self._gathered = False      # done for this mission
        self._gathered_at = -99.0
        self._full_since = None     # since when the shift bar is full
        self._shifting = None       # when we pressed shift; hands off until the titan stands there
        self._shift_started = False # the slot went on cooldown: the transformation really began
        self._cooling = 0           # pictures in a row with the shift slot on cooldown
        self._shift_due = False     # bar full and slot ready: nothing else is used, stay in the air and press shift
        self._shift_tries = 0
        self._bar = 0.0, -99.0      # last shift bar that could be read, and when
        self._shift_presses = 0     # how often shift was pressed for this transformation
        self._quiet_until = -99.0   # the last spear has not exploded yet: nothing else goes off before that
        self._shift_rest = -99.0    # it does not work right now: fight on until then
        self._shifted = False       # the shift can be used once per mission
        self._move_at = -99.0       # last titan move
        self._feet_at = -99.0       # last time a titan stood around our titan's feet
        self._titan_since = None    # since when we are in titan form
        self._crowd = (0, -99.0)    # most titans around our titan so far, and when that was
        self._titan_moves = 0       # moves used in titan form
        self._combo_begun = False   # the first of them was used in this mission
        self._stack_reset()
        self._used = {}             # when each of them was used last
        self._crowds = []           # how many stood there in the last few pictures: one odd picture does not count
        self._hunt = None           # going to a titan that is left far away: {since, turns, yaw, seen}
        self._goal = None           # the one we were going to: (direction, when seen, killed so far)
        self._looked = 0, None, -99.0   # how far around we had looked when we had to stop, the best we saw, and when
        self._nowhere = 0           # boosts ahead because there was nobody anywhere
        self._hunt_again = -99.0    # looking around for them again not before that
        self._near_rounds = 0       # how often one was near without anybody getting killed
        self._below_at = -99.0      # after the titan form: when we last saw a titan below us (or had no time to look yet)
        self._below_seen = -99.0    # the same, but really seen
        self._below_look = -99.0
        self._below_none = 0        # clear pictures in a row with nobody below us
        self._grown = 0.0, 0.0      # shift bar: as full as it was so far, and the last reading
        self._fetched = 0           # how often we went for more titans before the titan form
        self._hit_at = None         # when it last grew: something was hit. None = nothing yet
        self._gas_gone = None       # since when the gas bar is empty
        self._gas_told = False
        self._gas = 1.0
        self._hq_at = None          # Shiganshina: since when we stand at the headquarters
        self._jumped = False        # ... and jumped off its roof after pressing shift
        self._skipped_at = -99.0    # last time a cutscene was skipped
        self._blank_due = False     # what has to be done after a pause without bars is still to do
        self._back_at = None        # the bars came back after a long pause: cutscene over, or we died
        self.respawned = False      # it was that: the runner prepares the start once more
        self.faced = False          # the mountains showed the right direction before the first boost (set by the runner)
        self.kills.reset()
        self._explore = None        # nothing in sight: flying to another part of the map until then
        self._explored = 0
        self._climb = None          # going up a wall: {since, sky, dist, moved_at}
        self._wall_since = None     # the number hangs at a small value: (since when, the number)
        self._looked_at = -99.0     # last search for a bigger group
        self._leg_since = None      # flying: when this hook was fired
        self._leg_hook = self.k["left_hook"]
        self._trip_since = None     # flying: since when, and how big the target was then
        self._trip_size = 0.0
        vision._short_bank()        # takes a moment, so not in the middle of the fight

    # -- reading ---------------------------------------------------------------
    def update_phase(self, frame):
        """Breach has two parts. First you clear the titans outside and inside the wall; then a cutscene
        plays and the HEADQUARTERS bar (green, top centre) appears. That bar marks the second part."""
        if self.phase == "CLEAR":
            share = vision.color_share(frame, self.cfg["regions"]["hq_bar"], self.cfg["bars"]["hq_bar"])
            self._hq_hits = self._hq_hits + 1 if share >= self.cfg["bars"]["hq_bar"]["min_share"] else 0
            if self._hq_hits >= 2:
                self.phase = "DEFEND"
                self._gather, self._gathered, self._hunt, self._back_at = None, True, None, None
                self.kills.defend()
                self.log.info("HQ bar is up (cutscene done) -> second part, shifting allowed")
        return self.phase

    @property
    def _gate(self):
        """Shiganshina: the titans stand outside a high wall, and the second part is at the headquarters."""
        return self.c.get("compass") == "gate"

    def skip_cutscene(self, frame):
        """Shiganshina has cutscenes at the start and before the second part: press E when the game offers to skip them."""
        now = time.monotonic()
        if self._gate and now - self._skipped_at > 1 and vision.skip_prompt(frame):
            self._skipped_at = now
            self.log.info("skipping the cutscene")
            self.inp.tap(self.k.get("skip_cutscene", "e"), hold=.05)

    def _died(self, gone):
        """The bars were gone for a while during the first part. Is there no headquarters bar afterwards either, then it was
        no cutscene: we died and stand at the start again."""
        now = time.monotonic()
        if gone > 2.5 and self.phase == "CLEAR" and self._gathered:
            self._back_at = now
        if self._back_at is None or self.phase != "CLEAR":
            return False
        if now - self._back_at > .7:
            self.log.info("back at the start (died?) -> over the wall once more")
            self._back_at, self.respawned = None, True
            self._gather, self._gathered, self._hunt, self._beat = None, False, None, None
        self.safety.sleep(.05)
        return True

    def shift_allowed(self):
        return self.c.get("shift_when", "after_cutscene") != "after_cutscene" or self.phase == "DEFEND"

    def read_hud(self, frame):
        b, r = self.cfg["bars"], self.cfg["regions"]
        hud = {name: vision.bar_fill(frame, r[name + "_bar"], b[name + "_bar"]) for name in ("health", "middle", "gas")}
        now, bar = time.monotonic(), vision.shift_fill(frame)
        if bar is not None:
            self._bar = bar, now
        hud["shift"] = self._bar[0] if now - self._bar[1] < 2 else None  # numbers and flashes cover it for a moment
        hud["spears"] = vision.ammo_fraction(frame, self.cfg)
        return hud

    # -- one tick --------------------------------------------------------------
    def tick(self, frame):
        self.last_action = self._tick(frame)
        return self.last_action

    def _believe(self, form, frame):
        """Titan form only after we pressed the shift key. A half drawn picture without the gold frames looked like it
        once (2026-12-22 00:12). If you shifted yourself: believed after 3 s.
        And the gear only after a second of it: the fire of a Colossal move looked like its gold frames for up to .6 s, in every
        third mission on one PC, and the combo waited and began once more (2026-12-25)."""
        now = time.monotonic()
        if self.form == "titan" and form == "gear":
            self._odd_gear = self._odd_gear or (now, frame.copy())
            return form if now - self._odd_gear[0] > 1 else "titan"
        if self._odd_gear and form == self.form == "titan":
            self.log.info("  the fire looked like the gear for a moment (%.1f s) -> still the titan", now - self._odd_gear[0])
            log.save_frame(self._odd_gear[1], "screen_fire", ext="jpg", keep=3)
        self._odd_gear = None
        early = self._shifting is not None and now - self._shifting < 14    # it takes 16 s and more: this is only the explosion
        if form != "titan" or self.form == "titan" or self._shifting is not None and not early:
            self._odd_form = None
            return form
        self._odd_form = self._odd_form or now
        if self._shifted or early:  # it was over already; the gear bars only hide for a moment (02:16 to 02:18: 17 times)
            return form if now - self._odd_form > 1.5 else self.form
        return form if now - self._odd_form > 3 else None

    def _tick(self, frame):
        self.last_hud = hud = self.read_hud(frame)
        self.update_phase(frame)
        form = self._believe(vision.player_form(frame, self.cfg), frame)
        if form is None:  # no fight HUD: cutscene, black screen or the end panel - hands off
            self._stop_moving()
            self.last_titans = 0
            self.safety.progress()
            if self._blank_since is None:
                self._blank_since = time.monotonic()
            self.skip_cutscene(frame)
            self.safety.sleep(0.1)
            return "no_hud"
        gone = time.monotonic() - self._blank_since if self._blank_since is not None else 0
        blank = self._seen_hud and gone > .6
        if gone > 2.5 and self._shifting is not None and form == "gear" \
                and vision.skill_ready(frame, self.cfg, int(self.k["shift_skill"])):
            self.log.info("back on the gear without a titan form (died?) -> once more")
            self._shifting, self._shift_started, self._cooling = None, False, 0
        self._blank_since, self._seen_hud = None, True
        if self._gate:
            self._blank_due = self._blank_due or blank
            if self._died(gone):
                return "wait"
            blank, self._blank_due = self._blank_due, False
        if form != self.form:
            self.log.info("now %s", "in titan form" if form == "titan" else "back on the gear")
            self.form = form
            self._titan_since, self._crowd, self._titan_moves = time.monotonic(), (0, time.monotonic()), 0
            self._used = {}
            self._crowds, self._hunt = [], None
            self._stack_reset()
            if self.kills.left is not None:
                self.log.info("  %d of %d titans killed so far", self.kills.done, self.kills.all)
            self._below_at = time.monotonic()
            self._stop_moving()
            self._combo_at["titan_skills"], self._pressed = 0, None
            self._try = self._grab = None
            blank = True
            self._beat = None
        if self.c.get("hover", False):
            self.kills.look(frame, 1.0 if self._gate or self._shifted or self._shifting is not None else 3.0)
        if blank:  # the game moved the camera itself meanwhile (cutscene, transformation, respawn)
            self._up.clear()
            self._spear.clear()
            self._beat = None
            self._camera_down()
            if form == "titan":
                self._look_at_pitch(math.radians(52))

        if form == "titan":
            self._shifted, self._shifting = True, None
        elif self._shifting is not None:
            if self._wait_for_titan(frame):
                return "shifting"
        elif self._try_shift(frame, hud):
            return "shift"
        if vision.washed_out(frame, self.cfg):
            if form == "gear" and self.c.get("hover", False) and self._gathered:
                self._track_height(time.monotonic())
                if self._landing():  # blind, but we know how we fall
                    return self._flip_up("falling too low in the flash")
            self.safety.sleep(0.05)  # flash / explosion: wait for a readable picture
            return "washed_out"

        if form == "gear" and self._launch_next:
            return self._launch()

        if form == "titan":
            return self._titan_form(frame)
        self._read_distance(frame)
        self._gas_ok = vision.boost_ready(frame) and not self._out_of_gas(frame)
        if form == "gear":
            did = self._grabbed(frame) or self._after_close_skill(frame)
            if did:
                return did
        if form == "gear" and self._open_shots:
            did = self._check_damage(frame)
            if did:
                return did
        if form == "gear" and self._climb:
            return self._climb_on()
        spears = hud["spears"] or 0
        if form == "gear" and self.c.get("hover", False):
            return self._open_field(frame, hud, spears)
        if form == "gear" and self._must_flip():
            did = self._close_skill(frame, spears)
            if did:
                return did
            did = self._backflip("%.0f from the titan" % self._dist)
            if did:
                return did
        if form == "gear" and self._want_gather():
            return self._gather_on(frame)
        t = self._pick(frame)
        if form == "gear" and self._hitting_wall():
            return self._start_climb()
        if t is None:
            self._sure = 0
            return self._lost(frame)
        self.no_target_turns = 0
        size = t.box[3]
        did = self._stay_above(t)
        if did:
            return did
        close = size >= self.c.get("close_size", 0.06)
        on_target = self._on_target(t)
        if close:
            self._aim(frame, t.cx, t.cy)
        else:
            self._steer(frame, t)

        # Fire only when sure: this one clearly outlined titan under the crosshair several pictures in a row
        self._sure = self._sure + 1 if close and on_target else 0
        if self._sure:
            self._seen_at = time.monotonic()
        sure = self._sure >= self.c.get("sure_pictures", 2)

        one = self._lock["one"]
        wall = on_target and self._behind_wall(one)
        self._wall_seen = self._wall_seen + 1 if wall else 0
        if wall:
            if self._wall_seen >= 2 and self._dist < self.c.get("wall_near", 80):
                return self._start_climb()
            return self._fly(size)  # wall still far off: keep flying, but don't fire
        now = time.monotonic()
        if close and sure and self._in_range() and now > self._hold_fire and \
                len(self._open_shots) < self.c.get("shots_per_try", 4):
            if now - self._fired_at > 1.5:  # first shot of a dive: keep the evidence
                self.log.info("firing at a titan: distance %.0f, height %.0f %% of the screen, outline %.2f",
                              self._dist, 100 * size, t.line)
                log.save_frame(frame, "shot", ext="jpg", keep=60)
            self._wall_tries = 0
            did = self._attack(frame, hud)
            if did:
                self._fired_at = time.monotonic()
                self._open_shots.append((self._fired_at, self._dist))
                self._flips = 0
                return did
        return self._fly(size)

    # -- the one target --------------------------------------------------------
    def _direction(self, x, y, f=None):
        """(yaw, pitch) in the world of a point on the screen, also right when looking steeply down."""
        f = f or focal(1440)
        u, v = (x - .5) * 1440 * self._ratio / f, (y - .5) * 1440 / f
        c, s = math.cos(self._pitch), math.sin(self._pitch)
        down, ahead = v * c + s, c - v * s
        return self._yaw + math.atan2(u, ahead), math.atan2(down, math.hypot(u, ahead))

    @staticmethod
    def _apart(a, b):
        """Angle between two directions."""
        cosine = math.sin(a[1]) * math.sin(b[1]) + math.cos(a[1]) * math.cos(b[1]) * math.cos(a[0] - b[0])
        return math.acos(max(-1.0, min(1.0, cosine)))

    def _same(self, titans, k, now):
        """The titan of these that is the one we are locked on (updates the lock), or None."""
        best, best_off = None, None
        for t in titans:
            off = self._apart(self._direction(t.cx, t.cy), (k["yaw"], k["pitch"]))
            # we move, so allow more drift the longer it was hidden and the closer (bigger) it is;
            # after a launch or a backflip we look at it from somewhere else
            room = math.radians(35 if k.get("moved") else self.c.get("lock_degrees", 7) * (1 + 1.5 * (now - k["seen"])))
            least, most = (.2, 6) if k.get("moved") else (.35, 3)
            ratio = t.box[3] / k["size"]
            # smoke can leave only a piece of a heap visible; when the heap is back, the piece is inside its outline
            piece = ratio >= most and off < .4 * min(t.box[2] * 2560, t.box[3] * 1440) / self._f
            if (piece or off < room + .5 * k["size"] and least < ratio < most) and (best is None or off < best_off):
                best, best_off = t, off
        if best is not None:
            yaw, pitch = self._direction(best.cx, best.cy)
            k.update(yaw=yaw, pitch=pitch, size=best.box[3], one=self._one(best, titans), seen=now, moved=False)
        return best

    @staticmethod
    def _one(t, titans):
        """Height on the screen of ONE titan: a clump is taller than each titan in it."""
        return t.box[3] / math.sqrt(max(vision.volume(t, titans), 1.5 if t.clump else 1))

    def _pick(self, frame):
        """The titan we are on, or a new one when it is dead or out of sight for lock_lost_seconds.
        While it is only hidden for a moment this returns None and _lost() keeps the course."""
        now = time.monotonic()
        self._ratio = frame.shape[1] / frame.shape[0]
        self._skip = [(y, until) for y, until in self._skip if until > now]
        k = self._lock
        if k and now - k["seen"] < 0.4 and not k.get("moved") and k["size"] < .2 and now - self._looked_at < 2:
            # we were just turning to it, so it is near the middle: looking only there is about 3 times as fast
            t = self._same(vision.find_titans(frame, self.cfg, (.5, .5, .2, .27)), k, now)
            if t is not None:
                return t
        titans = vision.find_titans(frame, self.cfg)
        self.last_titans = len(titans)
        self._looked_at = now
        if k:
            t = self._same(titans, k, now)
            if t is not None:
                if not self._bigger_group(t, titans, k, now):
                    return t
            elif now - k["seen"] < self.c.get("lock_lost_seconds", 1.2):
                return None
            self._lock = None
        fresh = [t for t in titans if all(abs(self._direction(t.cx, t.cy)[0] - y) > math.radians(12) for y, _ in self._skip)]
        t, group = vision.best_group(fresh or titans)
        if t is None:
            return None
        near = [o for o in titans if abs(o.cx - t.cx) < .12 and abs(o.cy - t.cy) < .18]
        t = max(near, key=lambda o: o.box[3])
        yaw, pitch = self._direction(t.cx, t.cy)
        self._lock = dict(yaw=yaw, pitch=pitch, size=t.box[3], one=self._one(t, titans), seen=now, since=now)
        self._wall_tries = self._explored = 0
        self._explore = None
        self.log.info("new target: %d together, height %.1f %% of the screen", group, 100 * t.box[3])
        return t

    def _bigger_group(self, t, titans, k, now):
        """Still far from our titan and there is a much bigger group somewhere else? Then we go there instead.
        At most every switch_seconds, so it doesn't keep changing its mind."""
        if self.form != "gear" or k["size"] >= self.c.get("close_size", .06) or \
                now - k["since"] < self.c.get("switch_seconds", 4):
            return False
        best, n = vision.best_group(titans)
        here = vision.group_volume(t, titans)
        if n >= 2 * here + 1 and (abs(best.cx - t.cx) > .12 or abs(best.cy - t.cy) > .18):
            self.log.info("bigger group: %d together instead of %.0f", n, here)
            return True
        return False

    def _lost(self, frame):
        """The target is hidden for a moment: keep going its way. Really gone: look around."""
        k = self._lock
        if k:
            return self._fly(k["size"])
        if self._explore is not None:
            if time.monotonic() < self._explore:
                return "explore" if self._fly() == "fly" else "launch"
            self._explore = None
        return self._no_target(frame)

    # -- the distance number ---------------------------------------------------
    def _read_distance(self, frame):
        now = time.monotonic()
        if self.c.get("hover", False) and self._pitch > math.radians(60):
            return self._follow_numbers(frame, now)
        d, sure = vision.crosshair_distance(frame)
        # a single digit is easily "seen" in random light spots, so it has to be clearer
        if d is not None and sure >= self.c.get("number_certainty", 0.33) + (.2 if d < 10 else 0):
            self._dist, self._dist_at, self._dist_sure = d, now, sure
        elif now - self._dist_at > 0.4:
            self._dist = None

    def _follow_numbers(self, frame, now):
        """Looking down on open maps: both numbers followed over many pictures (numbers.py). A distance only counts when
        it is certain, everything else is thrown away. The spear number says how high we are, too."""
        both = self._spear.look(frame, now, self._up.v if self._up.h is not None else 0.0)
        ground = both.ground
        said = []
        if self._spear.known is not None and self._spear.known[0] == now:
            said.append(self._spear.n + BEHIND)
        if ground.at == now and ground.good >= 2:
            said.append(ground.n)
            self._ground_said = now, ground.n
        if said:  # the spear can stick far to the side while we are nearly down, so the smaller one
            self._dist, self._dist_at, self._dist_sure = min(said), now, 1.0
        elif both.far_at == now and now - self._dist_at > .4:
            self._dist, self._dist_at, self._dist_sure = float("inf"), now, 1.0
        elif now - self._dist_at > 0.4:
            self._dist = None

    def _in_range(self):
        return self._dist is not None and self._dist <= self._range

    def _check_damage(self, frame):
        """Did the last shots hurt anything? Yellow numbers = yes. A few shots without any = there is a wall in
        between or we were too far away: stop firing, go up, and next time only fire from closer."""
        now = time.monotonic()
        if vision.damage_numbers(frame, self.cfg):
            self._blast_at = now
            far = max(d for _, d in self._open_shots)
            self._range = min(self.c.get("spear_max_distance", 300), max(self._range, 1.2 * far))
            self._open_shots, self._misses = [], 0
            return None
        if now - self._open_shots[-1][0] < self.c.get("damage_wait_seconds", 1.8):
            return None
        shots, self._open_shots = self._open_shots, []
        if len(shots) < 2:
            return None
        self._misses += 1
        self._range = max(self.c.get("spear_min_distance", 130), .75 * min(self._range, shots[-1][1]))
        self._hold_fire = now + 1.5
        self.log.info("%d shots at %.0f did no damage (wall or too far) -> firing only from %.0f now",
                      len(shots), shots[-1][1], self._range)
        if self._misses >= 2 and self._lock:
            self.log.info("shots do nothing there -> trying other titans")
            self._skip.append((self._lock["yaw"], now + 10))
            self._lock, self._misses = None, 0
        return None if self.c.get("hover", False) or self._high() or self._climb else self._launch()

    def _behind_wall(self, size):
        """Height on the screen x distance is about 15 to 36 for a titan in the open (measured on the player's
        recordings) and was 2 to 6 for titans behind walls."""
        return self._dist is not None and size * self._dist < self.c.get("wall_factor", 8)

    def _hitting_wall(self):
        """Something is right in front of us that is not the titan: the number is small and much smaller than
        how far away the titan looks, or it hangs at the same small value while we try to fly on."""
        d, now, k = self._dist, time.monotonic(), self._lock
        # in the fire and smoke of an explosion the number can't be read well
        if d is None or d >= self.c.get("wall_near", 80) or now - self._blast_at < 1:
            self._wall_since, self._wall_hits = None, 0
            return False
        if self._wall_since is None or abs(d - self._wall_since[1]) > 8:
            self._wall_since = (now, d)
        flying = self._leg_since is not None
        if flying and now - self._wall_since[0] > self.c.get("wall_stuck_seconds", 1.5):
            return True
        facing = k and self._apart((self._yaw, self._pitch), (k["yaw"], k["pitch"])) < math.radians(15)
        far = self.c.get("titan_height", 40) / max(k["one"] * 1440 / self._f, .005) if k else 0
        self._wall_hits = self._wall_hits + 1 if facing and flying and d < .4 * far else 0
        return self._wall_hits >= 3

    def _start_climb(self):
        """Look up along the wall and grapple up it. _climb_on() goes on with it in the next ticks."""
        now = time.monotonic()
        if not self.c.get("map_has_walls", False):  # a tree, a rock or a titan: just get up and away from it
            self._wall_since, self._wall_seen, self._wall_hits = None, 0, 0
            if now - self._launched_at < 2:
                return self._fly()
            self._shots["walls"] += 1
            self.log.info("something in the way (%.0f away) -> up", self._dist)
            return self._launch(back=True)
        self._wall_tries += 1
        self._wall_seen = self._wall_hits = self._sure = 0
        self._wall_since = None
        self._shots["walls"] += 1
        self.log.info("hitting a wall (%.0f away) -> climbing over it", self._dist)
        if self._wall_tries > 3 and self._lock:
            self.log.info("still behind the wall -> trying other titans")
            self._skip.append((self._lock["yaw"], now + 10))
            self._lock, self._wall_tries = None, 0
        self._let_go_hooks()
        self._look_at_pitch(-math.radians(self.c.get("climb_degrees", 60)))
        self._climb = dict(since=now, sky=0, dist=self._dist, moved_at=now)
        self._fly()
        self.safety.sleep(0.15)
        return "wall"

    def _climb_on(self):
        """Up the wall until there is only sky under the crosshair (N/A), then launch over the top."""
        c, d, now = self._climb, self._dist, time.monotonic()
        up = now - c["since"]
        c["sky"] = c["sky"] + 1 if d is None or d > 600 else 0
        if d is not None and abs(d - c["dist"]) > 8:
            c["dist"], c["moved_at"] = d, now
        stuck = now - c["moved_at"] > 2 and up > 2
        if (c["sky"] >= 2 and up > .3) or stuck or up > self.c.get("climb_seconds", 8):
            self._climb = None
            self.log.info("wall: %s after %.1f s", "stuck under something" if stuck else "at the top", up)
            return self._launch(back=stuck and c["sky"] < 2)
        self._trip_since = now
        self._fly()
        return "wall"

    # -- staying above the titans ----------------------------------------------
    def _where(self, t):
        """(how far away over the ground, how far we are above its head) for a titan on the screen, in the units
        of the distance number. The number itself when the crosshair is on it, else worked out from its size."""
        tall = self.c.get("titan_height", 40)
        x, y, w, h = t.box
        pitch = self._direction(t.cx, t.cy)[1]
        one = self._lock["one"] if self._lock else h
        if self._dist is not None and self._dist < 1300 and self._on_target(t) and not self._behind_wall(one):
            far = self._dist
        else:
            angle = self._apart(self._direction(t.cx, y), self._direction(t.cx, y + h)) * one / h
            # seen from above a titan looks shorter: less of its height, more of its shoulders
            far = tall * (math.cos(pitch) + .4 * abs(math.sin(pitch))) / max(angle, .005)
        return far * math.cos(pitch), far * math.sin(pitch) - tall / 2

    def _stay_above(self, t):
        """Near a titan we have to be above its head. Two pictures in a row must say that we are too low:
        backflip. Still below its head after that, or flying at one from below: launch into the sky."""
        now = time.monotonic()
        away, above = self._where(t)
        with_number = self._dist is not None and self._dist < 1300 and self._on_target(t)
        before = self._above[-1] if self._above else None
        self._above = self._above[-4:] + [(now, above, with_number)]
        if away > self.c.get("danger_distance", 250) or self._high():
            return None
        if before is None or before[2] != with_number or not .03 < now - before[0] < .6:
            return None  # one picture alone can be wrong
        # how far we drop until the flip works. One wrong picture must never look like a huge fall.
        speed = max(-150.0, min(150.0, (above - before[1]) / (now - before[0])))
        height = max(above, before[1])
        if height < 0 and now - self._launched_at > 3 and (now - self._flipped_at < 3 or away > 150) and speed < 60:
            self.log.info("below the head of the titan (%.0f away) -> up", away)
            return self._launch()
        if height + min(0, speed) * self.c.get("flip_ahead_seconds", 0.3) >= self.c.get("min_height_above_titan", 40):
            return None
        if speed > 20 and above > 0:
            return None  # low, but already on the way up
        return self._backflip("%.0f above the titan's head, %.0f away, speed %.0f" % (above, away, speed))

    def _high(self):
        """Far above whatever is under the crosshair: no reason to go up any more."""
        return (self._dist is not None and self._pitch > math.radians(20)
                and self._dist * math.sin(self._pitch) > self.c.get("high_enough", 180))

    def _on_ground(self):
        return (self._dist is not None and self._pitch > math.radians(5)
                and self._dist * math.sin(self._pitch) < 20)

    # -- backflip --------------------------------------------------------------
    def _must_flip(self):
        """Diving at a titan and now close to it: get away before it hits us (and before our own spear does)."""
        now = time.monotonic()
        if self._dist is None or now - self._flipped_at < self.c.get("flip_pause_seconds", 1.5):
            return False
        limit = self.c.get("flip_distance", 110)
        if now - self._fired_at > 1.5:  # nothing fired yet in this dive: go a bit closer first
            limit *= 0.6
            if now - self._seen_at > 1.0:
                return False
        k = self._lock
        return k is not None and now - k["seen"] < 1 and not self._behind_wall(k["one"]) and self._dist <= limit

    def _close_skill(self, frame, spears):
        """The move that has to be used right above the titans (kills up to 9 around us). While it is
        ready we dive a bit further than usual instead of flipping away. None = not now, so flip."""
        key = self._next_close(frame)
        if key is None or spears > self.c.get("close_skill_spears", 1.0):
            return None
        if self._dist > self.c.get("close_skill_distance", 85):
            return self._fly()
        self.log.info("skill %s right above them: %.0f away", key, self._dist)
        self._press_next(frame, "combat_skills")
        self._fired_at = self._near_at = self._close_at = time.monotonic()
        self._open_shots, self._flips = [], 0
        return "attack"

    def _after_close_skill(self, frame):
        """Skill 2 plays a short animation with a camera of its own (the player's recording) and leaves us in the middle
        of the titans. Hands off until it is over, then flip up at once, whatever the picture says."""
        p, since = self._pressed, time.monotonic() - self._close_at
        if self.c.get("hover", False) or p is None or self._close_at <= self._flipped_at or since > 4:
            return None
        if since > .3 and vision.skill_ready(frame, self.cfg, int(p["key"])):
            return None  # it did not go off: the combo presses it again
        self._open_shots = []
        if since < self.c.get("close_skill_seconds", 1.0) or not self._gas_ok and since < 2.5:
            self.safety.sleep(0.03)
            return "attack"
        return self._backflip("up again after skill %s" % p["key"])

    def _backflip(self, why):
        """Look straight down, S twice, then W again and look back at the titan. At most flips_without_shot in a
        row: after that we have to come down and shoot first (or wait flip_rest_seconds), else we only climb."""
        now = time.monotonic()
        if now - self._flipped_at > self.c.get("flip_rest_seconds", 8):
            self._flips = 0
        if now - self._flipped_at < self.c.get("flip_pause_seconds", 1.5) or \
                self._flips >= self.c.get("flips_without_shot", 2):
            return None
        self._flips += 1
        self._flipped_at = now
        self.log.info("backflip %d: %s", self._flips, why)
        self._shots["backflips"] += 1
        self._let_go_hooks()
        if self.k["forward"] in self.inp.held:
            self.inp.up(self.k["forward"])
        self._camera_down()
        for _ in range(2):
            self.inp.tap(self.k["back_swerve"], hold=0.04)
            self.safety.sleep(self.c.get("double_tap_gap", 0.08) * .75)
        self._watch_gas(1.1)
        self._walk()
        self.safety.sleep(self.c.get("flip_seconds", 0.3))
        # from up here the titan is further down than before the flip
        down = math.radians(self.c.get("flip_look_back_degrees", 35))
        if self._lock:
            down = min(math.radians(75), max(down, self._lock["pitch"]))
            self._lock.update(seen=time.monotonic(), pitch=down, moved=True)  # same target after the flip
        self._look_at_pitch(down)
        self._sure = 0
        self._above = []
        self._trip_since = None
        return "backflip"

    def _on_target(self, t, above=0.0):
        """The crosshair (middle of the screen) is on this titan (or at most `above` over it) and its white outline
        is unmistakable."""
        x, y, w, h = t.box
        mx, my = w * .1, h * .1
        return (t.line >= self.c.get("sure_outline", 0.9)
                and x - mx <= .5 <= x + w + mx and y - my - above <= .5 <= y + h + my)

    # -- shift -----------------------------------------------------------------
    def _try_shift(self, frame, hud):
        """Shift when the bar is at shift_at_fraction. It works once per mission and the explosion hits
        everything around, so with titans further away we first fly to them (at most shift_wait_seconds).
        On open maps: see _keep_pressing_shift."""
        now, bar = time.monotonic(), hud["shift"] or 0
        self._shift_due = False
        self._watch_bar(now, bar)
        flying = self.c.get("hover", False) and self._gathered
        if self._gate and self.phase == "DEFEND" and not self._shifted and self._hq_at is None:
            self._hq_at, self._spot = now, [0.0, 0.0]
            self._look_at_pitch(math.radians(8))    # straight ahead, to see where the titans are
        arrived = self._hq_at is not None and not self._shifted and now - self._hq_at < self.c.get("hq_press_seconds", 4)
        if arrived and hud["shift"] is None and now - self._hq_at < 1.5:
            self.safety.sleep(.05)
            return True     # the bars are still fading in
        # a kill fills about 5 %, and the bar stands at 89.5 when the game says 90
        if self._shifted or bar < min(1.0, self.c["shift_at_fraction"]) - (.02 if flying else .01):
            self._full_since = None
            return False
        if not self.shift_allowed():
            if not self._told_saving:
                self.log.info("shift bar %.0f %% - saving the shift for after the cutscene", 100 * bar)
                self._told_saving = True
            return False
        if self._full_since is None:
            self._full_since, self._shift_tries, self._shift_presses, self._cooling = now, 0, 0, 0
            if self._gather:
                self._end_gather("the shift bar is full")
        if flying:
            return self._keep_pressing_shift(frame, now, bar)
        k = self._lock
        there = now - self._near_at < 4 or \
            k is not None and now - k["seen"] < 1 and k["one"] >= self.c.get("shift_near_size", .06)
        if not there and now - self._full_since < self.c.get("shift_wait_seconds", 6):
            return False
        if now - self.shift_pressed_at < 3 or not vision.skill_ready(frame, self.cfg, int(self.k["shift_skill"])):
            return False
        self._stop_moving()
        self._shift_tries += 1
        if self._shift_tries == 1:
            self.log.info("shift bar %.0f %% -> transforming", 100 * bar)
        else:
            self.log.info("  the transformation did not start -> pressing %s again (%d)", self.k["shift_skill"], self._shift_tries)
        self.inp.tap(self.k["shift_skill"])
        self.shift_pressed_at = self._shifting = now
        self._cooling, self._shift_started = 0, False
        self.safety.sleep(0.4)
        return True

    def _keep_pressing_shift(self, frame, now, bar):
        """Open map: from shift_at_fraction on press 1 every shift_every_seconds, whatever else is going on, until slot 1 is
        on cooldown. A single press often does nothing: when we are too high (nothing from 360 up, it worked at 330 and
        lower), while a spear still sticks somewhere, or a moment too early. Meanwhile the fight goes on around it:
        _open_field first uses nothing else and stays low, after two backflips without success it goes on with the combo."""
        if not vision.washed_out(frame, self.cfg):
            self._cooling = 0 if vision.skill_ready(frame, self.cfg, int(self.k["shift_skill"])) else self._cooling + 1
        if self._cooling >= 3:  # no matter who pressed it (2026-12-22 01:22: the player did)
            pressed = now - self.shift_pressed_at < 5
            self.log.info("  it started after %d presses (slot %s is on cooldown) -> waiting for the titan form",
                          self._shift_presses, self.k["shift_skill"])
            self._shifting, self._shift_started = self.shift_pressed_at if pressed else now, True
            self._beat = None
            return self._wait_for_titan(frame)
        # At 88.3 % the game did not take it for 27 s (2026-12-22 23:45): below that keep fighting while pressing it
        self._shift_due = now >= self._shift_rest and bar >= min(1.0, self.c["shift_at_fraction"]) - .012
        if now - self.shift_pressed_at >= self.c.get("shift_every_seconds", .3):
            self._shift_presses += 1
            if self._shift_presses == 1:
                self.log.info("shift bar %.0f %% -> pressing %s until it starts", 100 * bar, self.k["shift_skill"])
                log.save_frame(frame, "shift", ext="jpg", keep=20)
            elif self._shift_presses % 10 == 0:
                self.log.info("  pressed %s %d times (bar %.0f %%, %s high)", self.k["shift_skill"], self._shift_presses, 100 * bar,
                              "?" if self._up.h is None else "%.0f" % self._up.h)
            self.inp.tap(self.k["shift_skill"], hold=.03)
            self.shift_pressed_at = now
        if self._hq_at is not None and now - self._hq_at < self.c.get("hq_press_seconds", 4):
            self.safety.sleep(.03)
            return True     # on the roof of the headquarters 1 works at once, so stay there until it did
        return False

    def _stay_low(self, now):
        """The bar is ready: use nothing else, fall until we are low, then backflip. Not over and over from high up, that
        only takes us higher, and 1 does nothing up there."""
        since = now - self._flipped_at
        if self._up.h is None or now - self._up.read_at > 4:
            falls = since > 2.6     # no idea how high
        else:
            falls = since > 1 and self._up.v < 0 and self._up.at(.1) < self.c.get("shift_flip_height", 170)
        if not falls:
            return self._wait()
        did = self._flip_up("up, to transform")
        if did != "hover":
            self._shift_tries += 1
            if self._shift_tries >= 2:
                self._shift_tries, self._shift_rest = 0, now + 7
                self.log.info("  not yet -> going on with the combo, still pressing %s", self.k["shift_skill"])
        return did

    def _wait_for_titan(self, frame):
        """The transformation (glow, explosion, smoke) takes 15 to 25 s, with the gear still on screen. It has really begun
        when the slot goes on cooldown, 1 to 1.5 s after the press: then hands off until the titan stands there (in the
        fire the slot can't be read, so once seen is enough). False = it did not start, or it takes far too long: go on
        fighting."""
        now = time.monotonic()
        waited = now - self._shifting
        if not self._shift_started and not vision.washed_out(frame, self.cfg):
            ready = vision.skill_ready(frame, self.cfg, int(self.k["shift_skill"]))
            self._cooling = 0 if ready else self._cooling + 1
            if self._cooling >= 2:
                self._shift_started = True
                self.log.info("  it started (slot %s is on cooldown after %.1f s) -> waiting for the titan form",
                              self.k["shift_skill"], waited)
        if waited > self.c.get("transform_seconds", 40) or not self._shift_started and waited > 2:
            self.log.info("no titan form after %.0f s -> going on with the gear", waited)
            self._shifting, self._cooling = None, 0
            return False
        self._stop_moving()
        if self._shift_started and self._hq_at is not None and not self._jumped:
            self._jumped = True
            self._leave_the_roof(frame)
        self.safety.progress()
        self.safety.sleep(0.1)
        return True

    def _leave_the_roof(self, frame):
        """The Colossal appears about 4 s after pressing 1, wherever we are then. In all five recordings the player jumped
        off the castle in the meantime, towards the titans."""
        seen = self._titans_around(frame)
        if seen:
            far = lambda a, b: abs(math.atan2(math.sin(a - b), math.cos(a - b)))
            self._turn_to(max((sum(o[2] for o in seen if far(o[0], t[0]) < math.radians(25)), -far(t[0], self._yaw), t[0]) for t in seen)[2])
        self._boost("off the roof of the headquarters, towards the titans", self.c.get("roof_degrees", 45))

    # -- titan form ------------------------------------------------------------
    def _titan_form(self, frame):
        """The Colossal titan: camera steeply down, stand still until most of the titans are stacked at the feet
        (_combo_due), then the first move. After that the moves of the combo titan_skills one after the other, each as soon as the game
        takes it, until all titans are gone. (Until 2026-12-22 it counted the titans around the feet and waited for a
        crowd: in the smoke it saw 0 and waited up to 11 s between two moves, or stomped at once with nobody there.)"""
        now = time.monotonic()
        titans = vision.find_titans(frame, self.cfg)
        self.last_titans = len(titans)
        self._ratio = frame.shape[1] / frame.shape[0]
        self._lock = None
        near = math.radians(self.c.get("titan_near_degrees", 38))  # this far below the horizon = around our feet
        feet = [t for t in titans if self._direction(t.cx, t.cy)[1] > near]
        self._crowds = (self._crowds + [sum(vision.volume(t, titans) for t in feet)])[-5:]
        crowd = sorted(self._crowds)[len(self._crowds) // 2]
        if feet:
            self._feet_at = now
        if crowd > self._crowd[0]:
            self._crowd = (crowd, now)
        due = self._titan_moves > 0 or self._combo_due(frame, now, titans, crowd)    # before the camera turns any further
        if self._hunt or self._far_off(now, titans):
            # The moves go on while it looks for the last ones and walks to them (until 2026-12-22 they stopped here for
            # good when no titan was recognised). On the way to one that it sees it saves them a little, until he is in reach.
            going = self._hunt and self._hunt["yaw"] is not None and self._hunt["down"] < math.radians(self.c.get("titan_hit_degrees", 18))
            wait = self.c.get("titan_going_seconds", 12) if going else 0
            if self._titan_move(frame, now, crowd, wait):
                return "titan_attack"
            return self._walk_to_the_last(frame, now)
        t, _ = vision.best_group(feet or titans)
        n = self._next(frame, "titan_skills")
        ahead = n is not None and n[1] in self.k.get("ahead_skills", ["3", "4"])  # only hits what is in front of us
        facing = True
        if t is not None:
            self.no_target_turns = 0
            yaw, pitch = self._direction(t.cx, t.cy)
            low, high = math.radians(self.c.get("titan_look_min", 45)), math.radians(self.c.get("titan_look_max", 60))
            turn, tilt = yaw - self._yaw, max(low, min(high, pitch)) - self._pitch
            # with a crowd all around there is nothing to turn to; only a lone one off to the side
            turn = math.atan2(math.sin(turn), math.cos(turn))
            facing = abs(turn) < math.radians(20)
            turn = 0 if crowd >= 4 and abs(turn) < math.radians(40) and not ahead else turn
            if max(abs(turn), abs(tilt)) > math.radians(3):
                self._turn(.7 * turn, .7 * tilt, focal(frame.shape[0]))
        if not due:
            self._stop_moving()
            if t is None and now - self._crowd[1] > 2:  # nobody on this side: look the other way
                self._crowd = (self._crowd[0], now)
                self._look_around(frame, 48)
            self.safety.sleep(0.1)
            return "titan_wait"
        # The moves reach far and smoke hides the titans, so don't wait until one is seen at the feet. Only when the last
        # few are in sight but far away, walk there for a while first.
        reach = math.radians(self.c.get("titan_reach_degrees", 28))
        far = titans and self.kills.left is not None and self.kills.left <= self.c.get("hunt_left", 8) \
            and all(self._direction(o.cx, o.cy)[1] <= reach for o in titans)
        if not far and (facing or not ahead) and self._titan_move(frame, now, crowd):
            return "titan_attack"
        if far and self._titan_move(frame, now, crowd, self.c.get("titan_walk_seconds", 8)):
            return "titan_attack"
        if now - self._feet_at < self.c.get("keep_hitting_seconds", 0.8):
            if feet and max(self._direction(o.cx, o.cy)[1] for o in feet) < math.radians(self.c.get("titan_walk_degrees", 55)):
                self._walk()  # none of them right at the feet: a few steps closer
            else:
                self._stop_moving()
            if n is None:
                self._clicks(self.c.get("titan_clicks", 2))
            return "titan_attack"
        if t is not None:
            self._walk()
            return "aim"
        return self._no_target(frame)

    def _stack_reset(self):
        """What _combo_due remembers, new with every titan form."""
        self._due = False           # the first move may start
        self._weak = 0              # readings in a row with too little health
        self._sights = []           # how many titans were in sight in the last few pictures, wherever they stand
        self._marks = []            # how many of their marks were around the feet the last few times
        self._stack = 0             # most titans around the feet so far, seen in several pictures
        self._marks_at = self._stack_said = -99.0

    def _combo_due(self, frame, now, titans, crowd):
        """Colossal, before the first move: start the combo now? As soon as most of the titans that are left stand around the
        feet, or the health is low, whichever comes first. (The night of 2026-12-22 waited for half of them as well: 46 of 71
        times they were there after 6.7 to 13.1 s.) What counts is the most so far: standing in one heap they hide each other.
        Not in the first titan_stack_least seconds: the slots come up, the camera turns down and nobody is there yet.
        And not for ever: titan_stack_seconds at most, and only titan_first_seconds when they can't be counted here, when just
        a few are left or when the combo was already running (the titan form was not recognised for a moment)."""
        if self._due:
            return True
        waited, left = now - self._titan_since, self.kills.left
        health = self._health(frame)
        if health is not None:
            self._weak = self._weak + 1 if health < self.c.get("titan_stack_health", .4) else 0
        self._sights = (self._sights + [sum(vision.volume(t, titans) for t in titans)])[-5:]
        seen, how = sorted(self._sights)[len(self._sights) // 2], ""
        if waited > 1.5 and len(self._crowds) >= 5:     # the first pictures are older than the turn of the camera
            self._stack = max(self._stack, crowd)
        if not seen and waited > 1.5:
            # One PC counted 0 in all of 372 titan forms: it seems that with low graphics settings the game draws no titans
            # that far below, only the white diamond over each of them.
            how = " (by their marks)"
            if now - self._marks_at > .5:
                near, self._marks_at = math.radians(self.c.get("titan_near_degrees", 38)), now
                self._marks = (self._marks + [sum(self._direction(x, y)[1] > near for x, y in vision.titan_marks(frame))])[-3:]
                if len(self._marks) >= 3:
                    self._stack = max(self._stack, sorted(self._marks)[1])
        share = self.c.get("titan_stack_share", .5)
        enough = max(3, share * left) if left is not None else max(8, share * seen)
        few = left is not None and left <= self.c.get("hunt_left", 8)
        longest = self.c.get("titan_first_seconds", 10)
        if seen >= 5 and not few and not self._combo_begun:
            longest = max(longest, self.c.get("titan_stack_seconds", 15))
        why = None
        if waited >= self.c.get("titan_stack_least", 3):
            if self._weak >= 5:     # about a second
                why = "low health"
            elif self._stack >= enough:
                why = "stacked"
            elif waited >= longest:
                why = "waited long enough"
        said = "%.0f of %s titans at the feet%s, %.0f in sight, health %s" % (
            self._stack, "?" if left is None else left, how, seen, "?" if health is None else "%.0f %%" % (100 * health))
        if why:
            self._due = True
            self.log.info("Colossal: the combo starts after %.1f s, %s: %s", waited, why, said)
            log.save_frame(frame, "screen_titan", ext="jpg", keep=3)    # these go first into Send logs
        elif now - self._stack_said >= 2.5:
            self._stack_said = now
            self.log.info("  waiting until the titans are stacked: %s", said)
        return self._due

    def _health(self, frame):
        """How full the health bar is, 0..1, or None when something covers it. hud["health"] leaves out the ends and the dark
        spots of the bar, so a full one is 87 to 97 % there. This one looks for the place where the red ends and the grey begins
        (all saved pictures: a full bar 99.6 to 100 %, the lowest one 3 %)."""
        H, W = frame.shape[:2]
        bar = np.median(frame[round(.7885 * H):round(.7965 * H) + 1, round(.3445 * W):round(.6555 * W)], axis=0).astype(np.int16)
        red = bar[:, 2] - bar[:, 1] >= 15       # filled: 24 and more, empty: 6 at most
        edge = int(np.argmax(np.concatenate([[0], np.cumsum(np.where(red, 1, -1))])))
        fits = (red[:edge].sum() + (~red[edge:]).sum()) / len(red)
        dark = (bar.max(axis=1) <= 110).mean()  # the whole bar is dark, fire and flashes over it are not
        return edge / len(red) if fits > .9 and dark > .9 and edge > .02 * len(red) else None

    def _titan_move(self, frame, now, crowd, wait=0):
        """The next move of the combo, over and over: as soon as one is ready and the last one is over (and at least wait
        seconds after it). True = pressed one."""
        # While a move plays the game ignores the keys. So press until the slot really goes on cooldown, instead of
        # once every titan_move_gap (that cost up to 3 s after the stomp).
        again, since = self._not_yet(frame, now), now - self._move_at
        if not again and self._titan_moves and since < max(wait, self.c.get("titan_move_gap", 3.5)):
            return False
        blind = False
        if not self._press_next(frame, "titan_skills"):
            # None of them looks ready. They come back about 30 to 40 s after they were used, so when that is over press
            # them anyway: should the slots be hard to read on some screen, the moves still go on.
            blind = since > self.c.get("titan_blind_seconds", 12) and self._press_oldest(now)
            if not blind:
                return False
        self._move_at = time.monotonic()
        self._used[self._pressed["key"]] = self._move_at
        if not again:
            self.log.info("Colossal: %s %s with about %.0f titans around the feet%s%s",
                          "first move" if self._titan_moves == 0 else "move", self._pressed["key"], crowd,
                          "" if self.kills.left is None else ", %d left" % self.kills.left,
                          " (it doesn't look ready, tried anyway)" if blind else "")
            self._titan_moves += 1
            self._combo_begun = True
        return True

    def _press_oldest(self, now):
        """Press the Colossal move that was used the longest time ago, when it must be ready again by now."""
        combo = self.k.get("titan_skills") or []
        if not combo:
            return False
        at = min(range(len(combo)), key=lambda i: self._used.get(combo[i], -99.0))
        if now - self._used.get(combo[at], -99.0) < self.c.get("titan_cooldown_seconds", 42):
            return False
        self.inp.tap(combo[at])
        self._pressed = dict(which="titan_skills", at=at, key=combo[at], time=time.monotonic(), tries=99)
        self._combo_at["titan_skills"] = at + 1
        return True

    def _not_yet(self, frame, now):
        """The last Colossal move was pressed, but its slot is still ready: it did not go off."""
        p = self._pressed
        return p is not None and p["which"] == "titan_skills" and self._titan_moves > 0 and .4 < now - p["time"] < 5 \
            and p["tries"] < 20 and vision.skill_ready(frame, self.cfg, int(p["key"]))

    # -- the last titans -------------------------------------------------------
    def _far_titan(self, frame, titan=False):
        """(yaw, pitch, height on the screen) of a titan to go to, looking about level, or None. Near ones by their
        outline, far ones by the white diamond the game draws over them, which is visible through hills too.
        titan = in titan form: also in the middle of the screen, because the one he walks to is right there."""
        seen = [(*self._direction(t.cx, t.cy), t.box[3]) for t in vision.find_titans(frame, self.cfg)
                if not (.4 < t.cx < .6 and .44 < t.cy or .43 < t.cx < .57 and .38 < t.cy and t.box[3] < .1)]  # our own back
        h = self._hunt
        off = lambda t: abs(math.atan2(math.sin(t[0] - h["yaw"]), math.cos(t[0] - h["yaw"])))
        if not seen or titan and h["yaw"] is not None and min(map(off, seen)) >= math.radians(30):
            seen = [(*self._direction(x, y), 0.0) for x, y in vision.titan_marks(frame, titan)]
        if h and h["yaw"] is not None:  # stay with the same one
            seen = [t for t in seen if off(t) < math.radians(30)]
            return min(seen, key=off) if seen else None
        return max(seen, key=lambda t: (t[2], t[1])) if seen else None  # the nearest

    def _far_off(self, now, titans):
        """Titan form: only a few left and none of them in sight."""
        left = self.kills.left
        return self.c.get("hover", False) and self.c.get("hunt", True) and self._titan_moves >= 2 and not titans and left is not None \
            and 0 < left <= self.c.get("hunt_left", 8) and now - max(self._feet_at, self._move_at) > 3

    def _look_for_it(self, frame, now, begin, titan=False):
        """Look about level and turn around until a titan is found, then keep looking at it. Returns it, or None =
        not yet (this picture is used up)."""
        level = math.radians(self.c.get("hunt_degrees", 12))
        h = self._hunt
        if h is None:
            self.log.info("%s: %s titans left, none in sight -> looking for them", begin, self.kills.left or "some")
            log.save_frame(frame, "hunt", ext="jpg", keep=40)
            self._stop_moving()
            # the way back up cuts a look around short, so go on where the last one ended instead of starting over
            turns, best = self._looked[:2] if now - self._looked[2] < 10 else (0, None)
            h = self._hunt = dict(since=now, turns=turns, best=best, yaw=None, seen=now, down=0.0)
            if self._goal and now - self._goal[1] < 12 and self._goal[2] == self.kills.done:
                h["yaw"] = self._goal[0]    # on to the same one, not back and forth between two
                self._turn_to(h["yaw"])
        if abs(self._pitch - level) > math.radians(2):
            self._look_at_pitch(level)
            self.safety.sleep(.15)
            return None
        t = self._far_titan(frame, titan)
        around = self._all_around() or titan and self.kills.left == 1   # the only one: no nearer one to look for
        if t is not None and h["yaw"] is None and t[1] < math.radians(self.c.get("hunt_sure_degrees", 9)) and not around:
            # far away: maybe there is a nearer one in another direction (it flew back and forth between two)
            if h["best"] is None or t[1] > h["best"][1]:
                h["best"] = t
            t = None
        if h["best"] is not None and around and (t is None or titan and t[1] < h["best"][1]):
            t, h["best"] = h["best"], None
        if t is None:
            # Colossal: the crosshair, his own head and the smoke hide the one he walks to for some seconds, so go on that way
            hidden = titan and self._goal and self._goal[2] == self.kills.done
            if h["yaw"] is not None and now - h["seen"] < (self.c.get("titan_lost_seconds", 4) if hidden else 1.0):
                self.safety.sleep(.05)
                return None
            h["yaw"] = None
            h["turns"] += 1
            self._stop_moving()
            self._turn(math.radians(self.c.get("hunt_turn_degrees", 60)), 0)
            self.safety.sleep(.15)
            return None
        if h["yaw"] is None:
            self.log.info("  there is one, %.0f degrees to the right and %.0f down%s", math.degrees(t[0] - self._yaw),
                          math.degrees(t[1]), "" if t[2] else " (only its mark)")
            log.save_frame(frame, "hunt", ext="jpg", keep=40)
        h.update(yaw=t[0], down=t[1], seen=now, turns=0, best=None)
        self._goal = t[0], now, self.kills.done
        self._turn_to(t[0])
        return t

    def _all_around(self):
        """Looked in every direction since we came here."""
        return self._hunt["turns"] * self.c.get("hunt_turn_degrees", 60) >= 350

    def _walk_to_the_last(self, frame, now):
        """Colossal: walk to the titan that is left, then fight as usual."""
        t = self._look_for_it(frame, now, "Colossal", True)
        h = self._hunt
        if t is None:
            if self._all_around() and h["best"] is None:    # nobody: some steps ahead and look again
                h["turns"] = 0
                self._walk()
                self.safety.sleep(1.5)
            return "hunt"
        if t[1] > math.radians(self.c.get("titan_near_degrees", 38)):
            self._hunt, self._feet_at = None, now
            self._stop_moving()
            self._look_at_pitch(math.radians(52))
            self.safety.sleep(.1)
            return "hunt"
        self._walk()
        self.safety.sleep(.05)
        return "hunt"

    def _last_ones(self):
        """On the gear after the titan form: only a few titans are left, and they may stand anywhere. In Shiganshina all of
        the first part has to be killed on the gear, so there it is always like that."""
        return (self._shifted or self._gate and self._gathered or self._fetching()) and self.c.get("hunt", True) and self.kills.left != 0

    def _watch_bar(self, now, bar):
        """Before the titan form: when did the shift bar grow the last time? Every hit fills it a little. One odd reading
        does not count, so it has to stand there twice."""
        most, last = self._grown
        if min(bar, last) > most + .015:
            most, self._hit_at = min(bar, last), now
        self._grown = most, bar

    def _fetching(self):
        """Before the titan form, and nothing was hit for fetch_quiet_seconds: perhaps nobody is left below us although the
        bar is not full (2026-12-23 15:50: 16 killed, 73 %, then two skills and two spears on the empty ground). So look
        first, and when nobody is there go to the next titans. Only once the first ones had time to come."""
        now = time.monotonic()
        return self.c.get("fetch_more", False) and self._gathered and self._hit_at is not None and not self._gate \
            and not self._shifted and self._shifting is None and not self._shift_due and self._gas > self.c.get("hunt_gas", .12) \
            and now - self._hit_at > self.c.get("fetch_quiet_seconds", 1.2) \
            and self._fetched < self.c.get("fetch_times", 3) and (self._fetched or now - self._gathered_at > self.c.get("fetch_after_seconds", 12))

    def _fetch(self, frame, now):
        """The way to them: high enough look around once, then boost to the side with the most titans (twice when
        they are far away) and end it like the gathering at the start, camera down and backflips, so that they come
        together below us. None = not now."""
        h, up = self._hunt, now - max(self._flipped_at, self._boosted_at)
        level = math.radians(self.c.get("hunt_degrees", 12))
        if h is None:
            if self._beat is not None or self._shift_due or self._below_none < 3 or now < self._hunt_again:
                return None
            if up > 1.6 and not (self._confirmed(now) and self._up.at(1.3) > 130):
                return None     # too low to look around: after the next backflip
            self.log.info("nobody left below us and the shift bar only at %.0f %% -> looking for more titans", 100 * self._grown[0])
            log.save_frame(frame, "fetch", ext="jpg", keep=40)
            self._stop_moving()
            self._let_go_hooks()
            self._hunt = dict(since=now, seen=[], views=0, boosts=0, most=0, turns=0, best=None)
            self._look_at_pitch(level)
            self.safety.sleep(.15)
            return "hunt"
        if self._shift_due:     # the last ones filled it after all
            return self._end_hunt(now, 0)
        if not h["most"]:
            f = focal(frame.shape[0])
            titans = [t for t in vision.find_titans(frame, self.cfg)
                      if not (.4 < t.cx < .6 and .44 < t.cy or .43 < t.cx < .57 and .38 < t.cy and t.box[3] < .1)]   # our own back
            h["seen"] += [(*self._direction(t.cx, t.cy, f), vision.volume(t, titans)) for t in titans]
            # far ones are too small for the outline finder, but some have the white diamond over them
            h["seen"] += [(*self._direction(x, y, f), 1.0) for x, y in vision.titan_marks(frame)
                          if all(abs(x - t.cx) > .03 or not -.02 < t.cy - y < .08 for t in titans)]
            h["views"] += 1
            if h["views"] < 4 and up < 3:
                self._turn(math.radians(90), 0)
                self.safety.sleep(.15)
                return "hunt"
            off = lambda t, yaw: abs(math.degrees(math.atan2(math.sin(t[0] - yaw), math.cos(t[0] - yaw))))
            count = lambda yaw: sum(t[2] * (1 if off(t, yaw) < 25 else .5) for t in h["seen"] if off(t, yaw) < 50)
            if h["seen"]:
                to = max(h["seen"], key=lambda t: count(t[0]))
                down = max(math.degrees(t[1]) for t in h["seen"] if off(t, to[0]) < 25)
                h["most"] = 1 if down > self.c.get("hunt_close_degrees", 20) else self.c.get("fetch_boosts", 3)
                self._turn_to(to[0])
                self.log.info("  most of them, about %.0f, are %.0f degrees to the right of the way we started, the nearest %.0f down",
                              count(to[0]), math.degrees(math.atan2(math.sin(to[0]), math.cos(to[0]))), down)
            else:
                h["most"] = self.c.get("fetch_boosts", 3)       # most of them stand on the right side of the map
                self._turn_to(math.radians((60, -90, 180)[self._fetched % 3]))
                self.log.info("  nobody to be seen from here -> to the %s", ("right", "left", "back")[self._fetched % 3])
        since = now - self._boosted_at
        if h["boosts"] < h["most"]:
            if not h["boosts"] or since > self.c.get("boost_every_seconds", 2.5) and self._gas_ok or since > 5:
                h["boosts"] += 1
                return self._boost("  boost %d of %d to them" % (h["boosts"], h["most"]), self.c.get("route_degrees") or self.c.get("hunt_boost_degrees", 25))
        elif since > self.c.get("after_last_boost_seconds", 1.0):
            self._fetched += 1
            self._hunt, self._hunt_again, self._below_none = None, now + self.c.get("fetch_wait_seconds", 8), 0
            self._up.clear()
            self._spear.clear()
            self._stop_moving()
            self._look_at_pitch(UP_LIMIT)
            self._idle = self._empty = 0
            if self._full_since is None:    # else 1 is being pressed already, that needs the fight
                self._gathered, self._gather = False, dict(stage="flips", flips=0, boosts=h["boosts"], since=h["since"], since_flips=now)
            return "gather"
        self._walk()
        self.safety.sleep(.03)
        return "hunt"

    def _look_below(self, frame, now):
        """After the titan form: is there anybody below us at all? Looked at a few times a second, straight down."""
        if now - self._below_look < .4 or self._pitch < math.radians(70) or self._up.h is not None and self._up.at(.2) < 100:
            return  # it takes a moment, not now when we have to backflip any time
        self._below_look = now
        if vision.heap_below(frame, self.cfg) is not None or any(
                .2 < t.cx < .8 and t.box[3] >= (.07 if .43 < t.cx < .57 and .45 < t.cy < .65 else .03)  # .07: our own back
                for t in vision.find_titans(frame, self.cfg)) or not self._shifted and not self._gate and vision.skin_below(frame):
            self._below_at = self._below_seen = now
            self._near_rounds = self._below_none = 0
        elif self._confirmed(now) and self._up.h < self.c.get("fetch_look_height", 330):
            self._below_none += 1       # from higher up a small heap is too pale to be sure (4 pictures from 400 and more)

    def _nobody_below(self, now, seconds):
        return self._last_ones() and now - self._below_at > seconds

    def _hunt_due(self, now):
        """Nobody below us for a while: look around for the ones that are left."""
        return self._beat is None and not self._shift_due and now > self._hunt_again and self._nobody_below(now, self.c.get("hunt_empty_seconds", 3)) \
            and self._gas > self.c.get("hunt_gas", .12)

    def _end_hunt(self, now, wait):
        """Back to looking straight down, where we see how high we are and backflip in time."""
        boosted = self._hunt["boosts"] if self._hunt else 0
        self._looked = (self._hunt["turns"], self._hunt["best"], now) if self._hunt else (0, None, -99.0)
        self._hunt, self._hunt_again = None, now + wait
        self._stop_moving()
        self._idle = self._empty = 0
        if boosted:     # we are somewhere else now
            self._up.clear()
            self._spear.clear()
        self._camera_down()
        return "hunt"

    def _fly_to_the_last(self, frame, now):
        """Go to the titans that are left (2026-12-22, 116 runs: without watching the height we landed between them and
        died, and boosting on and on we flew over them until the gas was empty). So: look around only right after a
        backflip, while we are high up. One is near = stay up here, it comes to us by itself. All far away = up to
        hunt_boosts boosts in a row, then look down again and backflip before we land. None = nothing to do yet."""
        up = now - max(self._flipped_at, self._boosted_at)
        if self._hunt is None and up > 1:
            return None     # wait for the next backflip
        if self._hunt is not None and self._hunt["boosts"] and now - self._boosted_at < 1.7:
            self._hunt["seen"] = now    # not looked for it meanwhile
            self._walk()
            self.safety.sleep(.03)
            return "hunt"
        if up > self.c.get("hunt_air_seconds", 3.2):
            return self._end_hunt(now, 0)
        t = self._look_for_it(frame, now, "on the gear")
        h = self._hunt
        h.setdefault("boosts", 0)
        if h["boosts"] >= self.c.get("hunt_boosts", 3):
            return self._end_hunt(now, 0)
        ahead, close = self.c.get("hunt_boost_degrees", 25), self.c.get("hunt_near_boost_degrees", 5)
        if self._gate and (t is not None or h["turns"] > 6):     # the wall can be in the way
            top = gate.top(frame, -math.degrees(self._pitch))
            ahead, close = self._steep(ahead, top), self._steep(close, top)
        if t is None:
            if not self._all_around():
                return "hunt"
            h["turns"] = 0
            if not self._gas_ok:
                return self._end_hunt(now, 0)
            h["boosts"] += 1
            if self._gate and math.hypot(*self._spot) > self.c.get("hunt_leash", 600):     # they stay near the gate
                self._turn_to(math.atan2(-self._spot[0], -self._spot[1]))
                return self._boost("  nobody to be seen from here -> back to where they were (%.0f away)" % math.hypot(*self._spot), ahead)
            self._nowhere += 1      # in a growing square around here, not further and further away
            if self._nowhere in (2, 3, 5, 7, 10, 13):
                self._turn(math.radians(90), 0)
            return self._boost("  nobody to be seen from here -> one boost ahead", ahead)
        near = t[1] > math.radians(self.c.get("hunt_close_degrees", 20)) or t[2] > self.c.get("hunt_close_size", .035)
        if near and not self._near_rounds:
            self.log.info("  it is near -> waiting for it up here")
            self._near_rounds = 1
            return self._end_hunt(now, self.c.get("hunt_wait_seconds", 10))
        if self._gas_ok:
            h["boosts"] += 1
            if near:    # it did not come: over to it, but not over it
                self._near_rounds, h["boosts"] = 0, 99
                return self._boost("  it is near, but does not come -> a flat boost to it", close)
            return self._boost("  boost towards it", ahead)
        self._walk()
        self.safety.sleep(.03)
        return "hunt"

    def _out_of_gas(self, frame):
        """The gas bar is empty for more than a second: boosts and backflips do nothing any more. That looks like being
        held by a titan, but it is not (2026-12-22 05:21, 0 % for minutes)."""
        now = time.monotonic()
        if self.c.get("hover", False):
            self._gas = vision.gas_left(frame)
        if self._gas > .03:
            if self._gas_gone is not None and now - self._gas_gone > 1:
                self.log.info("there is gas again")
            self._gas_gone = None
            return False
        if self._gas_gone is None:
            self._gas_gone = now
        elif now - self._gas_gone > 1 and not self._gas_told:
            self.log.info("no gas left: fighting from the ground with whatever is ready")
            self._gas_told = True
        return now - self._gas_gone > 1

    def _on_the_ground(self, frame, spears, now):
        """Without gas: look straight down and use whatever is ready on the titans that stand around us."""
        self._beat, self._hunt = None, None
        self._let_go_hooks()
        if self._pitch < math.radians(78):
            self._camera_down()
        key = self._what_next(frame, spears)
        if key is None or now - self._fired_at < self.c.get("ground_every_seconds", 1.6) * (2.5 if key == "m1" else 1):
            self._walk()    # slowly on, so that they come after us
            self.safety.sleep(.05)
            return "hover"
        self._stop_moving()
        return self._ground_use(frame, key)

    def _ground_use(self, frame, key):
        self.log.info("%s from the ground", "spear (M1)" if key == "m1" else "skill %s" % key)
        if key == "m1":
            self.inp.tap(self.k["slash"], hold=0.04)
            self._opening = False
        else:
            self._press_next(frame, "combat_skills")
        self._fired_at = time.monotonic()
        return "attack"

    # -- gathering -------------------------------------------------------------
    def _want_gather(self):
        """Once, at the start of a mission. Not any more when the shift bar is full."""
        if self._gathered or not self.c.get("gather", True) or self._full_since is not None:
            return False
        if self._gather is None:
            now = time.monotonic()
            self._gather = dict(stage="route", boosts=0, since=now)
            self.log.info("gathering: %d boosts across the map so that the titans follow%s", len(self.c["gather_route"]),
                          "" if self._gate else " (%s)" % self.c.get("route", "own route"))
        return True

    def _gather_on(self, frame):
        """The way the player wants it: boosts across the map (gather_route), then look down and double backflip twice.
        The titans come after us meanwhile."""
        g, now = self._gather, time.monotonic()
        return self._route(frame, g, now) if g["stage"] == "route" else self._flips_up(frame, g, now)

    def _end_gather(self, why):
        self.log.info("gathering done after %.0f s: %s", time.monotonic() - self._gather["since"], why)
        self._gather, self._gathered, self._lock = None, True, None
        self._below_at = self._gathered_at = time.monotonic()
        self._spot = [0.0, 0.0]
        return "gather"

    def _face_the_heap(self):
        """Shiganshina: we also fly forward when we boost up from the ground, so that has to be towards the titans, or
        away from the wall when we are with them. Otherwise we end at the foot of the wall, or inside again."""
        if self._gate and self._gathered and self._hq_at is None:
            x, z = self._spot
            self._turn_to(math.atan2(-x, -z) if math.hypot(x, z) > 250 else 0.0)

    def _moved(self, by):
        """Roughly where we are since the gathering ended (to the right and ahead of the way we looked at the start)."""
        self._spot[0] += by * math.sin(self._yaw)
        self._spot[1] += by * math.cos(self._yaw)

    def _route(self, frame, g, now):
        """gather_route = the direction of every boost, in degrees from the way we looked at the start of the
        mission. On Outskirts the player chooses one in the window (config.routes). Titans follow from about 500 away and run half as fast as we fly, so
        what counts is how much of the map we pass. The camera stays route_degrees up (from level_boosts_from on less) and
        W stays held. No hooks: from up here they only catch the ground or a tree and pull us down."""
        route, since = self.c["gather_route"], now - self._boosted_at
        every = self.c.get("boost_every_seconds", 2.5)
        if self._gate:
            if g["boosts"] and .9 < since < every - .1 and not g.get("extra"):
                self._glance(frame, g, now)
                now = time.monotonic()
        elif g["boosts"] and 1.2 < since < every - .2 and now - g.get("looked", -99) > .4:   # never when a boost is due
            g["looked"] = now
            self._check_direction(frame, g)
            now = time.monotonic()
        if g.get("down", 0) >= 2 and self._gas_ok and g.get("extra", 0) < 3:
            g["extra"], g["down"] = g.get("extra", 0) + 1, 0
            return self._boost("on the ground: looking up and boosting", self.c.get("escape_degrees", 65))
        below = self._gate and not g.get("extra") and g["boosts"] < self.c.get("gather_most", 7) and (g.get("top") or 0) > 9
        if g["boosts"] >= len(route) and not below:     # below = the wall is still higher than we are
            if since > self.c.get("after_last_boost_seconds", 1.0) + .5 * (self._gate and not g.get("extra")):
                g.update(stage="flips", flips=0, since_flips=now)
                self._stop_moving()
                self._look_at_pitch(UP_LIMIT)
                if not self._gate:      # the fight always faced straight across the map: boosts off the ground go that way
                    self._turn_to(0.0)
                return "gather"
        elif (since > every and self._gas_ok) or since > every + 2.5:
            low = g["boosts"] and not self._gate and self._low_over_ground(frame, g)
            self._turn_to(g.get("side", math.radians(route[min(g["boosts"], len(route) - 1)])))
            up = self._over_the_wall(g) if self._gate else self.c.get("low_boost_degrees", 45) if low else None
            g["boosts"] += 1
            usual = self.c.get("route_degrees") or self.c.get("boost_degrees", 16)
            if up is None and g["boosts"] >= self.c.get("level_boosts_from", 5):    # high enough
                up = min(self.c.get("level_boost_degrees", 14), usual)
            log.save_frame(frame, "boost%d" % g["boosts"], ext="jpg", keep=40)
            side = round(math.degrees(self._yaw))
            return self._boost("boost %d of %d%s%s" % (g["boosts"], len(route), " (low over the ground: steeper)" if low else
                                                       "" if up is None else ", %.0f degrees up" % up,
                                                       ", %d degrees to the %s" % (abs(side), "right" if side > 0 else "left") if side else ""), usual if up is None else up)
        self._walk()
        self.safety.sleep(0.03)
        return "gather"

    # -- Shiganshina: over the wall --------------------------------------------
    def _titans_around(self, frame):
        """[(yaw, pitch, how many)] of all titans on the screen while we fly (the game then shows a wider picture)."""
        f = 720 / math.tan(math.radians(gate.FLYING / 2))
        titans = vision.find_titans(frame, self.cfg)
        self.last_titans = len(titans)
        return [(*self._direction(t.cx, t.cy, f), vision.volume(t, titans)) for t in titans]

    def _glance(self, frame, g, now):
        """While we glide between two boosts: look straight ahead for a moment. How high is the top of the wall from here,
        and where are the titans? They can be seen through the wall."""
        level = math.radians(self.c.get("glance_degrees", 5))
        if abs(self._pitch - level) > .02:
            self._look_at_pitch(level)
            g["level_at"] = now
            return
        if now - g["level_at"] < .12 or now - g.get("looked", -99) < .35:
            return
        g["looked"] = now
        top = gate.top(frame, -math.degrees(self._pitch))
        if top is not None:
            g["top"], g["top_at"], g["no_top"] = top, now, 0
        else:       # not seen once = it can be a slip; still high just before = we are too close to see where it ends
            g["no_top"] = g.get("no_top", 0) + 1
            if g["no_top"] >= 2 and ((g.get("top") or 0) < 25 or now - g["top_at"] > 3):
                g["top"] = None     # we are above it
        there = sorted(t[0] for t in self._titans_around(frame) if abs(t[1]) < math.radians(50))
        if len(there) >= 4:
            g["side"] = max(-.6, min(.6, there[len(there) // 2]))
        self.log.info("  the wall ends %s, %d titans%s", "?" if g.get("top") is None else "%.0f degrees above us" % g["top"], len(there),
                      " around %.0f degrees to the right" % math.degrees(g["side"]) if "side" in g else "")

    def _over_the_wall(self, g):
        """How steep the next boost has to be: as planned (gather_degrees), or steeper when the wall is still high above us."""
        plan = self.c.get("gather_degrees") or [35]
        return self._steep(plan[min(g["boosts"], len(plan) - 1)], g.get("top"))

    def _steep(self, up, top):
        """A boost has to go over_wall_degrees above the top of the wall that we see (None = nothing seen)."""
        return up if top is None or top < 9 else max(up, min(72, top + self.c.get("over_wall_degrees", 25)))

    def _over_them(self, frame, g, now):
        """After the boosts, looking down: are the titans below us? When most of them are still far off, one boost there (at
        most two). None = we are there, on with the backflips."""
        if g.get("extra", 0) >= self.c.get("gather_extra", 3) or now - self._boosted_at > 4.5:
            return None
        if not self._gas_ok or now - g["since_flips"] < .15:
            self.safety.sleep(.03)
            return "gather"
        wall = self.c.get("wall_height", 460)
        high = self._height() or wall + 100
        spots = []
        for yaw, pitch, many in self._titans_around(frame):
            if pitch > math.radians(20):
                away = high / math.tan(min(pitch, 1.55))
                spots += [(away * math.sin(yaw), away * math.cos(yaw))] * max(1, round(many))
        if not spots:
            return None
        middle = lambda values: sorted(values)[len(values) // 2]
        x, z = middle([s[0] for s in spots]), middle([s[1] for s in spots])
        away = math.hypot(x, z)
        self.log.info("  most of the titans are %.0f ahead and %.0f to the right (%.0f high, %d seen)", z, x, high, len(spots))
        # still ahead = the wall may be between us. Behind or beside us is good enough, they come by themselves.
        if z < self.c.get("gather_near", 80) and away < 350:
            return None
        g["extra"] = g.get("extra", 0) + 1
        g["stage"] = "route"    # after the boost look down again
        self._turn_to(math.atan2(x, z))
        return self._boost("over to the titans", 50 if away < 450 or high < wall + 100 else 20)

    def _low_over_ground(self, frame, g):
        """Is the fog below us darker than it was higher up? Then the next boost has to bring us up again."""
        light = vision.fog_light(frame, -math.degrees(self._pitch))
        if light is None:
            return False
        g["light"] = max(light, g.get("light", 0))
        return light < .8 * g["light"]

    def _check_direction(self, frame, g):
        """In the air nothing hides the clouds and mountains any more: where do we really look? The next boost then turns
        the camera to the right line, should the start have been crooked. Done while we glide (it takes about 0.03 s), so
        no boost ever waits for it: late boosts brought us down to the ground (2026-12-22 13:57)."""
        name = self.c.get("compass")
        seen = compass.get(name).look_up(frame, -math.degrees(self._pitch)) if name else None
        if seen is None:
            return
        off = seen[0] - self.c.get("start_degrees", 0) - math.degrees(self._yaw), seen[1] - math.degrees(self._pitch)
        # To the left and higher up, the clouds can look like another part of the sky (2026-12-23 19:41: "67 degrees too far
        # to the right, 61 % sure", and the rest of the route went that far to the left). When the start was seen to be
        # right we can't be that wrong, and otherwise not more than the game turns us at the start (seen: 32 left to 54 right).
        if abs(off[0]) > 15 if self.faced else not -45 < off[0] < 62:
            self.log.info("  in the air: that can't be (%.0f degrees to the %s, %.0f %% sure) -> flying on as planned",
                          abs(off[0]), "right" if off[0] > 0 else "left", 100 * seen[2])
            return
        g["down"] = g.get("down", 0) + 1 if seen[3] else 0
        if abs(off[0]) > 8 and seen[2] < .6 and abs(self._yaw) > .1:
            return      # to the side the panorama has less to compare with: no big turn there because of a weak look
        if max(abs(off[0]), abs(off[1])) > 1.5:
            self.log.info("  in the air: we look %.0f degrees too far to the %s and %.0f too far %s (%.0f %% sure) -> turning back",
                          abs(off[0]), "right" if off[0] > 0 else "left", abs(off[1]), "down" if off[1] > 0 else "up", 100 * seen[2])
            self._yaw += math.radians(off[0])
            self._pitch += math.radians(off[1])
        self._low_over_ground(frame, g)     # remember how bright it is up here

    def _flips_up(self, frame, g, now):
        """Looking straight down: a double backflip as soon as the gas bar is purple again, gather_flips times."""
        if self._gate and not g["flips"]:
            did = self._over_them(frame, g, now)
            if did:
                return did
            if not g.get("turned"):     # every backflip takes us a bit back: that must not be over the wall again
                g["turned"] = True
                self._turn_to(math.pi)
        if self._dist is not None and self._height() is not None:
            g["high"] = self._height()
        if g["flips"] >= self.c.get("gather_flips", 2):
            if now - self._flipped_at > .4:
                return self._end_gather("%d boosts and %d double backflips" % (g["boosts"], g["flips"]))
        elif (self._gas_ok and now - self._flipped_at > 1) or now - max(self._flipped_at, g["since_flips"]) > 3:
            g["flips"] += 1
            return self._hop("%d of %d after the boosts (%s high)" % (
                g["flips"], self.c.get("gather_flips", 2), "%.0f" % g["high"] if "high" in g else "?"))
        self.safety.sleep(0.03)
        return "gather"

    # -- open field: fight from above ------------------------------------------
    def _open_field(self, frame, hud, spears):
        """Outskirts, the way the player wants it. After the two backflips the camera looks straight down and stays there:
        no titan is aimed at, they gather below us by themselves. Then over and over:
        1. right after the backflip one spear (M1) or the next slot of the combo, and make sure that it really went off,
        2. hold the grapple until the left number is surely under 30, or was going down and is gone = the spear popped,
        3. only then backflip.
        Nothing else is a reason for a backflip, except really being about to land between the titans."""
        now = time.monotonic()
        self._track_height(now)
        if self._want_gather():
            return self._gather_on(frame)
        if self._gas_gone is not None and now - self._gas_gone > 1 and not self._shift_due:
            return self._on_the_ground(frame, spears, now)
        did = self._rise(now) or self._off_the_ground(now)
        if did:
            return did
        if self._last_ones():
            if self._beat is not None and self._fetching():
                self._below_at, self._below_none = now, 0   # its timing counts, so look after the backflip
            else:
                self._look_below(frame, now)
        else:
            self._below_at, self._below_none = now, 0
        fetch = not self._shifted and not self._gate
        if fetch and (self._hunt or self._fetching()) or not fetch and (self._hunt or self._hunt_due(now)):
            did = self._fetch(frame, now) if fetch else self._fly_to_the_last(frame, now)
            if did:
                return did
        if self._pitch < math.radians(78):
            self._camera_down()
        if self._beat is not None:  # something was just used: grapple in, then flip up
            did = self._finish_beat(frame, now)
            if did:
                return did
        now = time.monotonic()
        if self._landing():
            return self._flip_up("about to land")
        if now - self._flipped_at < self.c.get("use_after_flip", .3):
            return self._wait()
        if self._spear.asked and self._spear.both.missing:  # it popped during the backflip
            if not self._spear.gone(now):
                return self._wait()
            self._spear.forget()
        if self._spear.there(now):
            # a spear still sticks there: nothing else goes off before it pops, so go and get it
            self._beat = self._new_beat("spear", now, frame)
            return self._finish_beat(frame, now) or "pull"
        if self._spear.flying(now):
            self._let_go_hooks()
            return self._wait()
        if self._shift_due:  # the bar is full: use nothing else, stay above them and press shift until it starts
            self._let_go_hooks()
            return self._stay_low(now)
        if now < self._quiet_until:
            self._let_go_hooks()
            return self._wait()
        if self._nobody_below(now, 1.5) or self._fetching() and (self._below_none >= 2 or self._fetched and now - self._below_seen > 1.5):  # nothing to hit: stay in the air until they come or we look around
            self._idle = 0
            self._let_go_hooks()
            return self._wait()
        if self._idle >= self.c.get("max_idle_flips", 2):
            return self._break_loop(frame, spears, now)
        if self._empty >= self.c.get("max_empty_uses", 6):
            self._empty = 0
            self._let_go_hooks()
            return self._boost_up("no titan below us and no damage for a while -> one boost ahead")
        key = self._what_next(frame, spears)
        if key is None:
            self._let_go_hooks()
            return self._wait()
        if key in self.k.get("close_skills", []) and self._last_ones() and now - self._below_seen > 1.5:
            self._let_go_hooks()    # only for somebody really there: it takes a minute until it is ready again, and often
            return self._wait()     # nothing else is left by now
        if self._skill_range(key) == "close":  # grapple all the way down to them first
            if not self._close_enough(now, key):
                self._pull()
                soon = self._up.h is not None and self._up.v < 0 and self._up.at(.4) < 230
                if not self._watch_numbers(lambda now: self._close_enough(now, key), .4 if soon else .1):
                    return "pull"
                if key not in self.k.get("close_skills", []) and self._landing():
                    return self._flip_up("about to land")  # too low already to float there for 4 s
            return self._use(frame, key, time.monotonic())
        reach = self._reach(key)
        if self._dist is not None and self._dist > reach and self._confirmed(now):
            self._pull()
            self._watch_numbers(lambda now: self._landing() or self._dist is not None and self._dist <= reach)
            return "pull"
        return self._use(frame, key, now)

    def _exploding(self, popped_at):
        """The number of a spear is gone since popped_at: it explodes in a moment."""
        self._quiet_until = (popped_at or time.monotonic()) + self.c.get("after_pop_seconds", 1.35)

    def _wait(self):
        """Nothing to do for a moment, but keep following the numbers."""
        if self._watch_numbers(lambda now: self._landing() or None, .06) and self._beat is None:
            return self._flip_up("about to land")
        self.safety.sleep(0.005)
        return "hover"

    def _break_loop(self, frame, spears, now):
        """Never backflip over and over without doing anything: throw a spear, whatever is next in the combo. Without
        spears one boost straight ahead, then go on as usual."""
        self._idle = 0
        if spears >= .06:
            self.log.info("backflips without using anything -> one spear, whatever the combo says")
            return self._use(frame, "m1", now)
        return self._boost_up("backflips without using anything and no spears -> one boost ahead")

    def _confirmed(self, now):
        """A certain number has just told us how high we are."""
        return self._up.h is not None and self._up.sure(now)

    def _skill_range(self, key):
        """From where a skill is used: chosen in the window for each place in the combo."""
        if key == "m1":
            return "long"
        combo, place = self.k.get("combat_skills") or [], self._place
        if combo[place:place + 1] != [key] and key in combo:
            place = combo.index(key)
        return config.skill_range(self.k, place)

    def _reach(self, key):
        """Higher up than this it first grapples in before it uses the spear or this skill."""
        if key == "m1":
            return self.c.get("reach", {}).get("m1", 1200)
        high = {"close": self.c.get("close_skill_height", 125), "medium": 350, "long": 1200, **self.c.get("range_heights", {})}
        return min(high.get(self._skill_range(key), 350), self._closer.get(key, 9999))

    def _hits_here(self, key):
        """A skill that hits what is around us, so backflip right after it. The others throw spears, those have to be
        grappled to until they pop."""
        # Only skills: "spear" (one of ours that still sticks somewhere) once counted as a close skill, too, so it did not
        # grapple to it and flipped after 1.2 s without looking at the number (1.1.3 to 1.1.6).
        return key in (self.k.get("combat_skills") or []) and key not in self.k.get("spear_skills", ["3"]) and \
            (key in self.k.get("near_skills", []) or self._skill_range(key) == "close")

    def _close_enough(self, now, key=None):
        """Near enough to the titans for a skill of close range by the time the key arrives? One that throws spears needs
        room: they pop 173 away from us, and from 155 high it was on the ground right after them."""
        low = self._up.at(.1)
        near = 230 if key in self.k.get("spear_skills", ["3"]) else self.c.get("close_skill_height", 125)
        return self._confirmed(now) and low <= near or self._landing()

    def _landing(self):
        """Really about to land between the titans? Only from numbers we are certain of: just read, or read a moment
        ago and since then we fell like a stone. Never while the spear number says that we are far up."""
        now = time.monotonic()
        if self._up.h is None or self._up.v > 50:
            return False
        at, ground = self._ground_said
        if self._spear.there(now) and self._spear.known is not None and now - self._spear.known[0] < .5 \
                and self._spear.n > 2 * self._spear.near and not (now - at < .5 and ground < 120):
            return False
        if self._up.sure(now):
            return self._low >= 4 or self._up.at(.2) < self.c.get("lowest", 35)
        if now - self._up.read_at < self.c.get("blind_seconds", 1.0):
            return self._up.read < 300 and self._up.at(.25) < self.c.get("lowest", 35)
        # nothing readable for a while: falling like a stone we must be down by now. Only once until the next certain number
        return self._up.down_at is not None and .4 < now - self._up.down_at < 5 and self._flipped_at < self._up.read_at + .3

    def _time_to_pull(self, b, now):
        """A spear flies for 1.5 to 5 s. Pulled down the whole time we would be between the titans before it arrives and
        had to backflip too early, so start as soon as the grapple brings us close just when the spear is there."""
        left, h = b["lands"] - now, self._up.at(0)
        if self._pull_since is not None or left <= 0 or h is None or self._spear.there(now):
            return True
        v, pull, fastest = self._up.v, self.c.get("pull_down", 400), 420.0
        speeding = max(0.0, min(left, (v + fastest) / pull))  # until we fall as fast as we can
        low = h + v * speeding - .5 * pull * speeding ** 2 - fastest * (left - speeding)
        return low > self.c.get("pull_arrive", 230)

    def _pull(self):
        """Grapple straight down: ONE hook key held down the whole time, W held too (the player). Only when we clearly
        don't get pulled after a while, the hook found nothing: try the other one."""
        now = time.monotonic()
        self._walk()
        left, right = self.k["left_hook"], self.k["right_hook"]
        if self._pull_since is None:
            self._leg_hook = right if self._leg_hook == left else left
            self.inp.down(self._leg_hook)
            self._pull_since = now
        elif now - self._pull_since > self.c.get("hook_retry_seconds", 2.0) and self._confirmed(now) and self._up.v > -120:
            self.inp.up(self._leg_hook)
            self._leg_hook = right if self._leg_hook == left else left
            self.inp.down(self._leg_hook)
            self._pull_since = now
        self._up.pulled = True

    def _watch_numbers(self, over, seconds=.1):
        """A picture of the whole window comes about 8 times a second, too slow to backflip at the right moment. So
        in between look only at the middle, where the numbers are, and ask `over` each time."""
        grab = getattr(self.inp.capture, "grab_middle", None)
        end = time.monotonic() + seconds
        begin, pictures = time.monotonic(), 0
        while grab is not None and time.monotonic() < end:
            middle = grab()
            if middle is None:
                return None
            now = time.monotonic()
            self._read_distance(middle)
            self._track_height(now)
            why = over(now)
            if why:
                return why
            self.safety.sleep(0.004)
            pictures += 1
            self._rate += .1 * (pictures / max(.01, time.monotonic() - begin) - self._rate)
        return None

    def _what_next(self, frame, spears):
        """'m1' or the next slot of the combo that is ready. None = nothing at all. The first one has to be a spear, but
        without any left that waited forever (2026-12-23 10:28, nothing used for 90 s with skill 2 ready)."""
        n = None if self._opening and spears >= .06 else self._next(frame, "combat_skills")
        if n:
            self._place = n[0]
        return n[1] if n else "m1" if spears >= .06 else None

    def _new_beat(self, key, now, frame):
        """What we just used and wait for. off = it really went off, popped = when its damage numbers came up."""
        extra = self.c.get("skill_flight", {}).get(key)
        lands = now if key == "spear" else now + flight(self._far(.9), *([] if extra is None else [extra]))
        return {"key": key, "at": now, "lands": lands, "quiet": not vision.damage_numbers(frame, self.cfg), "popped": None,
                "high": self._up.at(0), "pic_at": now, "off": key == "spear", "tries": 1, "changed": 0,
                "count": vision.spear_count(frame, self.cfg) if key == "m1" else None}

    def _far(self, seconds):
        """How far away the titans below will be in that many seconds, or None."""
        return max(50.0, self._up.at(seconds)) if self._up.h is not None else self._dist if self._dist != float("inf") else None

    def _use(self, frame, key, now):
        """One spear or one skill. Nothing else until the backflip after it."""
        where = "%.0f" % self._up.h if self._confirmed(now) else "?"
        self.log.info("%s from %s high, crosshair number %s", "spear (M1)" if key == "m1" else "skill %s" % key, where,
                      "?" if self._dist is None else "%.0f" % self._dist)
        log.save_frame(frame, "use_%s" % key, ext="jpg", keep=40)
        self._beat = self._new_beat(key, now, frame)
        if self._confirmed(now) and self._up.h < 400:
            self._empty = 0 if vision.heap_below(frame, self.cfg) is not None else self._empty + 1
        if self._hits_here(key):
            self._let_go_hooks()
        if key == "m1":
            self.inp.tap(self.k["slash"], hold=0.04)
            self._spear.fire(time.monotonic(), self._far(.9))
            self._opening = False
        else:
            self._spear.forget()
            self._press_next(frame, "combat_skills")
            hold = self.k.get("float_seconds", {}).get(key)
            if hold:
                self._up.float(now, hold)
        self._fired_at = time.monotonic()
        return "attack"

    def _went_off(self, b, frame, now, since):
        """Did the spear or the skill really go off? True / False, None = not known yet."""
        if b["key"] != "m1":
            if since < .4:
                return None
            return not vision.skill_ready(frame, self.cfg, int(b["key"]))
        same = vision.same_count(b["count"], vision.spear_count(frame, self.cfg))
        if same is not None and same < .8:
            if not b["changed"]:
                b["left_at"] = (b.get("same_at", now) + now) / 2
            b["changed"] += 1
        else:
            b["changed"], b["same_at"] = 0, now
        if b["changed"] >= 2:
            return True  # one spear less
        return False if since > self.c.get("spear_leaves_seconds", 1.6) else None

    def _finish_beat(self, frame, now):
        """After a spear or a skill: make sure that it went off, hold the grapple down until the left number says that the
        spear is near or has popped, then backflip at once."""
        b, since = self._beat, now - self._beat["at"]
        key = b["key"]
        near_skill = self._hits_here(key)
        if not b["off"]:
            went = self._went_off(b, frame, now, since)
            if went:
                b["off"], self._idle, self._fails = True, 0, 0
                if key == "m1":
                    self._spear.left(b["left_at"], self._far(b["left_at"] - now))
                    b["lands"] = self._spear.lands
                    self._shots["spears"] += 1
                    self.log.info("  the spear is on its way (one less after %.1f s)", since)
            elif went is False and key == "m1":
                if self._spear.there(now):  # nothing leaves while an older one still sticks somewhere: get that one first
                    self.log.info("  M1 did nothing, a spear still sticks %.0f away -> grapple in", self._spear.both.spear.n)
                    self._beat = b = self._new_beat("spear", now, frame)
                    key, since = "spear", 0.0
                elif b["tries"] < 3 and not self._landing():
                    self.log.info("  M1 did not throw a spear -> again")
                    log.save_frame(frame, "no_spear_less", ext="jpg", keep=10)
                    self.inp.tap(self.k["slash"], hold=0.04)
                    self._spear.fire(time.monotonic(), self._far(.9))
                    b.update(at=now, tries=b["tries"] + 1, changed=0, lands=self._spear.lands, count=vision.spear_count(frame, self.cfg))
                    return "attack"
                else:
                    self.log.info("  still no spear thrown (or the counter can't be read)")
                    b["off"] = True
            elif went is False:  # a skill did not go off: closer, the combo brings it again
                self._beat = None
                if b["high"] and self._skill_range(key) != "close":
                    self._closer[key] = max(250, min(self._reach(key), .85 * b["high"]))
                self.log.info("skill %s did not go off from %s high", key, "%.0f" % b["high"] if b["high"] else "?")
                self._fails += 1
                if self._fails >= 2:  # don't fall down pressing it again and again: a spear in between
                    self._fails, self._opening = 0, True
                return None
        numbers = vision.damage_numbers(frame, self.cfg)
        if numbers:
            self._empty = 0
        hurt = key in ("m1", "spear", "3") and numbers
        b["quiet"] = b["quiet"] or not hurt  # numbers of the shot before are gone
        if hurt and b["popped"] is None and now > b["lands"] - .6 and since > (.8 if b["quiet"] else 1.4) \
                and not self._spear.there(now):
            b["popped"] = since
            self._spear.away = False
        close = self._spear.there(now) and (self._spear.time_left() or 9) < .5
        if now - b["pic_at"] > .5 and not close:  # to check afterwards how the numbers looked
            b["pic_at"] = now
            log.save_frame(frame, "pull_%s" % key, ext="jpg", keep=60)
        why = self._beat_over(now)
        if near_skill and key in self.k.get("close_skills", []):  # the game has the camera now, no number means anything
            if why is None:
                self.safety.sleep(0.01)
                return "pull"
            self._up.clear()  # it left us somewhere: the next certain number tells where
        elif near_skill:  # skill 5 holds us up in the air and swallows every backflip until it is over
            why = why or self._watch_numbers(self._beat_over, .1)
            if why is None:
                return "pull"
        if why is None:
            if since > self.c.get("pull_after", {}).get(key, .1) and self._time_to_pull(b, now):
                self._pull()
            why = self._watch_numbers(self._beat_over, self._keep_looking(b))
        if why is None:
            return "pull"
        path = self._spear.path[-400:]
        said = " ".join("%.0f" % n for n in path[::max(1, len(path) // 8)] + path[-1:]) or "never there"
        if why.startswith("-"):  # not popped: too old, too far or never seen. No reason for a backflip
            self.log.info("  %s after %.1f s, no backflip | left number %s", why[1:], since, said)
            self._beat = None
            self._spear.clear()
            return None
        self._let_go_hooks()
        if not self._gas_again():
            return self._wait()
        did = self._flip_up(why)
        if did != "hover":
            self.log.info("  %.1f s after it | left number %s | %.0f pictures a second", since, said, self._rate)
            size = vision.NUMBER_SIZE
            if size.pixels and size.sure and size.placed and not size.told:
                size.told = True
                self.log.info("numbers at the crosshair: %d pixels big, %d beside and %d below", size.pixels, size.aside, size.below)
            self._beat = None
            if not why.startswith("about"):  # a good one, that is how it should be
                self._idle = 0
                # it pops during the backflip at the latest, and nothing else goes off before it has exploded
                self._exploding(self._spear.both.gone_since if "popped" in why else self._flipped_at)
                self._spear.done(time.monotonic())
            elif key in ("m1", "spear", "3") and (b["off"] or since > .5):
                if self._spear.known is not None and self._spear.n < 2 * self._spear.near:
                    self._exploding(self._flipped_at)
                    self._spear.done(time.monotonic())
                elif not self._spear.there(now):
                    self._exploding(max(self._flipped_at, b["lands"]))  # we are close, so it pops as soon as it lands
        return did

    def _keep_looking(self, b):
        """For how many seconds to look only at the numbers now. Reading a whole picture takes a tenth of a second, and we
        fall 40 in that time: so never in the last half second before the backflip."""
        now = time.monotonic()
        left = self._spear.time_left() if self._spear.there(now) else None
        if left is not None and left < .5:
            return left + .3
        if self._up.h is not None and self._up.h < 300 and 0 < b["lands"] - now < .4:
            return .5
        return .2

    def _gas_again(self):
        """Is the gas ready for a backflip? If the last whole picture said no, look again right now."""
        if not self._gas_ok:
            frame = self.inp.capture.grab()
            self._gas_ok = frame is not None and vision.boost_ready(frame) and vision.gas_left(frame) > .01
        return self._gas_ok

    def _beat_over(self, now):
        """Why it is time for the backflip after the last spear or skill, or None. Starts with "-" when the wait is over
        without a reason for a backflip."""
        b, since = self._beat, now - self._beat["at"]
        key = b["key"]
        if self._hits_here(key):
            return "after skill %s" % key if since > self.c.get("flip_after", {}).get(key, 1.2) else None
        early = since < self.c.get("flip_after", {}).get(key, .2)
        high = self._up.at(0) if self._confirmed(now) else None
        why = None if early else self._spear.over(now)  # its number is proof enough, don't wait for the counter
        early = early or not b["off"]
        if why and high is not None and high > 300:
            why = None  # the white number says that we are far up, so the other one was no spear
        if why or self._landing():
            return why or "about to land"
        if early:
            return None
        if self._spear.there(now):
            return None  # the left number is there: that is the one that counts
        if self._spear.known is not None and self._spear.gone(now) and now - self._spear.both.gone_since > .6:
            return "-the number is gone, but it was still far"
        near = high is not None and high < self.c.get("skill_flip_height", 165)
        if b["popped"] and near:
            return "damage after %.1f s" % b["popped"]
        # it landed while we were close: then it pops at once, without any number
        if now > b["lands"] + .05 and near and self._up.v < 0:
            return "%.0f above them, so it popped" % high
        if now > b["lands"] + self.c.get("beat_seconds", 4.0):
            return "-nothing seen"
        return None

    def _track_height(self, now):
        fresh = self._dist is not None and self._dist < 1300 and now - self._dist_at < .05 and self._pitch > math.radians(60)
        height = self._dist * math.sin(self._pitch) if fresh else None
        self._up.step(now, height)
        if height is not None:
            self._low = self._low + 1 if height < 60 else 0
            self._ground = self._ground + 1 if height < 25 else 0
            self._ground_since = (self._ground_since or now) if height < 25 else None
        if self._up.h is not None and self._up.h > 150:
            self._hops = 0

    def _standing(self, now):
        """Do we stand on the ground? Falling past it takes a tenth of a second, standing there lasts."""
        return self._ground_since is not None and now - self._ground_since > .2 and now - self._dist_at < .15

    def _off_the_ground(self, now):
        """A backflip does not lift us from the ground, so look up and boost (the player, 2026-12-22 13:57). None = not
        needed, or not possible right now."""
        b = self._beat
        if not self._standing(now) or not self._gas_ok or now - max(self._boosted_at, self._flipped_at) < 1 \
                or b is not None and now - b["at"] < self.k.get("float_seconds", {}).get(b["key"], 0):
            return None
        self._beat, self._ground_since, self._hops, self._ground = None, None, 0, 0
        self._let_go_hooks()
        self._face_the_heap()
        return self._boost_up("on the ground (%.0f high): looking up and boosting" % self._dist, self.c.get("escape_degrees", 65))

    def _boost_up(self, why, up=None):
        """A boost out of the fight, where the camera otherwise looks straight down. The game keeps pushing us to where the
        camera looks for a moment, so that has to stay up until we are really on our way. (Until 2026-12-22 it turned down
        again at once: in the night run we were still on the ground after nearly every one of these boosts.)"""
        up = self.c.get("boost_degrees", 16) if up is None else up
        did = self._boost(why, up)
        self._rising = time.monotonic() + self.c.get("boost_hold_seconds", 1.0), up
        self._up.clear()    # nothing to be read up there, and what we knew about our height is over
        return did

    def _rise(self, now):
        """Such a boost is carrying us up: keep looking up and flying ahead. None = over, on with the fight."""
        if self._rising is None:
            return None
        if now < self._rising[0]:
            self._walk()
            self.safety.sleep(.02)
            return "rise"
        self._rising = None
        return None

    def _flip_up(self, why):
        """Backflip as soon as the gas bar allows it. From the ground it does not lift us, so boost up instead."""
        now = time.monotonic()
        if not self._gas_ok or now - self._flipped_at < 1 or now - self._boosted_at < 1:
            self.safety.sleep(0.01)
            return "hover"
        if self._ground_since is not None and self._dist is not None and self._dist < 12 and not self._standing(now) and now - self._ground_since < .3:
            self.safety.sleep(0.01)     # down already: see first if we stand there, then a flip would do nothing
            return "hover"
        self._low = 0
        self._hops += 1
        self._idle += 1
        where = "?" if self._up.h is None else "%.0f" % self._up.h
        if self._ground >= 3 or self._hops > 2 or self._standing(now):
            self._hops, self._ground, self._ground_since = 0, 0, None
            self._face_the_heap()
            return self._boost_up("down on the ground (%s high): up and away" % where, self.c.get("escape_degrees", 65))
        return self._hop("%s (%s high)" % (why, where))

    def _height(self):
        """How high we are above whatever is under the crosshair, or None when we can't tell."""
        if self._dist is None or self._dist >= 1300 or self._pitch < math.radians(25):
            return None
        if time.monotonic() - self._blast_at < 1 and self._dist_sure < .7:
            return None  # fire and smoke: the number can't be read well
        return self._dist * math.sin(self._pitch)

    def _hop(self, why):
        """Backflip: look down, S twice. Shoots us 200-300 up. Every moment counts, so the camera is only turned
        first if it does not look down yet. Afterwards it is turned all the way down in any case."""
        self.log.info("backflip: %s", why)
        self._shots["backflips"] += 1
        self._stop_moving()
        steep = self._pitch > math.radians(55)
        if not steep:
            self._camera_down()
        for _ in range(2):
            self.inp.tap(self.k["back_swerve"], hold=0.04)
            self.safety.sleep(self.c.get("double_tap_gap", 0.08) * .75)
        self._flipped_at = time.monotonic()
        self._moved(-60)
        self._up.flip()
        self._watch_gas(1.1)
        if steep:
            self._camera_down()
        self._sure = 0
        return "backflip"

    def _boost(self, why, up=None):
        """Double Space: shoots us the way the camera looks. Level or a little up = far over the map."""
        self.log.info("%s", why)
        self._stop_moving()
        self._walk()
        self._look_at_pitch(-math.radians(self.c.get("boost_degrees", 16) if up is None else up))
        self.safety.sleep(0.06)
        self.inp.tap(self.k["boost"], hold=0.05)
        self.safety.sleep(self.c.get("double_tap_gap", 0.08))
        self.inp.tap(self.k["boost"], hold=0.05)
        self._boosted_at = self._launched_at = time.monotonic()
        self._moved(500 * math.cos(self._pitch))
        self._watch_gas(2.0)
        self._sure = self._low = 0
        return "boost"

    # -- held by a titan -------------------------------------------------------
    def _watch_gas(self, grey_for):
        """A boost or flip was just pressed. If it went off, the gas bar turns grey and stays so for grey_for s."""
        self._try = (time.monotonic(), grey_for) if self._gas_ok else None

    def _grabbed(self, frame):
        """While a titan holds us, boosts and flips do nothing and the gas bar stays purple (seen in the runs of
        20:53 and 21:44). Two in a row without effect = held. The game then shows W, A, S or D and that key has to
        be pressed (the player). How the letter looks is not known yet, so press all four in turn, try a flip now and
        then to see if we are free, and keep pictures of it."""
        now, g = time.monotonic(), self._grab
        if not self._gas_ok:  # a boost or flip went off
            if g is not None:
                self.log.info("free again after %.1f s", now - g["since"])
                self._sure = self._low = self._hops = 0
            self._try, self._grab, self._no_effect = None, None, 0
            return None
        b = self._beat
        if g is None and b is not None and b["key"] in self.k.get("float_seconds", {}) \
                and now - b["at"] < self.c.get("flip_after", {}).get(b["key"], 0):
            self._try = None  # skill 5 swallows boosts and flips, that is no titan (it looked like one three times, 01:21-01:26)
            return None
        if g is None:
            if self._try is None or now - self._try[0] < self.c.get("no_effect_seconds", 0.5):
                return None
            late = now - self._try[0] > self._try[1]  # looked too late, it may have been grey in between
            self._try = None
            if late:
                return None
            self._no_effect += 1
            if self._no_effect < 2:
                if self._gather and self._gather.get("stage") == "route":
                    return self._boost("the boost did not go off: again")
                if self._rising is not None:
                    return self._boost_up("the boost did not go off: again", self._rising[1])
                return self._hop("the last one did not go off: again")
            self.log.info("a titan holds us: boosts and flips do nothing -> pressing W A S D")
            self._stop_moving()
            self._lock, self._open_shots = None, []
            g = self._grab = {"since": now, "keys": 0, "pics": 0, "pic_at": -99.0, "flip_at": now}
        if now - g["since"] > self.c.get("grab_give_up_seconds", 10):
            self.log.info("still not free after %.0f s: going on as usual", now - g["since"])
            self._try, self._grab, self._no_effect = None, None, 0
            return None
        if now - g["pic_at"] > .4 and g["pics"] < 15:
            g["pics"], g["pic_at"] = g["pics"] + 1, now
            log.save_frame(frame, "grab%02d" % g["pics"], ext="jpg", keep=10)
        if now - g["flip_at"] > 1:
            g["flip_at"] = now
            self._look_at_pitch(UP_LIMIT)
            for _ in range(2):
                self.inp.tap(self.k["back_swerve"], hold=0.04)
                self.safety.sleep(self.c.get("double_tap_gap", 0.08) * .75)
            self._flipped_at = time.monotonic()
            return "grabbed"
        keys = self.k.get("escape_keys", ["w", "a", "s", "d"])
        self.inp.tap(keys[g["keys"] % len(keys)], hold=0.04)
        g["keys"] += 1
        self.safety.sleep(0.02)
        return "grabbed"

    def _turn_to(self, yaw):
        yaw -= self._yaw
        self._turn(math.atan2(math.sin(yaw), math.cos(yaw)), 0)

    def _aim(self, frame, x, y):
        """Turn so that the point (window fractions) comes to the middle of the screen."""
        H, W = frame.shape[:2]
        f = focal(H)
        self._ratio = W / H
        yaw, pitch = self._direction(x, y)
        yaw, pitch = yaw - self._yaw, pitch - self._pitch
        tol = self.c.get("aim_tolerance_degrees", 0.6)
        if max(abs(yaw), abs(pitch)) >= math.radians(tol):
            gain = self.c["aim_gain"]
            self._turn(gain * yaw, gain * pitch, f)

    def _steer(self, frame, t):
        """Turn toward a titan that is still far away. With walls and roofs around: look a little above it, so
        that the hooks carry us over them. In the open there is nothing up there to hook into, so look at the
        ground on the way to it, hook_distance away (the number tells)."""
        if self.c.get("map_has_walls", False):
            return self._aim(frame, t.cx, t.cy - self.c.get("fly_high", 0.06))
        yaw, pitch = self._direction(t.cx, t.cy)
        # stay close enough to its direction to keep it on the screen
        self._look_ahead(frame, pitch - math.radians(5), pitch + math.radians(25), self.c["aim_gain"] * (yaw - self._yaw))

    def _look_ahead(self, frame, least, most, turn=0.0):
        """Tilt the camera (between least and most) until the thing under the crosshair is about hook_distance away."""
        want, step = self.c.get("hook_distance", 280), math.radians(5)
        if self._dist is not None and self._dist < .7 * want:
            tilt = -step
        elif self._dist is None or self._dist > 1.3 * want:
            tilt = step
        else:
            tilt = 0
        tilt = max(least, min(most, self._pitch + tilt)) - self._pitch
        if max(abs(turn), abs(tilt)) > math.radians(self.c.get("aim_tolerance_degrees", 0.6)):
            self._turn(turn, tilt, focal(frame.shape[0]))

    def _turn(self, yaw, pitch, f=None):
        """Turn the camera by angles (radians; + = right / down)."""
        f = f or self._f
        self._f = f
        kx = self.c["mouse_units_per_pixel"]
        ky = self.c.get("mouse_units_per_pixel_y") or kx * UP_DOWN
        self.inp.move_relative(yaw * f * kx, pitch * f * ky, max_units=3000, pause=0.002)
        self._yaw += yaw
        self._pitch = max(-UP_LIMIT, min(UP_LIMIT, self._pitch + pitch))

    def _camera_down(self):
        """Turn further down than the camera can go: now we know again where it looks."""
        self._turn(0, 2 * UP_LIMIT)
        self._pitch = UP_LIMIT

    def _look_at_pitch(self, pitch):
        self._turn(0, pitch - self._pitch)

    # -- moving ----------------------------------------------------------------
    def _walk(self):
        if self.k["forward"] not in self.inp.held:
            self.inp.down(self.k["forward"])

    def _stop_moving(self):
        """Let go of everything the flying holds down."""
        for key in (self.k["left_hook"], self.k["right_hook"], self.k["boost"], self.k["forward"]):
            if key in self.inp.held:
                self.inp.up(key)
        self._leg_since = self._trip_since = self._pull_since = None
        self._up.pulled = False

    def _fly(self, size=0.0, gas=True):
        """Hook + boost + forward, held over many ticks while the aim keeps correcting. Every
        fly_leg_seconds the other hook takes over. No closer after fly_stuck_seconds -> launch over it."""
        now = time.monotonic()
        if self._trip_since is not None and now - self._trip_since > self.c.get("fly_stuck_seconds", 5):
            if self._high():
                self._trip_since = now  # already high: no need for more height
            else:
                self.log.info("not getting closer -> up and over")
                return self._launch()
        if self._trip_since is None or size > self._trip_size * 1.2:
            self._trip_since, self._trip_size = now, size
        self._walk()
        if not self.c.get("hooks", True):  # open map: only the boost, there is nothing to hook into
            if gas and self._gas_ok and now - self._boosted_at > 2:
                for _ in range(2):
                    self.inp.tap(self.k["boost"], hold=0.05)
                    self.safety.sleep(self.c.get("double_tap_gap", 0.08) * .75)
                self._boosted_at = time.monotonic()
            return "fly"
        self._hook(gas)
        return "fly"

    def _hook(self, gas):
        """Fire a hook where the crosshair is and hold it. Every fly_leg_seconds the other hook takes over."""
        now = time.monotonic()
        if self._leg_since is None or now - self._leg_since > self.c.get("fly_leg_seconds", 0.9):
            self.inp.up(self._leg_hook)
            left, right = self.k["left_hook"], self.k["right_hook"]
            self._leg_hook = right if self._leg_hook == left else left
            self.inp.up(self.k["boost"])
            self.inp.down(self._leg_hook)
            if gas:
                self.inp.down(self.k["boost"])
            self._leg_since = now

    def _let_go_hooks(self):
        self._up.pulled, self._pull_since = False, None
        for key in (self.k["left_hook"], self.k["right_hook"], self.k["boost"]):
            if key in self.inp.held:
                self.inp.up(key)
        self._leg_since = None

    def _launch(self, back=False):
        """Look up (launch_degrees), double-tap Space to shoot into the sky, then look down over the map
        (or at the titan we are on). back=True: first a step back, away from the wall in front."""
        self._launch_next = False
        self._stop_moving()
        self._sure = 0
        self.log.info("launching into the sky")
        if back:
            self.inp.hold(self.k["back_swerve"], self.c.get("step_back_seconds", 0.25))
        up = self.c.get("launch_degrees", 80)
        if up < 80:  # open map: up and forward
            self._walk()
            self._look_at_pitch(-math.radians(up))
        else:
            self._turn(0, -2 * UP_LIMIT)  # further than the camera can go: now it surely looks up
            self._pitch = -UP_LIMIT
        self.safety.sleep(0.08)
        self.inp.tap(self.k["boost"], hold=0.05)
        self.safety.sleep(self.c.get("double_tap_gap", 0.08))
        self.inp.tap(self.k["boost"], hold=0.05)
        self._watch_gas(2.0)
        self.safety.sleep(self.c.get("launch_seconds", 0.9))  # on the way up
        down = math.radians(self.c.get("look_down_degrees", 15))
        self._look_at_pitch(max(down, min(math.radians(75), self._lock["pitch"])) if self._lock else down)
        if self._lock:  # from up here the same titan is further down
            self._lock.update(seen=time.monotonic(), pitch=max(self._lock["pitch"], self._pitch), moved=True)
        self._walk()
        self.safety.sleep(0.1)
        self._above = []
        self._launched_at = time.monotonic()
        return "launch"

    # -- hitting ---------------------------------------------------------------
    def _attack(self, frame, hud):
        """Sure it is a titan, in the open and in range: ONE skill or ONE spear, then everything is checked
        again. W stays held. None = nothing ready."""
        if time.monotonic() - self._skill_at < self.c.get("skill_busy_seconds", 1.2):
            return None  # the last skill is still going on, nothing else works meanwhile
        self._let_go_hooks()
        self._walk()
        # the next one of the combo has to be used from close by (skill 2): only spears until we are down there
        if not self._next_close(frame) and self._press_next(frame, "combat_skills"):
            return "attack"
        if (hud["spears"] or 0) >= 0.06:
            self.inp.tap(self.k["slash"], hold=0.04)
            self._shots["spears"] += 1
            self.safety.sleep(self.c["attack_interval"])
            return "attack"
        return None

    def _clicks(self, n):
        for _ in range(n):
            self.inp.tap(self.k["slash"], hold=0.04)
            self.safety.sleep(self.c["attack_interval"] * random.uniform(0.9, 1.15))

    def _next(self, frame, which):
        """The combo (keys.combat_skills on the gear, keys.titan_skills as titan): the slots in that order, over
        and over. One that is on cooldown is skipped. (position, slot), or None when none of them is ready."""
        combo, p = self.k.get(which) or [], self._pressed
        if p and p["which"] == which and .3 < time.monotonic() - p["time"] < 5 and \
                p["tries"] < (20 if which == "titan_skills" else 5) and \
                p["at"] < len(combo) and combo[p["at"]] == p["key"] and vision.skill_ready(frame, self.cfg, int(p["key"])) and \
                self._enough_spears(frame, which, p["key"]):
            return p["at"], p["key"]  # still ready after we pressed it: it did not go off, so once more
        for i in range(len(combo)):
            at = (self._combo_at[which] + i) % len(combo)
            if vision.skill_ready(frame, self.cfg, int(combo[at])) and self._enough_spears(frame, which, combo[at]):
                return at, combo[at]
        return None

    def _enough_spears(self, frame, which, key):
        """A skill that throws thunder spears does nothing when there are too few left, although its slot looks ready
        (2026-12-23 00:06: skill 5 pressed five times with 1 to 3 left, and it fell without a backflip)."""
        needs = self.k.get("skill_spears", {"3": 3, "5": 4}).get(key, 0) if which == "combat_skills" else 0
        return not needs or vision.spears_left(frame, self.cfg) >= needs

    def _next_close(self, frame):
        """The next slot of the gear combo if it is one that only works from close by (keys.close_skills)."""
        n = self._next(frame, "combat_skills")
        return n[1] if n and n[1] in self.k.get("close_skills", []) else None

    def _press_next(self, frame, which):
        """Press the next slot of the combo. False = nothing ready."""
        n = self._next(frame, which)
        if n is None:
            return False
        at, key = n
        p, now = self._pressed, time.monotonic()
        again = p and (p["which"], p["at"]) == (which, at) and now - p["time"] < 5
        self.inp.tap(key)
        self._shots["skills"] += 1
        self._skill_at = time.monotonic()
        self._pressed = dict(which=which, at=at, key=key, time=self._skill_at, tries=p["tries"] + 1 if again else 1)
        self._combo_at[which] = at + 1
        self.safety.sleep(self.c.get("skill_gap_seconds", 0.06))
        return True

    # -- nothing to see --------------------------------------------------------
    def _no_target(self, frame):
        """No titan on screen: never shoot. Look around once, then steeper down if we are high up (they are below
        us then), else launch for a better view."""
        self.no_target_turns += 1
        around = self.c["search_turns_before_moving"]
        if self.form == "gear":
            if self._on_ground() and self.no_target_turns > 1 and time.monotonic() - self._launched_at > 3:
                self.log.info("on the ground and no titan in sight")
                self.no_target_turns = 0
                return self._launch()  # never stand around down here
            if around < self.no_target_turns <= 2 * around:
                high = self._dist is not None and self._dist * math.sin(max(0, self._pitch)) > 200  # N/A = very high
                if self.no_target_turns == around + 1 or high:
                    self._stop_moving()
                    self._look_around(frame, 45)
                    return "search"
        self._stop_moving()
        if self.no_target_turns > around:
            self.no_target_turns = 0
            if self.form == "titan":
                self._walk()
                self.safety.sleep(1.0)
                return "move"
            # nobody here: up, and off to another part of the map (each time another way and a bit further)
            self._explored += 1
            self.log.info("no titan in sight -> flying on to look elsewhere")
            self._launch()
            self._turn(math.radians(110), math.radians(20) - self._pitch)
            self._explore = time.monotonic() + min(8, 2 + 1.5 * self._explored)
            return "launch"
        self._look_around(frame)
        return "search"

    def _look_around(self, frame, down=None):
        """A bit less than one screen to the right, looking slightly down."""
        self._f = focal(frame.shape[0])
        down = math.radians(down or (self.c.get("look_down_degrees", 15) if self.form == "gear" else 45))
        self._turn(math.radians(self.c.get("search_turn_degrees", 60)), down - self._pitch)
        self.safety.sleep(self.c.get("search_pause_seconds", 0.12))

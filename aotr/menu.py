"""From the end panel back to the menu and into the same mission again (the player: after 10 RETRYs):
LEAVE -> lobby -> PLAY -> MISSIONS -> map -> OBJECTIVES: game mode -> difficulty -> REWARDS on -> CREATE -> MODIFIERS
(only when some were chosen in the window, modifiers.py) -> START.
Nothing is clicked blindly: every step first looks which page is open (gold buttons by colour, their places never change;
the rest by reading a few narrow spots) and after CREATE map and difficulty are read once more before START.
The same way back when the connection was lost (offline.py): Reconnect -> SELECT under SLOT A (slots.py) -> PLAY -> NO to
the tutorial -> LOBBY -> ..."""
import time

import numpy as np

from . import log, modifiers, slots, vision
from .inputs import RobloxNotInFront

ROW = .8056                    # the gold buttons at the bottom of every panel
PAGES = {                      # which buttons are there (centres) -> which page it is
    "difficulty": (.3137, .4113, .509),   # BACK, OBJECTIVES, CREATE
    "room": (.4014, .5, .599),            # LEAVE, MODIFIERS, START
    "mode": (.4113,),                     # BACK under the game modes
    "modifiers": (.5,),                   # BACK under the modifiers
}
LEAVE_END = (.3925, .7833)     # on the panel after the mission
OBJECTIVES, CREATE = (.4113, ROW), (.509, ROW)
LEAVE_ROOM, START, MODE_BACK, MODIFIERS = (.4014, ROW), (.599, ROW), (.4113, ROW), (.5, ROW)
PLAY, MISSIONS, GEAR_UP = (.873, .853), (.22, .58), (.045, .077)
TITLE_PLAY, LOBBY_CARD = (.5, .565), (.408, .5)
REWARDS, REWARDS_ON = (.4113, .566), [.385, .553, .055, .026]  # the switch under REWARDS (luck rates): gold = on
ARROWS = {-1: (.2595, .4475), 1: (.5635, .4475)}
MAPS = {"SHIGANSHINA": (.69, .385), "TROST": (.69, .51), "OUTSKIRTS": (.69, .645), "FOREST": (.69, .77)}
CARDS = (.298, .417, .5315)    # the three game modes
NOWHERE = (.5, .215)           # the cursor waits here: a button goes dark while it is on it
DIFFICULTIES = ("EASY", "NORMAL", "HARD", "SEVERE", "ABERRANT", "FREEDOM")


def _runs(row, shortest):
    """(start, end) of the stretches of True in a row."""
    edge = np.flatnonzero(np.diff(np.concatenate([[0], row.astype(np.int8), [0]])))
    return [(a, b) for a, b in zip(edge[::2], edge[1::2]) if b - a >= shortest]


def gold_buttons(frame, y, width):
    """Centres of the gold buttons of that width in the row y (looked at above the letters)."""
    W = frame.shape[1]
    line = vision._gold(frame, [0, y - .0106, 1, .0022])
    row = (line > 0).mean(axis=0) > .5
    return [(a + b) / 2 / W for a, b in _runs(row, 20) if abs((b - a) / W - width) < .008]


def _same(found, places):
    return [p for p in places if any(abs(p - f) < .006 for f in found)]


def page(frame):
    """Which panel is open, by its gold buttons (1 ms), or None. One button may be dark (cursor on it, fading in)."""
    found = gold_buttons(frame, ROW, .0883)
    for name, places in PAGES.items():
        here = _same(found, places)
        if len(here) == len(found) and len(here) >= max(1, len(places) - 1):
            return name
    return None


def dialog(frame):
    """Height of the NO / YES buttons of a question in the middle, or None."""
    for y in np.arange(.5, .72, .005):
        if len(_same(gold_buttons(frame, y, .0742), (.4527, .5473))) == 2:
            return float(y) + .006
    return None


def _like(a, b):
    """The same word, give or take what the reading gets wrong?"""
    import difflib
    return a in b or difflib.SequenceMatcher(None, a, b).ratio() >= .72


class Menu:
    def __init__(self, cfg, inp, safety, reader, offline=None):
        self.cfg, self.inp, self.safety, self.reader, self.offline = cfg, inp, safety, reader, offline
        self.log = log.get()
        self.layout = getattr(getattr(inp, "capture", None), "layout", None)
        self.lost = None           # since when the connection is gone, until a page of the game is there again
        self.modifiers = modifiers.Modifiers(self)
        self.begin()

    def begin(self, out=False, joining=False):
        """out = we are out of the mission already (the connection was lost). joining = the game is just being opened."""
        self.started = False       # START was pressed: only the loading of the mission is left
        self.made = None           # what was chosen in the window when START was pressed
        self.in_menu = out         # LEAVE worked, we are out of the mission
        self.rejoins = 0           # how often Reconnect was pressed in a row
        self.rejoining = joining   # Reconnect was pressed and we are not in the lobby yet: it asks for the slot
        self.slot = None           # where the SELECT button of our slot is
        self.mode_set = None       # the map for which the game mode is chosen
        self.modifiers.begin()
        self.seen, self.unread, self.blind = None, 0, 0
        self.clicks = {}           # what was clicked how often since the last new page
        self.at = -99.0
        self.began = self.last_new = time.monotonic()
        if joining:
            self.lost = self.began

    # -- looking -----------------------------------------------------------------
    def _read(self, frame, region):
        return [w for w, _, _ in self.reader.words(frame, region)]

    def _has(self, frame, region, words, need):
        seen = set()
        for part in self.reader.word_passes(frame, region):
            seen.update(w for w, _, _ in part)
            if sum(any(_like(k, w) for w in seen) for k in words) >= need:
                return True
        return False

    def look(self, frame):
        """Name of the page, or None. The cheap checks first."""
        if self.offline and self.offline.check(frame):
            return "offline"
        if vision.end_screen(frame):
            return "end"
        if dialog(frame):
            return "dialog"
        if self._slot(frame):
            return "slots"
        name = page(frame)
        if name:
            return name
        if vision.hud_visible(frame) and (self.started or vision.mission_loaded(frame, self.cfg)):
            return "mission"
        if float(frame[::16, ::16].mean()) < 4:
            return "black"
        if self._has(frame, [.4, .88, .2, .07], ["LOADING"], 1):
            return "loading"
        if self.started:
            return None
        if self._has(frame, [.14, .32, .73, .065], ["MISSIONS", "RAIDS", "WAVES", "JOIN"], 2):
            return "cards"
        play = vision.crop(frame, [.81, .82, .125, .07]).max(axis=2)
        if float(np.percentile(play, 98)) > 190 and self._has(frame, [.79, .80, .165, .11], ["PLAY"], 1):
            return "lobby"
        if self._has(frame, [.33, .365, .34, .07], ["LOBBY", "TRADE"], 2):
            return "server"
        if self.rejoining and self._slot(frame, read_all=True):
            return "slots"
        if self._has(frame, [.4, .54, .2, .42], ["CUSTOMIZATION", "ZONE", "CODES", "FRIENDS", "SETTINGS"], 2):
            return "title"
        if self._has(frame, [.07, .055, .65, .045], ["QUESTS", "EQUIPMENT", "INVENTORY", "MARKET", "RANKINGS", "REGIMENT"], 2):
            return "tab"
        if self._has(frame, [.2, .1, .6, .8], ["RESUME", "RESPAWN", "PEOPLE", "GALLERY"], 2):
            return "roblox"
        return None

    def _slot(self, frame, read_all=False):
        self.slot = slots.find(self.reader, frame, self.cfg["mission"].get("rejoin_slot", "A"), read_all)
        return self.slot is not None

    def _title(self, frame, region, names):
        """Which of the names stands there, or None."""
        words = self._read(frame, region)
        for name in names:
            if any(_like(name, w) for w in words):
                return name
        return None

    def _map(self, frame, region):
        want = self.cfg["mission"]["map"]
        return self._title(frame, region, [want] + [m for m in MAPS if m != want])

    # -- clicking ----------------------------------------------------------------
    def _click(self, what, point, wait=1.2, sure=False):
        """One click, then the cursor goes away from the buttons and the page gets time to change."""
        n = self.clicks[what] = self.clicks.get(what, 0) + 1
        if n == 3 and self.layout and self.layout.words(self.reader):   # nothing happens: maybe the button is elsewhere
            self.inp.capture.grab()
        self.log.info("menu: %s%s", what, "" if n == 1 else " again (%d)" % n)
        if self.inp.click_at(*point, sure=sure) is False:
            self.log.info("shift lock holds the cursor in the middle -> switching it off for the click")
            self.inp.tap(self.cfg["keys"]["lock"])
            self.safety.sleep(.3)
            self.inp.click_at(*point)
        self.safety.sleep(.25)
        self.inp.point_at(*NOWHERE)
        self.at = time.monotonic()
        self.safety.sleep(wait)

    # -- one step ----------------------------------------------------------------
    def step(self, frame):
        """Look and do the next thing. "done" = the mission is there, "stuck" = no way forward, None = going on.
        Any other text = stop, and why."""
        try:
            return self._step(frame)
        except RobloxNotInFront:  # paused: that time does not count
            self.clicks, self.at = {}, -99.0
            self.began = self.last_new = time.monotonic()
            raise

    def _step(self, frame):
        now, name = time.monotonic(), self.look(frame)
        self.safety.progress()
        if name != self.seen:
            self.log.info("menu: page %s", name or "unknown")
            log.save_frame(frame, "menu_%s" % (name or "unknown"), ext="jpg", keep=4)
            if name:
                self.last_new = now
                self.clicks, self.unread = {}, 0
            self.seen = name
        if name and name not in ("end", "dialog", "mission", "black", "loading"):
            self.in_menu = True
        self.blind = 0 if name else self.blind + 1
        if self.layout and name:
            self.layout.keep(name)
        elif self.layout and self.blind in (2, 6, 14, 30, 60, 100):   # not 16:9: maybe this page is somewhere else
            self.layout.words(self.reader)
        m = self.cfg["mission"]
        if self.lost:
            if name in (None, "offline", "black", "loading"):  # Roblox takes its time to come back
                self.began = now
            else:
                self.log.info("menu: back in the game after %.0f s", now - self.lost)
                self.lost, self.rejoins = None, 0
        patience = m.get("rejoin_page_seconds", 240) if self.lost else m.get("menu_page_seconds", 90)
        if now - self.last_new > patience and name != "offline" or now - self.began > m.get("menu_seconds", 300) \
                or max(self.clicks.values(), default=0) > 8:
            return "stuck"
        if name == "mission":
            if self.started or now - self.last_new > 8:
                return "done"
            self.safety.sleep(.3)
            return None
        handler = getattr(self, "on_" + name, None) if name else None
        if handler is None:
            self.safety.sleep(.4)
            return None
        return handler(frame)

    def on_offline(self, frame):
        """Roblox's box "Disconnected": Reconnect. As long as the internet is gone it comes back, so wait longer each
        time. Returns why it gives up, or None."""
        now, box = time.monotonic(), self.offline.last
        if self.lost is None:
            self.lost, self.at = now, -99.0
        self.rejoining = True
        if box["button"]:
            self.last_new = now
        self.started, self.in_menu, self.mode_set, self.clicks = False, True, None, {}
        if box["stay_out"]:
            return "kicked or logged in somewhere else, so it does not rejoin by itself. Roblox says: %s" % box["text"]
        if now - self.lost > 60 * self.cfg["mission"].get("rejoin_minutes", 30):
            return "no connection for %.0f minutes" % ((now - self.lost) / 60)
        if box["button"] is None:
            if now - self.last_new > 60:
                return "no Reconnect button in the box: %s" % box["text"]
            self.safety.sleep(.5)
        elif now - self.at >= (2, 10, 20, 40, 60)[min(self.rejoins, 4)]:
            self.rejoins += 1
            self.log.info("menu: %s (try %d)", box["text"], self.rejoins)
            self._click("Reconnect", box["button"], 2, sure=True)
        else:
            self.safety.sleep(.5)
        return None

    def on_end(self, frame):
        if time.monotonic() - self.at > 6:  # the way to the lobby takes a few seconds
            self._click("LEAVE", LEAVE_END, .5, sure=True)
        else:
            self.safety.sleep(.3)

    def on_dialog(self, frame):
        """YES only to leave the mission, NO to everything else (tutorial, trade server, ...)."""
        y = dialog(frame)
        words = self._read(frame, [.36, .38, .28, y - .02 - .38])
        self.log.info("menu: question: %s", " ".join(words))
        yes = not self.in_menu and any(_like(k, w) for k in ("LEAVE", "LOBBY", "MENU") for w in words if len(w) > 3)
        self._click("YES" if yes else "NO", (.5473 if yes else .4527, y))

    def on_slots(self, frame):
        what = "SLOT " + self.cfg["mission"].get("rejoin_slot", "A")
        x, y = self.slot
        if self.clicks.get("SELECT under " + what, 0) == 2 and what not in self.clicks:     # nothing happens: maybe the card first
            self._click(what, (x, y - .13), .8)
        self._click("SELECT under " + what, (x, y), 2)

    def on_title(self, frame):
        self._click("PLAY on the title screen", TITLE_PLAY)

    def on_server(self, frame):
        self._click("LOBBY", LOBBY_CARD, 4)

    def on_lobby(self, frame):
        self.mode_set, self.rejoining = None, False
        self._click("PLAY", PLAY)

    def on_tab(self, frame):
        self._click("GEAR UP", GEAR_UP)

    def on_roblox(self, frame):
        self.inp.tap("esc")
        self.safety.sleep(1)

    def on_cards(self, frame):
        self._click("MISSIONS", MISSIONS)

    def on_modifiers(self, frame):
        if self.modifiers.step(frame):
            self._click("BACK", MODIFIERS)

    def _unread(self, what):
        """Something could not be read: look again a few times. True = still not, give up on it."""
        self.unread += 1
        if self.unread <= 4:
            self.safety.sleep(.4)
            return False
        self.log.info("menu: can't read the %s", what)
        self.unread = 0
        return True

    def on_difficulty(self, frame):
        m = self.cfg["mission"]
        shown = self._map(frame, [.235, .283, .35, .055])
        if shown != m["map"]:
            if shown or self._unread("map"):
                self.mode_set = None
                self._click("map " + m["map"], self._map_point(frame))
            return
        if self.mode_set != m["map"]:
            return self._click("OBJECTIVES", OBJECTIVES)
        want = m.get("difficulty", "")
        if want in DIFFICULTIES:
            shown = self._title(frame, [.275, .425, .275, .047], DIFFICULTIES)
            if shown is None:
                if self._unread("difficulty"):
                    self._click("difficulty: one down", ARROWS[-1], .6)
                return
            if shown != want:
                way = 1 if DIFFICULTIES.index(shown) < DIFFICULTIES.index(want) else -1
                return self._click("difficulty is %s, %s" % (shown, "up" if way > 0 else "down"), ARROWS[way], .6)
        if m.get("menu_rewards", True) and vision._gold(frame, REWARDS_ON).astype(bool).mean() < .5 \
                and self.clicks.get("REWARDS", 0) < 2:
            return self._click("REWARDS", REWARDS, .8)
        self.modifiers.begin()      # a new room
        self._click("CREATE (%s, %s, %s)" % (m["map"], m["mode"], want or "difficulty as it is"), CREATE, 1.5)

    def _map_point(self, frame):
        """Where to click for the map: the one with its name over it, else its usual place in the list."""
        want = self.cfg["mission"]["map"]
        for x, y in MAPS.values():
            if self._title(frame, [x - .065, y - .068, .13, .036], [want]):
                return x, y
        return MAPS.get(want, MAPS["SHIGANSHINA"])

    def on_mode(self, frame):
        """The game modes of this map: the chosen one is bright, the others are grey."""
        m = self.cfg["mission"]
        spots = [[x - .056, .4, .112, .04] for x in CARDS]
        names = [self._title(frame, s, [m["mode"]]) for s in spots]
        light = [float(np.percentile(vision.crop(frame, s).max(axis=2), 99)) for s in spots]
        if m["mode"] in names:
            at = names.index(m["mode"])
        elif not self._unread("game modes"):
            return
        else:
            at = {"SKIRMISH": 0, "RANDOM": 2}.get(m["mode"], 1)
        if light[at] > 215 and light[at] >= max(light) - 5 and sorted(light)[1] < light[at] - 25:
            self.mode_set = m["map"]
            return self._click("%s is chosen, BACK" % m["mode"], MODE_BACK)
        self._click("game mode " + m["mode"], (CARDS[at], .6))

    def on_room(self, frame):
        m = self.cfg["mission"]
        if self.started:  # pressed already, it fades out
            if time.monotonic() - self.at > 6:
                self._click("START", START, .5)
            else:
                self.safety.sleep(.3)
            return
        shown = self._map(frame, [.3, .275, .4, .055])
        level = self._title(frame, [.4, .345, .2, .045], DIFFICULTIES)
        if None in (shown, level) and not self._unread("room"):
            return
        want = m.get("difficulty", "")
        if shown not in (None, m["map"]) or want in DIFFICULTIES and level not in (None, want):
            self.log.warning("menu: this is %s %s, not what we want -> out again", shown, level)
            self.mode_set = None
            return self._click("LEAVE this room", LEAVE_ROOM)
        if modifiers.wanted(self.cfg) is not None and not self.modifiers.done:
            if self.modifiers.opened and time.monotonic() - self.at < 4:   # it needs a moment to open
                return self.safety.sleep(.2)
            if self.modifiers.opened < 4:
                self.modifiers.opened += 1
                return self._click("MODIFIERS", MODIFIERS)
            self.log.warning("menu: the list of modifiers does not open -> going on without")
            self.modifiers.done = True
        self.made = modifiers.chosen(self.cfg)
        self._click("START (%s, %s)" % (shown or "?", level or "?"), START, .5)
        self.started = True

"""After joining the game again it asks which save slot to play: three cards next to each other, SLOT A, SLOT B and SLOT C,
each with its own gold SELECT button at the bottom. (Built after a photo of 2026-12-22, the player: slot A, SELECT, then PLAY
as usual.) The buttons are found by their colour, and a card counts only when SLOT stands at its top. Should the colour not
fit one day, the words alone are enough, that just takes a second."""
import difflib
import re

import cv2
import numpy as np

from .config import region_px
from .vision import _gold

WHERE = [.15, .25, .7, .55]         # the cards are in the middle
LABEL = .27                         # SLOT A stands this much higher than the button, share of the window height
WIDE = 1500                         # the picture is made this wide for reading


def _like(word, w):
    return w == word or abs(len(w) - len(word)) <= 1 and len(w) > 3 and difflib.SequenceMatcher(None, word, w).ratio() >= .8


def buttons(frame):
    """[(x, y)] of two or more gold buttons of the same size in one row, from left to right, or []."""
    x0, y0, x1, y1 = region_px(frame.shape, WHERE)
    H, W = frame.shape[:2]
    gold = cv2.morphologyEx(_gold(frame, WHERE), cv2.MORPH_CLOSE, np.ones((15, 25), np.uint8))   # the letters are dark
    found = []
    for x, y, w, h, area in cv2.connectedComponentsWithStats(gold)[2][1:]:
        if .055 < w / W < .125 and .02 < h / H < .06 and area > .75 * w * h:
            found.append(((x0 + x + w / 2) / W, (y0 + y + h / 2) / H, w / W))
    best = []
    for f in sorted(found, key=lambda f: f[1]):
        row = sorted(g for g in found if abs(g[1] - f[1]) < .01 and abs(g[2] - f[2]) < .012)
        best = row if len(row) >= len(best) else best      # the lowest row: thick headings can look like buttons too
    gaps = [b[0] - a[0] for a, b in zip(best, best[1:])]
    return [(x, y) for x, y, _ in best] if gaps and min(gaps) > .11 and max(gaps) - min(gaps) < .02 else []


def words(reader, frame, region=WHERE):
    """[(WORD, x, y, width, height)] in window fractions, single letters too."""
    x0, y0, x1, y1 = region_px(frame.shape, region)
    light = frame[y0:y1, x0:x1].max(axis=2)
    scale = min(3.0, WIDE / light.shape[1])
    light = cv2.resize(light, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    out = []
    # light letters on the dark card, dark letters on the buttons; each compared with what is right around it
    for dark, mode in ((False, 11), (False, 12), (True, 11)):
        hat = cv2.morphologyEx(light, cv2.MORPH_BLACKHAT if dark else cv2.MORPH_TOPHAT, np.ones((41, 41), np.uint8))
        _, ink = cv2.threshold(hat, 60, 255, cv2.THRESH_BINARY)
        for shape in ((1, 90), (70, 1)):    # frames and lines confuse the reading: away with all that is far longer than a letter
            line = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones(shape, np.uint8))
            ink = cv2.subtract(ink, cv2.dilate(line, np.ones((3, 3), np.uint8)))
        d = reader.t.image_to_data(255 - ink, config="--psm %d" % mode, output_type=reader.t.Output.DICT)
        for i, text in enumerate(d["text"]):
            text = re.sub(r"[^A-Z0-9]", "", text.upper())
            if text and float(d["conf"][i]) >= 20:
                x, y, w, h = (d[key][i] / scale for key in ("left", "top", "width", "height"))
                out.append((text, (x0 + x + w / 2) / frame.shape[1], (y0 + y + h / 2) / frame.shape[0],
                            w / frame.shape[1], h / frame.shape[0]))
    return out


def _behind(word, others):
    """The word right behind this one in the same line, or ""."""
    _, x, y, w, h = word
    near = [(o[1] - x, o[0]) for o in others if o is not word and abs(o[2] - y) < .6 * h
            and -.4 * min(w, o[3]) < o[1] - x - (w + o[3]) / 2 < max(.016, 1.2 * h)]     # not the same word read twice
    return min(near)[1] if near else ""


def labels(found):
    """({letter: (x, y)}, [(x, y)] of the ones whose letter was not read): where SLOT A, SLOT B, ... stand."""
    named, plain = {}, []
    for word in found:
        text, x, y, w, _ = word
        letter = text[4] if len(text) == 5 and _like("SLOT", text[:4]) else _behind(word, found) if _like("SLOT", text) else None
        if letter is not None and len(letter) == 1 and letter in "ABC":
            named.setdefault(letter, (x, y))
        elif letter is not None:
            plain.append((x, y))
    return named, plain


def find(reader, frame, want="A", read_all=False):
    """Where the SELECT button of that slot is, or None when this is not the page with the slots. read_all = we are just
    joining the game, so the slots are expected: then three such buttons are enough, or the words alone."""
    row = buttons(frame)
    if row:
        x, y = row[0][0], row[0][1] - LABEL
        named, plain = labels(words(reader, frame, [x - .07, y - .06, row[-1][0] - x + .14, .12]))
        if not named and not plain and not (read_all and len(row) == 3):
            return None
        if want in named:
            return min(row, key=lambda b: abs(b[0] - named[want][0]))
        at = "ABC".find(want)   # its letter was not read: they stand in the order of the alphabet
        return row[at] if len(row) == 3 and at >= 0 else None
    if not read_all:
        return None
    found = words(reader, frame)
    named, plain = labels(found)
    select = [(x, y) for text, x, y, _, _ in found if _like("SELECT", text) and text != "SELECTED"]
    cards = sorted([*named.values(), *plain])
    if want not in named and len(cards) == 3 and cards[1][0] - cards[0][0] > .1 < cards[2][0] - cards[1][0]:
        named[want] = cards["ABC".index(want)]
    if want not in named or len(cards) < 2 or not select:
        return None
    x = named[want][0]
    under = [s for s in select if abs(s[0] - x) < .04]
    return under[0] if under else (x, select[0][1])     # its own SELECT was not read: they are all at the same height

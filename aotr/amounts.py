"""The amount in the corner of a reward. On some PCs the game draws small text from a coarse picture: its characters are
blurred or touch, and single digits can't be cut out any more. But font, size and place are always the same, so whole
numbers are drawn from saved characters and compared with the box.

amounts.npz: shapes = the characters 0 to 9 and the comma, first as they look when they are sharp, then as they look on a
PC that draws them blurred; widths = how far each one moves the next, end = where the last one ends. Everything is
measured in a box that is made 400 pixels high."""
from pathlib import Path

import cv2
import numpy as np

SIZE = 356, 82          # the strip with the amount, in pixels
PAD = 6                 # this much more than its width is saved of a character, to both sides
BLUR, SHIFT, MOVED = 2., 3, .004        # every character may stand up to SHIFT pixels off; a pixel costs this share
BRIGHT = .5, .65, .8, 1.                # how bright the text is compared with the sharp one
ENDS = -6, -3, 0, 3, 6                  # the whole number can end this much further left or right in its box,
LOWER = 0, 2, -2                        # and stand this much lower or higher: one pixel of the screen is about 4 here
FITS, MARGIN = .75, .045    # how much of the text must be explained, and how much better than by any other number
SURE = .93                  # sharp text: no need to compare it with the blurred characters too
CHARS = "0123456789,"
_saved = []


def _characters():
    """The sharp and the blurred characters: for each one its shape and its width, and where the last one ends."""
    if not _saved:
        with np.load(Path(__file__).resolve().parent / "reward_icons" / "amounts.npz") as f:
            shapes, widths, end = f["shapes"].astype(np.float32) / 255, f["widths"], float(f["end"])
        for first in range(0, len(shapes), len(CHARS)):
            known = {"end": end}
            for ch, shape, wide in zip(CHARS, shapes[first:], widths):
                shape = cv2.GaussianBlur(cv2.copyMakeBorder(shape, 0, 0, 12, 12, cv2.BORDER_CONSTANT), (0, 0), BLUR)
                known[ch] = shape[:, 12 + PAD:12 + PAD + int(round(wide))], float(wide)
            _saved.append(known)
    return _saved


def strip(box):
    """The part of a reward box with the amount, always in the same size."""
    h, w = box.shape[:2]
    line = box[round(.7 * h):round(.905 * h), round(.06 * w):round(.95 * w)].min(axis=2)
    return cv2.resize(line, SIZE, interpolation=cv2.INTER_CUBIC)


def ink(line):
    line = line.astype(np.float32)
    return np.clip(line - np.median(line) - 8, 0, None) / 200


def match(box):
    """(number, how much of the text it explains, how much better than the next number)."""
    seen = cv2.GaussianBlur(ink(strip(box)), (0, 0), BLUR)
    best = None, 0., 0.
    for known in _characters():
        if best[1] < SURE:
            best = max([best] + [_match(np.roll(seen, -lower, axis=0), known) for lower in LOWER], key=lambda m: m[1])
    return best


def _match(seen, known):
    column = (seen * seen).sum(axis=0)
    left = np.r_[0, np.cumsum(column)]      # the text up to here, when nothing is there to explain it
    whole = float(left[-1])
    if whole <= 0:
        return None, 0., 0.
    moved = MOVED * whole / max(1., (column > .02 * column.max()).sum() / 40)   # per pixel and character
    end, found = known["end"], []
    overlap = {ch: cv2.matchTemplate(seen, known[ch][0], cv2.TM_CCORR)[0] for ch in CHARS}
    for bright in BRIGHT:
        cost = {}
        for ch in CHARS:
            shape, n = known[ch][0], len(overlap[ch])
            c = (left[shape.shape[1]:shape.shape[1] + n] - left[:n] + bright ** 2 * float((shape * shape).sum())
                 - 2 * bright * overlap[ch])
            far = np.pad(c, SHIFT, constant_values=1e9)
            cost[ch] = np.min([far[SHIFT + j:SHIFT + j + n] + abs(j) * moved for j in range(-SHIFT, SHIFT + 1)], axis=0)
        # (cost, digits so far, where the next one ends)
        states = [(whole - float(left[min(len(left) - 1, round(end + e))]), "", end + e) for e in ENDS]
        for n in range(9):
            longer = []
            for c, text, x in states:
                if n and n % 3 == 0:        # a comma before every third digit
                    x -= known[","][1]
                    if round(x) < 0:
                        continue
                    c += cost[","][min(round(x), len(cost[","]) - 1)]
                for ch in CHARS[:10]:
                    at = x - known[ch][1]
                    if round(at) >= 0:
                        longer.append((c + cost[ch][min(round(at), len(cost[ch]) - 1)], ch + text, at))
            longer.sort(key=lambda s: s[0] + left[round(s[2])])
            states = longer[:40]
            found += [(c + left[round(x)], text) for c, text, x in states if text[0] != "0"]
    if not found:
        return None, 0., 0.
    found.sort()
    best, text = found[0]
    other = next((c for c, t in found if t != text), whole)
    return int(text), float(1 - best / whole), float((other - best) / whole * (len(text) + (len(text) - 1) // 3))


def read(box):
    """The amount, or None when it is not certain."""
    number, fits, margin = match(box)
    return number if number is not None and fits > FITS and margin > MARGIN else None

"""The amount in the corner of a reward when its characters are blurred or touch: on some PCs the game draws small text
from a coarse picture, and then single digits can't be cut out any more (rewards._by_digits). But font, size and place are
always the same, so whole numbers are drawn from saved characters and compared with the box.

amounts.npz: shapes = the characters 0 to 9 and the comma as they look when they are sharp, widths = how far each one
moves the next, end = where the last one ends. Everything is measured in a box that is made 400 pixels high."""
from pathlib import Path

import cv2
import numpy as np

SIZE = 356, 82          # the strip with the amount, in pixels
PAD = 6                 # this much more than its width is saved of a character, to both sides
BLUR, SHIFT, MOVED = 2., 3, .004        # every character may stand up to SHIFT pixels off; a pixel costs this share
BRIGHT = .5, .65, .8, 1.                # how bright the text is compared with the sharp one
FITS, MARGIN = .75, .045    # how much of the text must be explained, and how much better than by any other number
CHARS = "0123456789,"
_saved = {}


def _characters():
    if not _saved:
        with np.load(Path(__file__).resolve().parent / "reward_icons" / "amounts.npz") as f:
            shapes, widths, end = f["shapes"].astype(np.float32) / 255, f["widths"], float(f["end"])
        for i, ch in enumerate(CHARS):
            wide = int(round(widths[i]))
            shape = cv2.GaussianBlur(cv2.copyMakeBorder(shapes[i], 0, 0, 12, 12, cv2.BORDER_CONSTANT), (0, 0), BLUR)
            _saved[ch] = shape[:, 12 + PAD:12 + PAD + wide], float(widths[i])
        _saved["end"] = end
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
    known, seen = _characters(), cv2.GaussianBlur(ink(strip(box)), (0, 0), BLUR)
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
            shape, _ = known[ch]
            wide, n = shape.shape[1], len(overlap[ch])
            c = left[wide:wide + n] - left[:n] - 2 * bright * overlap[ch] + bright ** 2 * float((shape * shape).sum())
            far = np.pad(c, SHIFT, constant_values=1e9)
            cost[ch] = np.min([far[SHIFT + j:SHIFT + j + n] + abs(j) * moved for j in range(-SHIFT, SHIFT + 1)], axis=0)
        states = [(whole - float(left[min(len(left) - 1, round(end))]), "", end)]     # (cost, digits so far, where the next one ends)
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

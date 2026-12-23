"""Measure how far the camera turns per mouse unit: turn a little, see how far the picture slides, turn back.
The picture is first unrolled onto a cylinder, where turning the camera is a plain slide everywhere."""
import math

import cv2
import numpy as np

FOV = 70                             # Roblox: vertical field of view in degrees
UP_DOWN = 0.953                      # mouse units for up/down compared to left/right, the same in every measurement so far
BAND = (0.12, 0.42)                  # above our own character, below Roblox's top bar


def focal(height):
    """Pixels per radian in the middle of the screen."""
    return height / 2 / math.tan(math.radians(FOV / 2))


def _unroll(frame):
    """Middle part of the picture in angles: half size, 1 pixel = 2 / focal radians."""
    H, W = frame.shape[:2]
    f = focal(H)
    half = math.atan(W * 0.3 / f)     # 60 % of the width: leaves out the objectives panel
    a = np.arange(-half, half, 2 / f, dtype=np.float32)
    e = np.arange(-(0.5 - BAND[0]) * H, -(0.5 - BAND[1]) * H, 2, dtype=np.float32)
    aa, ee = np.meshgrid(a, e)
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    g = cv2.remap(g, W / 2 + f * np.tan(aa), H / 2 + ee / np.cos(aa), cv2.INTER_AREA).astype(np.float32)
    g -= cv2.GaussianBlur(g, (0, 0), 12)  # edges only: no slow brightness changes (fog, clouds)
    return g


def _slide(a, b):
    a, b = _unroll(a), _unroll(b)
    (dx, dy), conf = cv2.phaseCorrelate(a, b, cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F))
    return 2 * dx, 2 * dy, conf


def _one_axis(cap, inp, safety, say, vertical, settle, sideways=None):
    """Mouse units per pixel for one direction, or None. Turns there and back; both must agree.
    sideways = what it is for left/right: tells how far up and down is not too far."""
    units, good = 4, []
    for _ in range(7):
        slides = []
        for u in (units, -units):
            a = cap.grab()
            inp.move_relative(0 if vertical else u, u if vertical else 0, max_units=abs(u))
            safety.sleep(settle)
            b = cap.grab()
            if a is None or b is None:
                return None
            dx, dy, conf = _slide(a, b)
            slides.append((-(dy if vertical else dx) / u, conf))  # turning right slides the picture left
        (s1, c1), (s2, c2) = slides
        moved = abs(units) * (s1 + s2) / 2
        ok = min(c1, c2) > 0.08 and min(s1, s2) > 0 and max(s1, s2) < 1.3 * min(s1, s2) and moved >= 8
        say(f"{units:3d} mouse units {'up/down' if vertical else 'left/right'} -> {moved:.0f} px"
            f" (confidence {min(c1, c2):.2f}){'' if ok else '  (ignored)'}")
        if ok:
            good.append((s1 + s2) / 2)
            if len(good) == 2:
                break
        units *= 3  # a bigger turn is measured more exactly
        if moved > 150 or vertical and units > 300 * sideways:
            break   # further up or down the camera hits its limit and would not come back to where it was
    if len(good) < 2 or max(good) > 1.25 * min(good):
        return None
    return 1 / good[-1]


def measure(cap, inp, safety, say=print, settle=0.25):
    """(units per pixel left/right, units per pixel up/down), or None when the picture doesn't follow."""
    x = _one_axis(cap, inp, safety, say, False, settle)
    if x is None:
        return None
    y = _one_axis(cap, inp, safety, say, True, settle, x)
    return x, y if y is not None and 0.85 < y / x < 1.15 else x * UP_DOWN

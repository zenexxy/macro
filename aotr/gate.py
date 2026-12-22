"""Shiganshina: where is the gate in the big wall? All titans of the first part stand outside in front of it, so that is
where the boosts have to go. The top of the wall has a small pillar every few metres, always equally far apart; only at the
gate four of them stand close together. That pattern on the edge between wall and sky can be seen from the start, also in fog."""
import math

import cv2
import numpy as np

from .calibrate import FOV

WIDE = 1.07     # the gate from its first to its last pillar, in distances between two normal ones
TOP = 19.6                      # so many degrees above the horizon the wall ends at the gate, seen from the start
FLYING = 95                     # field of view while we fly


def _edge(grey):
    """For every second column: the highest row where bright sky ends in something darker."""
    H = grey.shape[0]
    g = grey[:, ::2].astype(np.float32)
    total = np.vstack([np.zeros((1, g.shape[1]), np.float32), np.cumsum(g, 0)])
    k = 5
    y = np.arange(k, H - k)
    step = (total[y] - total[y - k] - total[y + k] + total[y]) / k      # above minus below
    step[:int(.08 * H)] = 0
    step[int(.62 * H):] = 0
    hit = step > 4
    first = hit.argmax(0)
    # from the first row over the limit down to the strongest one close below it
    near = np.stack([step[np.minimum(first + i, len(step) - 1), np.arange(step.shape[1])] for i in range(12)])
    return np.where(hit.any(0), first + near.argmax(0) + k, -999).astype(np.float32)


def _rim(edge, f, W):
    """The smooth line of the wall's top through these points: rows for every column, or None. Trees, houses and towers in
    front of it don't fit on the line."""
    x = (np.arange(len(edge)) * 2 - W / 2) / f
    jumps = np.abs(np.diff(edge, prepend=edge[0])) > 2
    calm = cv2.blur(jumps.astype(np.float32)[None], (25, 1))[0] < .3        # a tree is all jumps, the wall has few
    edge = np.where(calm, edge, -999)
    ok = np.flatnonzero(edge > 0)
    if len(ok) < .3 * len(edge):
        return None
    r = np.random.default_rng(1)
    pick = r.choice(ok, (400, 3))
    pick = pick[(np.ptp(pick, 1) > .3 * len(edge)) & (np.diff(np.sort(pick, 1), axis=1).min(1) > .06 * len(edge))]
    if not len(pick):
        return None
    a = np.stack([np.ones_like(x[pick]), x[pick], x[pick] ** 2], -1)
    lines = np.linalg.solve(a, edge[pick][..., None])[..., 0]
    lines = lines[lines[:, 2] < .05 * f]        # it hangs down in the middle, never the other way round
    if not len(lines):
        return None
    rows = lines @ np.stack([np.ones_like(x), x, x * x])
    good = (np.abs(rows - edge) < 5).sum(1)
    best = rows[good.argmax()]
    use = edge > 0
    for reach, degree in ((8, 3), (7, 4), (6, 4), (5, 4), (4, 4), (4, 4), (3, 4), (3, 5), (3, 5)):
        off = np.abs(best - edge) / reach
        weight = np.where(use & (off < 1), (1 - np.minimum(off, 1) ** 2), 0)
        if (weight > 0).sum() < .2 * len(edge):
            return None
        best = np.polyval(np.polyfit(x, np.where(use, edge, 0), degree, w=weight), x)
    fit = cv2.blur((weight > 0).astype(np.float32)[None], (61, 1))[0] > .3      # further away it is only guessed
    best[~fit] = -999
    return best


def _pillars(edge, rim, scale):
    """(how far the edge stands above the line, column by column: 1 = a pillar, 0 = plain wall; where that is the wall
    at all). Trees and houses in front of it are left out."""
    out = rim - edge
    wall = (rim > 0) & (edge > 0) & (np.abs(out) < 24 * scale)
    wall &= cv2.blur(wall.astype(np.float32)[None], (31, 1))[0] > .8
    out = np.where(wall, np.clip(out / (11 * scale), -.4, 1.2), 0).astype(np.float32)
    return out, wall.astype(np.float32)


def find(frame, fov=FOV):
    """(column, row, sure) of the gate's middle on the wall's top, in pixels of a picture that is 1440 high, or None.
    sure = both outer pillars can be seen; else something hides one side of it."""
    H, W = frame.shape[:2]
    if H != 1440:
        frame = cv2.resize(frame, (round(W * 1440 / H), 1440), interpolation=cv2.INTER_AREA)
        H, W = frame.shape[:2]
    grey = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    f = H / 2 / math.tan(math.radians(fov / 2))
    edge = _edge(grey)
    rim = _rim(edge, f, W)
    if rim is None:
        return None
    out, wall = _pillars(edge, rim, f / 1028)
    high = np.concatenate([[0], (out > .55).astype(np.int8), [0]])
    starts, ends = np.flatnonzero(np.diff(high) == 1), np.flatnonzero(np.diff(high) == -1)
    wide = 13 * f / 1028
    tops = [(a + b - 1) / 2 for a, b in zip(starts, ends) if 2 <= b - a <= wide]
    gaps = np.diff(tops)
    if len(gaps) < 3:
        return None
    gap = float(np.median(gaps[gaps > 1.8 * wide])) if (gaps > 1.8 * wide).any() else 0
    if not gap:
        return None

    def raised(a, b):
        """How high the edge stands between two columns, or None when something hides it."""
        a, b = round(a + wide / 2), round(b - wide / 2)
        return float(np.percentile(out[a:b], 35)) if b - a > 3 and a > 0 and b < len(out) and wall[a:b].mean() > .9 else None

    def plain(t, side):
        """Is there nothing but wall until the next pillar on that side?"""
        level = raised(*sorted((t, t + side * .8 * gap)))
        return level is not None and level < .16
    whole, half = [], []
    for t in tops:
        for other in tops:
            if .85 * gap < other - t < 1.4 * gap:
                between = raised(t, other)
                if between is not None and .15 < between < .7:
                    whole.append((plain(t, -1) + plain(other, 1), between, (t + other) / 2))
        for side in (1, -1):
            between = raised(*sorted((t, t + side * .5 * gap)))
            if (between is None or between > .15) and any(.2 * gap < side * (o - t) < .42 * gap for o in tops):
                between = .3        # a tree hides the rest, but two pillars that close only stand at the gate
            if between is not None and .15 < between < .7 and plain(t, -side):
                half.append((between, t + side * WIDE / 2 * gap))
    if not whole and not half:
        return None
    middle = max(whole)[2] if whole else max(half)[1]
    seen = np.flatnonzero(rim > 0)
    x = seen[np.abs(seen - middle).argmin()]
    return middle * 2, float(rim[x]), bool(whole) and max(whole)[0] > 0


def _picture(frame):
    H, W = frame.shape[:2]
    if H != 1440:
        frame = cv2.resize(frame, (round(W * 1440 / H), 1440), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)


def top(frame, up, fov=FLYING):
    """How many degrees above the horizon the wall in front of us ends, or None when we don't see that: we are above it, or so
    close that it goes out of the picture. up = so many degrees up the camera looks. The edge between sky and wall is a sharp
    line, clouds are soft; looked for beside our own character."""
    H, W = frame.shape[:2]
    h, w = 480, round(W * 480 / H)
    grey = cv2.cvtColor(cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    rows = []
    for a, b in ((.28, .43), (.57, .72)):
        part = grey[:, int(a * w):int(b * w)]
        n = part.shape[1]
        total = np.vstack([np.zeros((1, n), np.float32), np.cumsum(part, 0)])
        k, y = 3, np.arange(3, h - 3)
        step = np.zeros_like(part)
        step[k:h - k] = (2 * total[y] - total[y - k] - total[y + k]) / k      # above minus below
        step[:int(.07 * h)] = 0
        step[int(.62 * h):] = 0
        step = np.clip(cv2.dilate(step, np.ones((3, 1))), 0, 6)
        line = np.zeros(h, np.float32)
        x, columns = np.arange(n) - n / 2, np.arange(n)[None]
        for slope in np.linspace(-.5, .5, 21):      # the line can lean
            at = np.arange(h)[:, None] + np.round(slope * x).astype(int)[None]
            line = np.maximum(line, np.where((at >= 0) & (at < h), step[np.clip(at, 0, h - 1), columns], 0).mean(1))
        sharp = np.clip(line - 1.15 * cv2.blur(line[:, None], (1, 25))[:, 0], 0, None)
        if sharp.max() >= 1.3:
            r = int(np.argmax(sharp >= max(1.3, .55 * sharp.max())))    # the highest clear one: below it there are roofs
            while r + 1 < h and sharp[r + 1] > sharp[r]:
                r += 1
            rows.append(r)
    if not rows:
        return None
    return up - math.degrees(math.atan((min(rows) - h / 2) / (h / 2 / math.tan(math.radians(fov / 2)))))


class Gate:
    """Finds the direction at the start of a mission like compass.Compass does it on Outskirts."""

    def look(self, frame, reach=16):
        """(degrees that we look too far right, too far down, how sure 0..1, sure), or None."""
        seen = find(frame)
        if seen is None:
            return None
        H, W = 1440, frame.shape[1] * 1440 / frame.shape[0]
        f = H / 2 / math.tan(math.radians(FOV / 2))
        x, y = (seen[0] - W / 2) / f, (seen[1] - H / 2) / f
        # how far up the camera looks, when the wall's top is TOP degrees above the horizon there
        up = math.asin(min(1, math.sqrt(1 + x * x + y * y) * math.sin(math.radians(TOP)) / math.hypot(1, y))) - math.atan2(-y, 1)
        right = -math.degrees(math.atan2(x, math.cos(up) + y * math.sin(up)))
        up = math.degrees(up)
        return right, (-up if abs(up) < max(reach, 12) else 0.0), .9 if seen[2] else .5, seen[2]

    def look_up(self, frame, up):
        return None     # in the air the titans show the way, see combat._glance

"""Which way does the camera look? The mountains and clouds around a map are always at the same place, wherever on the
start platform you spawn, so they work like a compass: compare the picture with a saved panorama of them.
Every picture is first unrolled into angles (yaw x pitch), where turning the camera is a plain slide."""
import math
import os

import cv2
import numpy as np

from .calibrate import FOV

PPD = 6.0                       # pixels per degree of the unrolled picture
YAWS, UP, DOWN = 48, 30, 22     # how far it reaches to each side, up and down
FLYING = 95, 90, 100            # while we fly the game shows more at once than on the ground (field of view, FOV there)
SEEN = -100, 125                # further to the sides the panoramas have nothing to compare with
SPAWN = -55, 75                 # that far we may stand turned to the left and right at the start (seen: 32 left to 54 right)
_grids = {}


def _grid(H, W, up, fov):
    """Where in the picture each angle is, when the camera looks this many degrees up."""
    key = H, W, up, fov
    if key not in _grids:
        f = H / 2 / math.tan(math.radians(fov / 2))
        yaw = np.radians(np.arange(-YAWS, YAWS, 1 / PPD))[None, :]
        pitch = np.radians(np.arange(-UP, DOWN, 1 / PPD) - up)[:, None]
        right, down, ahead = np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)
        c, s = math.cos(math.radians(up)), math.sin(math.radians(up))
        depth = np.maximum(ahead * c - down * s, .05)
        _grids[key] = ((right / depth * f + W / 2).astype(np.float32),
                       ((down * c + ahead * s) / depth * f + H / 2).astype(np.float32))
    return _grids[key]


def unroll(frame, up=0, fov=FOV):
    """(contrast, mask): the picture in angles, without our own character, the bars and the objectives."""
    H, W = frame.shape[:2]
    x, y = _grid(H, W, up, fov)
    grey = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (0, 0), 3 * H / 1440)
    use = np.ones_like(grey)
    for x0, x1, y0, y1 in ((0, 1, 0, .075), (0, 1, .75, 1), (.36, .64, .4, 1), (.82, 1, .14, .36)):
        use[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)] = 0
    grey = cv2.remap(grey, x, y, cv2.INTER_LINEAR).astype(np.float32)
    mask = cv2.remap(use, x, y, cv2.INTER_NEAREST).astype(np.float32)
    # how much brighter than its surroundings, compared to how much the surroundings vary: the same in fog and in sun
    near = lambda a: cv2.GaussianBlur(a, (0, 0), 14)
    share = near(mask) + 1e-3
    diff = (grey - near(grey * mask) / share) * mask
    return np.clip(diff / (np.sqrt(near(diff * diff) / share) + 2), -2.5, 2.5) * mask, mask


def compare(a, b, up=0, reach=16, yaws=None, known=None):
    """How far b is turned to the right of a and down from a, in degrees: (yaw, pitch, score, margin). score = how well
    they fit there (1 = the same picture), margin = how much better than anywhere else. up = b was unrolled for that
    angle, so it is looked for there (reach degrees more or less). known = a dict that keeps the work done on a."""
    (a, ma), (b, mb) = a, b
    size = cv2.getOptimalDFTSize(a.shape[0] + b.shape[0]), cv2.getOptimalDFTSize(a.shape[1] + b.shape[1])
    to = lambda x: np.fft.rfft2(x, size)
    slide = lambda x, y: np.fft.irfft2(x * np.conj(y), size)
    known = {} if known is None else known
    if size not in known:
        known[size] = to(a), to(ma), to(a * a)
    fa, fma, faa = known[size]
    fb, fmb = to(b), to(mb)
    s = slide(fa, fb) / np.sqrt(np.maximum(slide(faa, fmb) * slide(fma, to(b * b)), 1))
    s[slide(fma, fmb) < .18 * mb.sum()] = -1        # they would hardly overlap
    s = np.fft.fftshift(s)
    cy, cx = size[0] // 2, size[1] // 2
    # b's middle against a's middle: the two can have different sizes
    cy, cx = cy + (a.shape[0] - b.shape[0]) / 2, cx + (a.shape[1] - b.shape[1]) / 2
    s[:max(0, int(cy - (up + reach) * PPD))] = -1
    s[int(cy - (up - reach) * PPD):] = -1
    if yaws:
        s[:, :max(0, int(cx + yaws[0] * PPD))] = -1
        s[:, int(cx + yaws[1] * PPD):] = -1
    y, x = np.unravel_index(np.argmax(s), s.shape)
    best = float(s[y, x])

    def between(before, here, after):  # the top of the hill lies between the pixels
        bend = before - 2 * here + after
        return float(np.clip(.5 * (before - after) / bend, -.5, .5)) if min(before, after) > -1 and bend < 0 else 0.0
    inside = 0 < y < s.shape[0] - 1 and 0 < x < s.shape[1] - 1
    dy = between(s[y - 1, x], best, s[y + 1, x]) if inside else 0.0
    dx = between(s[y, x - 1], best, s[y, x + 1]) if inside else 0.0
    s[max(0, y - 12):y + 12, max(0, x - 24):x + 24] = -1
    return (x + dx - cx) / PPD, (y + dy - cy) / PPD, best, best - float(s.max())


def turned(before, after):
    """Degrees that the camera turned between two pictures: (right, down), or None when that can't be told."""
    yaw, pitch, score, margin = compare(unroll(before), unroll(after))
    return (yaw, pitch) if score > .6 and margin > .1 else None


class Compass:
    """The saved panorama of a map. Its middle is the direction in which the boosts should go."""

    def __init__(self, name):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
        data = np.fromfile(path, np.uint8) if os.path.exists(path) else None  # imread can't open every Windows path
        image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data is not None else None
        self.map, self._known, self._fov = None, {}, FLYING[0]
        if image is not None:
            mask = (image > 0).astype(np.float32)
            self.map = (image.astype(np.float32) - 128) / 50 * mask, mask

    def look(self, frame, reach=16):
        """(degrees that we look too far right, too far down, score, sure), or None when these are not the known
        mountains. Not sure = it looks like it, but something stands in front of them (gas tanks, a wall).
        reach = how many degrees up or down the camera can be off."""
        if self.map is None:
            return None
        yaw, pitch, score, margin = compare(self.map, unroll(frame), reach=reach, yaws=SEEN, known=self._known)
        if score > .45 and margin > .1:
            return yaw, pitch, score, True
        return (yaw, pitch, score, False) if score > .39 and margin > .035 and abs(pitch) < 6 else None

    def look_up(self, frame, up):
        """The same while we fly and look about that many degrees up: (right, down, score), or None. down is about -up.
        In the boost pictures of the night of 2026-12-22: at most 1 degree off, scores .49 to .74."""
        if self.map is None:
            return None
        best = None
        for fov in sorted(FLYING, key=lambda v: v != self._fov):    # the one that fitted last time comes first
            yaw, pitch, score, margin = compare(self.map, unroll(frame, round(up), fov), round(up), 10, SEEN, self._known)
            if best is None or score > best[2]:
                best = yaw, pitch, score, margin
                self._fov = fov
            if score > .6 and margin > .1:
                break
        return best[:3] if best[2] > .42 and best[3] > .08 else None


_maps = {}


def get(name):
    """The panorama with that name, read only once."""
    if name not in _maps:
        _maps[name] = Compass(name)
    return _maps[name]


def save_map(path, pictures):
    """Make the panorama: pictures = [(frame, yaw, pitch)], where each one looks in degrees from the middle."""
    side = int(90 * PPD)
    h, w = int((UP + DOWN + 20) * PPD), 2 * side
    total, weight = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    for frame, yaw, pitch in pictures:
        a, m = unroll(frame)
        y, x = round((h - a.shape[0]) / 2 + pitch * PPD), round((w - a.shape[1]) / 2 + yaw * PPD)
        y0, x0, y1, x1 = max(0, y), max(0, x), min(h, y + a.shape[0]), min(w, x + a.shape[1])
        total[y0:y1, x0:x1] += a[y0 - y:y1 - y, x0 - x:x1 - x]
        weight[y0:y1, x0:x1] += m[y0 - y:y1 - y, x0 - x:x1 - x]
    image = np.where(weight > 0, np.clip(total / np.maximum(weight, 1) * 50 + 128, 1, 255), 0).astype(np.uint8)
    cv2.imencode(".png", image)[1].tofile(path)
    return image

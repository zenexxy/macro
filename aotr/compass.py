"""Which way does the camera look? The mountains and clouds around a map are always at the same place, wherever on the
start platform you spawn, so they work like a compass: compare the picture with a saved panorama of them.
Every picture is first unrolled into angles (yaw x pitch), where turning the camera is a plain slide."""
import math
import os

import cv2
import numpy as np

from .calibrate import focal

PPD = 6.0                       # pixels per degree of the unrolled picture
YAWS, UP, DOWN = 48, 30, 22     # how far it reaches to each side, up and down


def unroll(frame):
    """(contrast, mask): the picture in angles, without our own character, the bars and the objectives."""
    H, W = frame.shape[:2]
    f = focal(H)
    yaw = np.radians(np.arange(-YAWS, YAWS, 1 / PPD))
    pitch = np.radians(np.arange(-UP, DOWN, 1 / PPD))
    x = np.tan(yaw)[None, :] * f + W / 2
    y = (np.tan(pitch)[:, None] * f / np.cos(yaw)[None, :] + H / 2).astype(np.float32)
    x = np.broadcast_to(x, y.shape).astype(np.float32)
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


def compare(a, b):
    """How far b is turned to the right of a and down from a, in degrees: (yaw, pitch, score, margin). score = how well
    they fit there (1 = the same picture), margin = how much better than anywhere else."""
    (a, ma), (b, mb) = a, b
    size = cv2.getOptimalDFTSize(a.shape[0] + b.shape[0]), cv2.getOptimalDFTSize(a.shape[1] + b.shape[1])
    to = lambda x: np.fft.rfft2(x, size)
    slide = lambda x, y: np.fft.irfft2(x * np.conj(y), size)
    fa, fb, fma, fmb = to(a), to(b), to(ma), to(mb)
    s = slide(fa, fb) / np.sqrt(np.maximum(slide(to(a * a), fmb) * slide(fma, to(b * b)), 1))
    s[slide(fma, fmb) < .18 * mb.sum()] = -1        # they would hardly overlap
    s = np.fft.fftshift(s)
    cy, cx = size[0] // 2, size[1] // 2
    # b's middle against a's middle: the two can have different sizes
    cy, cx = cy + (a.shape[0] - b.shape[0]) / 2, cx + (a.shape[1] - b.shape[1]) / 2
    reach = int(16 * PPD)
    s[:max(0, int(cy) - reach)] = -1
    s[int(cy) + reach:] = -1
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
        self.map = None
        if image is not None:
            mask = (image > 0).astype(np.float32)
            self.map = (image.astype(np.float32) - 128) / 50 * mask, mask

    def look(self, frame):
        """(degrees that we look too far right, too far down, score), or None when these are not the known mountains."""
        if self.map is None:
            return None
        yaw, pitch, score, margin = compare(self.map, unroll(frame))
        return (yaw, pitch, score) if score > .45 and margin > .1 else None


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

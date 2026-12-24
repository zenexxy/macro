"""Read-only capture of the Roblox window. Takes screenshots of the window's client area - nothing else."""
import ctypes
import sys
import time

import cv2
import numpy as np

from .layout import Layout, same_size

IS_WINDOWS = sys.platform == "win32"

if IS_WINDOWS:
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # real pixels, not scaled ones
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass


def find_roblox():
    """hwnd of the Roblox player window, or None."""
    if not IS_WINDOWS:
        return None
    first = hwnd = user32.FindWindowW(None, "Roblox")
    while hwnd and not user32.IsWindowVisible(hwnd):    # closed ones can live on hidden, with an icon next to the clock
        hwnd = user32.FindWindowExW(None, wintypes.HWND(hwnd), None, "Roblox")
    return hwnd or first or None


def roblox_in_front(hwnd):
    return IS_WINDOWS and hwnd is not None and user32.GetForegroundWindow() == hwnd


def to_front(hwnd):
    """Bring the window to the front. Windows only allows it right after a key press, so tap Alt first."""
    user32.keybd_event(0x12, 0, 0, 0)
    user32.keybd_event(0x12, 0, 2, 0)
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    user32.SetForegroundWindow(hwnd)


def client_rect(hwnd):
    """(left, top, width, height) of the window's client area in screen pixels."""
    r = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(r))
    pt = wintypes.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    return pt.x, pt.y, r.right - r.left, r.bottom - r.top


HIGH = 1440     # Every picture is made this high, whatever the screen: all the sizes in the code are meant for that.
SCREEN = [HIGH]  # how high the pictures really are, before that


def scaling(hwnd):
    """The display scaling of Windows on the screen Roblox is on, in percent."""
    try:
        return round(user32.GetDpiForWindow(hwnd) / .96)
    except Exception:
        return 100


def refresh_rate():
    """How often the main screen shows a new picture, in Hz, or None."""
    try:
        dc = user32.GetDC(None)
        hz = ctypes.windll.gdi32.GetDeviceCaps(wintypes.HDC(dc), 116)   # VREFRESH
        user32.ReleaseDC(None, dc)
        return hz if hz > 1 else None
    except Exception:
        return None


class WindowCapture:
    def __init__(self):
        import mss
        self._sct = mss.mss()
        self.hwnd = None
        self.rect = None
        self.layout = Layout()      # makes a 16:9 picture out of every shape of window
        self.fight = False          # we are in a mission (set by the runner)

    def refresh(self):
        self.hwnd = find_roblox()
        self.rect = client_rect(self.hwnd) if self.hwnd else None
        return self.hwnd is not None

    def grab(self):
        """BGR numpy frame of the Roblox client area, always HIGH lines high and as if the window were 16:9 (layout.py),
        or None (no window / minimised)."""
        if self.hwnd is None and not self.refresh():
            return None
        try:
            self.rect = client_rect(self.hwnd)
        except Exception:
            self.hwnd = None
            return None
        x, y, w, h = self.rect
        if w < 200 or h < 200:
            self.hwnd = None  # minimised, or Roblox was closed and opened again: look for the window anew
            return None
        SCREEN[0] = h
        shot = self._sct.grab({"left": x, "top": y, "width": w, "height": h})
        shot = cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2BGR)   # 10 times as fast as cutting it out with numpy
        return self.layout.picture(shot, self.fight)

    def grab_middle(self, width=240, height=176):
        """Only the middle of the window (crosshair and its numbers), which is many times faster than all of it.
        Uses the window position of the last grab(). width and height are for a screen HIGH lines high."""
        if self.hwnd is None or not self.rect or self.rect[3] < 200:
            return None
        x, y, w, h = self.rect
        size = width, height
        width, height = 2 * round(width * h / HIGH / 2), 2 * round(height * h / HIGH / 2)
        shot = self._sct.grab({"left": x + w // 2 - width // 2, "top": y + h // 2 - height // 2,
                               "width": width, "height": height})
        piece = cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2BGR)
        if h == HIGH:
            return piece
        return cv2.resize(piece, size, interpolation=cv2.INTER_CUBIC if h < .97 * HIGH else        # keeps the numbers sharper
                          cv2.INTER_LINEAR if h < 1.3 * HIGH else cv2.INTER_AREA)

    def speeds(self, pictures=10):
        """How many pieces of the middle a second we get, the way mss does it and without CAPTUREBLT (which waits for
        see-through windows), and how alike the two are (1 = the same). Only for the log so far: one PC gets 30 a second
        and another one 72. None = could not be measured."""
        try:
            from mss import windows as where
            where = getattr(where, "gdi", where)
            flag, out, last = where.CAPTUREBLT, [], []
            try:
                for value in (flag, 0):
                    where.CAPTUREBLT = value
                    begin = time.perf_counter()
                    for _ in range(pictures):
                        piece = self.grab_middle()
                    out.append(pictures / (time.perf_counter() - begin))
                    last.append(piece.astype(np.float32).ravel())
            finally:
                where.CAPTUREBLT = flag
            return out[0], out[1], float(np.corrcoef(*last)[0, 1])
        except Exception:
            return None

    def to_screen(self, fx, fy):
        """A place in the last picture (share of its width and height) -> absolute screen pixel (for clicks)."""
        x, y = self.layout.point(fx, fy)
        return int(self.rect[0] + x), int(self.rect[1] + y)


class ImageSource:
    """Offline stand-in: returns frames from image files (for testing the vision code)."""

    def __init__(self, paths):
        self.frames = [same_size(cv2.imread(str(p))) for p in paths]
        self.i = 0
        self.rect = (0, 0, self.frames[0].shape[1], self.frames[0].shape[0])
        self.hwnd = 1

    def refresh(self):
        return True

    def grab(self):
        f = self.frames[min(self.i, len(self.frames) - 1)]
        self.i += 1
        return f.copy()

    def to_screen(self, fx, fy):
        return int(fx * self.rect[2]), int(fy * self.rect[3])

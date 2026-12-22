"""Read-only capture of the Roblox window. Takes screenshots of the window's client area - nothing else."""
import ctypes
import sys

import cv2
import numpy as np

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
WIDE = 16 / 9   # the shape of window the positions in config.json are meant for


def scaling(hwnd):
    """The display scaling of Windows on the screen Roblox is on, in percent."""
    try:
        return round(user32.GetDpiForWindow(hwnd) / .96)
    except Exception:
        return 100


def same_size(frame):
    """The picture as it would be on a screen 1440 lines high."""
    h, w = frame.shape[:2]
    if h == HIGH:
        return frame
    return cv2.resize(frame, (round(w * HIGH / h), HIGH), interpolation=cv2.INTER_LINEAR if h < HIGH else cv2.INTER_AREA)


def best_window(work, border):
    """(x, y, width, height) for the whole window, so that its inside is as big as possible and 16:9.
    work = (left, top, right, bottom) of the screen without the taskbar, border = (width, height) of the window's frame."""
    left, top, right, bottom = work
    w, h = right - left - border[0], bottom - top - border[1]
    w, h = (w, round(w / WIDE)) if w / h < WIDE else (round(h * WIDE), h)
    return left + (right - left - w - border[0]) // 2, top, w + border[0], h + border[1]


def fit_window(hwnd, press_f11, sleep):
    """The game puts its bars elsewhere on a screen that is not 16:9 (laptops with 16:10, very wide ones). So there: leave
    full screen and give the window a 16:9 inside. Returns (width, height) of the inside before and after."""
    before = client_rect(hwnd)[2:]
    if not IS_WINDOWS or min(before) < 200 or abs(before[0] / before[1] / WIDE - 1) < .01:
        return before, before

    class MonitorInfo(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT), ("rcWork", wintypes.RECT),
                    ("dwFlags", wintypes.DWORD)]
    info = MonitorInfo(ctypes.sizeof(MonitorInfo))
    user32.MonitorFromWindow.restype = ctypes.c_void_p
    user32.GetMonitorInfoW(ctypes.c_void_p(user32.MonitorFromWindow(hwnd, 2)), ctypes.byref(info))
    screen = info.rcMonitor.right - info.rcMonitor.left, info.rcMonitor.bottom - info.rcMonitor.top
    if before == screen:
        press_f11()
        for _ in range(20):
            sleep(.1)
            if client_rect(hwnd)[2:] != screen:
                break
        else:
            return before, before
        sleep(.5)
    if user32.IsZoomed(hwnd):
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE: a maximised window can't be given another size
        sleep(.4)
    whole = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(whole))
    inside = client_rect(hwnd)
    border = whole.right - whole.left - inside[2], whole.bottom - whole.top - inside[3]
    work = info.rcWork.left, info.rcWork.top, info.rcWork.right, info.rcWork.bottom
    user32.SetWindowPos(hwnd, None, *best_window(work, border), 0x0014)  # keep the order of the windows, don't activate
    sleep(.8)
    return before, client_rect(hwnd)[2:]


class WindowCapture:
    def __init__(self):
        import mss
        self._sct = mss.mss()
        self.hwnd = None
        self.rect = None

    def refresh(self):
        self.hwnd = find_roblox()
        self.rect = client_rect(self.hwnd) if self.hwnd else None
        return self.hwnd is not None

    def grab(self):
        """BGR numpy frame of the Roblox client area, always HIGH lines high, or None (no window / minimised)."""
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
        return same_size(cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2BGR))   # 10 times as fast as cutting it out with numpy

    def grab_middle(self, width=240, height=160):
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
        return piece if h == HIGH else cv2.resize(piece, size, interpolation=cv2.INTER_LINEAR if h < HIGH else cv2.INTER_AREA)

    def to_screen(self, fx, fy):
        """Window fraction -> absolute screen pixel (for clicks)."""
        x, y, w, h = self.rect
        return int(x + fx * w), int(y + fy * h)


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

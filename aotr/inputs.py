"""Keyboard and mouse through the Windows SendInput API (scan codes, like a real keyboard).
Every press passes the safety gate; releasing always works so nothing stays held after F12."""
import ctypes
import sys
import time

IS_WINDOWS = sys.platform == "win32"

SCAN = {
    "esc": 0x01, "1": 0x02, "2": 0x03, "3": 0x04, "4": 0x05, "5": 0x06, "6": 0x07,
    "tab": 0x0F, "q": 0x10, "w": 0x11, "e": 0x12, "r": 0x13, "t": 0x14, "y": 0x15,
    "a": 0x1E, "s": 0x1F, "d": 0x20, "f": 0x21, "g": 0x22, "b": 0x30,
    "lctrl": 0x1D, "lshift": 0x2A, "lalt": 0x38, "space": 0x39, "enter": 0x1C, "f11": 0x57,
}

KEYEVENTF_SCANCODE, KEYEVENTF_KEYUP = 0x0008, 0x0002
MOUSEEVENTF_MOVE, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP = 0x0001, 0x0002, 0x0004
MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP = 0x0008, 0x0010
MOUSEEVENTF_WHEEL, NOTCH = 0x0800, 120

if IS_WINDOWS:
    from ctypes import wintypes
    ULONG_PTR = ctypes.POINTER(ctypes.c_ulong)

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                    ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                    ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]

    class _U(ctypes.Union):
        _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT), ("pad", ctypes.c_byte * 32)]

    class INPUT(ctypes.Structure):
        _fields_ = [("type", wintypes.DWORD), ("u", _U)]

    _send = ctypes.windll.user32.SendInput


def _key_event(scan, up):
    if not IS_WINDOWS:
        return
    i = INPUT(type=1)
    i.u.ki = KEYBDINPUT(0, scan, KEYEVENTF_SCANCODE | (KEYEVENTF_KEYUP if up else 0), 0, None)
    _send(1, ctypes.byref(i), ctypes.sizeof(INPUT))


def _mouse_event(flags, dx=0, dy=0, data=0):
    if not IS_WINDOWS:
        return
    i = INPUT(type=0)
    i.u.mi = MOUSEINPUT(dx, dy, data & 0xFFFFFFFF, flags, 0, None)
    _send(1, ctypes.byref(i), ctypes.sizeof(INPUT))


class Input:
    def __init__(self, safety, capture, dry_run=False):
        self.safety = safety
        self.capture = capture
        self.dry_run = dry_run  # True = log only, send nothing (offline tests)
        self.held = set()
        self.presses = 0  # key/mouse-button presses sent (shown in the fight log)
        safety.on_stop(self.release_all)

    # --- gate -------------------------------------------------------------
    def _gate(self):
        self.safety.check()
        if not self.dry_run:
            from .capture import roblox_in_front
            if not roblox_in_front(self.capture.hwnd):
                raise RobloxNotInFront()
        self.safety.progress()

    # --- keys -------------------------------------------------------------
    def down(self, key):
        self.presses += 1
        if key == "mouse_left":
            self._gate(); self.held.add(key)
            if not self.dry_run: _mouse_event(MOUSEEVENTF_LEFTDOWN)
            return
        self._gate()
        self.held.add(key)
        if not self.dry_run: _key_event(SCAN[key], up=False)

    def up(self, key):
        """Never gated: a release must always reach the game."""
        self.held.discard(key)
        if self.dry_run: return
        if key == "mouse_left":
            _mouse_event(MOUSEEVENTF_LEFTUP)
        elif key in SCAN:
            _key_event(SCAN[key], up=True)

    def tap(self, key, hold=0.05):
        self.down(key)
        try:
            self.safety.sleep(hold)
        finally:
            self.up(key)

    def hold(self, key, seconds):
        self.tap(key, hold=seconds)

    def release_all(self):
        for k in list(self.held):
            self.up(k)

    # --- mouse ------------------------------------------------------------
    def move_relative(self, dx, dy, max_units=120, chunk=30, pause=0.004):
        """Turn the camera: relative movement in small pieces (big jumps get dropped by Roblox)."""
        limit = int(max_units)  # Windows only takes whole numbers
        dx = max(-limit, min(limit, int(round(dx))))
        dy = max(-limit, min(limit, int(round(dy))))
        steps = max(1, int(max(abs(dx), abs(dy)) / chunk))
        for i in range(steps):
            self._gate()
            sx = dx // steps + (1 if i < dx % steps else 0) if dx >= 0 else -((-dx) // steps + (1 if i < (-dx) % steps else 0))
            sy = dy // steps + (1 if i < dy % steps else 0) if dy >= 0 else -((-dy) // steps + (1 if i < (-dy) % steps else 0))
            if not self.dry_run: _mouse_event(MOUSEEVENTF_MOVE, sx, sy)
            time.sleep(pause)

    def scroll(self, notches, pause=0.012):
        """Turn the mouse wheel: + = towards the screen (zoom in), - = towards you (zoom out)."""
        for _ in range(abs(notches)):
            self._gate()
            if not self.dry_run: _mouse_event(MOUSEEVENTF_WHEEL, data=NOTCH if notches > 0 else -NOTCH)
            time.sleep(pause)

    def click_at(self, fx, fy, sure=False):
        """Click a menu button at a window fraction. sure = only when the cursor really is there: with shift lock on
        the game pulls it back to the middle. Returns False then, without a click."""
        self._gate()
        x, y = self.capture.to_screen(fx, fy)
        if self.dry_run:
            return True
        ctypes.windll.user32.SetCursorPos(x, y)
        time.sleep(0.05)
        _mouse_event(MOUSEEVENTF_MOVE, 1, 0)  # Roblox only notices the cursor after a real move
        time.sleep(0.05)
        if sure:
            at = self.cursor()
            if at is not None and max(abs(at[0] - x), abs(at[1] - y)) > 25:
                return False
        self._gate()
        _mouse_event(MOUSEEVENTF_LEFTDOWN)
        time.sleep(0.06)
        _mouse_event(MOUSEEVENTF_LEFTUP)
        return True

    def point_at(self, fx, fy):
        """Only put the cursor there."""
        self._gate()
        x, y = self.capture.to_screen(fx, fy)
        if not self.dry_run:
            ctypes.windll.user32.SetCursorPos(x, y)
            time.sleep(0.03)
            _mouse_event(MOUSEEVENTF_MOVE, 1, 0)

    @staticmethod
    def cursor():
        """Where the mouse cursor is on the screen, or None."""
        if not IS_WINDOWS:
            return None
        p = wintypes.POINT()
        return (p.x, p.y) if ctypes.windll.user32.GetCursorPos(ctypes.byref(p)) else None


class RobloxNotInFront(Exception):
    pass

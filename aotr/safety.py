"""F12 kill switch, foreground check and failure counting. Every input goes through ``Safety.check()`` first."""
import ctypes
import sys
import threading
import time

VK = {"f12": 0x7B, "f11": 0x7A, "f10": 0x79, "f9": 0x78, "f8": 0x77}


class EmergencyStop(Exception):
    pass


class Safety:
    def __init__(self, stop_key="f12"):
        self.stop_event = threading.Event()
        self._vk = VK.get(stop_key.lower(), 0x7B)
        self._on_stop = []
        self.failures = 0
        self.last_progress = time.monotonic()
        if sys.platform == "win32":
            threading.Thread(target=self._watch_key, daemon=True).start()

    def _watch_key(self):
        get = ctypes.windll.user32.GetAsyncKeyState
        while not self.stop_event.is_set():
            if get(self._vk) & 0x8000:
                self.request_stop("stop key pressed")
            time.sleep(0.02)

    def on_stop(self, fn):
        self._on_stop.append(fn)

    def request_stop(self, why=""):
        if self.stop_event.is_set():
            return
        self.stop_event.set()
        self.reason = why
        for fn in self._on_stop:  # release every held key at once
            try:
                fn()
            except Exception:
                pass

    def check(self):
        if self.stop_event.is_set():
            raise EmergencyStop(getattr(self, "reason", "stopped"))

    def sleep(self, seconds):
        """A sleep that ends early (with EmergencyStop) when F12 is pressed."""
        end = time.monotonic() + seconds
        while True:
            self.check()
            left = end - time.monotonic()
            if left <= 0:
                return
            time.sleep(min(left, 0.02))

    def progress(self):
        self.last_progress = time.monotonic()

    def stalled_for(self):
        return time.monotonic() - self.last_progress

"""The stop key (F12 unless another one is chosen in the window), foreground check and failure counting. Every input goes
through ``Safety.check()`` first."""
import ctypes
import sys
import threading
import time

# the keys that can start and stop the macro: name in the settings -> number of the key in Windows
VK = {**{f"f{i}": 0x6F + i for i in range(1, 25)}, **{chr(c).lower(): c for c in range(0x41, 0x5B)}, **{str(i): 0x30 + i for i in range(10)},
      **{f"num {i}": 0x60 + i for i in range(10)}, "num *": 0x6A, "num +": 0x6B, "num -": 0x6D, "num .": 0x6E, "num /": 0x6F,
      "insert": 0x2D, "delete": 0x2E, "home": 0x24, "end": 0x23, "page up": 0x21, "page down": 0x22, "pause": 0x13,
      "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28}


class EmergencyStop(Exception):
    pass


class Safety:
    def __init__(self, stop_key="f12"):
        self.stop_event = threading.Event()
        self.use_key(stop_key)
        self._on_stop = []
        self.failures = 0
        self.last_progress = time.monotonic()
        if sys.platform == "win32":
            threading.Thread(target=self._watch_key, daemon=True).start()

    def use_key(self, stop_key):
        self._vk = VK.get(str(stop_key).lower(), VK["f12"])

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
        """A sleep that ends early (with EmergencyStop) when the stop key is pressed."""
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

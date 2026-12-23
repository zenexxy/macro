import logging
import queue
import threading
import time
from pathlib import Path

from .config import ROOT

_log = None
_waiting = queue.Queue(maxsize=8)   # pictures that still have to be written
_writer = None
_kept = {}                          # what is in the folder already, oldest first


def setup(log_dir="logs", extra_handlers=()):
    """New log file per call (the window starts a fresh one for every Start)."""
    global _log
    d = ROOT / log_dir
    d.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    handlers = [logging.FileHandler(d / f"run_{time.strftime('%Y%m%d_%H%M%S')}.log", encoding="utf-8"),
                logging.StreamHandler(), *extra_handlers]
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
        try:
            h.close()
        except Exception:
            pass
    for h in handlers:
        h.setFormatter(fmt)
        root.addHandler(h)
    root.setLevel(logging.INFO)
    _log = logging.getLogger("aotr")
    return _log


def get():
    return _log or logging.getLogger("aotr")


PICTURES = [True]    # False = only the few that are needed when something goes wrong (safety.save_debug_frames)


def save_frame(frame, name, log_dir="logs", ext="png", keep=None):
    """Save a picture of the game window (debugging only) without holding up the fight: a thread of its own writes it.
    keep=N deletes older pictures with the same name. When the disk can't keep up, pictures are left out."""
    global _writer
    if not PICTURES[0] and not name.startswith(("fail", "raw", "regions", "reward", "offline", "screen", "refill")):
        return None
    p = ROOT / log_dir / "frames" / f"{time.strftime('%H%M%S')}_{name}.{ext}"
    if _writer is None:
        _writer = threading.Thread(target=_write, daemon=True)
        _writer.start()
    try:
        _waiting.put_nowait((p, frame.copy(), name, ext, keep))
    except queue.Full:
        return None
    return p


def flush(seconds=5):
    """Before the end: let the last pictures be written."""
    until = time.monotonic() + seconds
    while _waiting.unfinished_tasks and time.monotonic() < until:
        time.sleep(.02)


def _write():
    import cv2
    while True:
        p, frame, name, ext, keep = _waiting.get()
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), frame, [cv2.IMWRITE_JPEG_QUALITY, 80] if ext == "jpg" else [])
            if keep:
                kind = p.parent, name, ext
                if kind not in _kept:   # the ones of earlier runs; looking through the whole folder takes long, so only once
                    _kept[kind] = sorted((q for q in p.parent.glob(f"*_{name}.{ext}") if q != p), key=lambda q: q.stat().st_mtime)
                _kept[kind] = [q for q in _kept[kind] if q != p] + [p]
                for q in _kept[kind][:-keep]:
                    q.unlink(missing_ok=True)
                _kept[kind] = _kept[kind][-keep:]
        except Exception as exc:  # never let debugging crash a run
            get().warning("could not save frame: %s", exc)
        finally:
            _waiting.task_done()

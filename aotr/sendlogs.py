"""Settings and logs of the last runs, packed into one file and sent to the Discord webhook (the button Send logs).

So that they can be passed on from another PC. The link of the webhook never gets into the file, and neither does the
name of the Windows account.
"""
import io
import json
import platform
import re
import time
import zipfile
from pathlib import Path

import cv2

from . import rewards, update
from .config import ROOT

SIZES = (9_500_000, 4_500_000)      # Discord takes at least 10 MB per file; said to be too big: once more, smaller
RUNS, HOURS = 20, 24                # the newest runs, and the pictures of the last day before the newest one
FIRST = re.compile(r"\d{6}_(fail|offline|screen|raw|regions)")      # pictures of when something went wrong
FIRST_MOST = 25                     # the newest ones of these come before all other pictures
UNREAD, UNREAD_MOST = re.compile(r"\d{6}_reward_amounts"), 10       # then these small ones
MORE = ("camera.json", "retries.json", "mission.json", "gui_crash.txt")


def clean(text):
    """Without the link of the webhook and the name of the Windows account."""
    text = rewards.LINK.sub("(webhook link)", text)
    home = str(Path.home())
    for way in {home, home.replace("\\", "\\\\"), home.replace("\\", "/")}:
        if len(way) > 3:
            text = re.sub(re.escape(way), "~", text, flags=re.I)
    return text


def _newest(files):
    """[(time, path)], newest first. A picture can be deleted while we look."""
    found = []
    for p in files:
        try:
            found.append((p.stat().st_mtime, p))
        except OSError:
            pass
    return sorted(found, reverse=True)


def _picture(p):
    """(name, bytes); a PNG as a JPEG, which is a tenth of its size."""
    if p.suffix == ".png" and p.stat().st_size > 300_000:
        picture = cv2.imread(str(p))
        if picture is None:
            return None
        return p.stem + ".jpg", cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
    return p.name, p.read_bytes()


def pack(limit, folder=None, about=""):
    """(zip file as bytes, number of runs, number of pictures), or None when there is no log yet."""
    folder = Path(folder or ROOT / "logs")
    runs = _newest(folder.glob("run_*.log"))[:RUNS]
    if not runs:
        return None
    out, size, pictures, n = io.BytesIO(), 0, 0, 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        def add(name, data, at=None, how=zipfile.ZIP_DEFLATED):
            nonlocal size
            before = out.tell()
            z.writestr(zipfile.ZipInfo(name, time.localtime(at)[:6]), data, compress_type=how)
            size += out.tell() - before + 2 * len(name) + 100     # with its line in the list at the end of the file

        add("info.txt", f"version {update.installed()}\n{about}\n{platform.platform()}, Python {platform.python_version()}\n"
                        f"packed {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        for p in [ROOT / "config.json"] + [folder / name for name in MORE]:
            try:
                add(p.name, clean(p.read_text(encoding="utf-8", errors="replace")))
            except OSError:
                pass
        for i, (at, p) in enumerate(runs):
            try:
                text = clean(p.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                continue
            if i and size + len(text) // 4 > limit // 2:     # half of the room is for the pictures
                break
            add(p.name, text, at)
            n += 1
        since = runs[0][0] - HOURS * 3600
        found = [f for f in _newest((folder / "frames").glob("*.*")) if f[0] >= since and f[1].suffix in (".jpg", ".png", ".txt")]
        first = [f for f in found if FIRST.match(f[1].name)][:FIRST_MOST]
        first += [f for f in found if UNREAD.match(f[1].name)][:UNREAD_MOST]
        for at, p in first + [f for f in found if f not in first]:
            try:
                picture = _picture(p)
            except OSError:
                continue
            if picture is None:
                continue
            if size + len(picture[1]) + 500 > limit:
                break
            add("frames/" + picture[0], picture[1], at, zipfile.ZIP_STORED)
            pictures += 1
    return out.getvalue(), n, pictures


def send(about=""):
    """(what was sent, None) or (None, why not)."""
    url = rewards.link()
    if not url:
        return None, "paste a webhook link first"
    why = None
    for limit in SIZES:
        packed = pack(limit, about=about)
        if packed is None:
            return None, "there are no logs yet"
        data, runs, pictures = packed
        what = f"{runs} run{'s' * (runs != 1)}, {pictures} picture{'s' * (pictures != 1)}"
        why = rewards.send(url, {"username": "AOTR Macro", "allowed_mentions": {"parse": []},
                                 "content": f"Logs of version {update.installed()}: {what}. {about}".strip()},
                           data, f"aotr_logs_{time.strftime('%Y%m%d_%H%M')}.zip", "application/zip", timeout=180)
        if why != rewards.TOO_BIG:
            break
    return (None, why) if why else (what, None)

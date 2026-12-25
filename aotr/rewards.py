"""What a mission gave: the boxes under OBTAINED on the end panel (colour, picture, amount), sent to a Discord webhook.

The link of the webhook is a secret: it lives in webhook.txt next to config.json and never gets into the log.
"""
import json
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import cv2
import numpy as np

from . import amounts, log, vision
from .config import ROOT

LINK_FILE = ROOT / "webhook.txt"
LINK = re.compile(r"https://(?:\w+\.)?discord(?:app)?\.com/api/(?:v\d+/)?webhooks/\d+/[\w-]+/?")
ICONS = Path(__file__).resolve().parent / "reward_icons"     # one picture per reward; the file name is its name
BOXES = (.28, .565, .44, .19)       # where the boxes are, below OBTAINED
PANEL = (.297, .181, .406, .637)    # the whole end panel
STATS = (.36, .32, .28, .18)
TITLE = (.33, .195, .34, .06)       # MISSION COMPLETED or MISSION FAILED
SIZE, GLYPH = 32, 64
# (name, square for the message, colour of the message), worst to best
RARITIES = {"grey": ("Common", "\u2b1c", 0x9AA0AD), "green": ("Uncommon", "\U0001f7e9", 0x64BE54), "blue": ("Rare", "\U0001f7e6", 0x5268BB),
            "purple": ("Epic", "\U0001f7ea", 0x925DBD), "gold": ("Legendary", "\U0001f7e7", 0xE0A526), "red": ("Mythic", "\U0001f7e5", 0xE03131),
            "divine": ("Divine", "\U0001f4a0", 0xB48CFF)}
ORDER = list(RARITIES)
TOO_BIG = "the file is too big for Discord"
FRAGMENT = "Divine Fragment"        # the only thing with a frame from pink to light blue, and only on Freedom


# -- the link ----------------------------------------------------------------
def link():
    try:
        return LINK_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def save_link(text):
    """False when this is no Discord webhook link. Empty = off."""
    text = text.strip()
    if text and not LINK.fullmatch(text):
        return False
    LINK_FILE.write_text(text, encoding="utf-8")
    return True


# -- reading the panel -------------------------------------------------------
def _fragments(part, side):
    """[(x, y, w, h)] of the frames that go from pink on the left to light blue on the right. All others are gold."""
    hsv = cv2.cvtColor(part, cv2.COLOR_BGR2HSV)
    mask = cv2.morphologyEx(cv2.inRange(hsv, (85, 40, 140), (170, 255, 255)), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    out = []
    for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:].tolist():
        if .7 * side < w < 1.3 * side and .85 < w / h < 1.18 and area < .5 * w * h:
            top = hsv[y + 1:y + 4, x:x + w, 0]
            if np.median(top[:, :w // 5]) > 132 and np.median(top[:, -(w // 5):]) < 116:
                out.append((x, y, w, h))
    return out


def boxes(frame):
    """[(x, y, w, h)] in pixels: the gold frames below OBTAINED, in reading order."""
    up = vision.end_higher(frame) or 0      # with a HEAL button below it the panel stands higher
    x0, y0, x1, y1 = vision.region_px(frame.shape, [BOXES[0], BOXES[1] - up, *BOXES[2:]])
    hsv, side, found = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV), .068 * frame.shape[0], []
    # the middle of a frame is paler: on a smaller screen it falls apart there, so then a second look that is less strict
    for least in ((14, 90, 150), (12, 40, 105)):
        for x, y, w, h, _ in cv2.connectedComponentsWithStats(cv2.inRange(hsv, least, (32, 255, 255)))[2][1:].tolist():
            x, y = x0 + x, y0 + y
            if .7 * side < w < 1.3 * side and .85 < w / h < 1.18 and not any(
                    abs(x - a) < .5 * side and abs(y - b) < .5 * side for a, b, _, _ in found):
                found.append((x, y, w, h))
    if found:
        found += [(x0 + x, y0 + y, w, h) for x, y, w, h in _fragments(frame[y0:y1, x0:x1], side)]
    top = min((b[1] for b in found), default=0)
    return sorted(found, key=lambda b: (round((b[1] - top) / side), b[0]))


def rarity(box):
    """The colour of the strip along the bottom of a box."""
    h, w = box.shape[:2]
    line = box[round(.915 * h):round(.935 * h) + 1]
    left, right = (cv2.cvtColor(np.uint8([[np.median(line[:, a:b].reshape(-1, 3), axis=0)]]), cv2.COLOR_BGR2HSV)[0, 0].astype(int)
                   for a, b in ((round(.08 * w), round(.2 * w)), (round(.8 * w), round(.92 * w))))
    if min(left[1], right[1]) > 45 and 128 < left[0] < 170 and 85 < right[0] < 118:
        return "divine"
    strip = np.median(line[:, round(.15 * w):round(.85 * w)].reshape(-1, 3), axis=0)
    hue, sat, _ = cv2.cvtColor(np.uint8([[strip]]), cv2.COLOR_BGR2HSV)[0, 0]
    if sat < 50:
        return "grey"
    return next(name for top, name in ((8, "red"), (35, "gold"), (90, "green"), (125, "blue"), (165, "purple"), (180, "red"))
                if hue <= top)


def icon(box):
    h, w = box.shape[:2]
    return cv2.resize(box[round(.12 * h):round(.68 * h), round(.2 * w):round(.8 * w)], (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def _alike(a, b):
    a, b = (v.astype(np.float32) - v.reshape(-1, 3).mean(axis=0) for v in (a, b))
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))


def _known():
    if not hasattr(_known, "all"):
        _known.all = {p.stem: cv2.imread(str(p)) for p in sorted(ICONS.glob("*.png"))}
    return _known.all


def name_of(box):
    """The name of the known reward that looks the same, or None."""
    this = icon(box)
    best = max(((_alike(this, seen), name) for name, seen in _known().items()), default=(0, None))
    return best[1] if best[0] > .8 else None


def glyphs(box):
    """The characters of the amount at the bottom right, left to right: [(picture, height)], white on black. Empty when
    two of them touch."""
    h, w = box.shape[:2]
    line = box[round(.7 * h):round(.905 * h), round(.06 * w):round(.95 * w)].min(axis=2)
    line = cv2.resize(line, None, fx=400 / h, fy=400 / h, interpolation=cv2.INTER_CUBIC)
    parts = cv2.connectedComponentsWithStats(cv2.inRange(line, 115, 255))[2][1:]
    out = []
    for x, y, pw, ph, area in sorted(parts.tolist()):
        if area < 25:   # dust
            continue
        if pw > 60:     # two digits that touch (not certain then), or the edge of something else
            if ph >= 40:
                return []
            continue
        canvas = np.zeros((GLYPH, GLYPH), np.uint8)
        part = line[y:y + ph, x:x + pw][:GLYPH, :GLYPH]
        canvas[:part.shape[0], (GLYPH - part.shape[1]) // 2:][:, :part.shape[1]] = part
        out.append((canvas, ph))
    return out


def _digits():
    if not hasattr(_digits, "all"):
        with np.load(ICONS / "digits.npz") as f:
            _digits.all = f["pictures"].astype(np.float32), f["digits"]
    return _digits.all


def amount(box, tesseract=None):
    """The number at the bottom right, or None when it is not certain. Our own characters first, else Tesseract."""
    number = amounts.read(box)
    if number is None:
        number = _by_digits(box)
    return _by_tesseract(box, tesseract) if number is None and tesseract is not None else number


def _by_digits(box):
    pictures, digits = _digits()
    text, commas = "", 0
    for picture, high in glyphs(box):
        if high < 25:
            commas += 1
            continue
        if high < 40:    # half a digit
            return None
        v = cv2.GaussianBlur(picture, (0, 0), 1.5).astype(np.float32)
        likes = (pictures * v).sum(axis=(1, 2)) / (np.sqrt((v * v).sum()) + 1e-6)
        best = int(likes.argmax())
        others = likes[digits != digits[best]].max()
        if likes[best] < .85 or likes[best] - others < .02:
            return None
        text += str(digits[best])
    return int(text) if text and commas == (len(text) - 1) // 3 else None


def _by_tesseract(box, tesseract):
    h, w = box.shape[:2]
    line = box[round(.72 * h):round(.895 * h), round(.05 * w):round(.95 * w)].min(axis=2)
    line = cv2.resize(line, None, fx=600 / h, fy=600 / h, interpolation=cv2.INTER_CUBIC)
    votes = []
    for level in (120, 145, 95):    # two of three must agree; the font writes 1 like a capital I
        ink = cv2.copyMakeBorder(255 - cv2.inRange(line, level, 255), 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)
        text = tesseract.image_to_string(ink, config="--psm 7").upper().strip().strip(".,:;'`|_- ")
        text = re.sub(r"[IL|\]\[!]", "1", text).replace("O", "0").replace(" ", "").replace(".", ",")
        if re.fullmatch(r"\d{1,3}(,\d{3})*", text):
            if text in votes:
                return int(text.replace(",", ""))
            votes.append(text)
    return None


def _text(frame, region, scale, tesseract):
    scale *= 1440 / frame.shape[0]
    line = cv2.resize(vision.crop(frame, region).max(axis=2), None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    ink = 255 - cv2.threshold(line, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return tesseract.image_to_string(ink, config="--psm 6").upper()


def stats(frame, tesseract):
    """{"time": "1:37", "titans": 51, "failed": True or "completed": True}, as far as it can be read."""
    text = _text(frame, STATS, 2, tesseract)
    digits = str.maketrans("IL|!O", "11110")
    out = {}
    m = re.search(r"TAKEN\D*?([\dIL|!O:.]{6,})", text)
    clock = re.sub(r"\D", "", m[1].translate(digits)) if m else ""
    if len(clock) == 6:
        out["time"] = f"{int(clock[:2]) * 60 + int(clock[2:4])}:{clock[4:]}"
    m = re.search(r"KILLED\W*([\dIL|!O]{1,3})(?!\w)", text)
    if m:
        out["titans"] = int(m[1].translate(digits))
    title = _text(frame, TITLE, 1, tesseract)
    if "FAIL" in title:
        out["failed"] = True
    elif "COMPL" in title:
        out["completed"] = True
    return out


def read(frame, tesseract):
    """[{"name", "rarity", "amount"}] of everything under OBTAINED. An unknown one has the name None. Gold that is not
    certain has "about" too: the best guess, at most a few percent off, so that a total does not miss a whole mission."""
    out = []
    for x, y, w, h in boxes(frame):
        box = frame[y:y + h, x:x + w]
        color = rarity(box)
        name = FRAGMENT if color == "divine" else name_of(box)
        if name is None:
            log.save_frame(icon(box), f"reward_{color}", keep=20)   # to give it a name later
        out.append({"name": name, "rarity": color, "amount": amount(box, tesseract)})
        if name == "Gold" and out[-1]["amount"] is None:
            guess, fits, _ = amounts.match(box)
            if guess and fits > amounts.FITS:
                out[-1]["about"] = guess
    if any(r["amount"] is None for r in out):
        log.save_frame(vision.crop(frame, BOXES), "reward_amounts", ext="jpg", keep=15)     # to learn to read them
    return out


# -- the message ---------------------------------------------------------------
def duration(seconds):
    """5000 -> "1 h 23 min"."""
    hours, minutes = divmod(int(seconds) // 60, 60)
    return f"{hours} h {minutes} min" if hours else f"{minutes} min"


def message(run, found, facts):
    lines = []
    for r in sorted(found, key=lambda r: -ORDER.index(r["rarity"])):
        name, square, _ = RARITIES[r["rarity"]]
        many = "?" if r["amount"] is None else f"{r['amount']:,}"
        lines.append(f"{square} **{r['name'] or 'Unknown item'}** x{many} ({name})")
    best = max((r["rarity"] for r in found), key=ORDER.index, default="grey")
    top = [f"Time {facts['time']}"] if "time" in facts else []
    top += [f"Titans {facts['titans']}"] if "titans" in facts else []
    head = ["  \u00b7  ".join(top)] if top else []
    head += [f"Macro running for {duration(facts['running'])}"] if "running" in facts else []
    return {"username": "AOTR Macro", "allowed_mentions": {"parse": []}, "embeds": [{
        "title": f"Run {run} {'failed' if facts.get('failed') else 'done'}", "color": RARITIES[best][2],
        "description": "\n".join(head) + "\n\n" + ("\n".join(lines) or "No rewards seen, look at the picture."),
        "image": {"url": "attachment://rewards.jpg"}}]}


def send(url, payload, file=None, name="rewards.jpg", kind="image/jpeg", timeout=20):
    """None = sent, else in a few words why not (never with the link in it). timeout: seconds for the whole upload."""
    if not LINK.fullmatch(url):
        return "the link is not a Discord webhook"
    edge = uuid.uuid4().hex
    parts = [(b'name="payload_json"\r\nContent-Type: application/json', json.dumps(payload).encode())]
    if file is not None:
        parts.append((f'name="files[0]"; filename="{name}"\r\nContent-Type: {kind}'.encode(), file))
    body = b"".join(b"--%s\r\nContent-Disposition: form-data; %s\r\n\r\n%s\r\n" % (edge.encode(), head, data) for head, data in parts)
    body += b"--%s--\r\n" % edge.encode()
    why = "no answer"
    for wait in (2, 10, 30, 0):
        request = urllib.request.Request(url, data=body, headers={
            "Content-Type": f"multipart/form-data; boundary={edge}", "User-Agent": "DiscordBot (aotr-macro, 1.0)"})
        try:
            urllib.request.urlopen(request, timeout=timeout).close()
            return None
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403, 404):
                return "Discord does not know this webhook (any more)"
            if exc.code == 413:
                return TOO_BIG
            why = f"Discord said {exc.code}"
            if exc.code == 429:
                try:
                    wait = min(60, float(exc.headers.get("Retry-After", wait)) + .5)
                except ValueError:
                    pass
            elif exc.code < 500:
                return why
        except Exception as exc:    # no internet right now
            why = f"no connection ({type(exc).__name__})"
        time.sleep(wait)
    return why


class Rewards:
    """Reads and sends in the background: the next mission never waits for it. on_read(run, found, facts) gets the same as
    the message, also without a webhook (the window counts with it, for the strip over the game)."""

    def __init__(self, reader):
        self.reader = reader
        self.on_read = None
        self.log = log.get()
        self.jobs = []

    def wanted(self):
        return bool(link() or self.on_read)

    def report(self, frame, run, running):
        """running = seconds since START."""
        url = link()
        if not self.wanted():
            return
        self.jobs = [j for j in self.jobs if j.is_alive()]
        job = threading.Thread(target=self._job, args=(frame.copy(), run, url, running), daemon=True)
        self.jobs.append(job)
        job.start()

    def _job(self, frame, run, url, running):
        why = None
        try:
            found, facts = read(frame, self.reader.t), {**stats(frame, self.reader.t), "running": running}
            self.log.info("rewards of run %d: %s", run, ", ".join(
                f"{r['name'] or 'unknown'} {r['amount']} {r['rarity']}" for r in found) or "none seen")
            if self.on_read:
                self.on_read(run, found, facts)
            if url:
                jpg = cv2.imencode(".jpg", vision.crop(frame, PANEL), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
                why = send(url, message(run, found, facts), jpg)
        except Exception as exc:
            why = f"{type(exc).__name__}: {exc}"
            why = why.replace(url, "...") if url else why
        if why and not url:
            self.log.warning("rewards not read: %s", why)
        elif why:
            self.log.warning("webhook not sent: %s", why)

    def wait(self, seconds):
        """Before the end: let the last message go out."""
        until = time.monotonic() + seconds
        for job in self.jobs:
            job.join(max(0, until - time.monotonic()))

"""How many RETRYs since the last way back to the menu. Written down, so that STOP, START and an update in between don't
begin at 0 again (the player, 2026-12-23: after 13 missions it still had not gone back to the menu)."""
import json
import time

from . import log

FILE = log.ROOT / "logs" / "retries.json"
MINUTES = 30        # stopped for longer than this: the count begins anew


def load():
    try:
        with open(FILE) as f:
            n, at = json.load(f)
        return max(0, int(n)) if 0 <= time.time() - at < 60 * MINUTES else 0
    except (OSError, ValueError, TypeError):
        return 0


def save(n):
    try:
        FILE.parent.mkdir(exist_ok=True)
        with open(FILE, "w") as f:
            json.dump([n, round(time.time())], f)
    except OSError:
        pass

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config.json"       # the settings of whoever uses it
DEFAULTS = ROOT / "defaults.json"   # what they are in this version; config.json starts as a copy of it


def load(path=None):
    p = Path(path) if path else CONFIG
    if p == CONFIG and not p.exists():
        shutil.copyfile(DEFAULTS, CONFIG)
    with open(p, encoding="utf-8") as fh:
        cfg = json.load(fh)
    keys = cfg.get("keys", {})
    if keys.get("combo_ranges") and not keys.get("skill_ranges"):
        # saved before 1.1.7: the ranges stayed where they were when the order of the skills was changed, so skill 2 was used
        # from 346 high and skill 3 right above the ground (2026-12-22 23:47). Start with the usual ones again.
        keys["combo_ranges"] = []
    use_route(cfg)
    return cfg


def macros(cfg):
    """Names of the macros to choose from."""
    return [name for name in cfg.get("macros", {}) if not name.startswith("_")]


def use_macro(cfg, name):
    """Choose a macro: its settings go into the sections the rest of the program reads."""
    for section in ("mission", "combat"):
        cfg[section].update(cfg["macros"][name].get(section, {}))
    cfg["macro"] = name
    use_route(cfg)


def routes(cfg):
    """The routes of the chosen macro to choose from: {name: its settings}. Empty = this macro has only one way to go."""
    return cfg.get("macros", {}).get(cfg.get("macro"), {}).get("routes") or {}


def use_route(cfg, name=None):
    """Fly this route from now on, without a name the one that is chosen in the settings. What belongs to it is always taken
    from the list of routes, so an update of a route also reaches those who chose it."""
    known = routes(cfg)
    if known:
        name = name if name in known else cfg["combat"].get("route")
        cfg["combat"]["route"] = name if name in known else next(iter(known))
        cfg["combat"].update(known[cfg["combat"]["route"]])


def remember_macro(cfg):
    """The other way round: keep the current settings with the chosen macro, so they are back when it is chosen again."""
    chosen = cfg.get("macros", {}).get(cfg.get("macro"), {})
    for section in ("mission", "combat"):
        for key in chosen.get(section, {}):
            chosen[section][key] = cfg[section][key]


RANGES = "close", "medium", "long"


def skill_range(keys, place):
    """From where the skill at this place of the thunder spear combo (0 = first) is used: "close", "medium" or "long".
    Until one is chosen in the window: close for a skill that hits around us, medium for any other."""
    chosen, combo = keys.get("combo_ranges") or [], keys.get("combat_skills") or []
    if place < len(chosen) and chosen[place] in RANGES:
        return chosen[place]
    return usual_range(keys, combo[place]) if place < len(combo) else "medium"


def usual_range(keys, slot):
    """The range that was last chosen for this skill, else close for a skill that hits around us and medium for any other."""
    mine = (keys.get("skill_ranges") or {}).get(slot)
    return mine if mine in RANGES else "close" if slot in keys.get("near_skills", []) else "medium"


def region_px(frame_shape, frac):
    """[x, y, w, h] fractions -> (x0, y0, x1, y1) pixels inside a frame of shape (H, W, ...)."""
    h, w = frame_shape[:2]
    x, y, rw, rh = frac
    x0, y0 = int(x * w), int(y * h)
    return x0, y0, max(x0 + 1, int((x + rw) * w)), max(y0 + 1, int((y + rh) * h))


def crop(frame, frac):
    x0, y0, x1, y1 = region_px(frame.shape, frac)
    return frame[y0:y1, x0:x1]

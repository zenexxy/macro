"""AOTR macro.

  python main.py run                 farm (Roblox in front, F12 stops)
  python main.py debug-frame         save one screenshot with every region drawn on it + what the macro reads
  python main.py test-image a.png    the same for a saved picture (no Roblox needed)
  python main.py calibrate-camera    measure how far the camera turns per mouse unit
"""
import argparse
import sys
import time

import cv2
import numpy as np

from aotr import capture, config, log, vision
from aotr.combat import Combat
from aotr.config import region_px
from aotr.inputs import Input
from aotr.safety import Safety


def describe(frame, cfg, reader=None):
    vision.set_regions(cfg)
    lines = []
    if reader:
        lines.append(f"screen: {vision.identify(frame, reader)}")
    hud = Combat(cfg, None, None).read_hud(frame)
    lines.append("bars: " + ", ".join(f"{k}={'-' if v is None else f'{v:.0%}'}" for k, v in hud.items()))
    lines.append("skills ready: " + str({s: vision.skill_ready(frame, cfg, s) for s in range(1, 6)}))
    lines.append(f"washed out: {vision.washed_out(frame, cfg)}")
    titans = vision.find_titans(frame, cfg)
    lines.append(f"titans: {len(titans)} " + " ".join(f"({t.cx:.2f},{t.cy:.2f} {t.area:.2%})" for t in titans[:5]))
    # overlay
    out = frame.copy()
    for name, r in cfg["regions"].items():
        if isinstance(r, list) and len(r) == 4:
            x0, y0, x1, y1 = region_px(out.shape, r)
            cv2.rectangle(out, (x0, y0), (x1, y1), (0, 255, 255), 2)
            cv2.putText(out, name, (x0 + 3, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    rf = cfg["regions"]
    for s in range(5):
        x, y, w, h = rf["skill_first"]
        x0, y0, x1, y1 = region_px(out.shape, [x + s * rf["skill_step_x"], y, w, h])
        cv2.rectangle(out, (x0, y0), (x1, y1), (255, 0, 255), 2)
    H, W = out.shape[:2]
    for t in titans:
        bx, by, bw, bh = t.box
        cv2.rectangle(out, (int(bx * W), int(by * H)), (int((bx + bw) * W), int((by + bh) * H)), (0, 0, 255), 3)
    return lines, out


def make_reader(cfg):
    try:
        return vision.Reader(cfg)
    except Exception:
        print("\nTesseract (the text reader) was not found.\n"
              "  1. Install it:   winget install UB-Mannheim.TesseractOCR\n"
              "  2. Close this window, open a NEW cmd window and try again.\n"
              "  3. Still not found? Put the full path of tesseract.exe into config.json -> ocr.tesseract_cmd\n"
              "     (use double backslashes, e.g. C:\\\\Program Files\\\\Tesseract-OCR\\\\tesseract.exe)\n")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["run", "debug-frame", "test-image", "calibrate-camera"])
    ap.add_argument("images", nargs="*")
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = config.load(a.config)
    vision.set_regions(cfg)
    lg = log.setup(cfg["safety"]["log_dir"])

    if a.command == "test-image":
        reader = make_reader(cfg)
        for p in a.images:
            frame = cv2.imread(p)
            lines, out = describe(frame, cfg, reader)
            print(p); [print("  " + l) for l in lines]
            cv2.imwrite(p.rsplit(".", 1)[0] + "_debug.png", out)
        return

    cap = capture.WindowCapture()
    if not cap.refresh():
        sys.exit("No Roblox window found. Start Roblox (windowed or fullscreen, not minimised).")

    if a.command == "debug-frame":
        print("Click into Roblox - the picture is taken in 3 s")
        time.sleep(3)
        frame = cap.grab()
        lines, out = describe(frame, cfg, make_reader(cfg))
        [print(l) for l in lines]
        print("saved:", log.save_frame(frame, "raw"), log.save_frame(out, "regions"))
        log.flush()
        return

    safety = Safety(cfg["safety"]["stop_key"])
    inp = Input(safety, cap)

    if a.command == "calibrate-camera":
        calibrate_camera(cap, inp, safety, cfg)
        return

    reader = make_reader(cfg)
    if reader is None:
        sys.exit("The farm needs Tesseract OCR to read the menus.")
    print("Click into Roblox within 5 s. F12 stops.")
    time.sleep(5)
    from aotr.runner import Runner
    Runner(cfg, cap, inp, safety, reader).run()


def calibrate_camera(cap, inp, safety, cfg):
    """Turn the camera by known mouse units and measure how far the picture moved."""
    from aotr.calibrate import measure
    print("Stand still in a mission with shift lock ON, nothing moving close to you. Click into Roblox; starts in 4 s. F12 stops.")
    time.sleep(4)
    r = measure(cap, inp, safety)
    if r:
        print(f"\nmouse_units_per_pixel = {r[0]:.3f}, mouse_units_per_pixel_y = {r[1]:.3f}   <- put this in config.json combat.mouse_units_per_pixel")
    else:
        print("\nThe picture did not move: is shift lock on and Roblox in front?")


if __name__ == "__main__":
    main()

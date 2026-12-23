"""Leave the game and join it again. A mission can't be reset, so this is the way out of one that never ends (the player,
2026-12-22: not done after 4 minutes -> leave, join again, then the same way as after a lost connection).
Leaving = closing the Roblox window, joining = a Roblox link, as if you had clicked Play on the website."""
import os
import subprocess
import time

from . import capture, log

PLACE = 13379208636     # roblox.com/games/13379208636/Attack-on-Titan-Revolution
LINKS = "roblox://experiences/start?placeId=%d", "roblox://placeId=%d"      # the second one is the old way to write it


def possible():
    """Is there a Roblox on this computer that opens such links? Asked before leaving."""
    if not capture.IS_WINDOWS:
        return False
    import winreg
    try:
        winreg.CloseKey(winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, "roblox"))
        return True
    except OSError:
        return False


def leave(hwnd, safety):
    """Close that Roblox window, like its X. When it doesn't react, end the program. True = it is gone."""
    user32 = capture.user32
    pid = capture.wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, capture.ctypes.byref(pid))
    user32.PostMessageW(hwnd, 0x0010, 0, 0)     # WM_CLOSE
    for i in range(80):
        safety.sleep(.25)
        if not user32.IsWindow(hwnd) or not user32.IsWindowVisible(hwnd):
            return True
        if i == 9 and pid.value:     # it asks "leave?" instead of closing (50 of 50 times), so don't wait long
            log.get().info("  Roblox does not close -> ending it")
            subprocess.run(["taskkill", "/F", "/PID", str(pid.value)], capture_output=True, creationflags=0x08000000)
    return False


def join(place, attempt, cap, safety, seconds=60):
    """Open the game and wait until its window is there and in front. False = nothing came."""
    try:
        os.startfile(LINKS[attempt % 2] % place)
    except OSError as exc:
        log.get().warning("  the link did not open: %s", exc)
        safety.sleep(3)
        return False
    until, pushed = time.monotonic() + seconds, 0
    while time.monotonic() < until:
        safety.progress()
        safety.sleep(1)
        cap.hwnd = None
        if cap.grab() is None:      # not there yet, or still tiny
            continue
        if capture.roblox_in_front(cap.hwnd):
            return True
        pushed += 1
        if pushed % 3 == 0:         # it normally comes to the front by itself
            capture.to_front(cap.hwnd)
    return False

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
    """Close that Roblox window, like its X, then end the program. True = it is gone. Where the window closes at once,
    Roblox goes on running without one, and the link we open next does nothing (3 of 4 times on 2026-12-23, a minute lost
    each time). Where it had to be ended, the next one opened 48 of 48 times."""
    user32 = capture.user32
    pid = capture.wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, capture.ctypes.byref(pid))
    user32.PostMessageW(hwnd, 0x0010, 0, 0)     # WM_CLOSE
    gone = lambda: not user32.IsWindow(hwnd) or not user32.IsWindowVisible(hwnd)
    for i in range(10):     # it often asks "leave?" instead of closing, so don't wait long
        safety.sleep(.25)
        if gone():
            safety.sleep(1)     # the time to save its settings
            break
    if pid.value:
        done = subprocess.run(["taskkill", "/F", "/PID", str(pid.value)], capture_output=True, creationflags=0x08000000)
        if done.returncode == 0:
            log.get().info("  Roblox was still running -> ended it")
        safety.sleep(.5)
    for i in range(60):
        if gone():
            return True
        safety.sleep(.25)
    return False


def join(place, attempt, cap, safety, seconds=None):
    """Open the game and wait until its window is there and in front. False = nothing came. It normally takes 3 to 9
    seconds, so the first try does not wait long; the later ones do, Roblox may be updating itself."""
    seconds = seconds or (30 if attempt == 0 else 60)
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

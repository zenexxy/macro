"""Gets the newest published version from GitHub and puts it in place of this one.

The newest version is whatever is on the main branch of the repository. To publish one: change version.txt, write what is new
into the first line of news.txt, and push both with the rest. The settings of whoever updates stay: config.json is never in
the download, only defaults.json is. What the player changed (= is different from the defaults of the version it came with)
is kept, everything else takes the new defaults. webhook.txt and the logs are not touched.

While the repository is private, GitHub only answers with an access key (a fine-grained token that may only read this one
repository). It is a secret: it lives in github_key.txt, never gets into the log, and only api.github.com ever gets it.
"""
import ast
import io
import json
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import PurePosixPath

from .config import CONFIG, DEFAULTS, ROOT, macros, use_macro

REPO = "zenexxy/macro"
API = "https://api.github.com/repos/{repo}"
KEY_FILE = ROOT / "github_key.txt"
KEY = re.compile(r"(?:github_pat|ghp)_[A-Za-z0-9_]{20,255}")
VERSION_FILE = ROOT / "version.txt"
BACKUP = ROOT / "backup"            # the version before the last update
MINE = {"config.json", "webhook.txt", "github_key.txt", "logs", "backup"}     # never touched, even if a download has them
NEEDED = {"gui.py", "main.py", "version.txt", "defaults.json", "requirements.txt", "aotr/runner.py", "aotr/combat.py"}
MOST = 60_000_000


class UpdateError(Exception):
    """Says in a few words what went wrong."""


class KeyWanted(UpdateError):
    """GitHub does not show the repository: it is private and the access key is missing or wrong."""


def numbers(version):
    """"v1.10.2" -> (1, 10, 2), or None when it is no version."""
    m = re.fullmatch(r"v?(\d+(?:\.\d+){0,3})", version.strip())
    return tuple(int(n) for n in m[1].split(".")) if m else None


def installed():
    try:
        return VERSION_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return "0"


def key():
    try:
        text = KEY_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    return text if KEY.fullmatch(text) else ""


def save_key(text):
    """False when this is no access key. Empty = none."""
    text = text.strip()
    if text and not KEY.fullmatch(text):
        return False
    if text:
        KEY_FILE.write_text(text, encoding="utf-8")
    else:
        KEY_FILE.unlink(missing_ok=True)
    return True


def _get(path, seconds, secret=None):
    secret = key() if secret is None else secret
    request = urllib.request.Request(API.format(repo=REPO) + path, headers={
        "User-Agent": "aotr-macro", "Accept": "application/vnd.github.raw+json"})
    if secret:  # unredirected: the server GitHub sends us to for the download does not get it
        request.add_unredirected_header("Authorization", "Bearer " + secret)
    try:
        with urllib.request.urlopen(request, timeout=seconds) as answer:
            data = answer.read(MOST + 1)
    except urllib.error.HTTPError as exc:
        if exc.code == 401 and secret:
            try:
                return _get(path, seconds, "")     # an old key does not matter once the repository is public
            except KeyWanted:
                raise KeyWanted("GitHub does not take this access key (any more)") from None
        if exc.code == 404:
            raise KeyWanted("this access key can't see the repository" if secret else "GitHub wants an access key") from None
        if exc.code in (403, 429):
            raise UpdateError("GitHub wants a break, try again in an hour") from None
        raise UpdateError(f"GitHub said {exc.code}") from None
    except OSError:
        raise UpdateError("no connection to GitHub") from None
    if len(data) > MOST:
        raise UpdateError("the download is far too big")
    return data


def newest():
    """{"version", "commit", "notes"} of the newest published version when it is newer than this one, else None. Everything is
    then taken from that one commit, so nothing can change between looking and downloading."""
    try:
        commit = json.loads(_get("/commits/main", 15))["sha"]
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError
    except (ValueError, KeyError, TypeError):
        raise UpdateError("GitHub gave an answer that makes no sense") from None
    version = _text(commit, "version.txt")
    there = numbers(version)
    if there is None:
        raise UpdateError(f"the newest version has a strange name ({version[:20]})")
    if there <= (numbers(installed()) or (0,)):
        return None
    try:
        notes = _text(commit, "news.txt")
    except UpdateError:
        notes = ""      # nice to have
    return {"version": version, "commit": commit, "notes": notes}


def _text(commit, name):
    return _get(f"/contents/{name}?ref={commit}", 15).decode("utf-8", "replace").strip()


def unpack(data):
    """{path: content} of the download, checked: complete, nothing outside our folder, and every program file is readable."""
    files = {}
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as package:
            if sum(i.file_size for i in package.infolist()) > 3 * MOST:
                raise UpdateError("the download is far too big")
            for info in package.infolist():
                parts = PurePosixPath(info.filename).parts[1:]    # GitHub puts everything into one folder
                if info.is_dir() or not parts:
                    continue
                if any(p in ("..", "") or "\\" in p or ":" in p for p in parts) or info.filename.startswith("/"):
                    raise UpdateError("the download has a strange file in it")
                if parts[0].lower() not in MINE and not parts[0].startswith("."):
                    files["/".join(parts)] = package.read(info)
    except (zipfile.BadZipFile, EOFError, NotImplementedError, RuntimeError):
        raise UpdateError("the download is broken") from None
    if not NEEDED <= files.keys():
        raise UpdateError("the download is not complete")
    try:
        for name, content in files.items():
            if name.endswith(".py"):
                ast.parse(content)
        json.loads(files["defaults.json"])
    except (SyntaxError, ValueError):
        raise UpdateError("the download is broken") from None
    return files


def merge(base, mine, new):
    """New defaults with what the player changed. base = the defaults that mine started from."""
    out = {}
    for key, value in new.items():
        if key not in mine or key.endswith("comment"):
            out[key] = value
        elif isinstance(value, dict) and isinstance(mine[key], dict):
            before = base.get(key)
            out[key] = merge(before if isinstance(before, dict) else {}, mine[key], value)
        elif key in base and mine[key] == base[key]:
            out[key] = value
        else:
            out[key] = mine[key]
    for key, value in mine.items():
        if key not in new and key not in base:
            out[key] = value    # added by hand
    return out


def install(found):
    """Download, check, keep a copy of the old files, then replace them. Any problem = everything stays as it was."""
    files = unpack(_get(f"/zipball/{found['commit']}", 120))
    if files["version.txt"].decode("utf-8", "replace").strip() != found["version"]:
        raise UpdateError("the download is another version than announced")
    try:
        old = json.loads(DEFAULTS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        old = {}
    try:
        mine = json.loads(CONFIG.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        mine = {}
    settings = merge(old, mine, json.loads(files["defaults.json"]))
    if settings.get("macro") in macros(settings):
        use_macro(settings, settings["macro"])
    files["config.json"] = json.dumps(settings, indent=2, ensure_ascii=False).encode("utf-8")
    try:
        packages_before = (ROOT / "requirements.txt").read_bytes().split()
    except OSError:
        packages_before = []
    existed = []
    try:
        shutil.rmtree(BACKUP, ignore_errors=True)
        for name in files:
            if (ROOT / name).exists():
                (BACKUP / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / name, BACKUP / name)
                existed.append(name)
    except OSError as exc:
        raise UpdateError(f"could not make a backup ({exc.strerror})") from None
    try:
        for name, content in files.items():
            (ROOT / name).parent.mkdir(parents=True, exist_ok=True)
            (ROOT / name).write_bytes(content)
        if files["requirements.txt"].split() != packages_before:
            _packages()
    except (OSError, UpdateError) as exc:
        _undo(files, existed)
        raise exc if isinstance(exc, UpdateError) else UpdateError(f"could not write the files ({exc.strerror})") from None


def _packages():
    """The new version needs other Python packages."""
    quiet = {"creationflags": 0x08000000} if sys.platform == "win32" else {}    # no black window
    try:
        done = subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")],
                              capture_output=True, timeout=600, stdin=subprocess.DEVNULL, **quiet)
    except (OSError, subprocess.TimeoutExpired):
        done = None
    if done is None or done.returncode:
        raise UpdateError("could not install a package it needs")


def _undo(files, existed):
    for name in files:
        try:
            if name in existed:
                shutil.copy2(BACKUP / name, ROOT / name)
            else:
                (ROOT / name).unlink(missing_ok=True)
        except OSError:
            pass


def restart():
    """Open the window again, with the new files. The old one has to close itself."""
    subprocess.Popen([sys.executable, str(ROOT / "gui.py")], cwd=str(ROOT), close_fds=True)

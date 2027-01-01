"""Hand a panorama to caelestia: one slice per monitor, its sky as the theme source.

Each monitor gets its slice through the fork's per-monitor override
(monitors/<name>/shell.json -> background.wallpaper). The full panorama becomes
the global wallpaper, so `caelestia wallpaper -N` builds the colour scheme (and
runs the postHook: kitty, spicetify, OpenRGB), in dark mode. It takes the accent
from its cached thumbnail, so we put one there that shows only the sky.
"""

import contextlib
import fcntl
import hashlib
import json
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

STATE = Path.home() / ".local" / "state" / "skyscape"
RENDERS = STATE / "renders"
BACKUP = STATE / "backup.json"
DISABLED = STATE / "disabled"
DEBUG = STATE / "debug"
MONITOR_CONFIGS = Path.home() / ".config" / "caelestia" / "monitors"
GLOBAL_PATH = Path.home() / ".local" / "state" / "caelestia" / "wallpaper" / "path.txt"
IMAGE_CACHE = Path.home() / ".cache" / "caelestia" / "imagecache"
WALL_CACHE = Path.home() / ".cache" / "caelestia" / "wallpapers"
KEEP = 2  # renders kept on disk: the current one and the one fading out


@dataclass
class Layout:
    monitors: list[tuple[str, int, int]]  # name, x offset in the panorama, width
    width: int
    height: int

    @classmethod
    def detect(cls, scale: int) -> "Layout":
        out = subprocess.run(["hyprctl", "monitors", "-j"], capture_output=True, text=True, check=True).stdout
        mons = sorted(json.loads(out), key=lambda m: m["x"])
        heights = {m["height"] for m in mons}
        if len(heights) != 1:
            raise RuntimeError(f"monitors need the same height for one panorama, got {sorted(heights)}")
        left = mons[0]["x"]
        layout = []
        for m in mons:
            if m["width"] % scale:
                raise RuntimeError(f"{m['name']} width {m['width']} is not a multiple of the pixel scale {scale}")
            layout.append((m["name"], m["x"] - left, m["width"]))
        width = max(x + w for _, x, w in layout)
        return cls(layout, width, heights.pop())


def debug_scene() -> str | None:
    """The scene pinned by `skyscape debug`, or None when following the real sky."""
    try:
        return DEBUG.read_text().strip() or None
    except OSError:
        return None


def set_debug_scene(name: str | None) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    if name:
        DEBUG.write_text(name)
    else:
        DEBUG.unlink(missing_ok=True)


def enabled() -> bool:
    return not DISABLED.exists()


def set_enabled(on: bool) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    if on:
        DISABLED.unlink(missing_ok=True)
    else:
        DISABLED.touch()


@contextlib.contextmanager
def single_instance():
    STATE.mkdir(parents=True, exist_ok=True)
    with open(STATE / "daemon.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("skyscape daemon is already running")
        yield


def _monitor_config(name: str) -> tuple[Path, dict]:
    path = MONITOR_CONFIGS / name / "shell.json"
    try:
        data = json.loads(path.read_text()) or {}
    except (OSError, json.JSONDecodeError):
        data = {}
    return path, data


def _set_override(name: str, wallpaper: str) -> None:
    path, data = _monitor_config(name)
    data.setdefault("background", {})["wallpaper"] = wallpaper
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".skyscape.tmp")
    tmp.write_text(json.dumps(data, indent=4) + "\n")
    tmp.replace(path)


def _backup(layout: Layout) -> None:
    if BACKUP.exists():
        return
    try:
        global_wall = GLOBAL_PATH.read_text().strip()
    except OSError:
        global_wall = ""
    if global_wall.startswith(str(RENDERS)):
        global_wall = ""
    monitors = {}
    for name, _, _ in layout.monitors:
        current = _monitor_config(name)[1].get("background", {}).get("wallpaper", "")
        monitors[name] = "" if current.startswith(str(RENDERS)) else current
    STATE.mkdir(parents=True, exist_ok=True)
    BACKUP.write_text(json.dumps({"global": global_wall, "monitors": monitors}, indent=2))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _set_thumbnail(render: Path, sky: Image.Image) -> None:
    """Have caelestia pick the accent from `sky`. It prefers bright colours, and at night
    only the lit windows are bright: from the whole panorama it would pick their yellow."""
    thumb = WALL_CACHE / _sha(render) / "thumbnail.jpg"  # caelestia only makes one if there is none
    thumb.parent.mkdir(parents=True, exist_ok=True)
    sky.save(thumb, "JPEG")


def _forget(path: Path) -> None:
    """Delete a render and the copies caelestia cached of it."""
    sha = _sha(path)
    for cached in IMAGE_CACHE.glob(f"{sha}@*"):
        cached.unlink(missing_ok=True)
    shutil.rmtree(WALL_CACHE / sha, ignore_errors=True)
    path.unlink(missing_ok=True)


def _prune(keep: int) -> None:
    sets = sorted({p.name.split("_", 1)[0] for p in RENDERS.glob("*.png")})
    for stamp in sets[: max(0, len(sets) - keep)]:
        for p in RENDERS.glob(f"{stamp}_*.png"):
            _forget(p)


def apply(pano: Image.Image, sky: Image.Image | None, layout: Layout) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    with open(STATE / "apply.lock", "w") as lock:  # the daemon and `skyscape debug` may race
        fcntl.flock(lock, fcntl.LOCK_EX)
        _apply(pano, sky, layout)


def _apply(pano: Image.Image, sky: Image.Image | None, layout: Layout) -> None:
    _backup(layout)
    RENDERS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d%H%M%S") + f"{time.time() % 1:.3f}"[2:]
    full = RENDERS / f"{stamp}_panorama.png"
    pano.save(full)
    for name, x, w in layout.monitors:
        part = RENDERS / f"{stamp}_{name}.png"
        pano.crop((x, 0, x + w, layout.height)).save(part)
        _set_override(name, str(part))
    if sky is not None:
        _set_thumbnail(full, sky)
    subprocess.run(["caelestia", "wallpaper", "-N", "-f", str(full)], check=True)
    _prune(KEEP)


def restore() -> None:
    try:
        backup = json.loads(BACKUP.read_text())
    except (OSError, json.JSONDecodeError):
        backup = {"global": "", "monitors": {}}
    for name, wallpaper in backup["monitors"].items():
        _set_override(name, wallpaper)
    if backup["global"]:
        subprocess.run(["caelestia", "wallpaper", "-N", "-f", backup["global"]], check=False)
    BACKUP.unlink(missing_ok=True)
    _prune(0)

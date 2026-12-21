"""The GIF in the README: a few scenes of the year, filmed off-screen with the live wallpaper's
own shader. `skyscape gif` makes it again after a change to the art.

Everything is fixed (dates, place, weather, clock), and nothing is fetched, so a new GIF only
differs where the picture itself does.
"""

import json
import os
import shutil
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from . import live
from . import weather as wx
from .render import render_layers

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "docs" / "scenes.gif"
PLAYER = ROOT / "qml" / "Showcase.qml"

YEAR = 2026  # weekdays decide on fireworks and laundry
PLACE = (47.5, 9.75)  # the sun the scenes were made for
ZONE = "Europe/Vienna"
WIDTH, HEIGHT = 960, 180
SCALE = 2
FPS = 10
SECONDS = 2.6  # per scene

# (scene of `skyscape debug`, seconds into it)
REEL = [
    ("spring-morning", 20),
    ("koinobori", 20),
    ("summer-noon", 20),
    ("summer-storm", 20),
    ("hanabi", 20),
    ("fox-girl", 27),
    ("fog-morning", 20),
    ("concept", 20),
    ("christmas", 20),
    ("snowfall-night", 20),
]
FRAMES = round(FPS * SECONDS)
LENGTH = len(REEL) * FRAMES / FPS


def _start(params: dict, index: int) -> float:
    """When to begin filming. One train crosses the town once in the whole GIF, whatever the
    scene, and leaves as the GIF starts over: the timetable's period is the GIF's length, and
    each scene begins where the one before it left the train. Every other train runs
    leftward, hence the two periods."""
    now = params["time"] % 3600
    wait = (index * FRAMES / FPS - now) % (2 * LENGTH)
    if now + wait + SECONDS > 3600:  # the shader's clock wraps every hour
        wait -= 2 * LENGTH
    return params["time"] + wait


def _scene(index: int, name: str, offset: float, scenes: dict, visits: dict, folder: Path) -> dict:
    at, preset = scenes[name]
    when = datetime.fromisoformat(f"{YEAR}-{at}").astimezone()
    # no space station: its orbit data is downloaded and new every day
    layers = render_layers(when, *PLACE, wx.PRESETS[preset], WIDTH, HEIGHT, houses="detailed", iss=False)
    params, length = layers.params, layers.train.shape[1]
    start = _start(params, index)
    params |= {"visit": visits.get(name, ""), "train_on": True, "train_period": LENGTH,
               "train_speed": (WIDTH + length) / LENGTH}
    folder.mkdir()
    # clouds and passers-by count from rendered_at
    return {"manifest": live.export(layers, folder) | {"rendered_at": start - offset}, "start": start}


def _film(job: dict, folder: Path) -> None:
    """Run the player without a screen; it saves one PNG per frame."""
    qml = shutil.which("qml6") or "/usr/lib/qt6/bin/qml"
    path = folder / "job.json"
    path.write_text(json.dumps(job))
    env = os.environ | {"QT_QPA_PLATFORM": "offscreen", "QT_QUICK_BACKEND": "rhi", "QSG_RHI_BACKEND": "opengl",
                        "QML_XHR_ALLOW_FILE_READ": "1"}
    run = subprocess.run([qml, str(PLAYER), "--", str(path)], env=env, capture_output=True, text=True, timeout=600)
    made, wanted = len(list(Path(job["out"]).glob("*.png"))), len(job["scenes"]) * job["frames"]
    if made != wanted:
        raise SystemExit(f"skyscape gif: {made} of {wanted} frames\n{run.stderr[-2000:]}")


def _nearest(colours: np.ndarray, palette: np.ndarray) -> np.ndarray:
    return np.concatenate([((part[:, None] - palette[None]) ** 2).sum(2).argmin(1)
                           for part in np.array_split(colours, len(colours) // 4096 + 1)])


def _palette(colours: np.ndarray, weight: np.ndarray, size: int = 255) -> np.ndarray:
    """k-means that starts from the colours worst served so far, so odd ones out get a place."""
    picked = [int(weight.argmax())]
    far = ((colours - colours[picked[0]]) ** 2).sum(1)
    while len(picked) < min(size, len(colours)):
        picked.append(int((far * weight).argmax()))
        far = np.minimum(far, ((colours - colours[picked[-1]]) ** 2).sum(1))
    palette = colours[picked]
    for _ in range(12):
        near = _nearest(colours, palette)
        total = np.bincount(near, weight, len(palette))
        for k in range(3):
            mean = np.bincount(near, weight * colours[:, k], len(palette)) / np.maximum(total, 1e-9)
            palette[:, k] = np.where(total > 0, mean, palette[:, k])
    return palette


def _paletted(files: list[Path]) -> list[Image.Image]:
    """One scene's frames in 255 colours of its own, not dithered: noise would hide the
    picture's own checkers, and unchanged pixels must stay equal for the file to stay small.
    Colours count by the root of their area, or the sky takes them all and small things (the
    girl's red hakama) turn brown. Pillow's own palettes do that too."""
    frames = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files]).astype(np.uint32)
    codes = frames[..., 0] << 16 | frames[..., 1] << 8 | frames[..., 2]
    unique, index, counts = np.unique(codes, return_inverse=True, return_counts=True)
    colours = np.stack([unique >> 16, unique >> 8 & 255, unique & 255], 1).astype(np.float64)
    palette = np.round(_palette(colours, np.sqrt(counts))).astype(np.uint8)
    pixels = _nearest(colours, palette.astype(np.float64))[index].reshape(codes.shape).astype(np.uint8)
    out = []
    for frame in pixels.repeat(SCALE, 1).repeat(SCALE, 2):
        image = Image.fromarray(frame)  # greyscale; a palette makes it "P" with the same indices
        image.putpalette(palette.tobytes())
        out.append(image)
    return out


def make(scenes: list[tuple], visits: dict, output: Path = OUTPUT) -> Path:
    """`scenes` and `visits` are __main__'s SCENES and VISITS."""
    os.environ["TZ"] = ZONE  # for the renderer and the player alike
    time.tzset()
    known = {name: (at, preset) for name, at, preset in scenes}
    with tempfile.TemporaryDirectory(prefix="skyscape-gif-") as tmp:
        tmp = Path(tmp)
        out = tmp / "frames"
        out.mkdir()
        job = {"fps": FPS, "frames": FRAMES, "out": str(out),
               "scenes": [_scene(i, name, offset, known, visits, tmp / name) for i, (name, offset) in enumerate(REEL)]}
        _film(job, tmp)
        frames = [f for i in range(len(REEL)) for f in _paletted(sorted(out.glob(f"{i:02}-*.png")))]
        output.parent.mkdir(parents=True, exist_ok=True)
        frames[0].save(output, save_all=True, append_images=frames[1:], duration=1000 // FPS, loop=0, disposal=1)
    return output

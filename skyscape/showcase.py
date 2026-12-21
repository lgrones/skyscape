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
from .render import render_layers, train_x

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "docs" / "scenes.gif"
PLAYER = ROOT / "qml" / "Showcase.qml"

YEAR = 2026  # weekdays decide on fireworks and laundry
PLACE = (47.5, 9.75)  # the sun the scenes were made for
ZONE = "Europe/Vienna"
WIDTH, HEIGHT = 960, 180
SCALE = 2
FPS = 10
SECONDS = 2.5

# (scene of `skyscape debug`, seconds into it), or TRAIN: when a train is halfway across
TRAIN = None
REEL = [
    ("spring-morning", TRAIN),
    ("koinobori", 20),
    ("summer-noon", TRAIN),
    ("summer-storm", 20),
    ("hanabi", 20),
    ("fox-girl", 27),
    ("fog-morning", 20),
    ("concept", TRAIN),
    ("christmas", 20),
    ("snowfall-night", 20),
]


def _start(params: dict, offset: float | None) -> float:
    """Seconds after the scene's moment at which to begin filming."""
    if offset is not None:
        return offset
    middle = (WIDTH - params["train_width"]) / 2
    seconds = np.arange(5, 2 * params["train_period"], 0.5)
    clock = params["time"] % 3600 + seconds + SECONDS / 2
    away = [abs(train_x(t % 3600, WIDTH, params["train_width"], params["train_period"]) - middle)
            if train_x(t % 3600, WIDTH, params["train_width"], params["train_period"]) is not None else 1e9
            for t in clock]
    return float(seconds[int(np.argmin(away))])


def _scene(name: str, offset: float | None, scenes: dict, visits: dict, folder: Path) -> dict:
    at, preset = scenes[name]
    when = datetime.fromisoformat(f"{YEAR}-{at}").astimezone()
    # no space station: its orbit data is downloaded and new every day
    layers = render_layers(when, *PLACE, wx.PRESETS[preset], WIDTH, HEIGHT, houses="detailed", iss=False)
    layers.params["visit"] = visits.get(name, "")
    folder.mkdir()
    manifest = live.export(layers, folder) | {"rendered_at": layers.params["time"]}
    return {"manifest": manifest, "start": layers.params["time"] + _start(manifest, offset)}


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


def _paletted(files: list[Path]) -> list[Image.Image]:
    """One scene's frames in 255 colours of its own, not dithered: noise would hide the
    picture's own checkers, and unchanged pixels must stay equal for the file to stay small."""
    frames = [Image.open(f).convert("RGB") for f in files]
    sample = np.vstack([np.asarray(f) for f in frames[:: max(1, len(frames) // 5)]])
    palette = Image.fromarray(sample).quantize(255, Image.Quantize.MEDIANCUT, kmeans=2, dither=Image.Dither.NONE)
    size = (WIDTH * SCALE, HEIGHT * SCALE)
    return [f.quantize(palette=palette, dither=Image.Dither.NONE).resize(size, Image.Resampling.NEAREST) for f in frames]


def make(scenes: list[tuple], visits: dict, output: Path = OUTPUT) -> Path:
    """`scenes` and `visits` are __main__'s SCENES and VISITS."""
    os.environ["TZ"] = ZONE  # for the renderer and the player alike
    time.tzset()
    known = {name: (at, preset) for name, at, preset in scenes}
    with tempfile.TemporaryDirectory(prefix="skyscape-gif-") as tmp:
        tmp = Path(tmp)
        out = tmp / "frames"
        out.mkdir()
        job = {"fps": FPS, "frames": round(FPS * SECONDS), "out": str(out),
               "scenes": [_scene(name, offset, known, visits, tmp / name) for name, offset in REEL]}
        _film(job, tmp)
        frames = [f for i in range(len(REEL)) for f in _paletted(sorted(out.glob(f"{i:02}-*.png")))]
        output.parent.mkdir(parents=True, exist_ok=True)
        frames[0].save(output, save_all=True, append_images=frames[1:], duration=1000 // FPS, loop=0, disposal=1)
    return output

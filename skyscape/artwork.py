"""The painted panorama as the scene, instead of the procedural one.

Two sources, chosen with `skyscape art original|master`:

  original  art/dusk.png, GPT's 1920 x 360 painting, shown exactly at 4x. The reference.
  master    art/master.png, the cleaned 1920 x 360 version, shown at 4x. It is
            edited in Aseprite (art/master.aseprite); the daemon exports the "master"
            layer to master.png and re-renders whenever the .aseprite file is saved.

For now both are shown as painted: no relighting, no masks. Those come back once the
pixels are right; the first relight attempt is in git (commit 30379a2).
"""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from .apply import STATE
from .render import CLOUD_MARGIN, Layers

ART = Path(__file__).resolve().parent.parent / "art"
ORIGINAL = ART / "dusk.png"
MASTER = ART / "master.png"
MASTER_ASE = ART / "master.aseprite"
SOURCE_FILE = STATE / "art"
SCALES = {"original": 4, "master": 4}
SKY = 0  # palette entry that marks sky in the master (first swatch; transparent in extra layers)
SKY_KEY = (0, 255, 0)
SKY_RAMP = ART / "sky.json"  # clean band colour per row, shown where the master is sky


def available() -> bool:
    return ORIGINAL.exists()


def source() -> str:
    try:
        name = SOURCE_FILE.read_text().strip()
    except OSError:
        name = "original"
    if name == "master" and not MASTER.exists():
        return "original"
    return name if name in SCALES or name == "procedural" else "original"


def set_source(name: str) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    SOURCE_FILE.write_text(name + "\n")


def scale() -> int:
    return SCALES.get(source(), 8)


def path() -> Path:
    return MASTER if source() == "master" else ORIGINAL


def stamp() -> tuple:
    """Changes whenever what is on screen should change: the source or its file."""
    f = path()
    return source(), f.stat().st_mtime_ns if f.exists() else 0


def export_master() -> bool:
    """master.aseprite -> master.png (its "master" layer only). False if nothing to do."""
    if not MASTER_ASE.exists():
        return False
    if MASTER.exists() and MASTER.stat().st_mtime_ns >= MASTER_ASE.stat().st_mtime_ns:
        return False
    exe = shutil.which("aseprite")
    if not exe:
        raise RuntimeError("master.aseprite changed, but aseprite is not installed to export it")
    tmp = MASTER.with_name("master.export.png")
    subprocess.run([exe, "-b", "--layer", "master", str(MASTER_ASE), "--save-as", str(tmp)],
                   check=True, capture_output=True, timeout=60)
    tmp.replace(MASTER)
    return True


LUA_SETUP = """
local spr = app.open(app.params.png)
spr.layers[1].name = "master"
spr:saveAs(app.params.ase)
"""


def make_aseprite() -> None:
    """master.png -> master.aseprite with its one layer named "master" (the layer the daemon
    exports). Further layers (reference, check) are for you and never exported."""
    exe = shutil.which("aseprite")
    if not exe:
        raise SystemExit("aseprite is not installed (yay -S aseprite)")
    script = STATE / "make_master.lua"
    STATE.mkdir(parents=True, exist_ok=True)
    script.write_text(LUA_SETUP)
    subprocess.run([exe, "-b", "--script-param", f"png={MASTER}", "--script-param", f"ase={MASTER_ASE}",
                    "--script", str(script)], check=True, capture_output=True, timeout=60)


def render_layers(width: int, height: int) -> Layers:
    """The chosen source as the base layer; every animated layer empty."""
    img = Image.open(path())
    if img.size != (width, height):
        raise SystemExit(f"{path().name} is {img.size[0]}x{img.size[1]}, the monitors want {width}x{height}")
    rgb = np.asarray(img.convert("RGB"), np.float32) / 255
    if source() == "master":
        sky = np.all(np.abs(rgb - np.array(SKY_KEY) / 255) < 1e-3, -1)  # by colour: any palette order
        ramp = np.asarray(json.loads(SKY_RAMP.read_text()), np.float32) / 255
        rgb = np.where(sky[..., None], ramp[:, None, :], rgb)
    h, w = height, width
    params = {
        "time": 0.0, "cloud_speed": 0.0, "cloud_margin": CLOUD_MARGIN, "wind": 0.0, "rain": 0.0,
        "snow": 0.0, "storm": False, "slant": 1, "darkness": 0.0, "trunks": [], "train_y": -100,
        "train_on": False, "train_period": 240.0, "train_speed": 24.0,
        "precip_color": [0.7, 0.76, 0.88],
    }
    return Layers(
        base=np.dstack([rgb, np.ones((h, w), np.float32)]),
        clouds=np.zeros((h, w + 2 * CLOUD_MARGIN, 4), np.float32),
        leaves=np.zeros((h, w, 4), np.float32),
        fx=np.zeros((h, w, 4), np.uint8),
        alt=np.zeros((h, w, 3), np.float32),
        train=np.zeros((1, 1, 4), np.float32),
        params=params,
    )

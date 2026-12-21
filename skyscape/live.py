"""Hand the layers to the live wallpaper (live/shell.qml), which animates them.

Each update writes a folder of art-resolution PNGs and then swaps
live/current.json to point at it; the QML side watches that file, loads the
new folder in the background and switches over once every image is ready.
"""

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .apply import STATE, Layout
from .render import Layers

LIVE = STATE / "live"
MANIFEST = LIVE / "current.json"
KEEP = 3


def _png(arr: np.ndarray, path, mode: str) -> None:
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8)
    Image.fromarray(arr, mode).save(path, optimize=False, compress_level=1)


def _pack_fx(fx: np.ndarray) -> np.ndarray:
    """Kind, random and level as opaque RGB, with the depth level (0..3) in the kind's upper
    bits. Not in alpha: Qt multiplies the other channels by it, which turned the konbini and
    the tower into house windows that switched off now and then."""
    out = fx[..., :3].copy()
    out[..., 0] += 16 * (fx[..., 3] // 85)
    return out


def export(layers: Layers, folder: Path) -> dict:
    """Save the layers as PNGs into `folder`; returns what the QML side needs to show them."""
    _png(layers.base[..., :3], folder / "base.png", "RGB")  # Qt premultiplies alpha: keep colour safe
    _png(layers.clouds, folder / "clouds.png", "RGBA")
    _png(layers.leaves, folder / "leaves.png", "RGBA")
    _png(_pack_fx(layers.fx), folder / "fx.png", "RGB")
    _png(layers.alt, folder / "alt.png", "RGB")
    _png(layers.train, folder / "train.png", "RGBA")
    sheet = layers.figures if layers.figures is not None else np.zeros((1, 1, 4), np.float32)
    _png(sheet, folder / "figures.png", "RGBA")
    lamps = layers.lamps if layers.lamps is not None else np.zeros((1, 1, 3), np.float32)
    _png(lamps, folder / "lamps.png", "RGB")
    h, w = layers.base.shape[:2]
    return {
        "dir": str(folder),
        "width": w,
        "height": h,
        "cloud_width": layers.clouds.shape[1],
        **layers.params,
        "train_width": layers.train.shape[1],
        "train_height": layers.train.shape[0],
        "sheet_width": sheet.shape[1],
        "sheet_height": sheet.shape[0],
    }


def _lamps_from(lamps_on: bool) -> float:
    """Seconds after this render at which the street lamps come on: soon, when the last render
    still had them off, or long ago. So they flicker on at dusk and not at every restart."""
    try:
        last = json.loads(MANIFEST.read_text())
    except (OSError, ValueError):
        return -1000.0
    dusk = lamps_on and not last.get("lamps_on", True) and time.time() - last.get("rendered_at", 0) < 1800
    return 3.0 if dusk else -1000.0


def write(layers: Layers, layout: Layout, scale: int) -> None:
    LIVE.mkdir(parents=True, exist_ok=True)
    folder = LIVE / (time.strftime("%Y%m%d%H%M%S") + f"{time.time() % 1:.3f}"[2:])
    folder.mkdir()
    manifest = export(layers, folder)
    manifest |= {
        "lamps_from": _lamps_from(manifest.get("lamps_on", False)),
        "scale": scale,
        "monitors": {name: [x // scale, mw // scale] for name, x, mw in layout.monitors},
        "rendered_at": time.time(),
    }
    tmp = MANIFEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest))
    os.replace(tmp, MANIFEST)
    for old in sorted((p for p in LIVE.iterdir() if p.is_dir()), reverse=True)[KEEP:]:
        shutil.rmtree(old, ignore_errors=True)


def clear() -> None:
    MANIFEST.unlink(missing_ok=True)

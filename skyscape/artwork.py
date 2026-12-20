"""The painted panorama (art/dusk.png) as the scene, instead of the procedural one.

Milestone 1: the artwork passes through the pipeline untouched; the live
layers are empty, so the static frame and the live wallpaper both show the
original pixels. Animated parts get peeled off it one at a time later.
"""

from pathlib import Path

import numpy as np
from PIL import Image

from .render import CLOUD_MARGIN, Layers

ART = Path(__file__).resolve().parent.parent / "art"
DUSK = ART / "dusk.png"
SCALE = 4  # 1920 x 360 art onto 7680 x 1440: 640 x 360 per monitor


def available() -> bool:
    return DUSK.exists()


def render_layers(when, width: int, height: int) -> Layers:
    art = np.asarray(Image.open(DUSK).convert("RGB"), np.float32) / 255
    if art.shape[:2] != (height, width):
        raise SystemExit(f"art is {art.shape[1]}x{art.shape[0]}, the monitors want {width}x{height}")
    h, w = art.shape[:2]
    base = np.dstack([art, np.ones((h, w), np.float32)])
    params = {
        "time": when.timestamp(),
        "cloud_speed": 0.0,
        "cloud_margin": CLOUD_MARGIN,
        "wind": 0.0,
        "rain": 0.0,
        "snow": 0.0,
        "storm": False,
        "slant": 1,
        "darkness": 0.0,
        "trunks": [],
        "train_y": -100,
        "train_on": False,
        "train_period": 240.0,
        "train_speed": 24.0,
        "precip_color": [0.7, 0.76, 0.88],
    }
    return Layers(
        base=base,
        clouds=np.zeros((h, w + 2 * CLOUD_MARGIN, 4), np.float32),
        leaves=np.zeros((h, w, 4), np.float32),
        fx=np.zeros((h, w, 4), np.uint8),
        alt=np.zeros((h, w, 3), np.float32),
        train=np.zeros((1, 1, 4), np.float32),
        params=params,
    )

"""What stands on the path, drawn by hand as data (art/foreground.json) to go with the
detailed front row: the fence, the end of a house at the left edge, two bins and the drinks
machine, all at one scale of 20 art px per metre. The poles are in poles.py. `skyscape
houses simple` keeps the generated ones (Lookout.railing, corner_house, bin, vending).
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import frontrow
from .canvas import FRONT, SOLID, UP, VENDING, WINDOW, Canvas

DATA = Path(__file__).resolve().parent.parent / "art" / "foreground.json"
# all in render.RIM_SKIP: the art has its own light edges
FENCE_DEPTH, HOUSE_DEPTH, PROP_DEPTH = 0.06, 0.055, 0.045
DEPTHS = {"fence": FENCE_DEPTH, "house": HOUSE_DEPTH, "bins": PROP_DEPTH, "vending": PROP_DEPTH}
RAIL = 150  # top row of the fence, where the cat sits
SHAPED = 0.8  # erand of the drinks machine's display: its colours are final, no bloom on top of them
# erand of the house's windows: someone is home downstairs all evening, upstairs only for a while
WINDOWS = {"windowLower": 0.05, "windowUpper": 0.4}
WINDOW_GLOW = 0.58  # they are large, and the bloom adds up: brighter, the curtains wash out


@lru_cache(maxsize=1)
def data() -> dict:
    return frontrow.load(DATA)


def draw(c: Canvas, thing: str, snowy: bool = False):
    """Paint one object: fence, house, bins or vending."""
    palette, lit = data()["palette"], data()["litPalette"]
    obj = next(o for o in data()["objects"] if o["id"] == thing)
    c.z, c.t = DEPTHS[thing], SOLID
    for layer in obj["drawOrder"]:
        pixels = {(x, y): name for name, rects in obj["layers"][layer].items()
                  for x0, y0, w, h in rects for y in range(y0, y0 + h) for x in range(x0, x0 + w)}
        window = WINDOWS.get(layer)
        for (x, y), name in pixels.items():
            up = snowy and window is None and layer not in ("display", "lattice") and (layer != "rails" or y == RAIL) and (
                (x, y - 1) not in pixels or (name.startswith("roof") and name != "roof.deep"))
            kind = 0 if name not in lit else WINDOW if window is not None else VENDING
            glow = WINDOW_GLOW if kind == WINDOW else 1 / 1.15  # render.shade turns lights up by 1.15
            c.px(x, y, frontrow.albedo(palette[name], up), normal=UP if up else FRONT, kind=kind,
                 rand=0.0 if not kind else window if window is not None else SHAPED,
                 ecol=tuple(v * glow for v in lit[name]) if kind else (0, 0, 0))


def eave() -> tuple:
    """(x0, x1, row under the roof, size, depth) of the house, as scene.eaves wants it."""
    house = next(o for o in data()["objects"] if o["id"] == "house")
    x, y, w, h = house["layers"]["structure"]["roof.deep"][0]
    return x, x + w, y + h, 2.0, HOUSE_DEPTH


def light() -> np.ndarray:
    """(h, w, 3): what the lit drinks machine adds around it, to be screened over the picture."""
    spec, (w, h) = data()["vendingLight"], data()["canvas"]
    colour = np.array([int(spec["color"][i : i + 2], 16) for i in (1, 3, 5)], np.float32) / 255
    dark = np.ones((h, w, 3), np.float32)
    for shape in spec["shapes"]:
        x, y, rw, rh = shape["rect"]
        dark[y : y + rh, x : x + rw] *= 1 - colour * shape["opacity"]
    return 1 - dark

"""The two power poles and their street lamps, drawn by hand as data (art/poles.json) to go
with the detailed front row; same rectangles as the houses. `skyscape houses simple` keeps
the generated poles (Lookout.utility_pole).

The poles go on the main canvas. The light of the lamps is a layer of its own (light()),
because it falls on the passers-by too, which only the live wallpaper knows: nested flat
shapes screened over the finished picture, not the bloom other lights get.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import frontrow
from .canvas import FRONT, LAMP, SOLID, UP, Canvas
from .weather import Weather

DATA = Path(__file__).resolve().parent.parent / "art" / "poles.json"
DEPTH = 0.09  # marks them for render.RIM_SKIP: the art has its own light edges
STREET = 0.8  # erand of the lamps' glass, which tells them from the other lamps (also in the shader)
HOLDS_SNOW = ("pole", "transformer", "crossarm", "lamp")


def _rgb(colour: str) -> tuple:
    return tuple(int(colour[i : i + 2], 16) for i in (1, 3, 5))


@lru_cache(maxsize=1)
def data() -> dict:
    d = json.loads(DATA.read_text())
    for name in ("palette", "litPalette"):
        d[name] = {k: _rgb(v) for k, v in d[name].items()}
    return d


def draw(c: Canvas, snowy: bool = False) -> list[tuple]:
    """Paint the poles; returns where the wires sit on each: (far, near)."""
    d = data()
    c.z, c.t = DEPTH, SOLID
    for pole in d["poles"]:
        pixels = {}
        for layer in d["drawOrder"]:
            for name, rects in pole["layers"][layer].items():
                for x0, y0, w, h in rects:
                    pixels |= {(x, y): (layer, name) for y in range(y0, y0 + h) for x in range(x0, x0 + w)}
        for (x, y), (layer, name) in pixels.items():
            up = snowy and layer in HOLDS_SNOW and (x, y - 1) not in pixels
            lit = d["litPalette"].get(name)
            c.px(x, y, frontrow.albedo(d["palette"][name], up), normal=UP if up else FRONT,
                 kind=LAMP if lit else 0, rand=STREET if lit else 0.0,
                 # render.shade turns every light up by 1.15
                 ecol=tuple(v / 1.15 for v in lit) if lit else (0, 0, 0))
    return [(tuple(p["farWire"]), tuple(p["nearWire"])) for p in d["poles"]]


def light(weather: Weather) -> np.ndarray:
    """(h, w, 3): what the lit lamps add, to be screened over the picture. The cones hardly
    show in clear air; rain, snow and fog catch the light."""
    spec = data()["light"]
    air = spec["coneWeatherFactor"]["fog" if weather.fog else "rainOrSnow" if weather.rain or weather.snow else "clear"]
    w, h = data()["canvas"]
    dark = np.ones((h, w, 3), np.float32)  # what is left after each shape: 1 - screen
    colour = np.array(_rgb(spec["color"]), np.float32) / 255
    for pole in data()["poles"]:
        for name, rects in pole["light"].items():
            opacity = spec["opacity"][name] * (air if name.startswith("cone") else 1)
            shape = np.zeros((h, w), bool)
            for x, y, rw, rh in rects:
                shape[y : y + rh, x : x + rw] = True
            dark[shape] *= 1 - colour * opacity
    return 1 - dark


def light_starts() -> int:
    """The first column any lamp lights. The drinks machine's light is left of it."""
    return min(r[0] for p in data()["poles"] for rects in p["light"].values() for r in rects)

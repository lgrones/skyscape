"""The detailed front row: 21 houses drawn by hand as data (art/front-row.json).

The file holds rectangles in absolute art pixels, by palette colour name, in layers. Its
colours are what the houses look like in plain daylight, so they are divided by GAIN to
get the albedo the renderer lights like everything else. `skyscape houses simple` goes
back to the generated houses in scene.py.
"""

import json
from functools import lru_cache
from pathlib import Path


from .apply import STATE
from .canvas import FRONT, LAMP, SIGN, SOLID, UP, WINDOW, Canvas, norm

DATA = Path(__file__).resolve().parent.parent / "art" / "front-row.json"
STYLE_FILE = STATE / "houses"
STYLES = ("detailed", "simple")

DEPTH = 0.32  # just beyond render.RIM_NEAR: the art has its own rim light, a second one would double it
# what the renderer's light does to a white wall on an overcast morning, the light the art
# was matched in. It is bluer than this, (0.557, 0.62, 0.69); taking all of that out would
# turn the cream walls orange on a sunny day
GAIN = (0.585, 0.62, 0.655)
# the path is raised and the houses stand on lower ground behind it: rows the art moves down,
# the last of them hidden by the path's edge. From 6 on the railing cuts the upstairs windows
DROP = 4
GROUND_FLOOR = 158  # first row below the band between the floors
GROUND_SHADE = 0.86  # a little darker down there, so the fox girl's white sleeves and tail stand out
GLOW = 0.82  # the bloom brightens lit windows again; at full strength their detail washes out
ROOF = norm((0, -0.75, 0.55))
HEMI = 1.3  # render.shade gives surfaces facing up this much more sky light; the art has it painted in
CATCHES_SNOW = ("ac.top", "hedge.light", "plant.light")  # besides the roofs


def style() -> str:
    try:
        name = STYLE_FILE.read_text().strip()
    except OSError:
        name = STYLES[0]
    return name if name in STYLES else STYLES[0]


def set_style(name: str) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    STYLE_FILE.write_text(name + "\n")


def load(path: Path) -> dict:
    """A file of rectangles, its palettes turned from hex into (r, g, b)."""
    d = json.loads(path.read_text())
    for name in ("palette", "litPalette"):
        d[name] = {k: tuple(int(v[i : i + 2], 16) for i in (1, 3, 5)) for k, v in d.get(name, {}).items()}
    return d


@lru_cache(maxsize=1)
def data() -> dict:
    return load(DATA)


def albedo(color, up: bool = False) -> tuple:
    """What a surface must reflect to come out as `color` in the light the art was matched in."""
    return tuple(v / g / (HEMI if up else 1) for v, g in zip(color, GAIN))


def fits(width: int, height: int) -> bool:
    """The art is drawn for one canvas size, three monitors wide."""
    return [width, height] == data()["canvas"]


# In the art the konbini stands on the middle screen (x 572-621). The five houses to its right
# move up into its place, which frees the same width on the right screen: the konbini lights
# that one, as the tower does the middle and the vending machine the left.
STORE_WIDTH = 50
MOVED_UP = tuple(f"house-{n}" for n in range(14, 19))
KONBINI = (790, 790 + STORE_WIDTH)


def _moved(b: dict, dx: int, dy: int) -> dict:
    def shift(layer):
        return {name: [[x + dx, y + dy, w, h] for x, y, w, h in rects] for name, rects in layer.items()}

    return b | {
        "wallX": [x + dx for x in b["wallX"]],
        "ridgeX": [x + dx for x in b["ridgeX"]],
        "ridgeY": b["ridgeY"] + dy,
        "eaveY": b["eaveY"] + dy,
        "layers": {name: shift(layer) for name, layer in b["layers"].items()},
        "windows": [shift(w) for w in b["windows"]],
    }


def _reroofed(b: dict) -> dict:
    """The house with its roof rebuilt. In the art every roof has another shape: ends that
    don't match, one without any slope on the left, edges in uneven steps. Here they are all
    hip roofs with the same clean slope, two pixels out for one down, on both sides: the left
    end catches the light, the right one lies in shade. Height and colours stay."""
    top, bottom = b["ridgeY"], b["eaveY"]
    left, right = b["wallX"]
    if left < 20:  # the outermost house goes on behind the balcony
        left -= 40
    layers = {name: {k: [r for r in rects if not (k.startswith("roof") and r[1] < bottom)] for k, rects in layer.items()}
              for name, layer in b["layers"].items()}
    colour = next(k for k, rects in b["layers"]["structure"].items()
                  if k.startswith("roof") and any(r[1] < bottom for r in rects)).split(".")[0]
    tiles = {}

    def put(tone, x, y):
        if x >= 0:
            tiles.setdefault(f"{colour}.{tone}", []).append([x, y, 1, 1])

    for y in range(top, bottom):
        inset, down = 2 * (bottom - 1 - y), y - top
        x0, x1 = left + inset, right - inset
        lit, shade = x0 + 2 + down // 2, x1 - 2 - round(down * 0.7)  # where the front slope begins and ends
        for x in range(x0, x1 + 1):
            course = down % 2 == 0  # the shadow below a row of tiles, broken by the joints
            joint = (x + down) % 5 == 0
            if y == top:
                tone = "rim" if x < x1 - 1 else "dark"
            elif x < x0 + 2:
                tone = "rim"
            elif x > x1 - 2:
                tone = "deepest"
            elif x < lit:
                tone = "base" if course else "light"
            elif x > shade:
                tone = "deepest" if course and not joint else "dark"
            elif course:
                tone = "base" if joint else "dark"
            else:
                tone = "light" if x < lit + (x1 - x0) // 4 and (x + down) % 5 else "base"
            put(tone, x, y)
    layers["structure"] = tiles | {k: tiles.get(k, []) + rects for k, rects in layers["structure"].items()}
    slope = 2 * (bottom - 1 - top)
    return b | {"layers": layers, "ridgeX": [max(left + slope, 0), right - slope]}


@lru_cache(maxsize=1)
def houses() -> list[dict]:
    """The houses to draw; the konbini between them is city.konbini."""
    return [_reroofed(_moved(b, -STORE_WIDTH if b["id"] in MOVED_UP else 0, DROP)) for b in data()["buildings"]]


def eaves() -> list[tuple]:
    """(x0, x1, first wall row, size, depth) as scene.eaves wants them, for snow and icicles."""
    return [(b["wallX"][0] - 1, b["wallX"][1] + 2, b["eaveY"] + 1, 1.0, DEPTH) for b in houses()]


def doors() -> list[tuple]:
    """(x, width, top, base) of every wooden door, found by its lit left edge."""
    found = []
    for b in houses():
        for x, y, w, h in b["layers"]["structure"].get("wood.light", []):
            if w == 1 and h in (11, 12):  # taller ones are timber cladding
                found.append((x, 5, y, y + h))
    return found


def _paint(c: Canvas, rects_by_color: dict, kind=0, rand=0.0):
    """Draw one layer. With a kind, the colours that have a lit version give light."""
    palette, lit = data()["palette"], data()["litPalette"]
    for name, rects in rects_by_color.items():
        up = name.startswith("roof") or name in CATCHES_SNOW
        normal = (ROOF if name.startswith("roof") else UP) if up else FRONT
        glows = kind if name in lit else 0
        for x, y, w, h in rects:
            c.rect(x, y, x + w, y + h, albedo(palette[name], up), normal=normal, kind=glows, rand=rand, ecol=tuple(v * GLOW for v in lit.get(name, (0, 0, 0))))


def draw(c: Canvas, rng, christmas=False, laundry=0.0, laundry_canvas: Canvas | None = None, buildings=None):
    """Paint the row. `laundry` is the share of balconies with washing out; it goes on its
    own canvas (the leaves layer) when there is one, so it sways in the wind."""
    c.z, c.t = DEPTH, SOLID
    washing = laundry_canvas if laundry_canvas is not None else c
    washing.z, washing.t = DEPTH, SOLID
    for b in houses() if buildings is None else buildings:
        layers = b["layers"]
        hang = rng.random() < laundry
        for layer in data()["drawOrder"]:
            if layer == "windows":
                for window in b["windows"]:
                    # low numbers light early and stay on; there are many windows, so a few
                    # stay dark even in the evening
                    _paint(c, window, WINDOW, rng.uniform(0, 0.95))
            elif layer == "laundry":
                if hang:
                    _paint(washing, layers.get(layer, {}))
            elif layer == "christmas":
                if christmas:
                    for name, rects in layers.get(layer, {}).items():
                        for r in rects:  # each bulb blinks on its own
                            _paint(c, {name: [r]}, SIGN, ((r[0] * 37) % 45) / 100)
            else:
                _paint(c, layers.get(layer, {}), LAMP if layer == "lamp" else 0, 0.5)
    ground_floor = GROUND_FLOOR + DROP
    low = c.depth[ground_floor:] == c.depth.dtype.type(DEPTH)
    c.alb[ground_floor:][low] *= GROUND_SHADE  # the paint, not the light: sunlight comes in steps

"""The garden trees behind the fence, drawn by hand as data (art/garden-trees.json) to go
with the detailed front row; same rectangles as the houses. Five broadleaf trees change with
the season, five evergreens (black pines and camphors) stay. `skyscape houses simple` keeps
its generated crowns (Lookout.treeline).

They stand on the lower ground behind the raised path, so its edge hides their feet.
Branches and evergreens go on the main canvas and stand still. Twigs and crowns go on the
leaves layer, tagged TWIG: the live wallpaper sways those by a pixel at most.
"""

import json
from functools import lru_cache
from pathlib import Path

from . import frontrow
from .canvas import FRONT, SOLID, TWIG, UP, Canvas

DATA = Path(__file__).resolve().parent.parent / "art" / "garden-trees.json"
# before the houses, and past render.RIM_NEAR: the art has its own light edges
DEPTH = 0.315
EVERGREEN_DEPTH = 0.3125  # in front of the broadleaf trees; exact in binary, scene.bush_depth compares with it
FORK = 157  # broadleaf wood above this row is limbs, whose top edges hold snow
# The art was made when the konbini stood on the middle screen. This camphor would hide half
# of it now, so it stands where the evergreen before it did, just left of the shop.
MOVED = {"evergreen-4": -30}


def season(month: int) -> str:
    return ("winter" if month in (12, 1, 2) else "spring" if month in (3, 4)
            else "autumn" if month in (10, 11) else "summer")


@lru_cache(maxsize=1)
def data() -> dict:
    d = json.loads(DATA.read_text())
    for group in ("barkPalettes", "leafPalettes"):
        d[group] = {name: {k: tuple(int(v[i : i + 2], 16) for i in (1, 3, 5)) for k, v in colours.items()}
                    for name, colours in d[group].items()}
    return d


def _pixels(shapes: list[tuple[dict, dict]], dx=0, dy=0) -> dict:
    """(x, y) -> (colour name, colour) of rectangles painted in order, down to the path's edge."""
    out = {}
    for rects_by_colour, palette in shapes:
        for name, rects in rects_by_colour.items():
            for x0, y0, w, h in rects:
                for y in range(y0 + dy, min(y0 + dy + h, data()["pathTopY"])):
                    for x in range(x0 + dx, x0 + dx + w):
                        out[x, y] = name, palette[name]
    return out


def _leaves_up(pixels: dict, snowy: bool):
    """Which leaf pixels face up. With snow lying that is more than the outline: two rows of
    it, and the top of every light clump, or the crowns stay green between white roofs."""
    lit = ("leaf.rim", "leaf.light")

    def up(x, y, name):
        if not name.startswith("leaf"):
            return False
        above = pixels.get((x, y - 1))
        if above is None or not snowy:
            return above is None
        return (x, y - 2) not in pixels or (name in lit and above[0] not in lit)
    return up


def _paint(to: Canvas, pixels: dict, tag, depth, holds_snow):
    to.t, to.z = tag, depth
    for (x, y), (name, colour) in pixels.items():
        up = holds_snow(x, y, name)
        to.px(x, y, frontrow.albedo(colour, up), normal=UP if up else FRONT)
    to.t = SOLID


def draw(c: Canvas, leaves: Canvas | None, month: int, sun_x: float = -1.0, snowy: bool = False, moved: dict = MOVED):
    """Paint the trees for a month. The bark is lit from the left; for a tree with the sun to
    its right, the light and shaded sides change places."""
    d, crowns = data(), data()["seasons"][season(month)]
    loose = leaves if leaves is not None else c
    drop = d["treeDropY"]
    for tree in d["trees"]:
        bark = dict(d["barkPalettes"]["tree"])
        if sun_x > tree["trunkX"]:
            bark["bark.light"], bark["bark.shade"] = bark["bark.shade"], bark["bark.light"]
        wood = _pixels([(tree["branches"], bark)], dy=drop)
        # a twig behind a branch would show when it sways
        twigs = {at: v for at, v in _pixels([(tree["twigs"], bark)], dy=drop).items() if at not in wood}
        _paint(loose, twigs, TWIG, DEPTH, lambda x, y, name: False)
        _paint(c, wood, SOLID, DEPTH, lambda x, y, name: y < FORK + drop and (x, y - 1) not in wood)
    for tree, leaf in zip(d["trees"], crowns or []):
        crown = _pixels([(clump, d["leafPalettes"][leaf]) for clump in tree["crownClumps"]], dy=drop)
        _paint(loose, crown, TWIG, DEPTH, _leaves_up(crown, snowy))
    for tree in d["evergreens"]:
        palette = d["barkPalettes"]["pine"] | d["leafPalettes"][tree["species"]]
        shape = _pixels([(tree["shape"], palette)], dx=moved.get(tree["id"], 0))
        _paint(c, shape, SOLID, EVERGREEN_DEPTH, _leaves_up(shape, snowy))

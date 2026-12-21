"""The bare trees of winter, drawn by hand as data (art/winter-trees.json) to go with the
detailed front row; same format as the houses. The other seasons keep their generated
crowns (Lookout.tree_crown), and so does `skyscape houses simple` (Lookout.bare_tree).

Branches go on the main canvas and stand still. Twigs go on the leaves layer, tagged TWIG,
so the live wallpaper can sway them by a pixel without bending the trunk.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import frontrow
from .canvas import FRONT, SOLID, TWIG, UP, Canvas

DATA = Path(__file__).resolve().parent.parent / "art" / "winter-trees.json"
DEPTH = 0.315  # before the houses, behind the bushes, and past render.RIM_NEAR: it has its own light
FORK = 157  # rows above this are limbs, whose top edges hold snow
# The art has four trees. The konbini's move to the right screen left room for a fifth: the
# first one again, mirrored, before a blank wall (at 555, its generated place, the trunk
# would stand in a doorway).
EXTRA, EXTRA_OLD = ("tree-1", 605), 555


def _mirrored(tree: dict, x: int) -> dict:
    """The tree turned around and moved to x, still lit from the left."""
    swap = {"bark.light": "bark.shade", "bark.shade": "bark.light"}
    turn = x + tree["trunkX"]
    layers = {
        layer: {swap.get(name, name): [[turn - rx - w + 1, y, w, h] for rx, y, w, h in rects]
                for name, rects in colors.items()}
        for layer, colors in tree["layers"].items()
    }
    return tree | {"id": tree["id"] + "-mirrored", "trunkX": x, "replacesOldTreeAtX": EXTRA_OLD, "layers": layers}


@lru_cache(maxsize=1)
def data() -> dict:
    return frontrow.load(DATA)


@lru_cache(maxsize=1)
def trees() -> list[dict]:
    first = next(t for t in data()["trees"] if t["id"] == EXTRA[0])
    return data()["trees"] + [_mirrored(first, EXTRA[1])]


def place(x: float) -> float:
    """Where the generated tree at x stands in the other seasons: on the trunk of its bare
    version, so a tree keeps its place all year."""
    return next((t["trunkX"] for t in trees() if abs(t["replacesOldTreeAtX"] - x) < 2), x)


def draw(c: Canvas, leaves: Canvas | None, sun_x: float = -1.0, only=None):
    """Paint the trees. The bark is lit from the left; for a tree with the sun to its right,
    the light and shaded sides change places."""
    for tree in trees() if only is None else only:
        palette = dict(data()["palette"])
        if sun_x > tree["trunkX"]:
            palette["bark.light"], palette["bark.shade"] = palette["bark.shade"], palette["bark.light"]
        wood = np.zeros((c.h, c.w), bool)
        for rects in tree["layers"]["branches"].values():
            for x, y, w, h in rects:
                wood[y : y + h, x : x + w] = True
        for layer in data()["drawOrder"]:
            twigs = layer == "twigs"
            to = leaves if twigs and leaves is not None else c
            to.z, to.t = DEPTH, TWIG if twigs else SOLID
            for name, rects in tree["layers"][layer].items():
                bright, dim = frontrow.albedo(palette[name]), frontrow.albedo(palette[name], up=True)
                for x0, y0, w, h in rects:
                    for y in range(y0, y0 + h):
                        for x in range(x0, x0 + w):
                            if twigs and wood[y, x]:
                                continue  # behind a branch, or it would show when it sways
                            top = not twigs and y < FORK and not wood[y - 1, x]
                            to.px(x, y, dim if top else bright, normal=UP if top else FRONT)
            to.t = SOLID

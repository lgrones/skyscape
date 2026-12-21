"""The city behind the detailed front row, drawn by hand as data: four planes of buildings,
landmarks, viaduct and train (art/city.json, art/train.json) and Tokyo Tower with its light
schemes (art/tower.json). Seen straight ahead, so every building shows the side that faces
the middle. `skyscape houses simple` keeps the generated city (Lookout.city).

Each step of the drawing order becomes one flat sheet of colours, made once per process.
"""

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import frontrow
from .canvas import BEACON, FRONT, LAMP, SIGN, SOLID, UP, VENDING, WINDOW, Canvas, norm

ART = Path(__file__).resolve().parent.parent / "art"

# far to near; the front row stands at frontrow.DEPTH
DEPTHS = {"skyline": 0.5, "TOWER": 0.48, "far": 0.46, "middle": 0.44, "chimney": 0.43, "landmarksMiddle": 0.425,
          "TRAIN": 0.42, "catenary": 0.4, "viaduct": 0.39, "near": 0.36, "landmarksNear": 0.35}
TOWER_DEPTH = DEPTHS["TOWER"]
# The temple's trees, clumps of leaves (middle x, y, half width, half height) from back to
# front. In the art they are straight-sided blocks, which read as a green building.
TEMPLE_TREES = ((364, 131, 5, 4), (357, 134, 5, 4), (361, 139, 7, 5), (355, 142, 5, 4),
                (391, 135, 3, 5), (393, 130, 5, 4), (400, 134, 5, 4), (396, 139, 7, 5), (403, 142, 4, 3))
# How much lower the taller small houses stand than in the art, by their left edge
HOUSE_DROP = {86: 3, 226: 3, 249: 3, 274: 1, 329: 4, 430: 3, 455: 3, 488: 3,
              563: 1, 595: 3, 618: 3, 783: 6, 848: 4, 943: 2}
# and how far some move sideways, so that no roof covers the end of the next one
HOUSE_SHIFT = {455: -2, 488: 2, 618: 2}
LANTERNS = (370, 385)  # left edges of the temple's paper lanterns, beside its doors
LANTERN = 0.45  # their erand, which tells them from other lamps
WINDOW_GLOW = 0.9  # the bloom brightens them again
LIT_SHARE = 0.8  # so that about 60% of the windows are lit in the evening (render.WINDOW_SHARE)
STORE_SIGN = 0.7  # erand of the department store's signs, which go out when it closes (render.light_state)
TEMPLE_ROOF = ("lm.temple.light", "lm.temple.base", "lm.temple.dark")
CARRY = 0.25  # how much better light carries through the haze than walls (render.air_light)
# where families fly their carp: pole tops beside the front houses
CARP_POLES = ((169.5, 120.0), (355.5, 119.0), (574.5, 122.0))


@lru_cache(maxsize=1)
def data() -> dict:
    d = frontrow.load(ART / "city.json")
    for mark in d["landmarks"]:
        if mark["id"] == "temple":
            for name in [n for n in mark["layers"]["structure"] if n.startswith("lm.green")]:
                del mark["layers"]["structure"][name]
            mark["layers"]["trees"] = _temple_trees()
            _hang_lanterns(mark["layers"]["structure"], d)
    _lower_catenary(d["objects"]["catenary"]["rects"])
    for plane in d["planes"]:
        for b in plane["buildings"]:
            if _is_house(b):
                _deepen_house(b, d["palette"])
        # the art goes from the middle outwards, whatever the size: bigger buildings and trees
        # cut off the ends of the small houses' roofs. The houses stand in front now.
        plane["buildings"].sort(key=lambda b: 2 if _is_house(b) else _is_tree(b))
        if plane["id"] == "near":
            # the buildings behind end at row 136: a hedge closes the gaps below that
            plane["buildings"][:0] = [
                {"x": x, "w": 40, "topY": 135, "windows": [],
                 "rects": {"green.base": [[x, 135, 40, 2]], "green.deep": [[x, 137, 40, 14]]}}
                for x in range(0, d["canvas"][0], 40)]
    return d


@lru_cache(maxsize=1)
def tower() -> dict:
    return frontrow.load(ART / "tower.json")


def _hex(colour: str) -> np.ndarray:
    return np.array([int(colour[i : i + 2], 16) for i in (1, 3, 5)], np.float64)


def _temple_trees() -> dict:
    """Round clumps in the art's three greens: lit from the upper left, dark underneath, and
    dark down to where the front roofs hide them."""
    leaves = {}
    for i, (cx, cy, rx, ry) in enumerate(TEMPLE_TREES):
        for y in range(cy - ry, 151):
            for x in range(cx - rx, cx + rx + 1):
                u, v = (x - cx) / (rx + 0.3), (y - cy) / (ry + 0.3)
                ragged = ((x * 7 + y * 13 + i * 5) % 5) * 0.06  # leaves, not a disc
                if u * u + v * v < 1.05 - ragged:
                    tone = v + 0.45 * u + ragged
                    leaves[x, y] = "light" if tone < -0.55 else "base" if tone < 0.35 else "deep"
                elif v > 0 and abs(u) < 0.75:
                    leaves[x, y] = "deep"
    out = {}
    for (x, y), tone in leaves.items():
        out.setdefault("lm.green." + tone, []).append([x, y, 1, 1])
    return out


def _hang_lanterns(structure: dict, d: dict):
    """Two red paper lanterns under the temple's eaves, alight from dusk to dawn, and a stone
    base: in the art the building behind shows below the temple."""
    d["palette"] |= {"lantern.rim": (52, 40, 48), "lantern.light": (214, 88, 66), "lantern.base": (176, 56, 50)}
    d["litPalette"] |= {"lantern.light": (255, 216, 142), "lantern.base": (255, 142, 78)}
    structure |= {"concrete.light": [[366, 142, 25, 1]], "concrete.shade": [[366, 143, 25, 8]],
                  "lantern.rim": [], "lantern.base": [], "lantern.light": []}
    for x in LANTERNS:
        structure["lantern.rim"] += [[x, 131, 2, 1], [x, 136, 2, 1]]
        structure["lantern.base"].append([x + 1, 132, 1, 4])
        structure["lantern.light"].append([x, 132, 1, 4])


def lanterns(c: Canvas) -> np.ndarray:
    return (c.ekind == LAMP) & np.isclose(c.erand, LANTERN)


def lantern_glow(c: Canvas) -> np.ndarray:
    """Warm light of the lanterns on the temple's front and steps. The roof keeps it in: as
    round halos in the dark the two would look like a pair of eyes."""
    out = np.zeros((c.h, c.w, 3), np.float32)
    x0, x1, y0, y1 = 364, 393, 130, 143
    ys, xs = np.mgrid[y0:y1, x0:x1]
    far = np.min([np.hypot(xs - x - 0.5, (ys - 134) * 0.7) for x in LANTERNS], axis=0)
    strength = np.select([far <= 3.2, far <= 5.6], [0.32, 0.2], 0.12)
    temple = np.isclose(c.depth[y0:y1, x0:x1], DEPTHS["landmarksNear"]) & (xs > 367) & (xs < 389)
    strength = strength * (temple & ~lanterns(c)[y0:y1, x0:x1])
    out[y0:y1, x0:x1] = strength[..., None] * np.array([1.0, 0.6, 0.32])
    return out


def _is_house(b: dict) -> bool:
    return any(name.startswith("tile.") for name in b["rects"])


def _is_tree(b: dict) -> bool:
    return all(name.startswith("green.") for name in b["rects"])


def _deepen_house(b: dict, palette: dict):
    """Redraw a small house at the depth of the bigger buildings around it. In the art its side
    wall is 0 to 3 px wide and the roof one flat colour. Like the others it shows the side that
    faces the middle of the panorama: the right one, in shade, or the left one, lit."""
    drop = HOUSE_DROP.get(b["x"], 0)
    b["topY"] += drop
    b["x"] += HOUSE_SHIFT.get(b["x"], 0)
    for window in b["windows"]:
        window[1] += drop + 1  # the roof is a row higher than in the art
    x, w, top = b["x"], b["w"], b["topY"]
    tile = next(n for n in b["rects"] if n.startswith("tile."))
    wall = next(n for n in b["rects"] if n.endswith(".base")).split(".")[0]
    right = x + w / 2 < 480
    side = 5 if w >= 20 else 4

    def tone(name, factor, new):
        palette[new] = tuple(min(255, v * factor) for v in palette[name])
        return new

    course = tone(tile, 0.86, tile + ".course")
    hip = tone(tile, 0.72, tile + ".shade") if right else tone(tile, 1.2, tile + ".lit")
    flank = f"{wall}.shade" if right else f"{wall}.lit"
    eave = tone(f"{wall}.base", 0.8, wall + ".eave")
    flank_eave = tone(flank, 0.8, flank + ".eave")
    out = {}

    def put(name, x0, y0, w0, h0):
        if w0 > 0 and x0 + w0 > 0:  # the outermost house starts left of the picture
            out.setdefault(name, []).append([x0, y0, w0, h0])

    corner = x + w - 1 - side if right else x + 1 + side  # first column of the side / of the front
    # a gentle slope and a short ridge: the art's steep roofs with a wide flat top look sawn off
    slope = 7 if w >= 20 else 5
    end = x + w - slope if right else x + slope  # where the ridge ends and the hip runs down from
    put("metal.light", x + slope, top, w - 2 * slope, 1)
    for k in range(5):
        inset = round(slope * (4 - k) / 5)
        y, x0, x1 = top + 1 + k, x + 1 + inset, x + w - inset
        put("metal.light", x0 - 1, y, 1, 1)
        edge = round(end + (corner - end) * (k + 1) / 6)
        if right:
            put(tile, x0, y, edge - x0, 1)
            put(hip, edge, y, x1 - edge, 1)
        else:
            put(hip, x0, y, edge - x0, 1)
            put(tile, edge, y, x1 - edge, 1)
        if k % 2:  # rows of tiles
            a, z = (x0 + 1, edge) if right else (edge + 1, x1)
            for i in range(a + k // 2 * 2, z, 4):
                put(course, i, y, min(3, z - i), 1)
    put("metal.deep", x, top + 6, w, 1)
    front, back = (x + 1, corner) if right else (corner, x + w - 1)
    wall_top, bottom = top + 7, 151
    put(f"{wall}.base", front, wall_top, back - front, bottom - wall_top)
    put(f"{wall}.light" if right else f"{wall}.line", front, wall_top, 1, bottom - wall_top)
    side_x = corner if right else x + 1
    put(flank, side_x, wall_top, side, bottom - wall_top)
    put(eave, front, wall_top, back - front, 1)
    put(flank_eave, side_x, wall_top, side, 1)
    n = len(b["windows"])
    for i, window in enumerate(b["windows"]):
        window[0] = front + round((back - front - 3 * n) * (i + 1) / (n + 1)) + 3 * i
        put("window", *window)
        put(f"{wall}.light", window[0], window[1] + window[3], window[2], 1)  # the sill
    b["rects"] = out


def _lower_catenary(rects: dict):
    """The masts end 2 px lower than in the art, where they towered over the 4 px train: the
    arm is their top now, the wire right below it, one row clear of the train's roof."""
    top = min(r[1] for r in rects["catenary.mast"])
    for r in rects["catenary.mast"]:
        if r[1] == top:
            r[1], r[3] = top + 2, r[3] - 2
        else:  # the arm
            r[1] = top + 2
    for r in rects["catenary.line"]:
        r[1] = top + 3


# --- sheets -------------------------------------------------------------------


@dataclass
class Sheet:
    mask: np.ndarray  # (h, w): what this step covers
    rgb: np.ndarray  # (h, w, 3), 0..255, daylight colours
    up: np.ndarray  # tops of buildings and roofs: they hold snow
    haze: np.ndarray
    middle: np.ndarray  # the column in the middle of each pixel's building, for its haze colour
    window: np.ndarray  # number of the window a pixel belongs to, or -1
    lit: np.ndarray  # (h, w, 3): colour of a landmark's lights, 0 for none
    windows: int = 0


def _sheet() -> Sheet:
    w, h = data()["canvas"]
    return Sheet(np.zeros((h, w), bool), np.zeros((h, w, 3), np.float32), np.zeros((h, w), bool),
                 np.zeros((h, w), np.float32), np.zeros((h, w), np.int16), np.full((h, w), -1, np.int32),
                 np.zeros((h, w, 3), np.float32))


def _paint(s: Sheet, groups: dict, haze: float, windows=(), palette=None, lit=None):
    """One object on top of what the sheet has."""
    palette = palette or data()["palette"]
    own, roof = np.zeros_like(s.mask), np.zeros_like(s.mask)
    for name, rects in groups.items():
        for x, y, w, h in rects:
            at = np.s_[max(y, 0) : y + h, max(x, 0) : x + w]
            own[at] = True
            roof[at] = name.startswith("tile.") or name in TEMPLE_ROOF
            s.rgb[at] = palette[name]
            s.lit[at] = (lit or {}).get(name, (0, 0, 0))
            s.window[at] = -1
    if not own.any():
        return
    columns = np.flatnonzero(own.any(0))
    above = np.vstack([np.zeros((1, own.shape[1]), bool), own[:-1]])
    s.mask |= own
    s.up[own] = (roof | ~above)[own]
    s.haze[own] = haze
    s.middle[own] = (columns[0] + columns[-1]) // 2
    for x, y, w, h in windows:
        s.window[y : y + h, max(x, 0) : x + w] = s.windows
        s.windows += 1


@lru_cache(maxsize=1)
def sheets() -> list[tuple[str, Sheet]]:
    """Every step of the drawing order but the train and the clock's hands."""
    d, out = data(), []
    planes = {p["id"]: p for p in d["planes"]}
    for step in d["drawOrder"]:
        s = _sheet()
        if step == "TRAIN":
            continue
        if step == "TOWER":
            for zone in tower()["drawOrder"]:
                _paint(s, tower()["zones"][zone], tower()["haze"], palette=tower()["palette"])
            s.up[:] = False  # steel lattice, no snow
        elif step in planes:
            for b in planes[step]["buildings"]:  # in this order: from the middle outwards
                _paint(s, b["rects"], planes[step]["haze"], b["windows"])
        elif step.startswith("landmarks"):
            for mark in d["landmarks"]:
                if "landmarks" + mark["plane"].capitalize() == step:
                    _paint(s, mark["layers"].get("trees", {}), mark["haze"])
                    _paint(s, mark["layers"]["structure"], mark["haze"], mark["windows"], lit=d["litPalette"])
        else:
            _paint(s, d["objects"][step]["rects"], d["objects"][step]["haze"])
            if step == "catenary":
                s.up[:] = False
        out.append((step, s))
    return out


def _put(c: Canvas, mask, rgb, normal=FRONT):
    c.alb[mask] = rgb / 255
    c.nrm[mask] = norm(normal)
    c.depth[mask] = c.z
    c.occ[mask] = 1
    c.tag[mask] = SOLID
    c.ekind[mask] = 0
    c.erand[mask] = 0


def draw(c: Canvas, when: datetime, snowy: bool = False, christmas_light=None):
    """Paint the city. `christmas_light(dx, row)` gives the tower's lights while it's dressed
    as a Christmas tree; otherwise the scheme of the day lights it."""
    evening = when - timedelta(hours=6)  # one pattern of lit windows from morning to morning
    rng = np.random.default_rng([11, evening.year, evening.timetuple().tm_yday])
    spec = data()["windowLight"]
    colours = np.array([_hex(v) for v in spec["colors"]])
    c.carry = CARRY
    for step, s in sheets():
        c.z = DEPTHS[step]
        m, up = s.mask, s.mask & s.up & snowy
        flat = np.array(frontrow.GAIN, np.float32)
        _put(c, m, s.rgb[m] / flat)
        _put(c, up, s.rgb[up] / flat / frontrow.HEMI, UP)
        c.air[m], c.air_x[m] = s.haze[m], s.middle[m]
        if s.windows:
            w = s.window >= 0
            rand = np.minimum(rng.random(s.windows) / LIT_SHARE, 1)
            colour = colours[rng.choice(len(colours), s.windows, p=spec["weights"])]
            c.ekind[w], c.erand[w] = WINDOW, rand[s.window[w]]
            c.ecol[w] = colour[s.window[w]] / 255 * WINDOW_GLOW
            # wide ones have a halo, which is part of the picture and would stay without them
            c.steady[w] = np.bincount(s.window[w], minlength=s.windows)[s.window[w]] > 3
        lit = s.mask & s.lit.any(-1)
        if lit.any():
            c.ekind[lit], c.erand[lit] = SIGN, STORE_SIGN
            c.ecol[lit] = s.lit[lit] / 255 / 1.15
            for name in ("lm.clock.face", "lantern.light", "lantern.base"):
                burning = lit & (s.lit == data()["litPalette"][name]).all(-1)
                c.ekind[burning], c.erand[burning] = LAMP, LANTERN if name.startswith("lantern") else 0.5  # all night
        if step == "TOWER":
            _light_tower(c, when, christmas_light)


def windows(c: Canvas) -> np.ndarray:
    return (c.ekind == WINDOW) & (c.depth > DEPTHS["landmarksNear"] - 0.005)


def clock() -> tuple[int, int]:
    """Middle of the school clock's face. Its hands move live (skyscape.frag, clock_hands)."""
    return tuple(next(m for m in data()["landmarks"] if m["id"] == "school")["clock"]["center"])


def clock_hands(hour: float) -> dict:
    """{(dx, dy): how much of the face's light is left} for a local time in hours. The long hand
    is paler and moves every five minutes, the short one knows eight directions."""
    minute, short = 2 * np.pi * np.floor(hour % 1 * 12 + 0.5) / 12, 2 * np.pi * hour / 12
    out = {}
    for angle, length, left in ((minute, 2.0, 0.5), (minute, 0.9, 0.5), (short, 1.2, 0.2), (0, 0, 0.2)):
        out[int(np.floor(np.sin(angle) * length + 0.5)), int(np.floor(0.5 - np.cos(angle) * length))] = left
    return out


# --- tower --------------------------------------------------------------------


def scheme(when: datetime) -> str:
    """How the tower is lit, by the real one's calendar. Christmas is not here: that light is
    scene.christmas_tower."""
    md = (when.month, when.day)
    if (10, 1) <= md <= (10, 3):
        return "pinkRibbon"
    if when.weekday() == 5 and 20 <= when.hour < 22:
        return "veilRainbow"  # the Diamond Veil, on Saturday evenings
    return "landmarkSummer" if (7, 7) <= md < (10, 1) else "landmarkWinter"


@lru_cache(maxsize=8)
def tower_light(name: str) -> dict:
    """{(x, y): (r, g, b)} of the lit tower."""
    t = tower()
    s, tones = t["schemes"][name], t["lighting"]["tones"]
    bottom, top = _hex(s["flood"][0]), _hex(s["flood"][-1])
    out = {}

    def flood(y):
        k = (t["baseY"] - y) / (t["baseY"] - t["topY"])
        return bottom * (1 - k) + top * k

    def put(x, y, colour):
        out[x, y] = tuple(int(v) for v in np.floor(np.minimum(255, colour) + 0.5))

    for x, y in t["body"]:  # a dim glow between the legs makes it one solid shape
        put(x, y, flood(y).astype(float) * s["body"] * s["level"])
    for zone in t["drawOrder"]:
        for name_, rects in t["zones"][zone].items():
            tone_name = name_.split(".")[1]
            for x0, y0, w, h in rects:
                for y in range(y0, y0 + h):
                    if zone in ("mainDeck", "topDeck"):
                        colour = _hex(s.get("topDeck", s["decks"]) if zone == "topDeck" else s["decks"])
                        tone = tones["decks"][tone_name]
                    else:
                        colour, tone = flood(y), tones["structure"][tone_name]
                        if zone == "antenna" and "antenna" in s:
                            colour, tone = _hex(s["antenna"]), max(tone, 0.9)
                        elif zone == "antenna":
                            tone *= tones["antennaFactor"]
                    for x in range(x0, x0 + w):
                        put(x, y, colour.astype(float) * tone * s["level"])
    for row, colour in zip(t["tiers"], s.get("dots", [])):
        for x, y in row:
            put(x, y, _hex(colour))
    for x, y, colour, _ in s.get("points", []):
        put(x, y, _hex(colour))
    return out


def _zones() -> dict:
    """{(x, y): zone} of the whole tower, the gaps between its legs included."""
    t = tower()
    out = {(x, y): "body" for x, y in t["body"]}
    for zone in t["drawOrder"]:
        out |= {(x, y): zone for rects in t["zones"][zone].values() for x0, y0, w, h in rects
                for y in range(y0, y0 + h) for x in range(x0, x0 + w)}
    return out


@lru_cache(maxsize=1)
def tower_shade() -> dict:
    """{(x, y): level} of the shading that gives the Christmas light its depth: bright left
    edge, dark right one, the far legs darker still. The other schemes have theirs painted in."""
    d = json.loads((ART / "tower-depth.json").read_text())
    return {(x, y): d["levels"][name] for name, rects in d["rects"].items()
            for x0, y0, w, h in rects for y in range(y0, y0 + h) for x in range(x0, x0 + w)}


def _shaded(colour, level: dict, light: bool) -> tuple:
    k = level["highlight"]
    f = level["light" if light else "steel"]
    return tuple(v * g * (1 - k) + w * k for v, g, w in zip(colour, f, (255, 238, 214)))


def _light_tower(c: Canvas, when: datetime, christmas_light):
    if christmas_light:
        zones = _zones()
        ring = max(y for (_, y), zone in zones.items() if zone == "topDeck")  # the lower row of the top deck
        light = {}
        for (x, y), zone in zones.items():
            if zone in ("legs", "shaft", "body"):
                zone = "steel"
            elif zone == "topDeck":
                zone = "ring" if y == ring else "top"
            dx, row = x - tower()["x"], y - tower()["topY"]
            light[x, y] = _shaded(christmas_light(dx, row, zone), tower_shade()[x, y], zone != "steel" or (dx + row) % 2 == 0)
    else:
        light = tower_light(scheme(when))
    for (x, y), colour in light.items():
        c.ekind[y, x], c.erand[y, x] = LAMP, 0.5  # steady
        c.depth[y, x] = TOWER_DEPTH  # also between the legs, where by day the sky shows
        c.ecol[y, x] = np.array(colour, np.float32) / 255 / 1.15  # render.shade turns lights up by 1.15
    x, y = tower()["beacons"][0]
    c.ekind[y, x], c.ecol[y, x] = BEACON, np.array((255, 70, 60), np.float32) / 255


def is_tower(c: Canvas) -> np.ndarray:
    return c.depth == c.depth.dtype.type(TOWER_DEPTH)


def tower_glow(c: Canvas, when: datetime) -> np.ndarray:
    """(h, w, 3) to screen over the sky, hills and skyline: hard steps around the lit tower."""
    h, w = c.depth.shape
    out = np.zeros((h, w, 3), np.float32)
    ys, xs = np.array([(y, x) for x, y in _zones()]).T
    r = max(step["radius"] for step in tower()["lighting"]["glow"])
    y0, y1, x0, x1 = ys.min() - r, ys.max() + r + 1, xs.min() - r, xs.max() + r + 1
    gy, gx = np.mgrid[y0:y1, x0:x1]
    near = np.sqrt(((gy[..., None] - ys) ** 2 + (gx[..., None] - xs) ** 2).min(-1))
    dark = np.ones(near.shape, np.float32)
    for step in tower()["lighting"]["glow"]:
        dark[near <= step["radius"]] *= 1 - step["opacity"]
    behind = c.depth[y0:y1, x0:x1] > TOWER_DEPTH + 1e-3
    colour = _hex(tower()["schemes"][scheme(when)]["glow"]) / 255
    out[y0:y1, x0:x1] = ((1 - dark) * behind)[..., None] * colour
    return out


# --- train --------------------------------------------------------------------


def train(cars: int = 4) -> tuple:
    """(canvas, y, depth) of the train as it runs to the right: the shader mirrors it."""
    d = frontrow.load(ART / "train.json")
    size = d["carWidth"]
    c = Canvas(cars * size, d["height"])
    c.tag[:] = 0  # SKY: see-through
    c.z, c.a = DEPTHS["TRAIN"], d["haze"]
    c.carry = 1.0
    for i in range(cars):
        kind = "headRight" if i == cars - 1 else "headLeft" if i == 0 else "middle"
        for name, rects in d["cars"][kind].items():
            lit = d["litPalette"].get(name)
            for x, y, w, h in rects:
                c.rect(i * size + x, y, i * size + x + w, y + h, frontrow.albedo(d["palette"][name]),
                       kind=(WINDOW if name == "window" else LAMP) if lit else 0, rand=0.0,
                       ecol=tuple(v / 1.15 for v in lit) if lit else (0, 0, 0))
    return c, d["topY"], c.z


# --- konbini ------------------------------------------------------------------


OPEN = 0.9  # erand of the konbini's lights: by day it's as painted, at night its colours are final
# the sign as it always was, by day and lit; the art's own green and blue are stronger
STRIPES = {"stripe.green": ((52, 160, 104), (122, 208, 178)), "stripe.white": ((240, 242, 238), (234, 244, 246)),
           "stripe.blue": ((56, 104, 196), (152, 202, 240))}
KONBINI_GLASS = 0.92  # at full strength the shop is the brightest thing in the picture


def konbini(c: Canvas, x: int, snowy: bool = False):
    """The convenience store, its left edge at column x. At the scale of the houses beside it,
    5 px per metre, and low enough that its sign shows between two rails of the fence."""
    d = frontrow.load(ART / "konbini.json")
    c.z, c.t, c.a = frontrow.DEPTH, SOLID, 0.0
    dx = x - d["x"][0]
    pixels = {(px + dx, py): name for layer in d["drawOrder"] for name, rects in d["layers"][layer].items()
              for x0, y0, w, h in rects for py in range(y0, y0 + h) for px in range(x0, x0 + w)}
    for (px, py), name in pixels.items():
        day, lit = d["palette"][name], d["litPalette"].get(name)
        if name in STRIPES:
            day, lit = STRIPES[name]
        elif lit:
            lit = tuple(v * KONBINI_GLASS for v in lit)
        up = snowy and (px, py - 1) not in pixels
        c.px(px, py, frontrow.albedo(day, up), normal=UP if up else FRONT, kind=VENDING if lit else 0,
             rand=OPEN if lit else 0.0, ecol=tuple(v / 1.15 for v in lit) if lit else (0, 0, 0))

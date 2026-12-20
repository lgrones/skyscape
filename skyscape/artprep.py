"""Make the master from GPT's 1920 x 360 painting: the painting itself, cleaned.

GPT's painting is fine in shape and shading; its noise is a speckle of nearly
identical colours (it uses 96, many a hair apart). Merging those near-duplicates
leaves the walls flat and every edge, window and tile where GPT put it. (A 960
grid can't hold its detail: snapped, the train and window rows break.)

The sky is keyed: palette entry 0 (pure green) is sky, so the master is its own
sky mask. On screen each green pixel shows its row's clean painted band colour
(art/sky.json); later the live sky replaces it. Paint green to make a pixel sky.

The palette comes in groups by use (art/palette.png): sky key, darkest lines,
buildings, ground, hills and haze, sunset light, lights, painted sky.

    skyscape art init     writes art/master.png (+ .aseprite); refuses over uncommitted edits
    skyscape art check    writes art/check.png, marking lone pixels to look at
"""

import json
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from .artwork import ART, MASTER, MASTER_ASE, ORIGINAL, SKY_KEY, SKY_RAMP, make_aseprite

LUMA = np.array([0.3, 0.59, 0.11])
MERGE = 16  # colours closer than this (weighted RGB distance) become one
HORIZON, CLOUD_LINE = 212, 164  # rows: the hill line, and the lowest painted cloud above Fuji

# GPT's cables fade in and out; they are redrawn as clean 2-px lines through the rows
# measured along them. (x range, points) per span, upper cable then lower cable; the
# upper one ends at the crossarm tips, the lower one runs on under the arm to the pole.
CABLE_INDEX = 65  # the painting's cable colour
HARDWARE = ((180, 270), (1695, 1790))  # columns of each pole's crossarm and transformer
CABLES = [
    ((0, 188), [(0, 43), (60, 38), (120, 33), (180, 27)]),
    ((262, 1706), [(280, 27), (520, 32), (760, 37), (1000, 39), (1240, 35), (1480, 29), (1640, 23)]),
    ((1778, 1920), [(1800, 24), (1840, 28), (1900, 33)]),
    ((0, 216), [(0, 53), (60, 49), (120, 43), (180, 37)]),
    ((232, 1734), [(280, 37), (520, 44), (760, 49), (1000, 51), (1240, 47), (1480, 41), (1640, 34)]),
    ((1750, 1920), [(1800, 33), (1840, 38), (1900, 43)]),
]

# What each of the painting's colours is used for, measured from where it sits in the
# picture and how warm and bright it is. Indices are the painting's own palette entries.
GROUPS = [
    ("darkest: cables, outlines, trees, fence", [65, 64, 60, 63, 56, 58, 68, 57, 54, 71]),
    ("buildings: walls and roofs", [13, 18, 12, 95, 6, 11, 16, 7, 5, 74, 81, 8, 17, 73, 78, 4, 85, 10, 14,
                                    80, 91, 86, 94, 24, 83, 49]),
    ("ground and street objects: path, curb, vending machine", [19, 93, 38]),
    ("hills and haze", [23, 45, 25, 89, 62, 87, 42, 90, 72, 33, 34, 75, 43]),
    ("sunset light: glow, lit rims and edges", [35, 26, 27, 41, 40, 32, 29, 46, 28, 31, 30, 39]),
    ("lights: lit windows, lamps, signs", [77, 69, 67, 76, 84, 88, 47, 79, 61, 44, 92]),
    ("painted sky: only for edge pixels", [53, 51, 55, 50, 52, 0, 1, 3, 9, 2, 15, 37, 20, 48, 59, 66, 22, 36,
                                           82, 21, 70]),
]


class Painting:
    def __init__(self):
        im = Image.open(ORIGINAL)
        self.idx = np.asarray(im)
        self.pal = np.asarray(im.getpalette()[: 3 * 96], np.float32).reshape(-1, 3)
        self.luma = self.pal @ LUMA


def merged(p: Painting) -> np.ndarray:
    """Painting index -> the index that stands for it. Most-used colours stand for the rest."""
    count = np.bincount(p.idx.ravel(), minlength=96)
    group = {i: g for g, (_, ids) in enumerate(GROUPS) for i in ids}
    reps, out = [], np.arange(96)
    for i in np.argsort(-count, kind="stable"):
        near = [(float(np.sqrt((((p.pal[i] - p.pal[r]) * [1.0, 1.3, 0.8]) ** 2).sum())), r) for r in reps
                if group[r] == group[i]]  # never merge across uses: a window stays a window
        near = [n for n in near if n[0] < MERGE]
        if near:
            out[i] = min(near)[1]
        else:
            reps.append(int(i))
    return out


def _grow(seed, allowed):
    while True:
        g = seed.copy()
        g[1:] |= seed[:-1]
        g[:-1] |= seed[1:]
        g[:, 1:] |= seed[:, :-1]
        g[:, :-1] |= seed[:, 1:]
        g &= allowed
        if (g == seed).all():
            return seed
        seed = g


def sky_mask(p: Painting):
    """The painting's sky, and the clean band colour of each row.

    The painted sky is one exact colour per row band. A pixel is sky when it matches
    the band of its row (or a near one) and connects to the open sky; painted clouds
    and the moon (warm, bright, above Fuji's peak) count as sky. Below the cloud line
    the horizon glow is told apart from the purple hills by being warmer (r > b).
    GPT's light fringe around cables and poles is sky, and so is anything left
    floating (cloud shadows), unless it hangs on to the city, the hills or the corner
    house; the poles and their cables do.
    """
    idx = p.idx
    h, w = idx.shape
    rgb = p.pal[idx] / 255
    lum = rgb @ LUMA
    ramp = np.zeros(h, int)
    for y in range(h):
        if y < HORIZON + 20:
            ok = np.ones(w, bool) if y < CLOUD_LINE else rgb[y, :, 0] > rgb[y, :, 2]
            ramp[y] = np.bincount(idx[y][ok], minlength=96).argmax() if ok.any() else ramp[y - 1]
        else:
            ramp[y] = ramp[y - 1]
    near = np.zeros((h, w), bool)
    for d in range(-3, 4):
        band = p.pal[ramp[np.clip(np.arange(h) + d, 0, h - 1)]] / 255
        near |= np.abs(rgb - band[:, None, :]).max(-1) < 0.03
    cloud = (rgb[..., 0] > rgb[..., 2]) & (lum > 0.5)
    cloud[CLOUD_LINE:] = False
    allowed = near | cloud
    allowed[HORIZON + 4 :] = False  # the hills stand behind the whole city: no sky below them
    seed = np.zeros((h, w), bool)
    seed[:CLOUD_LINE] = allowed[:CLOUD_LINE]
    sky = _grow(seed, allowed)
    # GPT's anti-aliased fringe around the cables and poles: lighter than any hardware
    # (which stays below 0.3 luminance). Not the tower, not the corner house.
    fringe = ~sky & (lum > 0.3)
    fringe[CLOUD_LINE:] = False
    fringe[:, 880:940] = False
    for a, b in ((214, 234), (1732, 1752)):  # the pole shafts: their lit edge is paint, not fringe
        fringe[:, a:b] = False
    fringe[140:, :100] = False
    sky |= fringe
    solid = ~sky
    anchor = np.zeros((h, w), bool)
    anchor[HORIZON:] = solid[HORIZON:]
    anchor[140:, :48] = solid[140:, :48]  # the corner house, from its roof down
    sky |= ~_grow(anchor, solid)
    return sky, ramp


def cables(sky, idx):
    """Clear the cable band outside the pole hardware, then draw the cables clean."""
    band = np.zeros_like(sky)
    band[:70] = True
    for a, b in HARDWARE:
        band[:, a:b] = False
    sky |= band
    for (x0, x1), pts in CABLES:
        xs, ys = zip(*pts)
        fit = np.polyfit(xs, ys, min(2, len(pts) - 1))
        prev = None
        for x in range(x0, x1):
            y = int(np.floor(np.polyval(fit, x)))
            top, bottom = (min(y, prev), max(y, prev)) if prev is not None else (y, y)
            sky[top : bottom + 2, x] = False  # two rows thick, steps joined
            idx[top : bottom + 2, x] = CABLE_INDEX
            prev = y


def _groups_in(used):
    """The groups, each holding only the given painting indices, dark to light."""
    out = []
    for name, ids in GROUPS:
        keep = [i for i in ids if i in used]
        out.append((name, keep))
    return out


def build(p: Painting | None = None) -> tuple[Image.Image, list]:
    p = p or Painting()
    rep = merged(p)
    sky, ramp = sky_mask(p)
    idx = p.idx.copy()
    cables(sky, idx)
    used = sorted(set(rep[idx[~sky]].tolist()))
    groups = [(n, sorted(ids, key=lambda i: float(p.luma[i]))) for n, ids in _groups_in(set(used))]
    order = [i for _, ids in groups for i in ids]
    new = np.zeros(96, np.uint8)
    new[order] = np.arange(1, len(order) + 1)  # entry 0 is the sky key
    m = np.where(sky, 0, new[rep[idx]]).astype(np.uint8)
    palette = list(SKY_KEY) + [int(v) for i in order for v in p.pal[i]]
    img = Image.fromarray(m, "P")
    img.putpalette(palette)
    legend = [("sky key: paint this to make a pixel sky", ["%02x%02x%02x" % SKY_KEY])]
    legend += [(n, ["%02x%02x%02x" % tuple(int(v) for v in p.pal[i]) for i in ids]) for n, ids in groups]
    SKY_RAMP.write_text(json.dumps([[int(v) for v in p.pal[r]] for r in ramp]) + "\n")
    return img, legend


def write_legend(legend) -> None:
    """art/palette.json (the groups, as hex) and art/palette.png (a labelled swatch sheet)."""
    groups, n = [], 0
    for name, colors in legend:
        groups.append({"name": name, "first": n, "colors": colors})
        n += len(colors)
    (ART / "palette.json").write_text(json.dumps({"groups": groups}, indent=1) + "\n")
    cell, label = 22, 300
    wide = max(len(g["colors"]) for g in groups)
    sheet = Image.new("RGB", (label + wide * cell + 8, len(groups) * (cell + 8) + 8), (24, 24, 30))
    d = ImageDraw.Draw(sheet)
    for row, g in enumerate(groups):
        y = 8 + row * (cell + 8)
        d.text((8, y + 5), f"{g['first']:>2}  {g['name']}", fill=(220, 220, 230))
        for k, hx in enumerate(g["colors"]):
            x = label + k * cell
            d.rectangle([x, y, x + cell - 2, y + cell - 2], fill="#" + hx)
    sheet.save(ART / "palette.png")


def _committed(path) -> bool:
    """True when the file is as git has it (so overwriting loses nothing)."""
    r = subprocess.run(["git", "-C", str(ART), "diff", "--quiet", "HEAD", "--", str(path)])
    return r.returncode == 0


def init() -> str:
    if subprocess.run(["pgrep", "-x", "aseprite"], capture_output=True).returncode == 0:
        raise SystemExit("close Aseprite first; it would save the old master back over the new one")
    for f in (MASTER, MASTER_ASE):
        if f.exists() and not _committed(f):
            raise SystemExit(f"{f} has uncommitted edits; commit or move it first")
    img, legend = build()
    img.save(MASTER)
    write_legend(legend)
    if shutil.which("aseprite"):
        make_aseprite()
    elif MASTER_ASE.exists():
        MASTER_ASE.unlink()  # stale; `skyscape art edit` makes a new one
    return f"{MASTER}: {img.size[0]}x{img.size[1]}, {len(img.getpalette()) // 3} colours"


def check() -> str:
    """art/check.png: lone pixels of the master (no same-coloured neighbour) in red, the rest
    transparent. Open it as a layer over the master in Aseprite to see where to look."""
    m = np.asarray(Image.open(MASTER))
    k = np.pad(m, 1, mode="edge")
    lone = np.all([m != k[:-2, 1:-1], m != k[2:, 1:-1], m != k[1:-1, :-2], m != k[1:-1, 2:]], axis=0)
    lone &= m != 0  # the sky key
    out = np.zeros((*m.shape, 4), np.uint8)
    out[lone] = (255, 40, 40, 200)
    Image.fromarray(out, "RGBA").save(ART / "check.png")
    return f"{ART / 'check.png'}: {int(lone.sum())} lone pixels"

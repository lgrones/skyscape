"""Make the 960 x 180 master from GPT's 1920 x 360 painting, as a start for hand cleanup.

The painting has no pixel grid: its detail is pixel-level noise, so no 2x2 snap
can be right. The start is the least-wrong automatic version (each 2x2 block
averaged, then mapped to the painting's 96 colours). On top of it, everything
built from straight lines is redrawn exactly: the cables, both utility poles,
the fence and the path. Each part takes its colours from the painting, along the
direction it is uniform in (a pole's colour per column, a rail's per row), so
the painted shading stays and the noise goes. Positions were measured from the
painting; fence posts are evened out.

Organic parts (houses, roofs, windows, trees) are left for the hand pass.

The sky is keyed: it is palette entry 0 (pure green) in the master, so the master
is its own sky mask. On screen each green pixel shows its row's clean band colour
(art/sky.json); later the live sky replaces it. Paint green to make a pixel sky.

    skyscape art init     writes art/master.png (refuses to overwrite hand edits)
    skyscape art check    writes art/check.png, marking lone pixels to look at
"""

import json

import numpy as np
from PIL import Image

from .artwork import ART, MASTER, MASTER_ASE, ORIGINAL, SKY, SKY_KEY, SKY_RAMP

RAW_SKY = 96  # the key while building, in the painting's own colour order (see GROUPS)

W, H = 960, 180
LUMA = np.array([0.3, 0.59, 0.11])

# measured in 960 coordinates
POLES = (  # shaft left edge, top row, crossarm top row
    (108, 7, 12),
    (867, 4, 9),
)
SHAFT_W = 8
BIN = (33, 46)  # columns [start, end) of the bin and the vending machine, which stand on the path
VENDING = (52, 77)
RAIL_TOP, RAIL_MID, CURB, PATH = 157, 167, 174, 176
POST_FIRST, POST_STEP, POST_COUNT = 32, 41.09, 23
OLD_POSTS = (32, 87, 130, 172, 213, 255, 296, 344, 383, 422, 463, 502, 542, 581, 620, 658, 697, 740,
             785, 807, 848, 895, 936)
# cable centre rows measured along each span: (x range, upper cable points, lower cable points)
CABLES = [
    ((0, 94), [(0, 21.5), (30, 19), (60, 16.5), (90, 13.5)], [(0, 26.5), (30, 24.5), (60, 21.5), (90, 18.5)]),
    ((131, 853), [(140, 13.5), (260, 16), (380, 18.5), (500, 19.5), (620, 17.5), (740, 14.5), (820, 11.5)],
                 [(140, 18.5), (260, 22), (380, 24.5), (500, 25.5), (620, 23.5), (740, 20.5), (820, 17)]),
    ((889, 960), [(900, 12), (920, 14), (950, 16.5)], [(900, 16.5), (920, 19), (950, 21.5)]),
]


class Painting:
    def __init__(self):
        im = Image.open(ORIGINAL)
        self.idx = np.asarray(im)
        self.palette = im.getpalette()[: 3 * 96]
        self.pal = np.asarray(self.palette, np.float32).reshape(-1, 3)
        self.luma = np.append(self.pal @ LUMA, 255.0)  # the sky key counts as bright

    def mode(self, x0, x1, y0, y1, exclude=()):
        """Commonest painted colour over the 960-grid box [x0, x1) x [y0, y1)."""
        block = self.idx[2 * y0 : 2 * y1, 2 * x0 : 2 * x1].ravel()
        block = block[~np.isin(block, exclude)]
        return int(np.bincount(block, minlength=96).argmax())

    def darkest(self, x0, x1, y0, y1):
        block = np.unique(self.idx[2 * y0 : 2 * y1, 2 * x0 : 2 * x1])
        return int(block[self.luma[block].argmin()])

    def quantize(self, rgb):
        d = (((rgb[..., None, :] - self.pal) * [2, 4, 3]) ** 2).sum(-1)
        return d.argmin(-1).astype(np.uint8)


def decabled(p: Painting) -> np.ndarray:
    """The painting with the painted cables taken out of the sky (1920 grid, palette indices)."""
    idx = p.idx.copy()
    dark = p.luma[p.idx] < 75
    keep = np.ones(2 * W, bool)
    for x, _, _ in POLES:
        keep[2 * (x - 15) : 2 * (x + SHAFT_W + 16)] = False  # crossarm and transformer
    for y in range(1, 2 * 32):
        cols = dark[y] & keep
        idx[y, cols] = idx[y - 1, cols]  # copies down from the sky above; cables are 2 rows thick
    return idx


def base(p: Painting, idx) -> np.ndarray:
    """Each 2x2 block averaged (in linear light), then mapped to the palette."""
    lin = (p.pal[idx] / 255) ** 2.2
    avg = lin.reshape(H, 2, W, 2, 3).mean((1, 3)) ** (1 / 2.2) * 255
    return p.quantize(avg)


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


def sky_mask(p: Painting, idx):
    """Sky of the painting (1920 grid) and the clean band colour of each row.

    The painted sky is one exact colour per row band. A pixel is sky when it matches
    the band of its row (or a near one) and connects to the open sky; painted clouds
    and the moon (warm, bright, above Fuji's peak) count as sky. Below the cloud line
    the horizon glow is told apart from the purple hills by being warmer (r > b).
    """
    horizon, cloud_line = 2 * 106, 2 * 82
    h, w = idx.shape
    rgb = p.pal[idx] / 255
    lum = rgb @ LUMA
    ramp = np.zeros(h, int)
    for y in range(h):
        if y < horizon + 20:
            ok = np.ones(w, bool) if y < cloud_line else rgb[y, :, 0] > rgb[y, :, 2]
            ramp[y] = np.bincount(idx[y][ok], minlength=96).argmax() if ok.any() else ramp[y - 1]
        else:
            ramp[y] = ramp[y - 1]
    near = np.zeros((h, w), bool)
    for d in range(-3, 4):
        band = p.pal[ramp[np.clip(np.arange(h) + d, 0, h - 1)]] / 255
        near |= np.abs(rgb - band[:, None, :]).max(-1) < 0.03
    cloud = (rgb[..., 0] > rgb[..., 2]) & (lum > 0.5)
    cloud[cloud_line:] = False
    allowed = near | cloud
    allowed[horizon + 4 :] = False  # the hills stand behind the whole city: no sky below them
    seed = np.zeros((h, w), bool)
    seed[:cloud_line] = allowed[:cloud_line]
    sky = _grow(seed, allowed)
    # bits left floating in the sky (cloud shadows, cable ends): sky too, unless attached
    # to the city or the corner house
    # (the poles don't hold anything up: pole() redraws them whole)
    solid = ~sky
    for x, _, _ in POLES:
        solid[: horizon - 10, 2 * (x - 16) : 2 * (x + SHAFT_W + 26)] = False
    anchor = np.zeros((h, w), bool)
    anchor[horizon:] = solid[horizon:]  # Fuji and the tower hang on to the hills and the city
    anchor[140:, :48] = solid[140:, :48]  # the corner house, from its roof down
    held = _grow(anchor, solid)
    sky |= ~held
    return sky, ramp


def sky(p: Painting):
    """Palette entries of the upper sky, to keep out of small samples near it."""
    top = p.idx[: 2 * 40]
    return tuple(int(i) for i in np.unique(top) if (top == i).mean() > 0.002 and p.luma[i] > 90)


def line(m, pts, x0, x1, color):
    """A one-pixel cable through measured points, as a smooth sag (quadratic fit)."""
    xs, ys = zip(*pts)
    fit = np.polyfit(xs, ys, min(2, len(pts) - 1))
    prev = None
    for x in range(x0, x1):
        y = int(np.floor(np.polyval(fit, x) + 0.25))
        if prev is not None and abs(y - prev) > 1:  # keep the line connected
            for yy in range(min(y, prev) + 1, max(y, prev)):
                m[yy, x - 1 if y > prev else x] = color
        m[y, x] = color
        prev = y


def cables(p: Painting, m):
    """The upper cable ends at the crossarm tips; the lower one runs on under the arm to the pole."""
    color = p.darkest(120, 400, 12, 28)
    poles = [x for x, _, _ in POLES]
    for (x0, x1), upper, lower in CABLES:
        line(m, upper, x0, x1, color)
        lo = max((x + SHAFT_W for x in poles if x < x0), default=x0)
        hi = min((x for x in poles if x >= x1), default=x1)
        line(m, lower, lo, hi, color)


def clear_hardware(m, x):
    """The painted crossarm and transformer (and their leftovers) become sky; pole() redraws them."""
    m[:50, x - 15 : x + SHAFT_W + 18] = RAW_SKY


def pole(p: Painting, m, x, top, arm):
    clear_hardware(m, x)
    px, _, parm = POLES[0]  # colours come from the left pole
    shaft = [p.mode(px + i, px + i + 1, 36, 48) for i in range(SHAFT_W)]
    outline = p.darkest(px, px + SHAFT_W, 36, 48)
    m[:100, x - 1] = m[:100, x + SHAFT_W] = RAW_SKY  # the painted edges of the shaft, down to the hills
    for i, c in enumerate(shaft):
        m[top + 1 : CURB + 1, x + i] = c
    m[top, x + 1 : x + SHAFT_W - 1] = shaft[1 : SHAFT_W - 1]  # rounded top
    # crossarm: five rows, coloured per row, outlined
    rows = [p.mode(px - 14, px, parm + j, parm + j + 1, exclude=sky(p)) for j in range(5)]
    for left, right in ((x - 14, x), (x + SHAFT_W, x + SHAFT_W + 15)):
        for j, c in enumerate(rows):
            m[arm + j, left:right] = c
        m[arm, left:right] = m[arm + 4, left:right] = outline
    m[arm : arm + 5, x - 14] = m[arm : arm + 5, x + SHAFT_W + 14] = outline
    # transformer: lid, box, bracket
    box = p.mode(px + 13, px + 22, 30, 45)
    m[26:28, x + 9 : x + 26] = outline
    m[26, x + 10 : x + 25] = p.mode(px + 10, px + 25, 26, 27, exclude=sky(p))
    m[28:48, x + 12 : x + 24] = box
    m[28:48, x + 12] = m[28:48, x + 23] = outline
    m[47, x + 12 : x + 24] = outline
    m[28, x + 13 : x + 23] = p.mode(px + 13, px + 23, 28, 30)
    m[32:34, x + SHAFT_W : x + 12] = outline
    # step bolts, alternating sides
    for y in range(51, 118, 8):
        m[y : y + 2, x - 1] = outline
        m[y + 4 : y + 6, x + SHAFT_W] = outline
    # three guard plates at the foot
    plate = p.mode(px, px + SHAFT_W, 153, 157, exclude=(60, 63, 56, 57))
    for y in (153, 161, 169):
        m[y : y + 4, x - 1 : x + SHAFT_W + 1] = outline
        m[y + 1 : y + 3, x : x + SHAFT_W] = plate


def fence(m):
    covered = np.zeros(W, bool)
    for a, b in (BIN, VENDING):
        covered[a:b] = True
    for x, _, _ in POLES:
        covered[x - 1 : x + SHAFT_W + 1] = True
    # the painted posts are unevenly spaced: paint them out with the hedge beside them
    for x in OLD_POSTS:
        for c in range(x - 1, x + 3):
            if 0 <= c < W and not covered[c]:
                src = c - 4 if c - 4 >= 0 and not covered[c - 4] else c + 4
                m[RAIL_TOP + 1 : CURB, c] = m[RAIL_TOP + 1 : CURB, src]
    free = ~covered
    lit, body, under, post_lit = 11, 57, 56, 54  # palette entries the painting uses for the rails
    m[RAIL_TOP, free] = lit
    m[RAIL_TOP + 1, free] = body
    m[RAIL_MID, free] = body
    m[RAIL_MID + 1, free] = under
    for k in range(POST_COUNT):
        x = round(POST_FIRST + k * POST_STEP)
        if covered[x : x + 2].any():
            continue
        m[RAIL_TOP - 1 : CURB, x] = post_lit
        m[RAIL_TOP - 1 : CURB, x + 1] = body
        m[RAIL_TOP - 1, x : x + 2] = lit
    # curb and path; the bin and vending machine keep their feet
    m[CURB, free] = 93
    m[CURB + 1, free] = 7
    m[PATH:, free] = 19
    m[H - 2 :, :] = 19


def build() -> Image.Image:
    p = Painting()
    idx = decabled(p)
    m = base(p, idx)
    sky1920, ramp = sky_mask(p, idx)
    key = sky1920.reshape(H, 2, W, 2).sum((1, 3)) >= 3  # mixed edge pixels stay for the hand pass
    m[key] = RAW_SKY
    SKY_RAMP.write_text(json.dumps([[int(v) for v in p.pal[ramp[2 * r]]] for r in range(H)]) + "\n")
    fence(m)
    for x, top, arm in POLES:
        pole(p, m, x, top, arm)
    cables(p, m)
    img = Image.fromarray(order()[m], "P")
    img.putpalette(grouped_palette())
    return img


def init(force: bool = False) -> str:
    if MASTER.exists() and not force:
        raise SystemExit(f"{MASTER} exists and may hold hand edits; move it away first")
    build().save(MASTER)
    return str(MASTER)


def check() -> str:
    """art/check.png: lone pixels of the master (no same-coloured neighbour) in red, the rest
    transparent. Open it as a layer over the master in Aseprite to see where to look."""
    m = np.asarray(Image.open(MASTER))
    k = np.pad(m, 1, mode="edge")
    lone = np.all([m != k[:-2, 1:-1], m != k[2:, 1:-1], m != k[1:-1, :-2], m != k[1:-1, 2:]], axis=0)
    lone &= m != SKY
    out = np.zeros((*m.shape, 4), np.uint8)
    out[lone] = (255, 40, 40, 200)
    Image.fromarray(out, "RGBA").save(ART / "check.png")
    return f"{ART / 'check.png'}: {int(lone.sum())} lone pixels"


# The palette in groups, by what each colour is used for in the painting (measured: where
# it sits in the picture and how warm and bright it is). Entries are the painting's own
# palette indices; inside a group they run dark to light. Palette entry 0 is the sky key,
# which is also what Aseprite treats as transparent in any layer but the background.
GROUPS = [
    ("sky key: paint this to make a pixel sky", [RAW_SKY]),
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


def _painting_rgb():
    pal = Image.open(ORIGINAL).getpalette()[: 3 * 96] + list(SKY_KEY)
    return np.asarray(pal, int).reshape(-1, 3)


def _sorted_groups():
    rgb = _painting_rgb()
    return [(name, sorted(ids, key=lambda i: float(rgb[i] @ LUMA))) for name, ids in GROUPS]


def order() -> np.ndarray:
    """Painting index -> grouped index."""
    flat = [i for _, ids in _sorted_groups() for i in ids]
    assert sorted(flat) == list(range(97)), "every colour in exactly one group"
    out = np.zeros(97, np.uint8)
    out[flat] = np.arange(97)
    return out


def grouped_palette() -> list[int]:
    rgb = _painting_rgb()
    return [int(v) for _, ids in _sorted_groups() for i in ids for v in rgb[i]]


def write_legend() -> None:
    """art/palette.json (the groups, as hex) and art/palette.png (a labelled swatch sheet)."""
    from PIL import ImageDraw

    rgb = _painting_rgb()
    groups, n = [], 0
    for name, ids in _sorted_groups():
        groups.append({"name": name, "first": n, "colors": ["%02x%02x%02x" % tuple(rgb[i]) for i in ids]})
        n += len(ids)
    (ART / "palette.json").write_text(json.dumps({"groups": groups}, indent=1) + "\n")
    cell, label = 22, 300
    sheet = Image.new("RGB", (label + 26 * cell, len(groups) * (cell + 8) + 8), (24, 24, 30))
    d = ImageDraw.Draw(sheet)
    for row, g in enumerate(groups):
        y = 8 + row * (cell + 8)
        d.text((8, y + 5), f"{g['first']:>2}  {g['name']}", fill=(220, 220, 230))
        for k, hx in enumerate(g["colors"]):
            x = label + k * cell
            d.rectangle([x, y, x + cell - 2, y + cell - 2], fill="#" + hx)
    sheet.save(ART / "palette.png")


LUA_REMAP = """
local spr = app.open(app.params.file)
local map = {}
for a, b in string.gmatch(app.params.map, "(%d+):(%d+)") do map[tonumber(a)] = tonumber(b) end
local hex = {}
for h in string.gmatch(app.params.palette, "%x%x%x%x%x%x") do hex[#hex + 1] = h end
app.transaction(function()
  for _, cel in ipairs(spr.cels) do
    local img = cel.image:clone()
    for it in img:pixels() do it(map[it()]) end
    cel.image = img
  end
  local pal = Palette(#hex)
  for i, h in ipairs(hex) do
    pal:setColor(i - 1, Color{ r = tonumber(h:sub(1, 2), 16), g = tonumber(h:sub(3, 4), 16),
                               b = tonumber(h:sub(5, 6), 16) })
  end
  spr:setPalette(pal)
  spr.transparentColor = 0
end)
spr:saveAs(app.params.file)
"""


def reorder() -> str:
    """Put the master (png and .aseprite, every layer) into the grouped palette order."""
    import shutil
    import subprocess

    from .apply import STATE
    from .artwork import export_master

    if subprocess.run(["pgrep", "-x", "aseprite"], capture_output=True).returncode == 0:
        raise SystemExit("close Aseprite first (save your work); it would write the old colour order back")
    current = Image.open(MASTER)
    have = np.asarray(current.getpalette()[: 3 * 97], int).reshape(-1, 3)
    want = np.asarray(grouped_palette(), int).reshape(-1, 3)
    if (have == want).all():
        return "the master is already in grouped order"
    # match by colour; the old sky key (green) and old entry 0 (Aseprite's transparent) go to 0
    lookup = {tuple(c): i for i, c in enumerate(want)}
    old_to_new = np.array([lookup[tuple(c)] for c in have], np.uint8)
    old_to_new[0] = 0
    hexes = "".join("%02x%02x%02x" % tuple(c) for c in want)
    if MASTER_ASE.exists():
        exe = shutil.which("aseprite")
        script = STATE / "remap_palette.lua"
        script.write_text(LUA_REMAP)
        pairs = ",".join(f"{a}:{b}" for a, b in enumerate(old_to_new))
        subprocess.run([exe, "-b", "--script-param", f"file={MASTER_ASE}", "--script-param", f"map={pairs}",
                        "--script-param", f"palette={hexes}", "--script", str(script)],
                       check=True, capture_output=True, timeout=120)
        export_master()
    else:
        img = Image.fromarray(old_to_new[np.asarray(current)], "P")
        img.putpalette([int(v) for v in want.ravel()])
        img.save(MASTER)
    write_legend()
    return "master reordered into colour groups; see art/palette.png"

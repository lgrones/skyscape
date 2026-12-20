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

    skyscape art init     writes art/master.png (refuses to overwrite hand edits)
    skyscape art check    writes art/check.png, marking lone pixels to look at
"""

import numpy as np
from PIL import Image

from .artwork import ART, MASTER, ORIGINAL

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
        self.luma = self.pal @ LUMA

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
    """The painting's colours with the painted cables taken out of the sky (1920 grid)."""
    rgb = p.pal[p.idx].copy()
    dark = p.luma[p.idx] < 75
    keep = np.ones(2 * W, bool)
    for x, _, _ in POLES:
        keep[2 * (x - 15) : 2 * (x + SHAFT_W + 16)] = False  # crossarm and transformer
    for y in range(1, 2 * 32):
        cols = dark[y] & keep
        rgb[y, cols] = rgb[y - 1, cols]  # copies down from the sky above; cables are 2 rows thick
    return rgb


def base(p: Painting) -> np.ndarray:
    """Each 2x2 block averaged (in linear light), then mapped to the palette."""
    lin = (decabled(p) / 255) ** 2.2
    avg = lin.reshape(H, 2, W, 2, 3).mean((1, 3)) ** (1 / 2.2) * 255
    return p.quantize(avg)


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


def clear_hardware(p: Painting, m, x):
    """Leftovers of the painted crossarm and transformer become the row's sky colour."""
    for y in range(0, 50):
        sky_row = np.bincount(m[y, x + 30 : x + 60], minlength=96).argmax()
        cols = np.arange(x - 15, x + SHAFT_W + 18)
        dark = p.luma[m[y, cols]] < 80
        m[y, cols[dark]] = sky_row


def pole(p: Painting, m, x, top, arm):
    clear_hardware(p, m, x)
    px, _, parm = POLES[0]  # colours come from the left pole
    shaft = [p.mode(px + i, px + i + 1, 36, 48) for i in range(SHAFT_W)]
    outline = p.darkest(px, px + SHAFT_W, 36, 48)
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
    m = base(p)
    fence(m)
    for x, top, arm in POLES:
        pole(p, m, x, top, arm)
    cables(p, m)
    img = Image.fromarray(m, "P")
    img.putpalette(p.palette)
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
    out = np.zeros((*m.shape, 4), np.uint8)
    out[lone] = (255, 40, 40, 200)
    Image.fromarray(out, "RGBA").save(ART / "check.png")
    return f"{ART / 'check.png'}: {int(lone.sum())} lone pixels"

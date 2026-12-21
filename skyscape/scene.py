"""Lookout over the city at the height of the rooftops: a low fence and a thin path
up front, a dark row of trees, then houses that shrink row by row toward a few
mid-rise blocks, a lattice tower, layered hills and a snow-capped volcano. An
elevated railway crosses the middle; its train is a separate sprite so the live
wallpaper can run it.

Built back to front on a canvas of 320 x 180 per screen. Heights are fractions
of the canvas height.
"""

import math
from datetime import datetime

import numpy as np

from . import city as town
from . import foreground as props
from . import frontrow, gardentrees
from . import poles as street
from .canvas import (
    BEACON, FOLIAGE, FRONT, GLASS, GROUND, LAMP, PEAK, SIGN, SOLID, UP, VENDING, WATER, WINDOW, WIRE, Canvas, norm,
)

EYE = 4.2  # meters: the viewer's eye above the path, which sets the scale of everything on it

WARM_WALLS = [(236, 222, 200), (228, 208, 190), (240, 230, 214), (226, 200, 196), (232, 216, 188)]
COOL_WALLS = [(214, 220, 230), (200, 206, 214), (222, 226, 232), (190, 200, 210), (236, 236, 236)]
HOUSE_ROOFS = [(84, 88, 104), (72, 78, 96), (96, 92, 100), (78, 84, 92), (110, 84, 76), (70, 92, 96), (120, 108, 100)]
HOUSE_WALLS = [(236, 226, 210), (220, 206, 190), (206, 200, 204), (226, 214, 196), (196, 184, 172), (214, 210, 200),
               (230, 220, 222), (184, 176, 170)]
ROOFS = [(112, 122, 136), (96, 104, 122), (146, 100, 88), (90, 122, 118), (152, 152, 156), (128, 116, 110)]
APARTMENT_WALLS = {  # light enough to go lavender at dusk; each kind its own family
    "danchi": [(226, 224, 218), (214, 212, 204), (222, 216, 200)],  # white, cream
    "mansion": [(206, 188, 162), (176, 146, 124), (192, 150, 128), (198, 192, 180)],  # tile
    "corridor": [(196, 196, 200), (184, 188, 196), (190, 198, 188)],  # grey, pale green
    "shop": [(204, 196, 184), (180, 176, 172), (210, 200, 196)],
}
SHOP_AWNINGS = [(176, 62, 52), (52, 96, 150), (60, 128, 92), (200, 160, 60)]
SIGNS = [(236, 80, 70), (80, 150, 236), (240, 200, 90), (120, 220, 170), (236, 120, 180)]
TOWERS = [(232, 234, 238), (204, 214, 226), (182, 198, 216), (236, 226, 212), (214, 214, 220), (198, 204, 200)]
WARM = (255, 212, 140)
FLAT = (255, 172, 96)  # an apartment's lit window: orange, as in the painting
COOL = (206, 224, 255)
LEAVES = [(58, 104, 66), (48, 90, 60), (74, 118, 70), (62, 98, 74)]
SUMMER_LEAVES = [(78, 132, 62), (64, 118, 56), (96, 146, 68), (72, 124, 64)]  # fresh, a touch yellow
EVERGREEN = [(46, 84, 66), (38, 72, 58), (56, 92, 70)]
DARK_LEAVES = [(34, 60, 52), (40, 70, 56), (30, 52, 48)]


def fireworks(when, darkness: float = 1.0) -> bool:
    """Fireworks over the city: summer festival evenings (weekends from mid-July to the end
    of August, as Tokyo's hanabi taikai) once it's dark, between 19:30 and 22:30 (the sky
    follows the real sun, which sets later here than in Tokyo), and New Year's Eve at
    midnight."""
    t = when.hour + when.minute / 60
    summer = (when.month == 7 and when.day >= 15) or when.month == 8
    if summer and when.weekday() >= 5 and 19.5 <= t <= 22.5 and darkness >= 0.55:
        return True
    return (when.month == 12 and when.day == 31 and t >= 23.75) or (when.month == 1 and when.day == 1 and t < 0.5)


def meteor_shower(when) -> bool:
    """The big yearly showers, a night either side of their peak: Quadrantids (3-4 Jan),
    Perseids (12-13 Aug), Geminids (13-14 Dec)."""
    md = (when.month, when.day)
    return md in {(1, 3), (1, 4), (8, 11), (8, 12), (8, 13), (12, 13), (12, 14)}


def koinobori_season(when) -> bool:
    """Carp streamers fly from late April to Children's Day (5 May) and a day after."""
    return (when.month == 4 and when.day >= 20) or (when.month == 5 and when.day <= 6)


def obon(when) -> bool:
    """Obon, 13-16 August: paper lanterns strung out in the evening."""
    return when.month == 8 and 13 <= when.day <= 16 and when.hour >= 17


def season_leaves(month: int):
    if month in (3, 4):
        return [(232, 170, 190), (220, 150, 176), (240, 196, 206)]  # sakura
    if month == 10:
        return [(196, 128, 56), (178, 104, 48), (214, 160, 74)]
    if month == 11:
        return [(178, 70, 48), (196, 96, 54), (150, 60, 46)]
    if month in (12, 1, 2):
        return None  # bare
    if month in (6, 7, 8):
        return SUMMER_LEAVES
    return LEAVES


def ground_scatter(month: int):
    if month in (3, 4):
        return [(246, 200, 212), (236, 176, 196)]
    if month in (10, 11):
        return [(200, 110, 50), (176, 70, 44), (214, 160, 70)]
    return None


def side_normal(right: bool):
    return norm((1.0, 0.0, 0.35)) if right else norm((-1.0, 0.0, 0.35))


def lerp(a, b, t):
    return a + (b - a) * t


def scale(c, f):
    return tuple(min(255, int(v * f)) for v in c)


class Lookout:
    def __init__(self, width: int, height: int, when: datetime, seed: int = 11, screen: int = 320, detailed: bool = False):
        self.w, self.h = width, height
        self.when = when
        self.month = when.month
        self.when = when
        self.eaves = []  # (x0, x1, y, size, depth) under the near roofs, where icicles hang in a freeze
        self.seed = seed
        self.screen = screen
        self.screens = max(1, round(width / screen))
        self.horizon = round(height * 0.6)
        self.rows = 9
        self.leaves = None  # optional separate Canvas for the tree row, swayed live
        self.trunks = []  # kept for the live shader: x of trees that sway from a root
        self.train = None  # (canvas, y, depth) once the railway is built
        self.chimney = (-1.0, -1.0)  # top of the bathhouse chimney, where the live smoke starts
        self.fuji_summit = (-1.0, -1.0)  # where the sun sets into the summit on Diamond Fuji days
        self.balconies = []  # (x0, x1, rail y) on the front houses, for laundry
        self.laundry = 0.0  # share of balconies airing laundry or futons (set from the weather)
        self.konbini = None  # (x0, x1) of the convenience store in the front row
        self.detailed = detailed and frontrow.fits(width, height)  # the hand-drawn front row (frontrow.py)
        self.sun_x = -1.0  # the sun's column, for art that is lit from one side (set by render)
        self.snowy = False  # snow lies: set by render_layers
        self.koinobori = []  # pole tops (x, y) for the live layer's carp streamers
        self.doors = []  # (x, width, top, base) of the front houses' doors, for New Year decorations
        # the garden trees: in front of the last houses, behind the fence
        self.bush_depth = gardentrees.EVERGREEN_DEPTH if self.detailed else 0.25

    def rng(self, salt: int):
        return np.random.default_rng([self.seed, salt])


    def path_y(self, x):
        return round(self.h * 0.955)

    def ppm(self, y):
        """Pixels per meter for something standing on the ground at screen row y: the
        viewer's eye is EYE meters above the path, so ground rows below the horizon
        map to distance and every prop gets the same real-world scale."""
        return max(1.0, (y - self.horizon) / EYE)


    def rail_y(self, x):
        """Top of the railing, 1.1 m above the curb."""
        y = self.path_y(x)
        return y - 1.1 * self.ppm(y)


    def rail_top(self) -> int:
        """The railing's top row, where the cat sits."""
        return props.RAIL if self.detailed else int(round(self.rail_y(0))) - 1

    def row_base(self, r):
        return round(lerp(self.horizon + 1, self.h * 0.92, (r / (self.rows - 1)) ** 2.0))

    def row_scale(self, r):
        return lerp(0.3, 2.6, (r / (self.rows - 1)) ** 1.8)

    def district(self, x):
        """0..1: low residential near 0, denser mixed city near 1; < -0.6 is park."""
        s = self.seed
        return math.sin(x * 0.021 + s) * 0.6 + math.sin(x * 0.0071 + 2 * s) * 0.5 + math.sin(x * 0.043 + s * 3) * 0.2


    def build(self, c: Canvas):
        self.hills(c)
        self.volcano(c)
        if self.detailed:
            self.underlay(c)
            town.draw(c, self.when, self.snowy, self.christmas_light if self.christmas_tree() else None)
            self.chimney, self.train = (616.5, 94.0), town.train()
            self.front_row(c)
        else:
            self.skyline(c)
            self.landmarks(c)
            self.city(c)
        self.airing()
        self.decorations(c)
        self.treeline(c)
        self.foreground(c)

    # -- far ----------------------------------------------------------------

    # far hills: (centre as a share of the width, half width px, height px), after the concept
    RIDGE_HUMPS = ((0.075, 24, 5.0), (0.19, 34, 7.0), (0.37, 36, 3.0), (0.58, 38, 8.0), (0.97, 28, 4.0))
    RIDGE = 8  # px: how far the far ridge stands over the horizon between its humps

    def hills(self, c: Canvas):
        """Two low ridges along the horizon: a far, paler one with broad humps and a nearer,
        darker one just above the rooftops. Flat-lit, so they read as calm silhouettes."""
        rng = self.rng(9)
        flat = norm((0, -0.55, 0.8))
        base = self.horizon
        for z, col, lift, humps, wobble in (
            (0.86, (180, 166, 206), self.RIDGE, True, 1.5),   # far ridge
            (0.8, (124, 108, 178), 4.0, False, 3.0),         # near ridge
        ):
            c.z, c.t = z, SOLID
            waves = [(rng.uniform(0.01, 0.03), rng.uniform(0, 6)) for _ in range(2)]
            trees = [(rng.uniform(0.15, 0.4), rng.uniform(0, 6)) for _ in range(2)]  # wooded crest
            for x in range(self.w):
                y = base - lift - wobble * sum(0.5 + 0.5 * math.sin(x * f + ph) for f, ph in waves)
                y -= 0.6 * sum(0.5 + 0.5 * math.sin(x * f + ph) for f, ph in trees)
                if humps:
                    y -= sum(hh * max(0.0, 1 - ((x - cx * self.w) / hw) ** 2) ** 1.5
                             for cx, hw, hh in self.RIDGE_HUMPS)
                c.rect(x, round(y), x + 1, base + 4, col, normal=flat)

    # Fuji measured off a photo (refs/fuji_photo.png) at 22 px tall: px out from the axis ->
    # px below the summit. A narrow top and straight 30-degree slopes, then the long
    # skirts of the concept painting from 36 px out.
    FUJI = ((0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 35.7, 41.7, 47.6, 54.6, 66.5, 78.4, 99.2),
            (0, .1, 1.1, 2.1, 3.3, 4.5, 5.6, 6.7, 7.7, 8.6, 9.3, 9.9, 10.7, 11.4, 12, 12.3, 12.7, 13.4, 15.4, 17.6, 18.5,
             19.5, 20.4, 21.96))
    # the winter snowline, px below the summit, per column from -12 to +16 px out (same
    # photo): nearly level, a little lower on the right, ragged by a pixel here and there
    FUJI_SNOWLINE = (6.2, 5.5, 6.3, 6.2, 5.9, 5.7, 5.5, 4.9, 4.5, 5.6, 5.6, 5.4, 5.6, 5.9, 6.5,
                     6.4, 5.9, 5.9, 6.4, 7.3, 7.1, 7.7, 7.9, 7.6, 7.8, 7.0, 7.1, 7.5, 7.9)

    def volcano(self, c: Canvas):
        """Mount Fuji on the far right, as on a clear winter day from Tokyo: a narrow
        summit, straight upper slopes, long skirts, and a snow cap with a ragged edge."""
        cx = self.w * (0.81 if self.screens >= 3 else 0.75)
        sx, sy = self.screen * 0.31 / 99.2, self.h * 0.122 / 21.96  # photo px -> ours
        half = 99.2 * sx
        # winter cap from the photo; thinner in spring and autumn, a trace in summer
        snow_amt = 0.25 if self.month in (7, 8, 9) else 0.6 if self.month in (6, 10) else 1.0
        c.z, c.t = 0.79, SOLID  # nearer than its distance, or the haze swallows it
        rock, snow = (112, 110, 158), (246, 238, 232)
        tops = {}
        for x in range(int(cx - half), int(cx + half) + 1):
            if abs(x - cx) >= half:
                continue
            tops[x] = round(self.horizon - self.h * 0.122 + float(np.interp(abs(x - cx) / sx, *self.FUJI)) * sy)
            c.rect(x, tops[x], x + 1, self.horizon + 2, rock, normal=self._slope(x, cx))
        self.fuji_summit = (cx, float(min(tops.values())))
        # snow cap: from the outline down to the snowline
        line = self.FUJI_SNOWLINE
        for x in tops:
            o = (x - cx) / sx + 12
            if not 0 <= o <= len(line) - 1:
                continue
            drop = float(np.interp(o, range(len(line)), line)) * sy * snow_amt
            bottom = round(self.horizon - self.h * 0.122 + drop)
            if bottom > tops[x]:
                self._snow(c, x, tops[x], bottom, snow, cx)

    @staticmethod
    def _slope(x, cx):
        return norm(((0.35 if x > cx else -0.35), -0.5, 0.8))

    def _snow(self, c: Canvas, x, y0, y1, col, cx):
        c.t = PEAK
        c.rect(x, y0, x + 1, y1, col, normal=self._slope(x, cx))
        c.t = SOLID

    # Aerial perspective: how much of the horizon's sky each layer of the city takes on, from
    # the skyline and farthest row to the row behind the front houses. The tower, the hills
    # and the front row stay clear of it (render.air_light does the mixing).
    AIR_FAR, AIR_NEAR = 0.28, 0.07

    def set_air(self, c: Canvas, amount: float, x=0):
        c.a, c.ax = amount, int(min(max(x, 0), self.w - 1))

    def skyline(self, c: Canvas):
        """The far city, after the concept painting: a dense band of low blocks with
        rooftop clutter standing over the ridge's foot, darker than the ridge, and a few
        mid-rises. The near city's first row hides its lower part."""
        rng = self.rng(1)
        w, base = self.w, self.horizon + 1
        cols = [(96, 90, 140), (90, 86, 132), (102, 96, 148), (86, 82, 128)]
        c.z, c.t = 0.78, SOLID  # in front of the ridges, behind the city and the tower
        tower = round(self.w * 0.475)
        fuji = (self.w * 0.81 - self.screen * 0.3, self.w * 0.81 + self.screen * 0.3)
        self._last_crane = -99
        x = 0
        while x < w:  # the band: tops 5-8 px over the horizon
            bw = int(rng.integers(3, 9))
            col = cols[rng.integers(len(cols))]
            self.set_air(c, self.AIR_FAR, x + bw / 2)
            self.far_block(c, x, base, bw, int(rng.integers(5, 9)), col, rng)
            x += bw + (1 if rng.random() < 0.15 else 0)
        for i in range(self.screens):  # a few mid-rises per screen
            for _ in range(int(rng.integers(2, 5))):
                mx = int((i + rng.uniform(0.05, 0.95)) * self.screen)
                bw = int(rng.integers(5, 11))
                if abs(mx + bw / 2 - tower) < bw / 2 + 8:
                    continue  # leave the tower its sky
                tall = 9 if fuji[0] < mx < fuji[1] else 17  # Fuji's skirts stay clear
                self.set_air(c, self.AIR_FAR, mx + bw / 2)
                self.far_block(c, mx, base, bw, int(rng.integers(8, tall)), cols[rng.integers(len(cols))], rng)
        self.set_air(c, 0)

    def far_block(self, c: Canvas, x, base, bw, bh, col, rng):
        """A far building: flat face, a darker right side, a few lit windows, and now and
        then rooftop clutter (an antenna, a water tank, a crane)."""
        top = base - bh
        face = norm((0, -0.3, 0.9))
        c.rect(x, top, x + bw, base + 4, col, normal=face)
        if bw >= 4:
            c.rect(x + bw - 1, top, x + bw, base + 4, scale(col, 0.88), normal=face)
        for wy in range(top + 2, base, 2):
            for wx in range(x + 1, x + bw - 1, 2):
                if rng.random() < 0.18:
                    c.px(wx, wy, scale(col, 0.85), kind=WINDOW, rand=rng.random(), ecol=WARM)
        dark = scale(col, 0.8)
        roof = rng.random()
        if roof < 0.15:  # antenna
            c.rect(x + int(rng.integers(0, bw)), top - 2, x + 1 + int(rng.integers(0, bw)), top, dark)
        elif roof < 0.3 and bw >= 4:  # water tank
            tx = x + int(rng.integers(0, bw - 2))
            c.rect(tx, top - 2, tx + 2, top, dark)
        elif roof < 0.35 and bw >= 5:  # tower crane
            mx = x + int(rng.integers(2, bw - 2))
            jib = 1 if rng.random() < 0.5 else -1
            # only on low blocks (on a tower it reads as a lamp post), and never bunched
            if bh > 10 or mx - self._last_crane < 20:
                return
            self._last_crane = mx
            c.rect(mx, top - 5, mx + 1, top, dark)  # mast, with its peak one px over the jib
            arm = top - 4
            c.rect(min(mx, mx + 5 * jib), arm, max(mx, mx + 5 * jib) + 1, arm + 1, dark)  # long jib
            c.rect(min(mx, mx - 2 * jib), arm, max(mx, mx - 2 * jib) + 1, arm + 1, dark)  # counter-jib
            c.px(mx - 2 * jib, arm + 1, dark)  # counterweight
            c.px(mx + 4 * jib, arm + 2, dark)  # hook hanging off the jib

    LANDMARK = "tokyo-tower"  # or "skytree"

    def landmarks(self, c: Canvas):
        c.z = 0.78  # in front of the ridges, like the concept painting
        if self.LANDMARK == "skytree":
            self.skytree(c, round(self.w * 0.475), self.horizon + 1)
        else:  # its foot stands a little higher so the flared legs show over the roofs;
            c.z = 0.62  # and less haze, or its red greys out
            self.tokyo_tower(c, round(self.w * 0.475), self.horizon - 2)

    # Tokyo Tower measured off a photo (refs/tokyotower_photo.png), 34 px tall: (width,
    # paint) per row, top to bottom. r/w red or white, R red lattice with a darker core,
    # D the white main deck with windows, O open legs (the arch shows through between them).
    TOKYO_TOWER = ([(1, "r")] * 2 + [(1, "w")] * 3 + [(1, "r")] * 2 + [(3, "w")] * 4 + [(3, "r")] * 3
                   + [(3, "w")] * 3 + [(3, "r")] * 3 + [(7, "D")] * 2 + [(5, "R")] * 5 + [(7, "R")] * 3
                   + [(9, "R"), (11, "R"), (13, "O"), (15, "O")])

    LATTICE = "tone"  # none | checker | x | tone: how the truss inside the legs is drawn

    def lattice_open(self, x, cx, half, i, first):
        """True where the truss lets the background show through (never the leg edges)."""
        d = abs(x - cx)
        if half < 1 or d >= half or self.LATTICE in ("none", "tone"):
            return False
        if self.LATTICE == "checker":
            return (x + i) % 2 == 1
        ph = 4  # X braces in panels of 4 rows: a girder row, then two diagonals crossing
        j = (i - first) % ph
        if j == 0:
            return False
        t = j / ph
        left, right = cx - half, cx + half
        on = {round(left + t * 2 * half), round(right - t * 2 * half)}
        return x not in on

    XMAS_STEEL = (122, 26, 20)

    def christmas_tower(self, dx, i):
        """The light at column dx, row i of the tower dressed as a Christmas tree, after a
        photo of November 2025: a golden antenna, a violet ring under the top deck, a white
        one around the main deck, and red steel hung with green and red lights. The real
        lights are single dots far apart; the user prefers them dense, in green bands."""
        if i < 7:
            return (255, 176, 40)
        if i < 9:
            return (226, 40, 58)
        if i == 9:
            return (206, 176, 255)
        if self.TOKYO_TOWER[i][1] == "D":
            return (232, 230, 255)
        return self.christmas_steel(dx, i)

    def christmas_steel(self, dx, i):
        if (dx + i) % 2:
            return self.XMAS_STEEL
        return (255, 48, 40) if ((dx + i) // 2 + 2 * i) % 3 == 0 else (52, 216, 84)

    def christmas_tree(self) -> bool:
        """The weeks the tower is lit as a Christmas tree (dates of 2025)."""
        return (11, 17) <= (self.when.month, self.when.day) <= (12, 25)

    def christmas_light(self, dx, row, zone):
        """christmas_tower for the hand-drawn tower of the detailed city, zone by zone."""
        if zone == "steel":  # both reds brighter than on the generated tower, which the bloom lights up
            if (dx + row) % 2:
                return (170, 58, 42)
            light = self.christmas_steel(dx, row)
            return (255, 72, 54) if light[0] > light[1] else light
        rows = {"antenna": 0, "top": 7, "ring": 9, "mainDeck": self.TOKYO_TOWER.index((7, "D"))}
        return self.christmas_tower(dx, rows[zone])

    def tokyo_tower(self, c: Canvas, cx, base):
        red, white = (214, 74, 44), (236, 232, 226)
        core, deck = (150, 52, 40), (196, 200, 206)
        # at night the floodlights ("Landmark Light") turn the steel warm orange, the white
        # bands pale gold; a steady lamp (rand 0.5: on after dark, never flickers)
        night = {red: (255, 132, 58), white: (255, 204, 140), core: (214, 96, 40)}
        md = (self.when.month, self.when.day)
        if (7, 7) <= md <= (10, 1) and md not in ((10, 1),):  # the summer landmark light: white
            # but on red paint, which shows through: all white it's a blank shape
            night = {red: (226, 112, 84), white: (226, 234, 250), core: (150, 66, 54)}
        if (10, 1) <= md <= (10, 3):  # Pink Ribbon
            night = {red: (255, 120, 176), white: (255, 196, 222), core: (214, 84, 140)}
        xmas = self.christmas_tree()
        rows = self.TOKYO_TOWER
        top = base - len(rows)
        first_r = next(i for i, (_, p) in enumerate(rows) if p == "R")
        for i, (w, paint) in enumerate(rows):
            y, half = top + i, w // 2
            last = i == len(rows) - 1
            for x in range(cx - half, cx + half + 1):
                d = abs(x - cx)
                if paint == "O" and d < half - 1:
                    continue  # open between the legs
                if paint == "R" and self.lattice_open(x, cx, half, i, first_r):
                    continue  # see-through truss
                col = white if paint in "wD" else red
                if paint == "R" and d < half:
                    # "tone": the dark core with a checker of the lit red over it, a truss
                    col = red if (self.LATTICE == "tone" and (x + i) % 2 == 0) else core
                if paint == "D" and i == rows.index((7, "D")) + 1 and d < half:
                    c.px(x, y, deck, kind=LAMP, rand=0.5, ecol=WARM)  # not WINDOW: those switch off live
                    continue
                # an open lattice catches light from above: faces tilt up a little
                side = (0.45 if x > cx else -0.45) if half > 0 and d == half else 0.0
                n = norm((side, -0.45, 0.85))
                glow = self.christmas_tower(x - cx, i) if xmas else night[col]
                c.px(x, y, col, normal=n, kind=LAMP, rand=0.5, ecol=glow)
                if last:  # the legs run on down behind the roofs
                    c.rect(x, y + 1, x + 1, self.horizon + 2, col, normal=n, kind=LAMP, rand=0.5,
                           ecol=self.XMAS_STEEL if xmas else night[col])
        c.px(cx, top - 1, (180, 40, 40), kind=BEACON, ecol=(255, 70, 60))


    # Tokyo Skytree measured off a photo (refs/skytree_photo.png), 34 px tall, widths x1.4
    # so it reads, rounded to odd widths around one centre column. Top to bottom:
    # antenna, upper deck ring, antenna section, main deck, then the shaft. The real shaft
    # tapers too gently to show in pixels, so it steps out once, 3 to 5, high enough that
    # the wider foot shows above the rooftops that hide the last few rows.
    SKYTREE = "1111111111" + "3" + "1111" + "3" + "55" + "3333333" + "555555555"

    def skytree(self, c: Canvas, cx, base):
        white, steel = (226, 230, 240), (176, 184, 204)
        rows = self.SKYTREE
        top = base - len(rows)
        c.t = PEAK  # tall and white: it keeps the afterglow like Fuji's snow
        for i, w in enumerate(rows):
            y, half = top + i, int(w) // 2
            for x in range(cx - half, cx + half + 1):
                edge = half > 0 and abs(x - cx) == half
                # below the deck the lattice reads as a darker core between two lit legs
                col = steel if (i > 16 and abs(x - cx) < half) else white
                c.px(x, y, col, normal=norm(((0.45 if x > cx else -0.45) if edge else 0.0, -0.45, 0.85)))
            if i in (15, 16):  # main deck windows
                for x in range(cx - 2, cx + 3):
                    c.px(x, y, (150, 160, 180), kind=WINDOW, rand=0.5, ecol=COOL) if i == 16 else None
        c.t = SOLID
        c.px(cx, top - 1, (180, 40, 40), kind=BEACON, ecol=(255, 70, 60))
        c.px(cx, top + 15, white, kind=BEACON, ecol=(255, 70, 60))

    # -- city -----------------------------------------------------------------

    def underlay(self, c: Canvas):
        """Seen from this high up there's no street: buildings stand edge to edge, and each
        reaches up behind the roofs of the row in front. A dark underlay for any sliver."""
        c.z, c.t = 0.7, SOLID
        c.rect(0, self.horizon + 3, self.w, self.path_y(0), (58, 54, 68), normal=norm((0, -0.6, 0.8)), occ=0.5)

    def city(self, c: Canvas):
        rng = self.rng(2)
        leaves = season_leaves(self.month) or [(84, 92, 80)]
        crng = self.rng(21)  # garden tree colours
        rail_row = 5
        self.underlay(c)
        for r in range(self.rows):
            base = self.row_base(r)
            reach = base - (self.row_base(r - 1) if r else self.horizon) + 2  # px a building must rise
            s = self.row_scale(r)
            c.z = lerp(0.85, 0.3, (r / (self.rows - 1)) ** 0.8)
            air = lerp(self.AIR_FAR, self.AIR_NEAR, r / (self.rows - 2)) if r < self.rows - 1 else 0.0
            x = -int(rng.integers(0, int(8 * s) + 2))
            while x < self.w:
                bw = int(rng.uniform(6, 15) * s) + 2
                d = self.district(x)
                bh = int(rng.uniform(4.5, 6.2) * s) + 2
                self.set_air(c, air, x + bw / 2)
                # houses fade in toward the viewer instead of starting all at once
                house_share = {self.rows - 3: 0.1, self.rows - 2: 0.3, self.rows - 1: 1.0}.get(r, 0.0)
                if rng.random() >= house_share:
                    # the field, as in the concept painting: apartment blocks of very mixed
                    # heights, past the railway too; never over the ridge or Fuji
                    bw = int(rng.uniform(5, 12) * max(s, 0.45) * 1.6) + 3
                    # at least tall enough to hide the street, then the mix of heights on top
                    # the tall blocks stay back; near the houses only low ones
                    extra = int(rng.integers(0, 4)) + (int(rng.integers(0, 5)) if d > 0.1 or rng.random() < 0.2 else 0)
                    if r >= rail_row:
                        extra = min(extra, max(0, 3 - (r - rail_row)))
                    floors = math.ceil(reach / max(2, round(2.2 * s))) + extra
                    under_fuji = abs(x - self.w * 0.81) < self.screen * 0.3
                    under_tower = abs(x + bw / 2 - self.w * 0.475) < bw / 2 + 9
                    cap = self.horizon - (2 if under_fuji or under_tower else 6)
                    self.apartment(c, x, base, bw, floors, s, rng, cap)
                elif s >= 1.15:
                    # each house a little in front of or behind its neighbours, so the roofs
                    # stagger; the last row stands right down to the path, no street below
                    if r == self.rows - 1:  # the front houses are big, one or two to a gap
                        bw = int(rng.uniform(14, 21) * s)
                        hb = self.path_y(0) + int(rng.integers(-2, 3))
                    else:
                        hb = base + int(rng.integers(0, round(1.5 * s) + 1))
                    need = hb - (self.row_base(r - 1) if r else self.horizon) + 2
                    if r == self.rows - 1:  # upper floor well over the railing, as in the painting
                        need += int(rng.integers(3, 8))
                    hh = max(bh, need) + int(rng.integers(0, round(2 * s) + 1))
                    if r == self.rows - 1 and self.konbini is None and x <= self.w * 0.85 < x + bw:
                        # the neighbourhood konbini takes this house's place; the house still
                        # draws its random values (on a scratch canvas) so the layout stays
                        ne, nb, nd = len(self.eaves), len(self.balconies), len(self.doors)
                        self.house(Canvas(self.w, self.h), x, hb, bw, hh, s, rng)
                        del self.eaves[ne:], self.balconies[nb:], self.doors[nd:]
                        self.konbini_shop(c, x, hb, bw, s)
                    else:
                        self.house(c, x, hb, bw, hh, s, rng)
                else:
                    self.building(c, x, base, bw, bh, s, rng, warm=d < 0.3)
                x += bw - (1 if rng.random() < 0.3 else 0)  # edge to edge, now and then overlapping
            c.t = FOLIAGE  # garden trees between the houses; near the fence the big crowns do that
            for _ in range(int(self.w / 45) if r < self.rows - 2 else 0):
                tx, rr = rng.uniform(0, self.w), 1.5 + 2.2 * s
                self.set_air(c, air, tx)
                # the colour comes from its own stream: the seasonal list's length must not move the city
                c.blob(tx, base - rr * 0.6, rr * 1.2, rr, leaves[crng.integers(len(leaves))], rng, ragged=0.5)
            c.t = SOLID
            if r == 4:  # the sento's chimney stands among this row's roofs
                self.set_air(c, air, self.w * 0.64)
                self.sento_chimney(c, round(self.w * 0.64), base, s)
            self.set_air(c, 0)
            if r == rail_row:
                self.railway(c, base, s)

    def front_row(self, c: Canvas):
        """The hand-drawn houses and the konbini between them."""
        c.z, c.t = frontrow.DEPTH, SOLID
        self.set_air(c, 0)
        if koinobori_season(self.when):
            self.koinobori = list(town.CARP_POLES)
        for px_, ptop in self.koinobori:
            self.carp_pole(c, int(px_), int(ptop) - 3, self.path_y(0))
        x0, x1 = self.konbini = frontrow.KONBINI
        town.konbini(c, x0, self.snowy)
        edge = self.path_y(0) + 1  # its light falls on the path
        c.lights.append(((x0 + x1) / 2, edge - 2, scale((236, 244, 255), self.KONBINI_POOL), self.h * 0.14,
                         (x0, edge - 35, x1, edge)))
        frontrow.draw(c, self.rng(43), self.christmas(), self.laundry, self.leaves)
        self.eaves, self.doors = frontrow.eaves(), frontrow.doors()
        self.balconies = []  # their washing is part of the art

    def christmas(self) -> bool:
        return self.when.month == 12 and self.when.day <= 25

    def carp_pole(self, c: Canvas, x, top, base):
        c.rect(x, top, x + 1, int(base), (206, 200, 190), normal=side_normal(True))
        c.px(x, top - 1, (236, 196, 80))
        c.rect(x - 1, top + 1, x + 2, top + 2, (150, 150, 156))  # the arrow wheel

    def apartment(self, c: Canvas, x, base, bw, floors, s, rng, cap):
        """An apartment block, one of four Tokyo kinds so the field isn't all concrete:
        a danchi slab (balcony band on every floor), a tiled mansion (a stairwell strip),
        a corridor block (open walkways, a row of doors) or a shop building (a lit sign and
        an awning at street level). Windows light up two at a time, one flat each."""
        kind = rng.choice(["danchi", "mansion", "corridor", "shop"], p=[0.3, 0.35, 0.2, 0.15])
        if kind == "shop":
            floors = min(floors, 4)
        wall = APARTMENT_WALLS[kind][rng.integers(len(APARTMENT_WALLS[kind]))]
        # neighbours differ a little, by one of three fixed steps: a continuous jitter gave
        # every block its own colours (1300 albedos in the city) instead of a palette
        # (the same draw as before, snapped, so the layout doesn't move)
        u = rng.uniform(0.9, 1.06)
        wall = scale(wall, min((0.92, 0.99, 1.06), key=lambda v: abs(v - u)))
        fh = max(2, round(2.2 * s))
        top = max(cap, base - floors * fh - 1)
        right = x + bw / 2 < self.w / 2
        c.rect(x, top, x + bw, base, wall)
        sw = max(1, round(bw * 0.15))
        sx = x + bw - sw if right else x
        c.rect(sx, top, sx + sw, base, scale(wall, 0.95), normal=side_normal(right))
        c.rect(x, top, x + bw, top + 1, scale(wall, 1.06), normal=UP)  # parapet
        lo, hi = (x + 1, sx - 1) if right else (sx + sw + 1, x + bw - 1)
        stair = None
        if kind == "mansion" and hi - lo >= 6:  # a stairwell: a darker strip, small windows
            stair = lo + int(rng.integers(0, 2)) if rng.random() < 0.5 else hi - 2
            c.rect(stair, top + 1, stair + 2, base, scale(wall, 0.84))
        shop_h = fh + 1 if kind == "shop" else 0
        for f, wy in enumerate(range(top + 2, base - 1 - shop_h, fh)):
            if kind == "danchi" and fh >= 2:  # balcony band: a light rail, its shadow under it
                c.rect(lo, wy + 1, hi, wy + 2, scale(wall, 1.06), normal=norm((0, -0.45, 0.85)))
            if kind == "corridor" and fh >= 2:  # open walkway: a rail line, doors behind it
                c.rect(lo, wy + 1, hi, wy + 2, scale(wall, 0.8))
            for ux in range(lo, hi - 1, 3):
                if stair is not None and stair - 1 <= ux <= stair + 1:
                    continue
                if rng.random() < 0.4:  # a lit flat: two windows side by side
                    ecol = FLAT if rng.random() < 0.85 else COOL
                    c.rect(ux, wy, ux + 2, wy + 1, scale(wall, 0.7), kind=WINDOW, rand=rng.random(), ecol=ecol)
                elif kind == "corridor":  # a door on the walkway
                    c.px(ux, wy, scale(wall, 0.7))
                elif rng.random() < 0.5:
                    c.rect(ux, wy, ux + 2, wy + 1, scale(wall, 0.88))
        if kind == "shop":  # ground floor: an awning, a lit shop front, a sign over it
            gy = base - shop_h
            awn = SHOP_AWNINGS[rng.integers(len(SHOP_AWNINGS))]
            c.rect(lo - 1, gy, hi + 1, gy + 1, awn, normal=UP)
            c.rect(lo, gy + 1, hi, base, scale(wall, 0.6), kind=WINDOW, rand=rng.random() * 0.3, ecol=WARM)
            if top + 2 < gy - 2 and s >= 0.8 and rng.random() < 0.6:
                sign = SIGNS[rng.integers(len(SIGNS))]
                c.rect(sx if not right else sx - 1, top + 2, (sx if not right else sx - 1) + 1, gy - 1, sign,
                       kind=SIGN, rand=0.0, ecol=sign)  # vertical sign down the corner
        # roof
        roof = rng.random()
        dark = scale(wall, 0.75)
        if roof < 0.2 and bw >= 6:  # water tank on its stand
            tx = x + int(rng.integers(1, bw - 3))
            c.rect(tx, top - 3, tx + 3, top - 1, dark)
            c.px(tx, top - 1, dark)
            c.px(tx + 2, top - 1, dark)
        elif roof < 0.38 and bw >= 7:  # elevator / stair house
            tx = x + int(rng.integers(1, bw - 4))
            c.rect(tx, top - 2, tx + 3, top, wall, normal=UP)
        elif roof < 0.5:  # antenna
            tx = x + int(rng.integers(1, bw - 1))
            c.rect(tx, top - 3, tx + 1, top, dark)
        elif roof < 0.56 and bw >= 8 and s >= 0.8:  # a rooftop sign, only on the nearer rows
            sign = SIGNS[rng.integers(len(SIGNS))]
            tx = x + int(rng.integers(1, bw - 5))
            c.rect(tx, top - 3, tx + 5, top - 1, sign, kind=SIGN, rand=0.0, ecol=sign)
            c.px(tx + 1, top - 1, dark)
            c.px(tx + 3, top - 1, dark)

    def building(self, c: Canvas, x, base, bw, bh, s, rng, warm=True):
        """A far house or shop, a few pixels big."""
        wall = (WARM_WALLS if warm else COOL_WALLS)[rng.integers(5)]
        roof = HOUSE_ROOFS[rng.integers(len(HOUSE_ROOFS))]
        top = base - bh
        right = x + bw / 2 < self.w / 2
        c.rect(x, top, x + bw, base, wall)
        sw = max(1, round(bw * 0.18)) if bw > 4 else 0
        if sw:
            sx = x + bw - sw if right else x
            c.rect(sx, top, sx + sw, base, wall, normal=side_normal(right))
        rh = max(1, round(2.2 * s))
        c.poly([(x - 1, top), (x + bw * 0.3, top - rh), (x + bw * 0.7, top - rh), (x + bw + 1, top)], roof,
               normal=norm((0, -0.8, 0.5)))
        if bh >= 4:
            for wy in range(top + 1, base - 1, 2):
                for wx in range(x + 1, x + bw - 1, 2):
                    if rng.random() < 0.6:
                        c.px(wx, wy, scale(wall, 0.72), kind=WINDOW, rand=rng.random(), ecol=WARM if rng.random() < 0.8 else COOL)

    # how bright the konbini's glass, sign and pool of light are: at 1 the bloom burns the
    # front out to plain white and the shelves disappear
    KONBINI_GLASS, KONBINI_SIGN, KONBINI_POOL = 0.53, 0.74, 0.52

    def konbini_shop(self, c: Canvas, x, base, bw, s):
        """A convenience store in the front row, lit day and night: low and flat-roofed, a
        three-stripe sign band, a big glass front with shelves, a door, AC units on the roof,
        and a pool of light on the path. Generic, no real chain's colours or name."""
        x, bw = int(x), int(bw)
        top = int(base - round(8.5 * s))  # tall enough that its sign shows over the railing
        wall = (222, 224, 226)
        c.rect(x, top, x + bw, base, wall)
        c.rect(x, top - 1, x + bw, top, scale(wall, 1.05), normal=UP)  # parapet
        for ax in (x + 3, x + bw - 8):  # AC units
            c.rect(ax, top - 3, ax + 5, top - 1, (176, 180, 184))
            c.rect(ax + 1, top - 2, ax + 3, top - 1, (120, 124, 130))
        for k, col in enumerate([(52, 160, 104), (52, 160, 104), (240, 242, 238), (56, 104, 196), (56, 104, 196)]):
            c.rect(x, top + 1 + k, x + bw, top + 2 + k, scale(col, 0.85), kind=VENDING,
                   ecol=scale(col, self.KONBINI_SIGN))  # sign band
        c.rect(x, top + 6, x + bw, top + 8, wall)  # fascia under the sign
        gy0, gy1 = top + 8, int(base) - 1
        glass = self.KONBINI_GLASS
        door = x + bw - 7
        c.rect(x + 1, gy0, door - 1, gy1, (170, 180, 190), kind=VENDING,
               ecol=scale((236, 244, 255), glass))  # glass
        for y in range(gy0 + 2, gy1, 3):  # shelves seen through it
            c.rect(x + 2, y, door - 2, y + 1, (140, 146, 156), kind=VENDING, ecol=scale((196, 206, 220), glass * 0.9))
        c.rect(door, gy0, door + 5, int(base), (120, 130, 140), kind=VENDING,
               ecol=scale((214, 226, 240), glass))  # the door
        c.rect(door + 2, gy0, door + 3, int(base), (90, 96, 104))
        c.lights.append((x + bw / 2, int(base) - 2, scale((236, 244, 255), self.KONBINI_POOL), self.h * 0.14, (x, top - 3, x + bw, int(base))))
        self.konbini = (x, x + bw)

    def house(self, c: Canvas, x, base, bw, bh, s, rng):
        """A near two-storey house: hip roof with an eave, window pairs, a door."""
        wall = HOUSE_WALLS[rng.integers(len(HOUSE_WALLS))]
        roof = HOUSE_ROOFS[rng.integers(len(HOUSE_ROOFS))]
        # (always two storeys: a bungalow would leave a gap down to the street)
        top = base - bh
        right = x + bw / 2 < self.w / 2
        c.rect(x, top, x + bw, base, wall)
        sw = max(1, round(bw * 0.14))
        sx = x + bw - sw if right else x
        c.rect(sx, top, sx + sw, base, wall, normal=side_normal(right))
        floors = 2 if bh > 3.5 * s else 1
        fh = bh / floors
        if floors == 2:  # band between the floors
            c.rect(x, top + fh, x + bw, top + fh + 1, scale(wall, 0.86), normal=UP)
        balcony = floors == 2 and rng.random() < 0.55
        # one family per house, as in the painting: each floor gets one or two big
        # two-pane windows and maybe a small one, in a few loose slots; many small
        # windows in a row would read as an apartment block and shrink the house
        bigw, bigh = max(3, round(3.2 * s)), max(2, round(2.3 * s))
        smw = max(2, round(1.3 * s))
        fx0, fw = (x, bw - sw) if right else (x + sw, bw - sw)  # the front face, not the side wall
        slots = max(2, int((bw - 2) // (bigw + 4)))  # counted on the full width: same draws, same layout
        slot_w = (fw - 2) / slots

        def inside(wx, ww):  # keep a window on the front face
            return int(min(max(wx, fx0 + 1), fx0 + fw - 1 - ww))

        def window(wx, wy, ww, wh, panes):
            c.rect(wx - 1, wy - 1, wx + ww + 1, wy + wh + 1, scale(wall, 0.8))  # frame
            # low rand: a family is home in the evening, so these light early and stay on
            c.rect(wx, wy, wx + ww, wy + wh, scale(wall, 0.6), kind=WINDOW, rand=rng.uniform(0, 0.6), ecol=FLAT)
            if panes == 2:
                c.rect(wx + ww // 2, wy, wx + ww // 2 + 1, wy + wh, scale(wall, 0.8))

        for f in range(floors):
            wy = int(top + f * fh + fh * 0.3)
            order = rng.permutation(slots)
            n_big = 1 + int(rng.random() < 0.75 and slots >= 3)
            for k, slot in enumerate(order[: n_big + int(rng.random() < 0.5)]):
                cx_ = fx0 + 1 + (slot + 0.5) * slot_w
                if f == floors - 1 and k == len(order) - 1:
                    break
                if k < n_big:
                    window(inside(cx_ - bigw / 2, bigw), wy, bigw, bigh, 2)
                else:
                    window(inside(cx_ - smw / 2, smw), wy, smw, smw, 1)
            if f == floors - 1:  # door in a free slot on the ground floor
                dx = inside(fx0 + 1 + (order[-1] + 0.5) * slot_w - smw / 2, smw)
                c.rect(dx, base - round(2.2 * s), dx + smw, base, scale(wall, 0.55))
                if base >= self.path_y(0) - 3:
                    self.doors.append((dx, smw, int(base - round(2.2 * s)), int(base)))
            if balcony and f == 0:  # upper-floor balcony: a rail with posts across the front
                by = int(top + fh) - 1
                bx0, bx1 = int(x + bw * 0.12), int(x + bw * 0.62)
                if base >= self.path_y(0) - 3:  # the front row: close enough for laundry
                    self.balconies.append((bx0, bx1, by - max(1, round(0.8 * s))))
                c.rect(bx0, by - max(1, round(0.8 * s)), bx1, by - max(1, round(0.8 * s)) + 1, scale(wall, 0.7))
                for px_ in range(bx0, bx1, 3):
                    c.rect(px_, by - max(1, round(0.8 * s)), px_ + 1, by + 1, scale(wall, 0.7))
        # low kawara roofs with wide eaves, as in the painting: the walls carry the house
        rh = max(2, round(rng.uniform(1.9, 2.4) * s), round(bw * 0.14))  # big houses, big roofs
        eave = max(1, round(0.5 * s))
        if rng.random() < 0.15:  # now and then a gable end facing us
            mid = x + bw / 2
            edge = ((x - eave, mid, x + bw + eave), (top + 1, top - rh * 1.4, top + 1))
            c.poly([(x - eave, top + 1), (mid, top - rh * 1.4), (mid, top + 1)], roof, normal=norm((-0.5, -0.7, 0.5)))
            c.poly([(mid, top - rh * 1.4), (x + bw + eave, top + 1), (mid, top + 1)], roof, normal=norm((0.5, -0.7, 0.5)))
        else:  # hip roof
            edge = ((x - eave, x + bw * 0.22, x + bw * 0.78, x + bw + eave), (top + 1, top - rh, top - rh, top + 1))
            c.poly([(x - eave, top + 1), (x + bw * 0.22, top - rh), (x + bw * 0.78, top - rh), (x + bw + eave, top + 1)],
                   roof, normal=norm((0, -0.75, 0.55)))
        c.rect(x - eave, top, x + bw + eave, top + 1, scale(roof, 0.7))  # eave shadow line
        if base >= self.path_y(0) - 3:  # the front row: close enough to show icicles
            self.eaves.append((x - eave, x + bw + eave, int(top + 1), 1.0, c.z))
            spread = all(abs(x - kx) > 120 for kx, _ in self.koinobori)  # spread out, clear of the left edge
            if koinobori_season(self.when) and len(self.koinobori) < 3 and x > 70 and spread and (int(x) * 7919) % 5 < 3:
                # a family with children flies carp: a tall pole beside the house, a gold
                # ball on top (the streamers themselves move in the live layer)
                px_ = int(x + bw + eave + 1)
                ptop = int(top - rh - 20)
                self.carp_pole(c, px_, ptop, base)
                self.koinobori.append((px_ + 0.5, ptop + 3.0))
        for tx in range(int(x + 1), int(x + bw), 3):  # tile rows, faint, inside the roof's outline
            y0 = math.ceil(float(np.interp(tx + 0.5, *edge))) + 1
            if y0 < top:
                c.rect(tx, y0, tx + 1, top, scale(roof, 0.94), normal=norm((0, -0.75, 0.55)))
        c.rect(x + bw * 0.22, top - rh, x + bw * 0.78, top - rh + 1, scale(roof, 1.12), normal=UP)  # ridge

    def block(self, c: Canvas, x, base, bw, bh, s, rng):
        """A mid-rise apartment block: flat roof, balconies, rows of windows."""
        col = TOWERS[rng.integers(len(TOWERS))]
        top = base - bh
        right = x + bw / 2 < self.w / 2
        c.rect(x, top, x + bw, base, col)
        sw = max(1, round(bw * 0.15))
        sx = x + bw - sw if right else x
        c.rect(sx, top, sx + sw, base, col, normal=side_normal(right))
        c.rect(x, top - 1, x + bw, top, scale(col, 1.05), normal=UP)
        step = max(2, round(1.6 * s))
        for wy in range(top + 2, base - 1, step):
            c.rect(x, wy + step - 1, x + bw, wy + step, scale(col, 0.85), normal=UP)  # balcony line
            for wx in range(x + 1, x + bw - 1, 2):
                if rng.random() < 0.85:
                    c.px(wx, wy, scale(col, 0.7), kind=WINDOW, rand=rng.random(), ecol=WARM if rng.random() < 0.7 else COOL)
        if bh > 26:
            c.px(x + bw // 2, top - 2, (180, 40, 40), kind=BEACON, rand=rng.random(), ecol=(255, 70, 60))

    def sento_chimney(self, c: Canvas, x, base, s):
        """A public bath's chimney: tall and slim over the roofs (about 27 m here), brick
        with a dark band near the top and a cap; its base hides behind the nearer rows.
        The live wallpaper puffs smoke from its top in the bath's opening hours."""
        h = round(27 * s)
        top = base - h
        brick = (156, 112, 98)
        c.z, c.t = lerp(0.85, 0.3, (4 / (self.rows - 1)) ** 0.8) - 0.01, SOLID
        c.rect(x, top, x + 3, base, brick, normal=norm((-0.3, -0.2, 0.93)))
        c.rect(x + 2, top, x + 3, base, brick, normal=side_normal(True))
        c.rect(x, top + 3, x + 3, top + 5, scale(brick, 0.6))  # the dark band
        c.rect(x - 1, top - 1, x + 4, top, scale(brick, 0.8), normal=UP)  # cap
        self.chimney = (x + 1.5, top - 1.0)

    def railway(self, c: Canvas, base, s):
        """Elevated line across the whole city. The train itself is a sprite: drawn on
        its own canvas so the live wallpaper can run it along the deck."""
        deck = base - round(6.5 * s)
        z = c.z - 0.02
        c.z = z
        concrete = (176, 172, 170)
        c.rect(0, deck, self.w, deck + 1, concrete)
        c.rect(0, deck + 1, self.w, deck + 2, scale(concrete, 0.68))
        c.rect(0, deck - 1, self.w, deck, scale(concrete, 1.05), normal=UP)
        for px_ in range(3, self.w, 16):
            c.rect(px_, deck + 2, px_ + 2, base, scale(concrete, 0.82))
        for px_ in range(0, self.w, 24):  # catenary masts
            c.rect(px_, deck - 6, px_ + 1, deck - 1, (110, 110, 116))
            c.rect(px_ - 1, deck - 6, px_ + 2, deck - 5, (110, 110, 116))
        c.rect(0, deck - 5, self.w, deck - 4, (92, 92, 100), occ=0.8)  # overhead wire
        length, height = int(self.screen * 0.27), 5
        tc = Canvas(length, height)
        tc.z, tc.t = z, SOLID
        body, stripe = (226, 228, 232), (70, 140, 96)
        tc.rect(0, 0, length, height, body)
        tc.rect(0, 0, length, 1, scale(body, 1.06), normal=UP)
        tc.rect(0, height - 2, length, height - 1, stripe)
        tc.rect(0, height - 1, length, height, (60, 60, 66))
        for car in range(4):
            cx0 = car * length / 4
            tc.rect(cx0, 0, cx0 + 1, height - 1, scale(body, 0.75))
            for wx in range(int(cx0) + 2, int(cx0 + length / 4) - 1, 3):
                tc.rect(wx, 1, wx + 2, 3, (96, 108, 124), kind=WINDOW, rand=0.0, ecol=(236, 240, 255))
        tc.rect(0, 1, 2, 3, (60, 66, 80))
        tc.rect(length - 2, 1, length, 3, (60, 66, 80))
        self.train = (tc, deck - 1 - height, z)

    # -- near -----------------------------------------------------------------

    def decorations(self, c: Canvas):
        """The calendar at the front houses: Tanabata bamboo with wish slips (1-7 July, on
        the leaves layer so it sways), Christmas lights along the eaves (December to the
        25th, blinking after dark), and kadomatsu by the doors at New Year."""
        md = (self.when.month, self.when.day)
        rng = self.rng(37)
        if (7, 1) <= md <= (7, 7) and self.leaves is not None:
            lc = self.leaves
            lc.t, lc.z = SOLID, 0.29
            slips = [(220, 70, 70), (240, 200, 70), (80, 130, 220), (230, 150, 190), (240, 240, 232), (110, 190, 120)]
            for x0, x1, y, _, _ in self.eaves[::3][:4]:
                bx = int(x1) + 1
                for k in range(16):  # the stalk, leaning a little
                    lc.px(bx + k // 8, y - 12 + k, (96, 140, 70))
                for k in range(10):  # leaf sprays and slips along the top
                    lx, ly = bx - 3 + int(rng.integers(0, 8)), y - 13 + int(rng.integers(0, 8))
                    lc.px(lx, ly, (110, 160, 80))
                    if k % 2 == 0:
                        col = slips[int(rng.integers(len(slips)))]
                        lc.rect(lx, ly + 1, lx + 1, ly + 3, col)
            lc.t = SOLID
        if self.christmas() and not self.detailed:  # the detailed houses bring their own
            c.t = SOLID
            colours = [(255, 80, 70), (255, 210, 80), (90, 220, 120), (90, 150, 255)]
            for x0, x1, y, _, z in self.eaves[1::2]:
                c.z = z - 0.001
                for x in range(int(x0) + 1, int(x1) - 1, 2):
                    col = colours[(x // 2) % len(colours)]
                    c.px(x, y, scale(col, 0.5), kind=SIGN, rand=((x * 37) % 45) / 100, ecol=col)
        if md >= (12, 29) or md <= (1, 7):
            if self.detailed:
                c.t, c.z = SOLID, frontrow.DEPTH
            for dx, w, top, base in self.doors[::2]:
                base = min(base, self.path_y(0))  # tall enough to show over the path's edge
                for side in (int(dx) - 3, int(dx + w) + 1):  # kadomatsu: three bamboo stalks in pine
                    c.rect(side, base - 5, side + 2, base, (80, 140, 70))
                    c.px(side, base - 6, (110, 170, 90))
                    c.rect(side - 1, base - 2, side + 3, base, (56, 100, 60))
                c.rect(int(dx) - 1, top - 1, int(dx + w) + 1, top, (236, 226, 190))  # shimenawa

    def airing(self):
        """Laundry and futons on the front houses' balconies on a dry, bright day (more at
        the weekend): a futon draped over the rail, or clothes on a pole above it. On the
        leaves layer, so they sway in the wind; drawn before the trees, which stand in front."""
        if self.laundry <= 0 or not self.balconies:
            return
        lc = self.leaves if self.leaves is not None else None
        if lc is None:
            return
        rng = self.rng(31)
        lc.t, lc.z = SOLID, 0.29
        futons = [(236, 232, 224), (168, 194, 222), (226, 178, 188), (214, 206, 160)]
        clothes = [(240, 238, 232), (52, 64, 110), (196, 62, 54), (232, 196, 80), (150, 190, 160), (226, 160, 170)]
        for bx0, bx1, ry in self.balconies:
            pick = rng.random()
            if pick > self.laundry:
                continue
            if rng.random() < 0.5:  # a futon over the rail, striped by its quilting
                fw = int(rng.integers(5, 8))
                fx = int(bx0 + rng.integers(0, max(1, bx1 - bx0 - fw)))
                col = futons[int(rng.integers(len(futons)))]
                for k, y in enumerate(range(ry - 1, ry + 4)):
                    lc.rect(fx, y, fx + fw, y + 1, scale(col, 0.92 if k % 2 else 1.0))
            else:  # a laundry pole above the rail, clothes hanging from it
                py_ = ry - 6
                lc.rect(bx0, py_, bx1, py_ + 1, (150, 150, 156))
                x = bx0 + 1
                while x < bx1 - 1:
                    col = clothes[int(rng.integers(len(clothes)))]
                    w, h = (2, 3) if rng.random() < 0.6 else (2, 4)
                    lc.rect(x, py_ + 1, x + w, py_ + 1 + h, col)
                    x += w + int(rng.integers(1, 3))
        lc.t = SOLID

    def treeline(self, c: Canvas):
        """Garden trees behind the fence, as in the concept painting: a few broad crowns
        standing well over the railing, spaced with gaps, each a dome of leaf clumps with
        a lobed top that catches the light and a dark inside; on their own canvas when the
        live wallpaper sways them. The detailed front row has its own, drawn by hand."""
        if self.detailed:
            gardentrees.draw(c, self.leaves, self.month, self.sun_x, self.snowy)
            return
        rng = self.rng(3)
        lc = self.leaves if self.leaves is not None else c
        leaves = season_leaves(self.month)
        lc.t, lc.z = FOLIAGE, self.bush_depth
        rail, bottom = self.rail_y(0), self.path_y(0)
        x = rng.uniform(-10, 30)
        while x < self.w + 20:
            width = rng.uniform(40, 76)  # broad, low crowns: about twice as wide as tall
            crown = rng.uniform(13, 24)  # how far the crown stands over the railing
            evergreen = 0.25 if self.month in (5, 6, 7, 8, 9) else 0.6  # summer: mostly leafy
            pick = rng.random()  # always drawn, so the season never moves the trees
            pal = EVERGREEN if (leaves is None or pick < evergreen) else [scale(v, 0.8) for v in leaves]
            # each crown draws from its own stream: how it's painted never shifts the layout
            crng = np.random.default_rng(int(rng.integers(1 << 31)))
            left = x  # where it's drawn; the walk along the row goes on from x either way
            if self.konbini and x < self.konbini[1] and x + width > self.konbini[0]:
                # no tree in front of the konbini: it steps aside, or stays away
                left = min(self.konbini[0] - width, self.konbini[1], key=lambda v: abs(v - x))
            if abs(left - x) > 32:
                pass
            elif leaves is None and pick >= evergreen:
                self.bare_tree(lc, left + width / 2, rail - crown, width, bottom, crng)
            else:
                self.tree_crown(lc, left + width / 2, rail - crown, width, bottom, pal, crng)
            # sometimes a second crown right beside it, so trees group; else a gap
            x += width * (rng.uniform(0.45, 0.75) if rng.random() < 0.3 else 1) + (
                rng.uniform(12, 72) if rng.random() >= 0.3 else 0)
        lc.t = SOLID

    def bare_tree(self, lc: Canvas, cx, top, width, bottom, rng):
        """A broadleaf tree in winter, in the same smoothed-triangle outline as the leafy
        crowns: a trunk forking into branches up and out, and the fine twigs around the
        outer branches as an ordered dither the background shows through: half close to a
        branch, a quarter a little further out, so the crown is a few ragged fans with gaps
        between them, not a net. Branch tops face up, so they hold snow."""
        bark, twig = (70, 60, 58), (112, 100, 96)
        half = width / 2
        height = bottom - top
        span = height * 0.5

        def outline(x):
            u = min(1.0, abs(x - cx) / half)
            return top + span * (u ** 1.3)

        segs = []  # (x0, y0, x1, y1, width, depth)

        def room(x, y, ang):  # how far a branch can grow this way before leaving the crown
            d = 0.0
            while d < height * 2:
                px_, py_ = x + math.cos(ang) * (d + 0.5), y - math.sin(ang) * (d + 0.5)
                if py_ < outline(px_) + 1 or abs(px_ - cx) > half - 1:
                    break
                d += 0.5
            return d

        share = (0.45, 0.5, 0.6, 0.85)  # of the way to the crown's edge, per fork level

        def branch(x, y, ang, w, depth):
            # a zelkova's vase: each branch grows a share of the way to the crown's edge, so
            # the twigs at the last fork reach almost to the outline and a bare crown fills
            # the same shape as a leafy one
            length = room(x, y, ang) * share[depth] * rng.uniform(0.9, 1.1)
            if length < 1.5:
                return
            x2, y2 = x + math.cos(ang) * length, y - math.sin(ang) * length
            segs.append((x, y, x2, y2, w, depth))
            if depth < 3:
                for side in (-1, 1):
                    # trees grow up: each fork leans back toward vertical and never droops
                    a2 = ang + side * rng.uniform(0.25, 0.5)
                    a2 = a2 + (math.pi / 2 - a2) * 0.2
                    a2 = min(max(a2, math.radians(20)), math.radians(160))
                    branch(x2, y2, a2, max(1, w - 1), depth + 1)

        fork = top + height * 0.68  # low, so the limbs have room to rise
        for k in range(5):  # fanned across the broad crown
            u = (k - 2) / 2  # -1 .. 1
            # the outer limbs spread wider (about 35-40 degrees up), their forks lean upward
            branch(cx, fork, math.pi / 2 - math.copysign(abs(u) ** 0.7, u) * rng.uniform(0.85, 0.95), 2, 0)

        # twigs: distance to the nearest outer branch, then the ordered dither by distance
        x0, x1, y0, y1 = int(cx - half) - 1, int(cx + half) + 2, int(top) - 1, int(fork) + 2
        gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32) + 0.5
        dist = np.full(gx.shape, 99.0, np.float32)
        for sx0, sy0, sx1, sy1, _, depth in segs:
            if depth < 2:  # twigs only at the outer forks, where a crown is densest
                continue
            vx, vy = sx1 - sx0, sy1 - sy0
            t = np.clip(((gx - sx0) * vx + (gy - sy0) * vy) / max(1e-3, vx * vx + vy * vy), 0, 1)
            dist = np.minimum(dist, np.hypot(gx - sx0 - t * vx, gy - sy0 - t * vy))
        for (j, i), d in np.ndenumerate(dist):
            x, y = x0 + i, y0 + j
            if y < outline(x):
                continue
            if d <= 2.2:
                on = (x + y) % 2 == 0
            elif d <= 4.2:
                on = x % 2 == 0 and y % 2 == 0
            else:
                continue
            if on:
                lc.px(x, y, twig)

        lc.line([(round(cx), round(bottom)), (round(cx), round(fork))], bark, width=3)  # trunk
        for sx0, sy0, sx1, sy1, w, depth in segs:
            lc.line([(round(sx0), round(sy0)), (round(sx1), round(sy1))], bark, width=w,
                    normal=UP if depth >= 1 else FRONT)

    def tree_crown(self, lc: Canvas, cx, top, width, bottom, pal, rng):
        """One crown, as in the painting: a smoothed triangle (rounded peak, flanks falling
        to the fence) filled with many small leaf clusters. Clusters are drawn from the
        back and bottom up, and take a fixed step of a three-tone ramp by where they sit:
        light toward the top left where the light comes from, dark inside and below. The
        clusters along the outline make it finely bumpy."""
        half = width / 2
        height = bottom - top
        span = height * 0.5  # the flanks drop this far from the peak to the crown's edge

        def outline(x):  # the crown's top edge at column x
            u = min(1.0, abs(x - cx) / half)
            return top + span * (u ** 1.3)

        base = pal[rng.integers(len(pal))]
        # hue-shifted ramp: the dark step toward blue, the light one toward yellow-green
        mixc = lambda a, b, t: tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))
        ramp = [mixc(scale(base, 0.62), (28, 36, 70), 0.3), scale(base, 0.95),
                mixc(scale(base, 1.4), (170, 182, 104), 0.25)]
        lc.blob(cx, top + height * 0.68, half * 0.95, height * 0.36, ramp[0], rng, ragged=0.2, occ=0.6)
        cells = []
        for _ in range(int(width * height / 9)):
            x = cx + rng.uniform(-1, 1) * half * 0.95
            y = rng.uniform(outline(x), bottom)
            cells.append((y, x))
        for y, x in sorted(cells):  # top first: each lower cluster in front, so every clump shows its lit top
            r = rng.uniform(2.4, 4.2)
            depth = (y - outline(x)) / max(1.0, bottom - outline(x))  # 0 on the outline .. 1 deep
            light = (1 - depth) * 0.8 + (cx - x) / half * 0.25 + rng.uniform(-0.15, 0.15)
            col = ramp[2] if light > 0.62 else ramp[1] if light > 0.25 else ramp[0]
            occ = (0.75, 0.85, 0.95)[min(2, int((1 - depth) * 3))]  # three steps, like the ramp
            lc.blob(x, y + r * 0.6, r, r * 0.8, col, rng, ragged=0.2, occ=occ)

    def foreground(self, c: Canvas):
        rng = self.rng(4)
        if not self.detailed:  # the detailed houses are drawn down to the ground, to be seen
            self.ground_shadow(c)
        self.path(c, rng)
        if self.detailed:
            props.draw(c, "fence", self.snowy)
            self.grass(c, rng)
        else:
            self.grass(c, rng)
            self.railing(c, rng)
        if self.screens >= 3:
            poles = [int(self.w * 0.112), int(self.w * 0.905)]
        else:
            poles = [int(self.w * 0.18), int(self.w * 0.86)]
        if self.detailed:
            props.draw(c, "house", self.snowy)
            self.eaves.append(props.eave())  # the nearest house: longer icicles
            self.wires(c, street.draw(c, self.snowy))
            props.draw(c, "bins", self.snowy)
            props.draw(c, "vending", self.snowy)
        else:
            self.corner_house(c)
            self.bin(c, int(self.screen * 0.11), rng)
            self.vending(c, int(self.screen * 0.17), rng)
            self.wires(c, [self.utility_pole(c, x) for x in poles])
        if obon(self.when):
            self.lanterns(c, poles)

    def lanterns(self, c: Canvas, poles):
        """Obon: a rope of paper lanterns between the two poles, sagging over the city,
        red and white in turn, each glowing warm from inside (steady lamps)."""
        c.z, c.t = 0.07, SOLID
        (xa, xb), ya = poles, self.h * 0.68
        rope = (40, 34, 36)
        sag = 16
        for x in range(xa + 6, xb):
            u = (x - xa) / (xb - xa)
            y = int(round(ya + sag * 4 * u * (1 - u)))
            c.px(x, y, rope)
            if (x - xa) % 14 == 7:  # a lantern hangs here: red or white, clearly not a window
                red = ((x - xa) // 14) % 2 == 0
                body, glow = ((196, 52, 44), (255, 86, 60)) if red else ((232, 226, 210), (255, 238, 205))
                c.rect(x - 1, y + 1, x + 2, y + 2, (44, 36, 36))  # cap
                c.rect(x - 1, y + 2, x + 2, y + 6, body, kind=LAMP, rand=0.5, ecol=glow)
                c.px(x, y + 4, scale(body, 0.8), kind=LAMP, rand=0.5, ecol=scale(glow, 0.85))  # a rib
                c.rect(x - 1, y + 6, x + 2, y + 7, (44, 36, 36))

    def corner_house(self, c: Canvas):
        """The end of a house cut by the left edge, measured off the concept painting (960
        px coordinates): a 12 px wall, a heavy tiled roof sloping out to an eave at x 20,
        a balcony sticking out to x 19, a drain pipe, two small windows. Backlit at dusk,
        so its wall is a mid tone, not pale."""
        k = self.h / 180
        Y = lambda v: int(round(v * k))
        wall, roof = (150, 140, 152), (58, 54, 82)
        c.z, c.t = 0.05, SOLID
        # shifted 10 px into the picture so a bar along the screen edge doesn't hide it;
        # the house still runs on past the edge
        dx = 10
        body, eave = 12 + dx, 21 + dx
        slope = (Y(84) - Y(72)) / 21
        roof_top = lambda x: Y(72) + slope * (x - dx)
        bottom = int(self.path_y(0)) + 1
        c.rect(0, Y(85), body, bottom, wall, occ=0.85)
        c.rect(body - 2, Y(85), body, bottom, wall, normal=side_normal(True), occ=0.85)
        # roof: a heavy mass from y 72 at the edge down to the eave, tiles in faint rows
        c.poly([(0, roof_top(0)), (eave, Y(84)), (eave, Y(86)), (0, Y(86))], roof, normal=norm((0.35, -0.75, 0.55)))
        for ty in range(int(roof_top(0)) + 3, Y(85), 3):  # tile rows, only inside the roof's outline
            for x in range(eave):
                y = ty + round(x / eave)
                if y > roof_top(x) + 1:
                    c.px(x, y, scale(roof, 0.82), normal=norm((0.35, -0.75, 0.55)))
        c.poly([(0, roof_top(0)), (eave, Y(84)), (eave, Y(85)), (0, roof_top(0) + 1)], scale(roof, 1.25), normal=UP)  # lit edge
        c.rect(0, Y(86), eave, Y(87), scale(roof, 0.6))  # gutter
        self.eaves.append((0, eave, Y(87), 2.0, c.z))  # the nearest house: longer icicles
        c.rect(0, Y(87), body, Y(89), scale(wall, 0.6), occ=0.6)  # shadow under the eave
        # upper floor: a tall window cut by the edge, dark glass (only the one below is lit)
        c.rect(dx - 1, Y(91), dx + 5, Y(103), scale(wall, 0.45))
        c.rect(dx - 2, Y(91), dx - 1, Y(103), scale(wall, 0.75))
        c.rect(dx + 5, Y(91), dx + 6, Y(103), scale(wall, 0.75))
        c.rect(dx + 2, Y(91), dx + 3, Y(103), scale(wall, 0.65))  # two sliding panes
        c.rect(body - 1, Y(86), body, bottom, (112, 108, 120))  # drain pipe, behind the balcony
        # balcony sticking out past the wall
        c.rect(0, Y(104), eave - 2, Y(105), (52, 50, 64))  # rail
        for bx in range(0, eave - 2, 2):
            c.rect(bx, Y(105), bx + 1, Y(113), (60, 58, 72))
        c.rect(0, Y(113), eave - 2, Y(116), (120, 116, 128), normal=UP)  # slab
        c.rect(0, Y(115), eave - 2, Y(116), (64, 60, 74))
        c.rect(0, Y(122), body, Y(124), scale(wall, 0.7))  # floor band
        # ground floor: one warm window, two panes in a frame
        wx0, wx1, wy0, wy1 = dx - 1, dx + 7, Y(132), Y(142)
        c.rect(wx0 - 1, wy0 - 1, wx1 + 1, wy1 + 1, scale(wall, 0.78))
        c.rect(wx0, wy0, wx1, wy1, scale(wall, 0.5), kind=WINDOW, rand=0.05, ecol=FLAT)
        c.rect((wx0 + wx1) // 2, wy0, (wx0 + wx1) // 2 + 1, wy1, scale(wall, 0.78))

    def ground_shadow(self, c: Canvas):
        """Behind the lower half of the fence the bottoms of houses and trees sit in deep
        shadow, as in the painting (near black from the middle rail down): it grounds the
        row. Only sky and sun light fade; lit windows still show."""
        top, bottom = int(self.rail_y(0)) + 4, int(self.path_y(0)) + 1
        t = np.clip((np.arange(self.h) - top) / 4, 0, 1)[:, None] * (np.arange(self.h) <= bottom)[:, None]
        for cv in (c, self.leaves):
            if cv is None:
                continue
            behind = cv.depth > 0.06
            cv.occ = np.where(behind, cv.occ * (1 - 0.8 * t), cv.occ).astype(np.float32)
            cv.sun = np.where(behind, cv.sun * (1 - 0.9 * t), cv.sun).astype(np.float32)

    def path(self, c: Canvas, rng):
        h, w = self.h, self.w
        top = self.path_y(0)
        c.t, c.z = GROUND, 0.04
        yy, xx = np.mgrid[0:h, 0:w]
        surface = yy >= top + 1
        base = np.array([112, 104, 104], np.float32)
        noise = rng.random((h, w))
        col = np.broadcast_to(base, (h, w, 3)).copy()
        col[noise < 0.08] *= 0.9
        col[noise > 0.96] *= 1.06
        c.fill(surface, col, normal=(0, -0.9, 0.45))
        c.rect(0, top, w, top + 1, (196, 190, 184), normal=UP)  # curb
        for _ in range(int(w / 40)):  # puddles, only shown when it rains
            px_ = rng.uniform(0, w)
            c.puddle |= ((xx - px_) / rng.uniform(5, 11)) ** 2 + ((yy - (top + 4.5)) / 1.4) ** 2 <= 1
        c.puddle &= c.tag == GROUND
        scatter = ground_scatter(self.month)
        if scatter:  # its own stream: petals and leaves only some months must not move the props
            srng = self.rng(41)
            for _ in range(int(w * 0.15)):
                c.px(srng.uniform(0, w), srng.uniform(top + 2, h), scatter[srng.integers(len(scatter))], normal=UP)

    def grass(self, c: Canvas, rng):
        """Tufts along the curb."""
        top = self.path_y(0)
        c.t, c.z = FOLIAGE, 0.04
        green = [(70, 112, 62), (58, 98, 56), (88, 126, 70)]
        for x in range(self.w):
            if rng.random() < 0.12:
                c.rect(x, top - rng.integers(1, 3), x + 1, top + 1, green[rng.integers(3)], normal=UP)
        c.t = SOLID

    def railing(self, c: Canvas, rng):
        c.t, c.z = SOLID, 0.06
        rail = (78, 68, 66)
        for x in range(self.w):
            y = int(round(self.rail_y(x)))
            mid = int(round((self.rail_y(x) + self.path_y(x)) / 2))
            c.rect(x, y - 1, x + 1, y, scale(rail, 1.15), normal=UP)
            c.rect(x, y, x + 1, y + 2, rail, occ=0.8)  # top rail 2 px, as in the painting
            c.rect(x, mid, x + 1, mid + 1, rail, occ=0.85)
        step = int(round(2.0 * self.ppm(self.path_y(0))))  # a post every 2 m
        for px_ in range(int(rng.integers(2, step)), self.w, step):
            y = int(round(self.rail_y(px_)))
            bottom = int(round(self.path_y(px_))) + 1
            c.rect(px_, y - 1, px_ + 2, bottom, rail)
            c.rect(px_ + 1, y - 1, px_ + 2, bottom, scale(rail, 0.8), normal=side_normal(True))


    def vending(self, c: Canvas, x, rng):
        """A drinks machine, measured off the concept painting: 21 x 35 px, a white body
        that takes the dusk light, a display of four rows of drinks lit warm peach, a coin
        slot at the right, a wide take-out flap, a darker base."""
        base = int(round(self.path_y(x))) + 3
        m = self.ppm(base)
        W, H = int(round(1.38 * m)), int(round(2.25 * m))
        body = [(222, 220, 218), (196, 48, 48), (60, 96, 176)][rng.integers(3)]
        top = base - H
        c.z, c.t = 0.035, SOLID
        c.rect(x, top, x + W, base, body)
        c.rect(x + W - 2, top, x + W, base, scale(body, 0.82), normal=side_normal(True))
        c.rect(x, top - 1, x + W, top, scale(body, 1.05), normal=UP)
        c.rect(x + 1, top + 1, x + W - 3, top + 2, scale(body, 0.9))  # header band, unlit
        win_top, win_bot = top + 3, top + int(H * 0.56)
        glow = (255, 214, 176)
        c.rect(x + 1, win_top, x + W - 3, win_bot, scale(body, 0.7))  # the case behind the glass
        drinks = [(220, 90, 70), (90, 130, 210), (236, 200, 90), (110, 180, 110), (240, 236, 228), (170, 110, 80)]
        for row, yy in enumerate(range(win_top + 1, win_bot - 2, 4)):  # lit rows of drinks, dark gaps
            c.rect(x + 2, yy, x + W - 4, yy + 2, (200, 190, 184), kind=VENDING, ecol=glow)
            for i, xx in enumerate(range(x + 2, x + W - 4, 2)):
                col = drinks[(i * 3 + row * 2 + x) % len(drinks)]
                lit = tuple(round(col[k] * 0.3 + glow[k] * 0.7) for k in range(3))  # seen through warm light
                c.rect(xx, yy, xx + 1, yy + 2, col, kind=VENDING, ecol=lit)
        c.rect(x + W - 6, win_bot + 3, x + W - 4, win_bot + 6, (40, 40, 44))  # coin slot / card reader
        c.rect(x + 2, base - 7, x + W - 3, base - 3, (30, 30, 34))  # take-out flap
        c.rect(x + 2, base - 7, x + W - 3, base - 6, scale(body, 0.6))
        c.rect(x, base - 2, x + W, base, scale(body, 0.7))  # base
        c.lights.append((x + W / 2, (win_top + win_bot) / 2, (255, 210, 170), self.h * 0.15, (x, top - 1, x + W, base)))

    def bin(self, c: Canvas, x, rng):
        base = int(round(self.path_y(x))) + 4
        m = self.ppm(base)
        W, H = int(round(0.45 * m)), int(round(0.9 * m))
        c.z, c.t = 0.035, SOLID
        for i, col in enumerate([(120, 124, 128), (70, 120, 170)]):  # burnable + bottles/cans
            bx = x + i * (W + 1)
            c.rect(bx, base - H, bx + W, base, col)
            c.rect(bx + W - 1, base - H, bx + W, base, scale(col, 0.8), normal=side_normal(True))
            c.rect(bx - 1, base - H - 1, bx + W + 1, base - H + 1, scale(col, 0.75), normal=UP)
            c.rect(bx + 2, base - H + 3, bx + W - 2, base - H + 4, (30, 30, 34))  # slot


    def utility_pole(self, c: Canvas, ux):
        """A concrete pole, measured off the concept painting: 8 px thick and round (a lit
        edge, the body, a shaded edge), one crossarm near the top, a transformer hanging
        beside it, step bolts and the yellow-black guard sleeve at the bottom. Returns the
        wire anchors: (far, near)."""
        h = self.h
        bottom = int(round(self.path_y(ux))) + 1
        m = self.ppm(bottom)
        wpx = max(4, int(round(0.52 * m)))
        top = int(h * 0.05)
        concrete = (98, 96, 94)  # dark enough to stand against the dusk sky
        c.z, c.t = 0.08, SOLID
        c.rect(ux, top, ux + wpx, bottom, concrete)  # body, facing us
        c.rect(ux, top, ux + 1, bottom, concrete, normal=norm((-0.75, 0, 0.66)))  # round: left edge
        c.rect(ux + wpx - 2, top, ux + wpx, bottom, concrete, normal=side_normal(True))  # and right
        c.rect(ux, top - 1, ux + wpx, top, scale(concrete, 1.05), normal=UP)  # cap
        for y in range(int(h * 0.3), bottom - 30, 6):  # step bolts
            c.rect(ux - 1, y, ux, y + 1, (70, 68, 66))
            c.rect(ux + wpx, y + 3, ux + wpx + 1, y + 4, (70, 68, 66))
        guard = int(round(1.3 * m))
        for y in range(bottom - guard, bottom):
            col = (178, 158, 92) if ((y // 3) % 2) else (66, 62, 58)
            c.rect(ux - 1, y, ux + wpx + 1, y + 1, col)
        # one crossarm, perpendicular to the fence and the wires, so it points at us. In
        # perspective it runs toward the vanishing point in the middle of the view at the
        # horizon: its near end away from it (up and outward), its far end toward it. The
        # two wires, one on each end, hang a few px apart; the far one passes behind the pole.
        ay = int(h * 0.075)
        cx, cy = ux + wpx / 2, ay
        vx, vy = cx - self.w / 2, cy - self.horizon
        n = math.hypot(vx, vy)
        L = 1.8 * m  # projected length of the arm
        dx, dy = vx / n * L / 2, vy / n * L / 2
        near = (int(round(cx + dx)), int(round(cy + dy)))
        far = (int(round(cx - dx)), int(round(cy - dy)))
        arm = (84, 82, 80)
        c.line([far, near], arm, normal=UP)
        c.line([(far[0], far[1] + 1), (near[0], near[1] + 1)], (68, 66, 66))
        c.line([(far[0], far[1] + 2), (near[0], near[1] + 2)], (52, 50, 50))  # 3 px thick, as in the painting
        anchors = []
        for ex, ey in (far, near):
            c.rect(ex, ey - 2, ex + 1, ey, (200, 200, 196))  # the insulator lifts the wire clear of the arm
            anchors.append((ex, ey - 3))
        tw, th = int(round(0.8 * m)), int(round(1.3 * m))  # 12 x 20 px, as in the painting
        ty, tx = int(h * 0.15), ux + wpx + 3
        c.rect(ux + wpx, ty + 2, tx, ty + 3, (60, 60, 60))  # bracket
        c.rect(ux + wpx, ty + th - 3, tx, ty + th - 2, (60, 60, 60))
        tank = (108, 116, 110)
        c.rect(tx, ty, tx + tw, ty + th, tank)
        c.rect(tx, ty, tx + 1, ty + th, tank, normal=norm((-0.75, 0, 0.66)))
        c.rect(tx + tw - 2, ty, tx + tw, ty + th, tank, normal=side_normal(True))
        c.rect(tx - 1, ty - 1, tx + tw + 1, ty, scale(tank, 0.85), normal=UP)  # lid
        c.rect(tx, ty + th // 3, tx + tw, ty + th // 3 + 1, scale(tank, 0.8))  # cooling band
        return anchors

    def wires(self, c: Canvas, anchors):
        """Two wires, one on each end of the crossarm, each running on past the poles: from
        the left edge through the same insulator of every pole to the right edge. The far
        wire passes behind the poles. Calm, shallow sag, dipping a little toward the next
        poles off screen."""
        c.t = WIRE
        wire = (36, 34, 40)
        anchors = sorted(anchors, key=lambda a: a[0][0])
        pole = np.isclose(c.depth, street.DEPTH if self.detailed else 0.08) & (c.tag == SOLID)  # the poles, arms and transformers
        keep = {k: getattr(c, k)[pole].copy() for k in ("alb", "nrm", "depth", "occ", "tag", "ekind", "erand", "ecol")}
        for j in range(2):
            pts = [a[j] for a in anchors]
            c.curve((-2, pts[0][1] + 5), pts[0], 3, wire)
            for a, b in zip(pts, pts[1:]):
                c.curve(a, b, 6 + (b[0] - a[0]) / 100, wire)
            c.curve(pts[-1], (self.w + 2, pts[-1][1] + 5), 3, wire)
            if j == 0:  # the far wire goes behind the poles: put them back over it
                for k, v in keep.items():
                    getattr(c, k)[pole] = v
        c.t = SOLID

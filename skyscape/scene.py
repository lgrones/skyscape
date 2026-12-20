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
TOWERS = [(232, 234, 238), (204, 214, 226), (182, 198, 216), (236, 226, 212), (214, 214, 220), (198, 204, 200)]
WARM = (255, 212, 140)
COOL = (206, 224, 255)
LEAVES = [(58, 104, 66), (48, 90, 60), (74, 118, 70), (62, 98, 74)]
EVERGREEN = [(46, 84, 66), (38, 72, 58), (56, 92, 70)]
DARK_LEAVES = [(34, 60, 52), (40, 70, 56), (30, 52, 48)]


def season_leaves(month: int):
    if month in (3, 4):
        return [(232, 170, 190), (220, 150, 176), (240, 196, 206)]  # sakura
    if month == 10:
        return [(196, 128, 56), (178, 104, 48), (214, 160, 74)]
    if month == 11:
        return [(178, 70, 48), (196, 96, 54), (150, 60, 46)]
    if month in (12, 1, 2):
        return None  # bare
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
    def __init__(self, width: int, height: int, when: datetime, seed: int = 11, screen: int = 320):
        self.w, self.h = width, height
        self.when = when
        self.month = when.month
        self.seed = seed
        self.screen = screen
        self.screens = max(1, round(width / screen))
        self.horizon = round(height * 0.6)
        self.rows = 9
        self.leaves = None  # optional separate Canvas for the tree row, swayed live
        self.trunks = []  # kept for the live shader: x of trees that sway from a root
        self.train = None  # (canvas, y, depth) once the railway is built
        self.bush_depth = 0.3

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
        self.skyline(c)
        self.landmarks(c)
        self.city(c)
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

    # the cone's profile, measured off the concept painting: distance from the axis as a
    # share of the half-width -> drop below the summit as a share of the height
    FUJI = ((0, .06, .12, .18, .24, .3, .36, .42, .48, .55, .67, .79, 1),
            (0, .045, .11, .25, .43, .5, .61, .7, .8, .84, .89, .93, 1))

    def volcano(self, c: Canvas):
        """A lone snow-capped cone on the far right, like the one in every Kanto sunset:
        rounded summit, a steep upper cone, long gentle skirts; snow in streaks."""
        cx = self.w * (0.81 if self.screens >= 3 else 0.75)
        height, half = self.h * 0.122, self.screen * 0.31
        snow_share = 0.15 if self.month in (7, 8, 9) else 0.35 if self.month in (6, 10) else 0.55
        rng = self.rng(8)
        c.z, c.t = 0.79, SOLID  # nearer than its distance, or the haze swallows it
        rock, snow = (126, 122, 210), (236, 232, 244)
        tops = {}
        for x in range(int(cx - half), int(cx + half) + 1):
            d = abs(x - cx) / half
            if d >= 1:
                continue
            top = tops[x] = round(self.horizon - height * (1 - float(np.interp(d, *self.FUJI))))
            c.rect(x, top, x + 1, self.horizon + 2, rock, normal=self._slope(x, cx))
        # snow: a cap over the summit, then rays down the fall lines from the summit, with
        # bare rock between them; near the top the rays merge into a snowfield
        peak, deep = min(tops.values()), height * snow_share
        for x in range(round(cx - 6), round(cx + 7)):
            self._snow(c, x, tops[x], tops[x] + 2, snow, cx)
        dx = -half * 0.3
        while dx < half * 0.3:
            end_x = cx + dx
            # rays end a little below the outline, the centre ones longest
            reach = deep * rng.uniform(0.7, 1.1) * (1 - abs(dx) / half * 2.2)
            end_y = max(tops[round(end_x)] + 1.5, peak + reach)
            if end_y - tops[round(end_x)] < reach + 2 and reach > 2:
                steps = int(max(abs(dx), end_y - peak)) + 1
                for i in range(steps + 1):  # one pixel per step: corner-to-corner diagonals
                    x = round(cx + dx * i / steps)
                    y = round(peak + (end_y - peak) * i / steps)
                    if y >= tops[x]:
                        self._snow(c, x, y, y + 1, snow, cx)
            dx += rng.uniform(2.6, 4.2)

    @staticmethod
    def _slope(x, cx):
        return norm(((0.35 if x > cx else -0.35), -0.5, 0.8))

    def _snow(self, c: Canvas, x, y0, y1, col, cx):
        c.t = PEAK
        c.rect(x, y0, x + 1, y1, col, normal=self._slope(x, cx))
        c.t = SOLID

    def skyline(self, c: Canvas):
        """The far city on the horizon: a low band of blocks with a few mid-rises, all in
        the lavender of the distance. Nothing tall: the hills and Fuji stay the outline."""
        rng = self.rng(1)
        w, base = self.w, self.horizon + 1
        cols = [(118, 110, 160), (110, 104, 152), (126, 116, 168), (104, 98, 146)]
        c.z, c.t = 0.78, SOLID  # in front of the ridges, behind the city
        flat = norm((0, -0.3, 0.9))
        x = 0
        while x < w:  # low far fabric, 1-4 px over the ridge foot
            bw = int(rng.integers(3, 9))
            top = base - int(rng.integers(2, 5))
            c.rect(x, top, x + bw, base + 6, cols[rng.integers(len(cols))], normal=flat)
            if rng.random() < 0.3:  # a lit window or two
                c.px(x + int(rng.integers(0, bw)), top + 1, (90, 84, 120), kind=WINDOW, rand=rng.random(), ecol=WARM)
            x += bw
        fuji = (self.w * 0.81 - self.screen * 0.3, self.w * 0.81 + self.screen * 0.3)
        for i in range(self.screens):
            for _ in range(int(rng.integers(3, 6))):
                mx = int((i + rng.uniform(0.05, 0.95)) * self.screen)
                tall = 6 if fuji[0] < mx < fuji[1] else 9  # under the ridge, now and then just over
                self.midrise(c, mx, base, int(rng.integers(5, 10)), int(rng.integers(5, tall)),
                             cols[rng.integers(len(cols))], rng)

    def midrise(self, c: Canvas, x, base, bw, bh, col, rng):
        """A far mid-rise block: flat face, a darker side, rows of tiny windows, maybe a
        water tank or an antenna on the roof."""
        top = base - bh
        c.rect(x, top, x + bw, base + 4, col, normal=norm((0, -0.3, 0.9)))
        c.rect(x + bw - 1, top, x + bw, base + 4, scale(col, 0.86), normal=norm((0, -0.3, 0.9)))
        for wy in range(top + 2, base, 2):
            for wx in range(x + 1, x + bw - 1, 2):
                if rng.random() < 0.35:
                    c.px(wx, wy, scale(col, 0.8), kind=WINDOW, rand=rng.random(), ecol=WARM)
        roof = rng.random()
        if roof < 0.3:
            c.rect(x + 1, top - 2, x + 3, top, scale(col, 0.9))
        elif roof < 0.5:
            c.rect(x + bw // 2, top - 3, x + bw // 2 + 1, top, scale(col, 0.85))

    def landmarks(self, c: Canvas):
        c.z = 0.92
        cx = int(self.w * 0.47)
        self.lattice_tower(c, cx, self.horizon + 1, int(self.h * 0.27))

    def lattice_tower(self, c: Canvas, cx, base, height):
        red, white = (206, 82, 60), (236, 232, 226)
        top = base - height
        for y in range(top, base):
            t = (y - top) / height
            half = 0.5 + t * t * 4.5
            band = red if ((y - top) // 4) % 2 == 0 else white
            for x in range(int(round(cx - half)), int(round(cx + half)) + 1):
                hollow = t > 0.45 and abs(x - cx) < half - 1 and (x + y) % 2 == 0
                if not hollow:
                    c.px(x, y, band, normal=side_normal(x > cx) if abs(x - cx) > half - 1 else FRONT)
        for deck in (0.42, 0.62):
            dy = int(top + height * deck)
            half = 0.5 + deck * deck * 4.5 + 1
            c.rect(cx - half, dy, cx + half + 1, dy + 1, white, normal=UP)
        c.px(cx, top - 1, (180, 40, 40), kind=BEACON, ecol=(255, 70, 60))


    # -- city -----------------------------------------------------------------

    def city(self, c: Canvas):
        rng = self.rng(2)
        leaves = season_leaves(self.month) or [(84, 92, 80)]
        rail_row = 5
        c.z, c.t = 0.7, SOLID  # streets and gardens showing between the houses
        c.rect(0, self.horizon + 3, self.w, self.path_y(0), (88, 84, 92), normal=norm((0, -0.6, 0.8)), occ=0.75)
        for r in range(self.rows):
            base = self.row_base(r)
            s = self.row_scale(r)
            c.z = lerp(0.85, 0.3, (r / (self.rows - 1)) ** 0.8)
            x = -int(rng.integers(0, int(8 * s) + 2))
            while x < self.w:
                bw = int(rng.uniform(6, 15) * s) + 2
                d = self.district(x)
                bh = int(rng.uniform(4.5, 6.2) * s) + 2
                if r <= 5 and rng.random() < 0.03 + 0.08 * max(0, d):
                    # mid-rise; in the far rows it stays under the ridge so the hills read
                    tall = int(bh * rng.uniform(2.2, 3.4))
                    under_fuji = abs(x - self.w * 0.81) < self.screen * 0.3
                    if r <= 3 or under_fuji:
                        tall = min(tall, base - (self.horizon - self.RIDGE + 1))
                    self.block(c, x, base, int(bw * 1.1), tall, s, rng)
                elif s >= 1.15:
                    self.house(c, x, base, bw, bh, s, rng)
                else:
                    self.building(c, x, base, bw, bh, s, rng, warm=d < 0.3)
                x += bw + int(rng.integers(0, 2 + int(s * 2)))
            c.t = FOLIAGE  # garden trees between the houses
            for _ in range(int(self.w / 45)):
                tx, rr = rng.uniform(0, self.w), 1.5 + 2.2 * s
                c.blob(tx, base - rr * 0.6, rr * 1.2, rr, leaves[rng.integers(len(leaves))], rng, ragged=0.5)
            c.t = SOLID
            if r == rail_row:
                self.railway(c, base, s)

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

    def house(self, c: Canvas, x, base, bw, bh, s, rng):
        """A near two-storey house: hip roof with an eave, window pairs, a door."""
        wall = HOUSE_WALLS[rng.integers(len(HOUSE_WALLS))]
        roof = HOUSE_ROOFS[rng.integers(len(HOUSE_ROOFS))]
        if rng.random() < 0.3:
            bh = int(bh * 0.62)  # single storey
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
        ww, wh = max(2, round(1.6 * s)), max(2, round(1.5 * s))
        for f in range(floors):
            wy = int(top + f * fh + fh * 0.35)
            n = max(1, int((bw - 3) / (ww + 3)))
            for i in range(n):
                wx = int(x + 2 + i * (bw - 4) / n + ((bw - 4) / n - ww) / 2)
                if f == floors - 1 and i == n - 1 and n > 1:  # door
                    c.rect(wx, base - wh - 1, wx + ww, base, scale(wall, 0.55))
                    continue
                c.rect(wx - 1, wy - 1, wx + ww + 1, wy + wh + 1, scale(wall, 0.8))  # frame
                lit = WARM if rng.random() < 0.85 else COOL
                c.rect(wx, wy, wx + ww, wy + wh, scale(wall, 0.6), kind=WINDOW, rand=rng.random(), ecol=lit)
        rh = max(2, round(rng.uniform(2.6, 3.8) * s))
        eave = max(1, round(0.8 * s))
        if rng.random() < 0.4:  # gable seen from the side: a triangle, one slope lit, one shaded
            mid = x + bw / 2
            c.poly([(x - eave, top + 1), (mid, top - rh * 1.3), (mid, top + 1)], roof, normal=norm((-0.5, -0.7, 0.5)))
            c.poly([(mid, top - rh * 1.3), (x + bw + eave, top + 1), (mid, top + 1)], roof, normal=norm((0.5, -0.7, 0.5)))
        else:  # hip roof
            c.poly([(x - eave, top + 1), (x + bw * 0.22, top - rh), (x + bw * 0.78, top - rh), (x + bw + eave, top + 1)],
                   roof, normal=norm((0, -0.75, 0.55)))
        c.rect(x - eave, top, x + bw + eave, top + 1, scale(roof, 0.7))  # eave shadow line
        for tx in range(int(x + 1), int(x + bw), 3):  # tile rows
            c.rect(tx, top - rh + 1, tx + 1, top, scale(roof, 0.88), normal=norm((0, -0.75, 0.55)))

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

    def treeline(self, c: Canvas):
        """Dark tree crowns between the houses and the fence, in clumps; on their own
        canvas when the live wallpaper sways them."""
        rng = self.rng(3)
        lc = self.leaves if self.leaves is not None else c
        leaves = season_leaves(self.month)
        lc.t, lc.z = FOLIAGE, self.bush_depth
        x = rng.uniform(-20, 20)
        bottom = self.path_y(0)
        while x < self.w + 20:
            width = rng.uniform(18, 50)
            crown = rng.uniform(4, 13)  # how far the clump rises above the fence line
            pal = EVERGREEN if (leaves is None or rng.random() < 0.6) else [scale(v, 0.8) for v in leaves]
            for k in range(int(width / 2.2)):  # back to front, low to high: a rounded mound of crowns
                u = rng.uniform(0.05, 0.95)
                px_ = x + u * width
                lift = crown * math.sin(math.pi * u) ** 0.7 * rng.uniform(0.6, 1.0)
                rx = rng.uniform(4, 8)
                lc.blob(px_, bottom - 6 - lift + rng.uniform(-2, 4), rx, rx * rng.uniform(0.75, 0.95),
                        scale(pal[rng.integers(len(pal))], 0.8), rng, ragged=0.75, occ=rng.uniform(0.65, 0.95))
            for k in range(int(width / 6)):  # fill under the crowns down to the path
                lc.blob(x + rng.uniform(0, width), bottom - rng.uniform(0, 5), rng.uniform(5, 9), rng.uniform(4, 6),
                        scale(DARK_LEAVES[rng.integers(3)], 0.85), rng, ragged=0.6, occ=0.6)
            x += width + rng.uniform(8, 60)
        lc.t = SOLID

    def foreground(self, c: Canvas):
        rng = self.rng(4)
        self.path(c, rng)
        self.railing(c, rng)
        if self.screens >= 3:
            poles = [int(self.w * 0.112), int(self.w * 0.905)]
        else:
            poles = [int(self.w * 0.18), int(self.w * 0.86)]
        self.corner_house(c)
        self.bin(c, int(self.screen * 0.11), rng)
        self.vending(c, int(self.screen * 0.17), rng)
        anchors = [self.utility_pole(c, x) for x in poles]
        self.wires(c, anchors)

    def corner_house(self, c: Canvas):
        """The end of a house cut by the left edge: wall, eave, balcony, a lit window."""
        h = self.h
        wall, roof = (214, 206, 214), (70, 72, 88)
        c.z, c.t = 0.05, SOLID
        right_edge, top, bottom = 22, int(h * 0.36), self.path_y(0)
        c.rect(0, top, right_edge, bottom, wall)
        c.rect(right_edge - 3, top, right_edge, bottom, wall, normal=side_normal(True))
        c.poly([(0, top - 10), (right_edge + 6, top + 1), (right_edge + 6, top + 3), (0, top - 7)], roof,
               normal=norm((0.3, -0.7, 0.6)))  # eave reaching out over the wall
        c.rect(0, top + 3, right_edge + 4, top + 4, scale(roof, 0.7))
        c.rect(3, top + 8, 13, top + 22, scale(wall, 0.55), kind=WINDOW, rand=0.02, ecol=WARM)  # upper window
        c.rect(2, top + 7, 14, top + 8, scale(wall, 0.8))
        bal = int(h * 0.6)
        c.rect(0, bal, right_edge + 5, bal + 2, (170, 166, 176), normal=UP)  # balcony slab
        c.rect(0, bal - 8, right_edge + 5, bal - 7, (60, 58, 70))  # balcony rail
        for bx in range(1, right_edge + 5, 3):
            c.rect(bx, bal - 7, bx + 1, bal, (60, 58, 70))
        c.rect(2, bal + 6, 14, bal + 22, scale(wall, 0.55), kind=WINDOW, rand=0.3, ecol=WARM)  # lower window
        c.rect(right_edge - 2, top + 4, right_edge - 1, bottom, (150, 146, 156))  # drain pipe
        c.rect(14, bal + 26, 21, bal + 31, (200, 200, 204))  # AC unit
        c.rect(15, bal + 27, 20, bal + 30, (150, 150, 156))

    def path(self, c: Canvas, rng):
        h, w = self.h, self.w
        top = self.path_y(0)
        c.t, c.z = GROUND, 0.04
        yy, xx = np.mgrid[0:h, 0:w]
        surface = yy >= top + 1
        base = np.array([150, 140, 136], np.float32)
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
        if scatter:
            for _ in range(int(w * 0.15)):
                c.px(rng.uniform(0, w), rng.uniform(top + 2, h), scatter[rng.integers(len(scatter))], normal=UP)
        c.t = FOLIAGE
        green = [(70, 112, 62), (58, 98, 56), (88, 126, 70)]
        for x in range(w):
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
            c.rect(x, y, x + 1, y + 1, rail, occ=0.8)
            c.rect(x, mid, x + 1, mid + 1, rail, occ=0.85)
        step = int(round(2.0 * self.ppm(self.path_y(0))))  # a post every 2 m
        for px_ in range(int(rng.integers(2, step)), self.w, step):
            y = int(round(self.rail_y(px_)))
            bottom = int(round(self.path_y(px_))) + 1
            c.rect(px_, y - 1, px_ + 2, bottom, rail)
            c.rect(px_ + 1, y - 1, px_ + 2, bottom, scale(rail, 0.8), normal=side_normal(True))


    def vending(self, c: Canvas, x, rng):
        base = int(round(self.path_y(x))) + 3
        m = self.ppm(base)
        W, H = int(round(1.0 * m)), int(round(1.83 * m))
        body = [(232, 232, 228), (196, 48, 48), (60, 96, 176)][rng.integers(3)]
        top = base - H
        c.z, c.t = 0.035, SOLID
        c.rect(x, top, x + W, base, body)
        c.rect(x + W - 2, top, x + W, base, scale(body, 0.82), normal=side_normal(True))
        c.rect(x, top - 1, x + W, top, scale(body, 1.08), normal=UP)
        c.rect(x + 1, top + 1, x + W - 3, top + 3, (240, 236, 220), kind=SIGN, rand=0.0, ecol=(255, 250, 235))  # header
        win_top, win_bot = top + 4, top + int(H * 0.55)
        c.rect(x + 1, win_top, x + W - 3, win_bot, (196, 214, 226), kind=VENDING, ecol=(226, 242, 255))
        drinks = [(220, 60, 50), (60, 120, 220), (240, 200, 60), (80, 180, 90), (240, 240, 240), (150, 90, 60)]
        for row, yy in enumerate(range(win_top + 1, win_bot - 1, 3)):
            for i, xx in enumerate(range(x + 2, x + W - 3, 2)):
                col = drinks[(i * 3 + row * 2 + x) % len(drinks)]
                c.rect(xx, yy, xx + 1, yy + 2, col, kind=VENDING, ecol=col)
            c.rect(x + 1, yy + 2, x + W - 3, yy + 3, (120, 130, 140), kind=VENDING, ecol=(150, 160, 170))  # buttons
        c.rect(x + W - 6, win_bot + 2, x + W - 4, win_bot + 5, (40, 40, 44))  # coin slot / card reader
        c.rect(x + 2, base - 5, x + W - 4, base - 2, (30, 30, 34))  # take-out flap
        c.rect(x + 2, base - 5, x + W - 4, base - 4, scale(body, 0.6))
        c.lights.append((x + W / 2, (win_top + win_bot) / 2, (200, 226, 255), self.h * 0.2))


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
        """A concrete pole: 0.35 m thick, crossarms, a transformer, step bolts and the
        yellow-black guard sleeve at the bottom."""
        h = self.h
        bottom = int(round(self.path_y(ux))) + 1
        m = self.ppm(bottom)
        wpx = max(3, int(round(0.35 * m)))
        top = int(h * 0.04)
        concrete = (128, 126, 122)
        c.z, c.t = 0.08, SOLID
        for y in range(top, bottom):
            x0, x1 = ux, ux + wpx
            c.rect(x0, y, x1, y + 1, concrete, normal=side_normal(False))
            c.rect(x0 + (x1 - x0) // 2, y, x1, y + 1, concrete, normal=side_normal(True))
        for y in range(int(h * 0.3), bottom - 30, 6):  # step bolts
            c.rect(ux - 1, y, ux, y + 1, (70, 68, 66))
            c.rect(ux + wpx, y + 3, ux + wpx + 1, y + 4, (70, 68, 66))
        guard = int(round(1.3 * m))
        for y in range(bottom - guard, bottom):
            col = (178, 158, 92) if ((y // 3) % 2) else (66, 62, 58)
            c.rect(ux - 1, y, ux + wpx + 1, y + 1, col)
        arms = []
        for i, ay in enumerate((int(h * 0.08), int(h * 0.135))):
            half = int(round((0.95 - i * 0.25) * m))
            c.rect(ux - half, ay, ux + wpx + half, ay + 1, (72, 70, 68), normal=UP)
            c.rect(ux - half, ay + 1, ux + wpx + half, ay + 2, (52, 50, 50))
            for ix in (ux - half, ux + wpx + half - 1):  # insulators
                c.rect(ix, ay - 1, ix + 1, ay, (200, 200, 196))
            arms += [(ux - half, ay - 1), (ux + wpx + half - 1, ay - 1)]
        tw, th = int(round(0.55 * m)), int(round(1.0 * m))
        ty = int(h * 0.19)
        c.rect(ux + wpx, ty + 2, ux + wpx + 2, ty + 3, (60, 60, 60))
        c.rect(ux + wpx + 2, ty, ux + wpx + 2 + tw, ty + th, (138, 146, 140), normal=side_normal(False))
        c.rect(ux + wpx + 2 + tw // 2, ty, ux + wpx + 2 + tw, ty + th, (138, 146, 140), normal=side_normal(True))
        c.rect(ux + wpx + 1, ty - 1, ux + wpx + 3 + tw, ty, (110, 116, 112), normal=UP)
        return arms


    def wires(self, c: Canvas, anchors):
        c.t = WIRE
        wire = (36, 34, 40)
        anchors = sorted(anchors, key=lambda a: a[0][0])
        for i, arms in enumerate(anchors):
            for j, (ax, ay) in enumerate(arms):
                if i == 0:
                    c.curve((ax, ay), (-2, ay + 10 + j * 6), 2 + j, wire)
                if i + 1 < len(anchors):
                    bx, by = anchors[i + 1][j]
                    c.curve((ax, ay), (bx, by), 10 + j * 3, wire)
                else:
                    c.curve((ax, ay), (self.w + 2, ay + 22 + j * 9 + (j % 2) * 5), 8 + j * 3, wire)
        c.t = SOLID


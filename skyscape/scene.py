"""Lookout over the city: a paved path and railing up front, tree tops on the
slope below, a city of districts (river, parks, an elevated railway,
landmarks), and a hazy skyline under distant mountains.

Built back to front on a canvas of 320 x 180 per screen. Heights are fractions
of the canvas height; framing (pole, lamp, canopy, props) is chosen per screen
so a three-screen panorama doesn't repeat itself.
"""

import itertools
import math
from datetime import datetime

import numpy as np

from .canvas import (
    BEACON, FOLIAGE, FRONT, GLASS, GROUND, LAMP, SIGN, SOLID, UP, VENDING, WATER, WINDOW, WIRE, Canvas, norm,
)

EYE = 3.0  # meters: the viewer stands a little above the path, at the lookout steps

WARM_WALLS = [(236, 222, 200), (228, 208, 190), (240, 230, 214), (226, 200, 196), (232, 216, 188)]
COOL_WALLS = [(214, 220, 230), (200, 206, 214), (222, 226, 232), (190, 200, 210), (236, 236, 236)]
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
        self.horizon = round(height * 0.655)
        self.rail_top = round(height * 0.79)
        self.focal = []  # x of landmarks the framing should keep clear
        self.leaves = None  # optional separate Canvas for the framing trees' foliage
        self.trunks = []  # x of each framing tree's root
        self.rows = 7

    def rng(self, salt: int):
        return np.random.default_rng([self.seed, salt])

    def path_y(self, x):
        return self.rail_top + 17 + 3.2 * math.sin(2 * math.pi * x / (self.screen * 1.7) + 0.9)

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
        return round(lerp(self.horizon + 2, self.h * 0.86, (r / (self.rows - 1)) ** 1.15))

    def district(self, x):
        """0..1: low residential near 0, denser mixed city near 1; < -0.6 is park."""
        s = self.seed
        return math.sin(x * 0.021 + s) * 0.6 + math.sin(x * 0.0071 + 2 * s) * 0.5 + math.sin(x * 0.043 + s * 3) * 0.2

    def build(self, c: Canvas):
        self.mountains(c)
        self.skyline(c)
        river = self.river_path()
        self.river(c, river)
        self.city(c, river)
        self.landmarks(c)
        self.slope(c)
        self.foreground(c)

    # -- far ----------------------------------------------------------------

    def mountains(self, c: Canvas):
        rng = self.rng(9)
        c.z, c.t = 0.995, SOLID
        waves = [(rng.uniform(0.004, 0.012), rng.uniform(0, 6), rng.uniform(4, 9)) for _ in range(3)]
        ridge = []
        for x in range(self.w):
            y = self.horizon - 3 - sum(a * (0.5 + 0.5 * math.sin(x * f + p)) for f, p, a in waves)
            ridge.append(y)
            c.rect(x, y, x + 1, self.horizon + 3, (150, 160, 182), normal=norm((math.cos(x * 0.05) * 0.5, -0.5, 0.7)))
        if self.month in (11, 12, 1, 2, 3, 4):
            line = min(ridge) + 4
            for x, y in enumerate(ridge):
                if y < line:
                    c.rect(x, y, x + 1, line, (236, 240, 246), normal=UP)

    def skyline(self, c: Canvas):
        rng = self.rng(1)
        w, base = self.w, self.horizon + 1
        c.z, c.t = 0.96, SOLID
        x = 0
        while x < w:  # low far fabric
            bw = int(rng.integers(3, 8))
            c.rect(x, base - rng.integers(2, 5), x + bw, base + 6, TOWERS[rng.integers(len(TOWERS))])
            x += bw
        # one or two clusters per screen; one screen gets the real downtown
        downtown = int(rng.integers(self.screens))
        self.clusters = []
        for i in range(self.screens):
            for _ in range(int(rng.integers(1, 3))):
                cx = (i + rng.uniform(0.15, 0.85)) * self.screen
                peak = 1.0 if i == downtown and not self.clusters_on(i) else rng.uniform(0.25, 0.65)
                self.clusters.append((cx, rng.uniform(0.05, 0.1) * self.screen * (1 + peak), peak))
        towers = []
        x = float(rng.integers(0, 4))
        while x < w:
            tw = int(rng.integers(3, 9))
            near = max(p * math.exp(-(((x - cx) / sd) ** 2)) for cx, sd, p in self.clusters)
            th = int(4 + rng.uniform(0.3, 1.0) * (6 + 44 * near))
            if near > 0.12 or rng.random() < 0.3:
                towers.append((x, tw, th))
            x += tw + rng.integers(0, 3)
        towers.sort(key=lambda t: t[2])
        for x, tw, th in towers:
            self.tower(c, int(x), base, tw, th, rng)

    def clusters_on(self, i):
        return any(i * self.screen <= cx < (i + 1) * self.screen and p == 1.0 for cx, _, p in self.clusters)

    def tower(self, c: Canvas, x, base, tw, th, rng):
        col = TOWERS[rng.integers(len(TOWERS))]
        top = base - th
        right = x < self.w / 2
        style = rng.random()
        if style < 0.25 and th > 18:  # setbacks
            c.rect(x, top + 6, x + tw, base, col)
            c.rect(x + 1, top + 2, x + tw - 1, top + 6, col)
            c.rect(x + 2, top, x + tw - 2, top + 2, col)
        else:
            c.rect(x, top, x + tw, base, col)
        sw = max(1, tw // 4)
        sx = x + tw - sw if right else x
        c.rect(sx, top + (6 if style < 0.25 and th > 18 else 0), sx + sw, base, col, normal=side_normal(right))
        for wy in range(top + 2, base, 2):
            c.rect(x + 1, wy, x + tw - 1, wy + 1, scale(col, 0.8), kind=WINDOW, rand=rng.random(),
                   ecol=WARM if rng.random() < 0.6 else COOL)
        if 0.25 <= style < 0.5:  # glass curtain wall that can catch the sun
            c.t = GLASS
            c.rect(x + 1, top + 1, x + tw - 1, base, (150, 170, 196), rand=rng.random())
            for wy in range(top + 2, base, 3):
                c.rect(x + 1, wy, x + tw - 1, wy + 1, (126, 146, 172), kind=WINDOW, rand=rng.random(), ecol=COOL)
            c.t = SOLID
        if th > 36:
            c.rect(x + tw // 2, top - 3, x + tw // 2 + 1, top, (120, 120, 126))
            c.px(x + tw // 2, top - 4, (180, 40, 40), kind=BEACON, ecol=(255, 70, 60))
        elif rng.random() < 0.4:
            c.rect(x + 1, top - 1, x + tw - 1, top, scale(col, 0.85), normal=UP)

    def landmarks(self, c: Canvas):
        base = self.horizon + 1
        order = sorted(self.clusters, key=lambda t: -t[2])
        c.z = 0.95
        lx = int(order[0][0] + self.screen * 0.07)
        self.lattice_tower(c, lx, base, int(self.h * 0.27))
        self.focal += [lx, order[0][0]]
        if self.screens >= 2 and len(order) > 1:
            nx = int(order[1][0] - self.screen * 0.05)
            self.needle_tower(c, nx, base, int(self.h * 0.42))
            self.focal.append(nx)
        if self.screens >= 3:
            rng = self.rng(7)
            fx = (int(rng.integers(self.screens)) + 0.6) * self.screen
            c.z = 0.78
            self.ferris_wheel(c, fx, self.row_base(2) - 1, 13)
            self.focal.append(fx)
            dx = (fx + self.screen * 1.3) % self.w
            c.z = 0.9
            self.dome(c, dx, self.row_base(0) + 1)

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

    def needle_tower(self, c: Canvas, cx, base, height):
        steel = (214, 218, 224)
        top = base - height
        for y in range(top, base):
            t = (y - top) / height
            half = 0.5 + t * 1.6
            c.rect(cx - half, y, cx + half + 1, y + 1, steel)
            c.rect(cx + half, y, cx + half + 1, y + 1, steel, normal=side_normal(True))
        for deck, r in ((0.32, 3), (0.5, 4)):
            dy = int(top + height * deck)
            c.rect(cx - r, dy, cx + r + 1, dy + 2, (190, 198, 210))
            c.rect(cx - r + 1, dy, cx + r, dy + 1, (120, 140, 170), kind=WINDOW, rand=0.0, ecol=COOL)
        c.rect(cx, top - 8, cx + 1, top, (150, 150, 156))
        c.px(cx, top - 9, (180, 40, 40), kind=BEACON, ecol=(255, 70, 60))

    def ferris_wheel(self, c: Canvas, cx, base, r):
        steel = (226, 226, 230)
        cy = base - r - 3
        colors = [(255, 110, 120), (120, 200, 255), (255, 220, 110), (150, 255, 170)]
        for a in range(0, 360, 4):
            x, y = cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a))
            c.px(round(x), round(y), steel)
        for i, a in enumerate(range(0, 360, 30)):
            ex, ey = cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a))
            c.line([(cx, cy), (ex, ey)], scale(steel, 0.85))
            col = colors[i % len(colors)]
            c.px(round(ex), round(ey) + 1, col, kind=SIGN, rand=0.0, ecol=col)
        c.line([(cx, cy), (cx - 5, base)], scale(steel, 0.8))
        c.line([(cx, cy), (cx + 5, base)], scale(steel, 0.8))

    def dome(self, c: Canvas, cx, base):
        c.blob(cx, base, 15, 7, (232, 234, 238), flat_below=base)
        c.rect(cx - 15, base - 1, cx + 16, base + 1, (180, 186, 196))

    # -- middle ---------------------------------------------------------------

    def river_path(self):
        rng = self.rng(5)
        x0 = (int(rng.integers(self.screens)) + rng.uniform(0.25, 0.75)) * self.screen
        bend, drift = rng.uniform(8, 18), rng.uniform(-30, 30)
        pts = []
        for i in range(41):
            t = i / 40
            y = lerp(self.horizon + 2, self.h * 0.83, t ** 1.2)
            x = x0 + math.sin(t * 3.3) * bend + drift * t
            pts.append((x, y, 1.2 + 15 * t ** 1.4, t))
        return pts

    def river(self, c: Canvas, pts):
        c.t = WATER
        for (x0, y0, w0, t0), (x1, y1, w1, t1) in zip(pts, pts[1:]):
            c.z = lerp(0.9, 0.5, t1)
            c.poly([(x0 - w0, y0), (x0 + w0, y0), (x1 + w1, y1 + 1), (x1 - w1, y1 + 1)], (90, 110, 130), normal=UP)
        c.t = SOLID
        for t in (0.35, 0.7):  # bridges
            x, y, w, _ = pts[int(t * 40)]
            c.z = lerp(0.88, 0.5, t) - 0.01
            c.rect(x - w - 3, y, x + w + 4, y + 1 + t * 2, (170, 168, 164), normal=UP)
            for lx in range(int(x - w), int(x + w), 5):
                c.px(lx, y - 1, (120, 110, 90), kind=LAMP, rand=0.0, ecol=(255, 186, 110))

    def river_half_width(self, pts, y):
        for x, py, w, _ in pts:
            if py >= y:
                return x, w
        return None, 0

    def city(self, c: Canvas, river):
        rng = self.rng(2)
        leaves = season_leaves(self.month) or [(84, 92, 80)]
        for r in range(self.rows):
            t = r / (self.rows - 1)
            base = self.row_base(r)
            s = lerp(0.35, 1.0, t)
            c.z = lerp(0.88, 0.5, t)
            rx, rw = self.river_half_width(river, base)
            x = -int(rng.integers(0, 6))
            while x < self.w:
                bw = int(rng.uniform(5, 13) * s) + 2
                if rx is not None and x + bw > rx - rw - 1 and x < rx + rw + 1:
                    x = int(rx + rw + 2)  # keep the river bank clear
                    continue
                d = self.district(x)
                if d < -0.85 and 1 <= r <= 4:  # small park: trees instead of buildings
                    c.t = FOLIAGE
                    rr = 2 + 3 * s
                    c.blob(x + bw / 2, base - rr * 0.7, rr * 1.4, rr, LEAVES[rng.integers(len(LEAVES))], rng, ragged=0.6)
                    c.t = SOLID
                else:
                    bh = int(rng.uniform(3, 9 + 5 * max(0, d)) * s) + 2
                    if rng.random() < 0.06 + 0.12 * max(0, d):
                        bh = int(bh * rng.uniform(1.8, 2.6))  # apartment block
                    self.building(c, x, base, bw, bh, s, rng, warm=d < 0.1)
                x += bw + (1 if rng.random() < 0.25 else 0)
            for lx in range(int(rng.integers(0, 10)), self.w, int(rng.integers(9, 16))):
                c.px(lx, base, (120, 110, 90), kind=LAMP, rand=rng.random(), ecol=(255, 176, 96))
            c.t = FOLIAGE
            for _ in range(int(self.w / 40)):
                tx = rng.uniform(0, self.w)
                rr = 1.5 + 2.5 * s
                c.blob(tx, base - rr * 0.6, rr * 1.2, rr, leaves[rng.integers(len(leaves))], rng, ragged=0.5)
            c.t = SOLID

    def building(self, c: Canvas, x, base, bw, bh, s, rng, warm=True):
        wall = (WARM_WALLS if warm else COOL_WALLS)[rng.integers(5)]
        roof = ROOFS[rng.integers(len(ROOFS))]
        top = base - bh
        right = x + bw / 2 < self.w / 2
        c.rect(x, top, x + bw, base, wall)
        sw = max(1, round(bw * 0.18)) if bw > 4 else 0
        if sw:
            sx = x + bw - sw if right else x
            c.rect(sx, top, sx + sw, base, wall, normal=side_normal(right))
        pitched = warm and bh < 9 * s + 3 and rng.random() < 0.7
        if pitched:
            rh = max(1, round(2.5 * s))
            mid = x + bw / 2
            c.poly([(x - 1, top), (mid, top - rh), (mid, top)], roof, normal=norm((-0.5, -0.7, 0.5)))
            c.poly([(mid, top - rh), (x + bw, top), (mid, top)], roof, normal=norm((0.5, -0.7, 0.5)))
            c.rect(x - 1, top, x + bw + 1, top + 1, scale(roof, 0.8))
        else:
            rh = max(1, round(1.6 * s))
            c.rect(x, top - rh, x + bw, top, scale(wall, 1.04), normal=UP)
            if bw > 5 and rng.random() < 0.4:
                ux = x + int(rng.integers(1, bw - 2))
                c.rect(ux, top - rh - 1, ux + 2, top - rh + 1, (170, 170, 172), normal=UP)
        if bh >= 4:
            step = 2 if s < 0.7 else 3
            for wy in range(top + 1, base - 1, step):
                for wx in range(x + 1, x + bw - 1, step):
                    if rng.random() < 0.75:
                        c.px(wx, wy, scale(wall, 0.72), kind=WINDOW, rand=rng.random(), ecol=WARM if rng.random() < 0.7 else COOL)
        if s > 0.6 and rng.random() < 0.12:
            sx = x + (bw - 1 if right else 0)
            col = [(220, 70, 60), (240, 200, 70), (236, 230, 220)][rng.integers(3)]
            c.rect(sx, top + 1, sx + 1, top + 1 + min(3, max(2, bh // 3)), col, kind=SIGN, rand=rng.random(), ecol=scale(col, 0.85))

    def railway(self, c: Canvas, base, s):
        """Elevated line across the city, with a train whose position follows the clock."""
        deck = base - round(6 * s) - 1
        c.z -= 0.02
        concrete = (172, 168, 162)
        rng = self.rng(6)
        start = rng.uniform(-0.1, 0.5) * self.w
        end = min(self.w + 10, start + rng.uniform(0.5, 0.8) * self.screen * max(1.0, self.screens * 0.7))
        c.rect(start, deck, end, deck + 1, concrete)
        c.rect(start, deck + 1, end, deck + 2, scale(concrete, 0.7))
        c.rect(start, deck - 1, end, deck, scale(concrete, 1.05), normal=UP)
        for px_ in range(int(start) + 3, int(end), 14):
            c.rect(px_, deck + 2, px_ + 1, base, scale(concrete, 0.85))
        self.rail_span = (start, end)
        minutes = self.when.hour * 60 + self.when.minute
        if not (1 <= self.when.hour < 5):
            length = 40
            span = end - start
            tx = start + (minutes * 23) % max(1, span - length)
            body = (226, 228, 230)
            c.rect(tx, deck - 4, tx + length, deck - 1, body)
            c.rect(tx, deck - 4, tx + length, deck - 3, (60, 150, 90))  # line colour stripe
            for wx in range(int(tx) + 1, int(tx) + length - 1, 3):
                c.rect(wx, deck - 3, wx + 2, deck - 2, (90, 104, 120), kind=WINDOW, rand=0.0, ecol=(236, 244, 255))

    # -- near -----------------------------------------------------------------

    def slope(self, c: Canvas):
        rng = self.rng(3)
        leaves = season_leaves(self.month)
        c.t, c.z = FOLIAGE, 0.4
        c.rect(0, int(self.h * 0.84), self.w, self.h, (36, 62, 52), normal=norm((0, -0.3, 1)), occ=0.7)
        for row, (y0, y1, z) in enumerate(((0.78, 0.84, 0.42), (0.83, 0.9, 0.32))):
            x = -8.0
            while x < self.w + 8:
                c.z = z + rng.uniform(-0.03, 0.03)
                cy = self.h * rng.uniform(y0, y1)
                rx, ry = rng.uniform(5, 10), rng.uniform(4, 7)
                pal = EVERGREEN if (leaves is None or rng.random() < 0.45) else leaves
                for _ in range(3):
                    c.blob(x + rng.uniform(-3, 3), cy + rng.uniform(-2, 3), rx * rng.uniform(0.6, 1), ry * rng.uniform(0.6, 1),
                           pal[rng.integers(len(pal))], rng, ragged=0.7, occ=rng.uniform(0.75, 1.0) - 0.1 * row)
                x += rng.uniform(4, 8)
        c.t = SOLID

    def foreground(self, c: Canvas):
        rng = self.rng(4)
        self.path(c, rng)
        self.railing(c, rng)
        trees = [(self.w - self.screen * 0.06, -1, 1.0)]
        if self.screens > 1:
            trees.append((self.screen * 0.04, 1, 0.8))
        poles = self.plan_poles([t[0] for t in trees])
        taken = list(poles) + [t[0] for t in trees]
        lamps, props = [], []
        for i in range(self.screens):
            r = self.rng(100 + i)
            x0 = i * self.screen
            free = [x0 + self.screen * f for f in np.arange(0.08, 0.93, 0.05)]
            free = [x for x in free if min((abs(x - t) for t in taken), default=99) > 24]
            if free:
                lamp = int(r.choice(free))
                lamps.append(lamp)
                taken.append(lamp)
            for kind in list(r.permutation(["bench", "vending", "bin"]))[: int(r.integers(1, 3))]:
                free = [x for x in free if min((abs(x - t) for t in taken), default=99) > 34]
                if free:
                    x = int(r.choice(free))
                    props.append((kind, x))
                    taken.append(x)
        for kind, x in props:
            {"bench": self.bench, "vending": self.vending, "bin": self.bin}[kind](c, x, rng)
        for x in lamps:
            self.lamp(c, x)
        anchors = [self.utility_pole(c, x) for x in poles]
        self.wires(c, anchors)
        self._tree_spans = []
        for i, (root, side, size) in enumerate(trees):
            self.tree(c, self.rng(200 + i), root, side, size)
        self.dapple(c, rng)

    def plan_poles(self, trunks):
        """Pick one pole per screen on a third or near an edge, scored so poles stay
        off landmarks and tree trunks and the wire spans between them stay even."""
        cands = (0.12, 0.3, 0.7, 0.88)
        avoid = list(self.focal) + list(trunks)
        best, best_score = None, float("inf")
        for combo in itertools.product(cands, repeat=self.screens):
            xs = [(i + f) * self.screen for i, f in enumerate(combo)]
            score = 0.0
            for f, x in zip(combo, xs):
                d = min((abs(x - a) for a in avoid), default=999)
                score += max(0, 45 - d) * 3
                score += min(abs(f - 1 / 3), abs(f - 2 / 3)) * 12
            gaps = np.diff(xs)
            score += sum(abs(g - 0.85 * self.screen) / self.screen * 20 for g in gaps)
            score += sum(200 for g in gaps if g < 0.5 * self.screen)
            if score < best_score:
                best, best_score = xs, score
        return [int(x) for x in best]

    def path(self, c: Canvas, rng):
        """Packed gravel path seen at a shallow angle: a stone curb under the railing,
        a surface that lightens toward us in a few dithered bands, a worn strip
        where people walk, grass along the front."""
        h, w = self.h, self.w
        c.t, c.z = GROUND, 0.04
        yy, xx = np.mgrid[0:h, 0:w]
        tops = np.array([int(round(self.path_y(x))) for x in range(w)])[None, :]
        v = (yy - tops - 2) / np.maximum(1, h - 2 - (tops + 2))
        surface = yy >= tops + 2
        check = ((xx + yy) % 2) * 0.5 + 0.25
        band = np.floor(np.clip(v, 0, 1) * 3 + check) / 3
        base = np.array([172, 156, 134], np.float32)
        col = base * (0.9 + 0.12 * band)[..., None]
        worn = (np.abs(v - 0.55) < 0.12) & (rng.random((h, w)) < 0.6)
        col[worn] *= 1.05
        noise = rng.random((h, w))
        col[noise < 0.07] *= 0.9
        col[noise > 0.97] *= 1.07
        c.fill(surface, col, normal=(0, -0.9, 0.45))
        for _ in range(int(w / 40)):  # a few cracks
            x0 = rng.uniform(0, w)
            y0 = rng.uniform(self.path_y(x0) + 4, h - 3)
            c.line([(x0, y0), (x0 + rng.uniform(3, 8), y0 + rng.uniform(-1, 1))], (148, 132, 114), normal=(0, -0.9, 0.45))
        # stone curb where the railing stands
        curb = (200, 194, 182)
        for x in range(w):
            top = int(tops[0, x])
            c.rect(x, top, x + 1, top + 1, curb, normal=UP)
            c.rect(x, top + 1, x + 1, top + 2, scale(curb, 0.7 if x % 9 == 0 else 0.84))
        scatter = ground_scatter(self.month)
        if scatter:
            for _ in range(int(w * 0.3)):
                x = int(rng.uniform(0, w))
                y = int(rng.uniform(self.path_y(x) + 3, h - 2))
                c.px(x, y, scatter[rng.integers(len(scatter))], normal=UP)
        for _ in range(int(w / 45)):  # puddles, only shown when it rains
            px_ = rng.uniform(0, w)
            py = rng.uniform(self.path_y(px_) + 5, h - 3)
            c.puddle |= ((xx - px_) / rng.uniform(5, 11)) ** 2 + ((yy - py) / 1.4) ** 2 <= 1
        c.puddle &= c.tag == GROUND
        c.t = FOLIAGE
        green = [(70, 112, 62), (58, 98, 56), (88, 126, 70)]
        c.rect(0, h - 2, w, h, green[1], normal=UP)
        for x in range(w):
            if rng.random() < 0.35:
                c.rect(x, h - 2 - rng.integers(1, 4), x + 1, h - 2, green[rng.integers(3)], normal=UP)
            if rng.random() < 0.1:
                top = int(tops[0, x])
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

    def lamp(self, c: Canvas, lx):
        pole = (58, 60, 66)
        base = int(round(self.path_y(lx))) + 2
        m = self.ppm(base)
        head = int(round(base - 4.6 * m))
        c.z, c.t = 0.05, SOLID
        c.rect(lx, head, lx + 2, base, pole)
        c.rect(lx + 1, head, lx + 2, base, scale(pole, 0.8), normal=side_normal(True))
        c.rect(lx - 1, base - 3, lx + 3, base, scale(pole, 0.9))  # foot
        c.rect(lx - 3, head - 2, lx + 5, head, pole, normal=UP)
        c.rect(lx - 2, head, lx + 4, head + 1, (210, 200, 170), kind=LAMP, rand=0.0, ecol=(255, 214, 150))
        c.lights.append((lx + 1, head + 1, (255, 200, 130), self.h * 0.3))

    def bench(self, c: Canvas, x, rng):
        base = int(round(self.path_y(x))) + 7
        m = self.ppm(base)
        L, seat, back = int(round(1.9 * m)), int(round(0.5 * m)), int(round(1.0 * m))
        wood, iron = (156, 104, 66), (54, 52, 56)
        c.z, c.t = 0.035, SOLID
        for lx in (x + 1, x + L - 3):  # cast-iron ends: leg, armrest, back support
            c.rect(lx, base - seat, lx + 2, base, iron)
            c.rect(lx, base - back, lx + 1, base - seat, iron)
            c.rect(lx - 1, base - seat - 3, lx + 3, base - seat - 2, iron, normal=UP)
        c.rect(x, base - seat - 1, x + L, base - seat, wood, normal=UP)  # seat slats, seen from above
        c.rect(x, base - seat, x + L, base - seat + 1, scale(wood, 0.78))
        for yy in (base - back, base - back + 3, base - back + 6):  # backrest slats
            c.rect(x, yy, x + L, yy + 2, wood)
            c.rect(x, yy + 1, x + L, yy + 2, scale(wood, 0.85))
        c.rect(x, base - seat + 1, x + L, base - seat + 2, scale(wood, 0.45), occ=0.6)  # shadow under seat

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

    def tree(self, c: Canvas, rng, root, side, size):
        """A tree in the very front. The trunk rises out of the bottom of the frame and
        leaves through the top; a few limbs reach `side` (-1 = left) and carry the
        foliage: flat-bottomed pine pads, or round blossom clouds in sakura season."""
        h, sc = self.h, self.screen
        sakura = self.month in (3, 4)
        if sakura:
            crown = [scale(v, 0.95) for v in season_leaves(self.month)]
        else:  # a pine: evergreen, a touch fresher in summer
            crown = [scale(v, 1.12) for v in DARK_LEAVES] if self.month in (5, 6, 7, 8) else DARK_LEAVES
        tip_col = scale(crown[0], 1.35)
        bark = (74, 58, 50)
        c.t, c.z = SOLID, 0.01
        phase = rng.uniform(0, 6)
        trunk = []
        for y in range(h + 2, -4, -1):
            t = (h + 2 - y) / (h + 6)
            x = root + side * sc * 0.03 * size * t + 3 * size * math.sin(t * 5.5 + phase)
            half = (4.8 - 2.0 * t) * size
            trunk.append((x, y))
            c.rect(x - half, y, x, y + 1, bark, normal=side_normal(False))
            c.rect(x, y, x + half, y + 1, bark, normal=side_normal(True))
            if (y + int(phase * 10)) % 7 == 0:  # bark ridges
                c.rect(x - half * 0.6, y, x + half * 0.3, y + 1, scale(bark, 0.72))
            if rng.random() < 0.25:
                c.px(x + rng.uniform(-half, half) * 0.7, y, scale(bark, 0.8))

        def on_trunk(frac):
            return trunk[min(len(trunk) - 1, int(frac * (len(trunk) - 1)))]

        limbs = [(0.58, rng.uniform(4, 14), sc * 0.3 * size), (0.76, rng.uniform(14, 26), sc * 0.25 * size),
                 (0.92, rng.uniform(-4, 8), sc * 0.2 * size)]
        spans = []
        pads = []
        for frac, ang, length in limbs:
            x0, y0 = on_trunk(frac)
            a = math.radians(ang)
            pts = []
            for i in range(17):
                t = i / 16
                bend = math.sin(t * 3.0 + phase) * 2.5 * size
                droop = t * t * length * 0.16
                pts.append((x0 + side * math.cos(a) * length * t, y0 - math.sin(a) * length * t + droop + bend))
            c.t = SOLID
            for i, ((ax, ay), (bx, by)) in enumerate(zip(pts, pts[1:])):
                width = max(1, round((3.2 - 2.6 * i / 16) * size))
                c.line([(ax, ay), (bx, by)], bark, width=width)
                if i in (6, 10, 13):  # twigs reaching up into the pads
                    c.line([(bx, by), (bx + side * 3, by - 4 * size)], bark)
            for i in range(4, 17, 2):
                pads.append((*pts[i], (1.2 - 0.45 * i / 16) * size))
            spans += [p[0] for p in pts]
        x_top, _ = trunk[-1]
        for _ in range(4):
            pads.append((x_top + rng.uniform(-10, 10) * size, rng.uniform(-4, h * 0.1), 1.3 * size))
        # foliage may go to its own canvas, so the live wallpaper can sway it
        lc = self.leaves if self.leaves is not None else c
        lc.t, lc.z = FOLIAGE, 0.01
        self.trunks.append(root)
        for px_, py, k in pads:
            if sakura:
                for _ in range(4):
                    r = rng.uniform(5, 9) * k
                    lc.blob(px_ + rng.uniform(-6, 6) * k, py + rng.uniform(-5, 2) * k, r, r * 0.85,
                           crown[rng.integers(len(crown))], rng, ragged=0.8)
            else:
                rx, ry = rng.uniform(8, 12) * k, rng.uniform(6, 8.5) * k
                flat = py + ry * 0.3
                for dx in (-0.45, 0.0, 0.45):  # a pad: wide, flat underneath, domed on top
                    lc.blob(px_ + dx * rx, py - abs(dx) * ry * 0.3, rx * 0.62, ry, crown[rng.integers(len(crown))], rng,
                           ragged=0.7, flat_below=flat)
                for _ in range(int(6 * k)):  # needle tips catching light on top
                    lc.px(px_ + rng.uniform(-rx, rx) * 0.8, py - ry * rng.uniform(0.4, 0.9), tip_col, normal=UP)
        lc.t = c.t = SOLID
        self._tree_spans.append((min(spans) - 6, max(spans) + 6))

    def dapple(self, c: Canvas, rng):
        h, w = self.h, self.w
        yy, xx = np.mgrid[0:h, 0:w]
        shade = np.zeros((h, w), bool)
        for lo, hi in self._tree_spans:
            for _ in range(int((hi - lo) / 5)):
                cx, cy = rng.uniform(lo, hi), rng.uniform(self.rail_top + 6, h)
                rx, ry = rng.uniform(4, 12), rng.uniform(1.5, 3.5)
                shade |= ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1
        shade &= ~(rng.random((h, w)) < 0.06) & (yy >= self.rail_top + 4)
        c.sun[shade] = 0

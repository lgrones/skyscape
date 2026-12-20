"""Lookout over the city: a paved path and railing up front, tree tops on the
slope below, a city of districts (river, parks, an elevated railway,
landmarks), and a hazy skyline under distant mountains.

Built back to front on a canvas of 320 x 180 per screen. Heights are fractions
of the canvas height; framing (pole, lamp, canopy, props) is chosen per screen
so a three-screen panorama doesn't repeat itself.
"""

import math
from datetime import datetime

import numpy as np

from .canvas import (
    BEACON, FOLIAGE, FRONT, GLASS, GROUND, LAMP, SIGN, SOLID, UP, VENDING, WATER, WINDOW, WIRE, Canvas, norm,
)

WARM_WALLS = [(236, 222, 200), (228, 208, 190), (240, 230, 214), (226, 200, 196), (232, 216, 188)]
COOL_WALLS = [(214, 220, 230), (200, 206, 214), (222, 226, 232), (190, 200, 210), (236, 236, 236)]
ROOFS = [(112, 122, 136), (96, 104, 122), (146, 100, 88), (90, 122, 118), (152, 152, 156), (128, 116, 110)]
TOWERS = [(232, 234, 238), (204, 214, 226), (182, 198, 216), (236, 226, 212), (214, 214, 220), (198, 204, 200)]
WARM = (255, 204, 136)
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
        self.rail_top = round(height * 0.80)
        self.rows = 7

    def rng(self, salt: int):
        return np.random.default_rng([self.seed, salt])

    def path_y(self, x):
        return self.rail_top + 21 + 3.2 * math.sin(2 * math.pi * x / (self.screen * 1.7) + 0.9)

    def rail_y(self, x):
        """Top of the railing: about hip height next to the bench and vending machine."""
        return self.path_y(x) - 11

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
        self.lattice_tower(c, int(order[0][0] + self.screen * 0.07), base, int(self.h * 0.27))
        if self.screens >= 2 and len(order) > 1:
            self.needle_tower(c, int(order[1][0] - self.screen * 0.05), base, int(self.h * 0.42))
        if self.screens >= 3:
            rng = self.rng(7)
            fx = (int(rng.integers(self.screens)) + 0.6) * self.screen
            c.z = 0.78
            self.ferris_wheel(c, fx, self.row_base(2) - 1, 13)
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
            if r == 3:
                self.railway(c, base, s)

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
            col = [(220, 70, 60), (240, 200, 70), (70, 130, 220), (240, 240, 240)][rng.integers(4)]
            c.rect(sx, top + 1, sx + 1, top + 1 + max(2, bh // 2), col, kind=SIGN, rand=rng.random(), ecol=col)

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
        # utility poles evenly spaced along the whole panorama
        spacing = self.screen * 0.8
        offset = self.rng(99).uniform(0.12, 0.4) * self.screen
        poles = [int(offset + k * spacing) for k in range(int((self.w - offset) // spacing) + 1)]
        taken = list(poles)
        lamps, props = [], []
        for i in range(self.screens):
            r = self.rng(100 + i)
            x0 = i * self.screen
            free = [x0 + self.screen * f for f in np.arange(0.08, 0.93, 0.05)]
            free = [x for x in free if min((abs(x - t) for t in taken), default=99) > 22]
            if free:
                lamp = int(r.choice(free))
                lamps.append(lamp)
                taken.append(lamp)
            for kind in list(r.permutation(["bench", "vending", "bin"]))[: int(r.integers(1, 3))]:
                free = [x for x in free if min((abs(x - t) for t in taken), default=99) > 16]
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
        # framing trees: one rising at the right edge, and at the left end of a wide panorama
        self._tree_spans = []
        self.tree(c, self.rng(200), self.w - self.screen * 0.06, -1, 1.0)
        if self.screens > 1:
            self.tree(c, self.rng(201), self.screen * 0.04, 1, 0.8)
        self.dapple(c, rng)

    def path(self, c: Canvas, rng):
        """Paved path: curb, slab rows getting bigger toward us, grass at the edges."""
        h, w = self.h, self.w
        c.t, c.z = GROUND, 0.04
        slab = np.array([182, 164, 140], np.float32)
        joint = np.array([150, 134, 116], np.float32)
        curb = np.array([206, 194, 170], np.float32)
        rows = [1, 4, 7, 11, 16, 22]
        for x in range(w):
            top = int(round(self.path_y(x)))
            for y in range(top, h):
                v = y - top
                ri = next((i for i, b in enumerate(rows) if v < b), len(rows))
                if v < 1:
                    col, n = curb, UP
                else:
                    width = 6 + 3 * ri
                    vertical = (x + ri * 5) % width == 0
                    horizontal = v in rows
                    shade = 0.96 + 0.08 * ((hash((ri, (x + ri * 5) // width, self.seed)) % 7) / 6)
                    col = joint if (vertical or horizontal) else slab * shade
                    n = norm((0, -0.9, 0.45))
                c.rect(x, y, x + 1, y + 1, tuple(col), normal=n)
        scatter = ground_scatter(self.month)
        if scatter:
            for _ in range(int(w * 0.25)):
                x = int(rng.uniform(0, w))
                y = int(rng.uniform(self.path_y(x) + 2, h - 2))
                c.px(x, y, scatter[rng.integers(len(scatter))], normal=UP)
        # puddles, only shown when it rains
        yy, xx = np.mgrid[0:h, 0:w]
        for _ in range(int(w / 50)):
            px_ = rng.uniform(0, w)
            py = rng.uniform(self.path_y(px_) + 4, h - 3)
            c.puddle |= ((xx - px_) / rng.uniform(4, 9)) ** 2 + ((yy - py) / 1.3) ** 2 <= 1
        c.puddle &= c.tag == GROUND
        # grass verge at the very front and tufts along the curb
        c.t = FOLIAGE
        green = [(70, 112, 62), (58, 98, 56), (88, 126, 70)]
        c.rect(0, h - 2, w, h, green[1], normal=UP)
        for x in range(w):
            if rng.random() < 0.35:
                c.rect(x, h - 2 - rng.integers(1, 4), x + 1, h - 2, green[rng.integers(3)], normal=UP)
            if rng.random() < 0.12:
                top = int(round(self.path_y(x)))
                c.rect(x, top - rng.integers(1, 3), x + 1, top + 1, green[rng.integers(3)], normal=UP)
        c.t = SOLID

    def railing(self, c: Canvas, rng):
        c.t, c.z = SOLID, 0.06
        rail = (78, 68, 66)
        for x in range(self.w):
            y = int(round(self.rail_y(x)))
            c.rect(x, y - 1, x + 1, y, rail, normal=UP)
            c.rect(x, y, x + 1, y + 1, rail, occ=0.8)
            c.rect(x, y + 5, x + 1, y + 6, rail, occ=0.85)
        for px_ in range(int(rng.integers(2, 12)), self.w, 17):
            y = int(round(self.rail_y(px_)))
            bottom = int(round(self.path_y(px_))) + 1
            c.rect(px_, y, px_ + 1, bottom, rail)

    def lamp(self, c: Canvas, lx):
        pole = (58, 60, 66)
        base = int(round(self.path_y(lx))) + 3
        head = base - 34
        c.z, c.t = 0.05, SOLID
        c.rect(lx, head, lx + 1, base, pole)
        c.rect(lx - 2, head - 2, lx + 3, head, pole, normal=UP)
        c.rect(lx - 1, head, lx + 2, head + 1, (210, 200, 170), kind=LAMP, rand=0.0, ecol=(255, 214, 150))
        c.lights.append((lx + 0.5, head + 1, (255, 200, 130), self.h * 0.26))

    def bench(self, c: Canvas, x, rng):
        base = int(round(self.path_y(x))) + 8
        wood, iron = (156, 104, 66), (54, 52, 56)
        c.z, c.t = 0.035, SOLID
        for lx in (x + 1, x + 11):
            c.rect(lx, base - 4, lx + 1, base, iron)
        c.rect(x, base - 5, x + 13, base - 4, wood, normal=UP)
        c.rect(x, base - 4, x + 13, base - 3, scale(wood, 0.8))
        c.rect(x, base - 9, x + 13, base - 8, wood)
        c.rect(x, base - 7, x + 13, base - 6, wood)
        for lx in (x + 1, x + 11):
            c.rect(lx, base - 9, lx + 1, base - 5, iron)

    def vending(self, c: Canvas, x, rng):
        base = int(round(self.path_y(x))) + 6
        body = [(232, 232, 228), (196, 48, 48), (60, 96, 176)][rng.integers(3)]
        c.z, c.t = 0.035, SOLID
        c.rect(x, base - 14, x + 8, base, body)
        c.rect(x + 7, base - 14, x + 8, base, scale(body, 0.85), normal=side_normal(True))
        c.rect(x, base - 15, x + 8, base - 14, scale(body, 1.05), normal=UP)
        c.rect(x + 1, base - 13, x + 7, base - 6, (196, 214, 226), kind=VENDING, ecol=(226, 242, 255))
        drinks = [(220, 60, 50), (60, 120, 220), (240, 200, 60), (80, 180, 90), (240, 240, 240)]
        for row, yy in enumerate((base - 12, base - 9)):
            for i, xx in enumerate(range(x + 2, x + 7, 2)):
                col = drinks[(i + row * 2 + x) % len(drinks)]
                c.px(xx, yy, col, kind=VENDING, ecol=col)
        c.rect(x + 2, base - 4, x + 6, base - 3, (30, 30, 34))
        c.lights.append((x + 4, base - 8, (200, 226, 255), self.h * 0.14))

    def bin(self, c: Canvas, x, rng):
        base = int(round(self.path_y(x))) + 5
        c.z, c.t = 0.035, SOLID
        c.rect(x, base - 6, x + 4, base, (120, 124, 128))
        for yy in range(base - 5, base, 2):
            c.rect(x, yy, x + 4, yy + 1, (92, 96, 100))
        c.rect(x - 1, base - 7, x + 5, base - 6, (80, 84, 90), normal=UP)

    def utility_pole(self, c: Canvas, ux):
        h = self.h
        c.z, c.t = 0.08, SOLID
        wood = (112, 102, 92)
        bottom = int(round(self.path_y(ux))) + 1
        c.rect(ux, int(h * 0.05), ux + 2, bottom, wood)
        c.rect(ux + 1, int(h * 0.05), ux + 2, bottom, wood, normal=side_normal(True))
        arms = []
        for i, ay in enumerate((int(h * 0.09), int(h * 0.14))):
            half = 6 - i * 2
            c.rect(ux - half, ay, ux + half + 2, ay + 1, (70, 68, 66), normal=UP)
            arms += [(ux - half, ay), (ux + half + 1, ay)]
        c.rect(ux + 2, int(h * 0.18), ux + 5, int(h * 0.24), (120, 128, 122))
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
        """A tree in the very front: the trunk rises out of the bottom of the frame and
        leaves through the top; a few limbs reach `side` (-1 = left) and carry the
        foliage, so leaves only appear where the tree actually reaches."""
        h, sc = self.h, self.screen
        bark = (62, 48, 42)
        cols = season_leaves(self.month)
        if cols is None:
            crown = DARK_LEAVES  # winter: an evergreen
        else:
            f = 0.9 if self.month in (3, 4) else 0.75 if self.month in (10, 11) else 0.62
            crown = [scale(v, f) for v in cols]
        c.t, c.z = SOLID, 0.01
        lean = side * sc * 0.02 * size
        trunk = []
        for y in range(h + 2, -3, -1):
            t = (h + 2 - y) / (h + 5)
            x = root + lean * t
            half = (4.2 - 1.6 * t) * size
            trunk.append((x, y))
            c.rect(x - half, y, x, y + 1, bark, normal=side_normal(False))
            c.rect(x, y, x + half, y + 1, bark, normal=side_normal(True))
            if (y * 7) % 5 == 0:
                c.px(x - half * 0.3, y, scale(bark, 0.75))
        def at_height(frac):
            return trunk[min(len(trunk) - 1, int(frac * (len(trunk) - 1)))]
        # limbs: (start height on trunk, angle above horizontal, length)
        limbs = [(0.62, rng.uniform(5, 18), sc * 0.3 * size), (0.8, rng.uniform(15, 30), sc * 0.26 * size),
                 (0.93, rng.uniform(-5, 8), sc * 0.22 * size)]
        c.t = FOLIAGE
        spans = []
        for frac, ang, length in limbs:
            x0, y0 = at_height(frac)
            a = math.radians(ang)
            pts = []
            for i in range(13):
                t = i / 12
                droop = t * t * length * 0.18  # limbs sag toward the tips
                pts.append((x0 + side * math.cos(a) * length * t, y0 - math.sin(a) * length * t + droop))
            c.t = SOLID
            for (ax, ay), (bx, by) in zip(pts, pts[1:]):
                c.line([(ax, ay), (bx, by)], bark, width=2 if ay < h * 0.5 else 1)
            c.t = FOLIAGE
            for i, (px_, py) in enumerate(pts[3:], start=3):
                t = i / 12
                r = (11 - 6 * t) * size
                for _ in range(3):
                    c.blob(px_ + rng.uniform(-r, r) * 0.7, py + rng.uniform(-r, r * 0.4), r * rng.uniform(0.7, 1.1),
                           r * rng.uniform(0.5, 0.75), crown[rng.integers(len(crown))], rng, ragged=0.9)
            spans += [p[0] for p in pts]
        # mass around the trunk where it leaves the frame
        tx, _ = trunk[-1]
        for _ in range(10):
            c.blob(tx + rng.uniform(-14, 14) * size, rng.uniform(-6, h * 0.14), rng.uniform(8, 14) * size,
                   rng.uniform(5, 9) * size, crown[rng.integers(len(crown))], rng, ragged=0.9)
        c.t = SOLID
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

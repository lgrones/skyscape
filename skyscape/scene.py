"""Lookout over the city: railing and path up front, tree tops on the slope
below, a dense city of roofs, a hazy skyline with towers at the horizon.

Built back to front on a canvas of about 320 x 180 per screen. Layout is in
fractions of the height so the scene widens sideways without redesign.
"""

import math

import numpy as np

from .canvas import (
    BEACON, FOLIAGE, FRONT, GLASS, GROUND, LAMP, SIGN, SOLID, UP, WINDOW, WIRE, Canvas, norm,
)

WALLS = [(236, 230, 218), (222, 214, 200), (206, 212, 218), (232, 208, 192), (214, 222, 232), (200, 196, 190),
         (236, 222, 196), (190, 200, 208), (228, 200, 200), (244, 240, 232)]
ROOFS = [(112, 122, 136), (96, 104, 122), (146, 100, 88), (90, 122, 118), (152, 152, 156), (128, 116, 110)]
TOWERS = [(232, 234, 238), (204, 214, 226), (182, 198, 216), (236, 226, 212), (214, 214, 220)]
WARM = (255, 204, 136)
COOL = (206, 224, 255)
LEAVES = [(58, 104, 66), (48, 90, 60), (74, 118, 70), (62, 98, 74)]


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


def side_normal(right: bool):
    return norm((1.0, 0.0, 0.35)) if right else norm((-1.0, 0.0, 0.35))


def lerp(a, b, t):
    return a + (b - a) * t


class Lookout:
    def __init__(self, width: int, height: int, month: int, seed: int = 11):
        self.w, self.h = width, height
        self.month = month
        self.seed = seed
        self.horizon = round(height * 0.655)  # skyline base
        self.rail_top = round(height * 0.80)
        self.path_top = round(height * 0.922)

    def rng(self, salt: int):
        return np.random.default_rng([self.seed, salt])

    def build(self, c: Canvas):
        self.skyline(c)
        self.city(c)
        self.slope(c)
        self.foreground(c)

    # -- far ----------------------------------------------------------------

    def skyline(self, c: Canvas):
        rng = self.rng(1)
        w, base = self.w, self.horizon + 1
        c.z, c.t = 0.96, SOLID
        # low far fabric
        x = 0
        while x < w:
            bw = int(rng.integers(3, 8))
            c.rect(x, base - rng.integers(2, 5), x + bw, base + 6, TOWERS[rng.integers(len(TOWERS))])
            x += bw
        # downtown clusters
        centers = [w * f for f in rng.uniform(0.05, 0.95, max(1, w // 200 + 1))]
        towers = []
        x = float(rng.integers(0, 4))
        while x < w:
            tw = int(rng.integers(3, 9))
            near = max(math.exp(-(((x - cx) / (w * 0.09)) ** 2)) for cx in centers)
            th = int(4 + rng.uniform(0.3, 1.0) * (8 + 40 * near))
            if near > 0.15 or rng.random() < 0.35:
                towers.append((x, tw, th))
            x += tw + rng.integers(0, 3)
        towers.sort(key=lambda t: t[2])
        for x, tw, th in towers:
            self.tower(c, int(x), base, tw, th, rng, tallest=th > 38)
        # a lattice tower near one cluster
        lx = int(centers[0] + w * 0.05)
        self.lattice_tower(c, lx, base, int(self.h * 0.27))

    def tower(self, c: Canvas, x, base, tw, th, rng, tallest=False):
        col = TOWERS[rng.integers(len(TOWERS))]
        top = base - th
        right = x < self.w / 2  # we see the face turned toward the middle of the view
        c.rect(x, top, x + tw, base, col)
        sw = max(1, tw // 4)
        sx = x + tw - sw if right else x
        c.rect(sx, top, sx + sw, base, col, normal=side_normal(right))
        rand = rng.random()
        for wy in range(top + 2, base, 2):
            c.rect(x + 1, wy, x + tw - 1, wy + 1, tuple(v * 0.8 for v in col), kind=WINDOW,
                   rand=rng.random(), ecol=WARM if rng.random() < 0.6 else COOL)
        c.t = GLASS
        if rand < 0.25:  # glassy tower that can catch the sun
            c.rect(x + 1, top + 1, x + tw - 1, top + max(3, th // 3), (150, 170, 196), rand=rng.random())
        c.t = SOLID
        if tallest:
            c.rect(x + tw // 2, top - 3, x + tw // 2 + 1, top, (120, 120, 126))
            c.px(x + tw // 2, top - 4, (180, 40, 40), kind=BEACON, ecol=(255, 70, 60))
        elif rng.random() < 0.4:
            c.rect(x + 1, top - 1, x + tw - 1, top, tuple(v * 0.85 for v in col), normal=UP)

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

    # -- middle ---------------------------------------------------------------

    def city(self, c: Canvas):
        rng = self.rng(2)
        rows = 7
        for r in range(rows):
            t = r / (rows - 1)
            base = round(lerp(self.horizon + 2, self.h * 0.86, t ** 1.15))
            s = lerp(0.35, 1.0, t)
            c.z = lerp(0.88, 0.5, t)
            x = -int(rng.integers(0, 6))
            while x < self.w:
                bw = int(rng.uniform(5, 13) * s) + 2
                bh = int(rng.uniform(3, 11) * s) + 2
                if rng.random() < 0.12:
                    bh = int(bh * rng.uniform(1.8, 2.6))  # apartment block
                self.building(c, x, base, bw, bh, s, rng)
                x += bw + (1 if rng.random() < 0.25 else 0)
            # street lights between rows
            for lx in range(int(rng.integers(0, 10)), self.w, int(rng.integers(9, 16))):
                c.px(lx, base, (120, 110, 90), kind=LAMP, rand=rng.random(), ecol=(255, 176, 96))
            # a few street trees
            leaves = season_leaves(self.month) or [(84, 92, 80)]
            c.t = FOLIAGE
            for _ in range(int(self.w / 40)):
                tx = rng.uniform(0, self.w)
                rr = 1.5 + 2.5 * s
                c.blob(tx, base - rr * 0.6, rr * 1.2, rr, leaves[rng.integers(len(leaves))], rng, ragged=0.5)
            c.t = SOLID

    def building(self, c: Canvas, x, base, bw, bh, s, rng):
        wall = WALLS[rng.integers(len(WALLS))]
        roof = ROOFS[rng.integers(len(ROOFS))]
        top = base - bh
        right = x + bw / 2 < self.w / 2
        c.rect(x, top, x + bw, base, wall)
        sw = max(1, round(bw * 0.18)) if bw > 4 else 0
        if sw:
            sx = x + bw - sw if right else x
            c.rect(sx, top, sx + sw, base, wall, normal=side_normal(right))
        pitched = bh < 9 * s + 3 and rng.random() < 0.55
        if pitched:  # Japanese house roof seen from above: two slopes
            rh = max(1, round(2.5 * s))
            mid = x + bw / 2
            c.poly([(x - 1, top), (mid, top - rh), (mid, top), ], roof, normal=norm((-0.5, -0.7, 0.5)))
            c.poly([(mid, top - rh), (x + bw, top), (mid, top)], roof, normal=norm((0.5, -0.7, 0.5)))
            c.rect(x - 1, top, x + bw + 1, top + 1, tuple(v * 0.8 for v in roof))
        else:
            rh = max(1, round(1.6 * s))
            c.rect(x, top - rh, x + bw, top, tuple(min(255, v * 1.04) for v in wall), normal=UP)
            if bw > 5 and rng.random() < 0.4:  # roof clutter
                ux = x + int(rng.integers(1, bw - 2))
                c.rect(ux, top - rh - 1, ux + 2, top - rh + 1, (170, 170, 172), normal=UP)
        # windows
        if bh >= 4:
            step_y = 2 if s < 0.7 else 3
            step_x = 2 if s < 0.7 else 3
            for wy in range(top + 1, base - 1, step_y):
                for wx in range(x + 1, x + bw - 1, step_x):
                    if rng.random() < 0.75:
                        c.px(wx, wy, tuple(v * 0.72 for v in wall), kind=WINDOW, rand=rng.random(),
                             ecol=WARM if rng.random() < 0.7 else COOL)
        if s > 0.6 and rng.random() < 0.12:  # vertical shop sign
            sx = x + (bw - 1 if right else 0)
            col = [(220, 70, 60), (240, 200, 70), (70, 130, 220), (240, 240, 240)][rng.integers(4)]
            c.rect(sx, top + 1, sx + 1, top + 1 + max(2, bh // 2), col, kind=SIGN, rand=rng.random(), ecol=col)

    # -- near -----------------------------------------------------------------

    def slope(self, c: Canvas):
        """Tree tops on the hillside just below the railing."""
        rng = self.rng(3)
        leaves = season_leaves(self.month)
        ever = [(46, 84, 66), (38, 72, 58), (56, 92, 70)]
        # the hillside itself, in shade under the trees
        c.t, c.z = FOLIAGE, 0.4
        c.rect(0, int(self.h * 0.84), self.w, self.path_top, (36, 62, 52), normal=norm((0, -0.3, 1)), occ=0.7)
        # two staggered rows of crowns so no gaps show through
        for row, (y0, y1, z) in enumerate(((0.78, 0.84, 0.42), (0.83, 0.9, 0.32))):
            x = -8.0
            while x < self.w + 8:
                c.z = z + rng.uniform(-0.03, 0.03)
                cy = self.h * rng.uniform(y0, y1)
                rx, ry = rng.uniform(5, 10), rng.uniform(4, 7)
                pal = ever if (leaves is None or rng.random() < 0.45) else leaves
                for _ in range(3):
                    c.blob(x + rng.uniform(-3, 3), cy + rng.uniform(-2, 3), rx * rng.uniform(0.6, 1), ry * rng.uniform(0.6, 1),
                           pal[rng.integers(len(pal))], rng, ragged=0.7, occ=rng.uniform(0.75, 1.0) - 0.1 * row)
                x += rng.uniform(4, 8)
        c.t = SOLID

    def foreground(self, c: Canvas):
        rng = self.rng(4)
        w, h = self.w, self.h
        # path
        c.z, c.t = 0.04, GROUND
        ground = (176, 156, 132)
        c.rect(0, self.path_top, w, h, ground, normal=norm((0, -0.9, 0.45)))
        gy, gx = np.mgrid[self.path_top:h, 0:w]
        grit = rng.random(gx.shape) < 0.08
        c.alb[self.path_top:h][grit] *= 0.86
        c.rect(0, self.path_top, w, self.path_top + 1, (198, 184, 160), normal=UP)
        # railing
        c.t = SOLID
        c.z = 0.06
        rail = (78, 68, 66)
        top = self.rail_top
        for px_ in range(int(rng.integers(4, 20)), w, 34):
            c.rect(px_, top, px_ + 2, self.path_top, rail)
            c.rect(px_ + 1, top, px_ + 2, self.path_top, rail, normal=side_normal(True))
        c.rect(0, top - 2, w, top - 1, rail, normal=UP)
        c.rect(0, top - 1, w, top + 1, rail, occ=0.8)
        c.rect(0, top + 8, w, top + 9, rail, occ=0.85)
        # park lamp
        lx = int(w * 0.86)
        pole = (58, 60, 66)
        c.z = 0.05
        c.rect(lx, int(h * 0.6), lx + 1, self.path_top + 2, pole)
        c.rect(lx - 2, int(h * 0.6) - 2, lx + 3, int(h * 0.6), pole, normal=UP)
        c.rect(lx - 1, int(h * 0.6), lx + 2, int(h * 0.6) + 1, (210, 200, 170), kind=LAMP, rand=0.0, ecol=(255, 214, 150))
        c.lights.append((lx + 0.5, int(h * 0.6) + 1, (255, 200, 130), h * 0.32))
        # utility pole with wires over the sky
        c.z, c.t = 0.08, SOLID
        ux = int(w * 0.11)
        wood = (112, 102, 92)
        c.rect(ux, int(h * 0.05), ux + 2, self.path_top + 1, wood)
        c.rect(ux + 1, int(h * 0.05), ux + 2, self.path_top + 1, wood, normal=side_normal(True))
        arms = []
        for i, ay in enumerate((int(h * 0.09), int(h * 0.14))):
            half = 6 - i * 2
            c.rect(ux - half, ay, ux + half + 2, ay + 1, (70, 68, 66), normal=UP)
            arms += [(ux - half, ay), (ux + half + 1, ay)]
        c.rect(ux + 2, int(h * 0.18), ux + 5, int(h * 0.24), (120, 128, 122))
        c.t = WIRE
        wire = (36, 34, 40)
        for i, (ax, ay) in enumerate(arms):
            c.curve((ax, ay), (-2, ay + 10 + i * 6), 2 + i, wire)
            c.curve((ax, ay), (w + 2, ay + 22 + i * 9 + (i % 2) * 5), 8 + i * 3, wire)
        # framing foliage
        c.t = FOLIAGE
        dark = [(34, 60, 52), (40, 70, 56), (30, 52, 48)]
        leaves = season_leaves(self.month)
        crown = dark if leaves is None else dark + [tuple(int(v * 0.6) for v in leaves[0])]
        c.z = 0.02
        for _ in range(int(w / 9)):  # top right canopy
            cx = rng.uniform(w * 0.6, w + 10)
            cy = rng.uniform(-8, h * 0.18) * (0.3 + 0.7 * (cx - w * 0.6) / (w * 0.4))
            c.blob(cx, cy, rng.uniform(5, 13), rng.uniform(4, 9), crown[rng.integers(len(crown))], rng, ragged=0.9)
        for _ in range(int(w / 30)):  # bit of top left
            cx = rng.uniform(-8, w * 0.12)
            c.blob(cx, rng.uniform(-6, h * 0.06), rng.uniform(4, 9), rng.uniform(3, 6), crown[rng.integers(len(crown))], rng, ragged=0.9)
        c.t = SOLID
        branch = (44, 36, 34)
        c.line([(w + 2, int(h * 0.02)), (w * 0.82, int(h * 0.09)), (w * 0.7, int(h * 0.07))], branch, width=2)
        c.line([(w * 0.82, int(h * 0.09)), (w * 0.76, int(h * 0.16))], branch)
        # dappled shade from the canopy on the path and railing
        dapple = np.zeros((h, w), bool)
        yy, xx = np.mgrid[0:h, 0:w]
        for _ in range(int(w / 6)):
            cx, cy = rng.uniform(w * 0.55, w + 8), rng.uniform(top - 6, h)
            rx, ry = rng.uniform(4, 12), rng.uniform(1.5, 3.5)
            dapple |= ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1
        holes = rng.random((h, w)) < 0.06
        dapple &= ~holes & (yy >= top - 3)
        c.sun[dapple] = 0
        # bushes framing the bottom corners
        c.t = FOLIAGE
        c.z = 0.03
        for corner in (0, w):
            for _ in range(5):
                c.blob(corner + rng.uniform(-14, 14), rng.uniform(h * 0.86, h * 0.98), rng.uniform(6, 12), rng.uniform(4, 8),
                       dark[rng.integers(len(dark))], rng, ragged=0.8)
        c.t = SOLID

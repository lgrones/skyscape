"""The town: a fixed layout (same seed every render) whose trees follow the season.

Designed on a 1536 x 288 canvas (three 2560 px monitors at 5x). The left third
is a shrine on a hill, the middle a shopping street with a pagoda behind it,
the right third a residential block with a konbini.
"""

import math
import random

import numpy as np

from .canvas import (
    BACK, FAR, FRONT, KONBINI, LAMP, LANTERN, MID, MOUNTAIN, SHOPFRONT, SHRINE, SIGN, STREET, VENDING, WINDOW, Canvas,
)

SIDEWALK = 262  # top of the sidewalk; everything on the street stands here
CURB = 268
ROAD = 270

PLASTER = [(222, 212, 190), (214, 206, 192), (230, 222, 204), (204, 196, 178), (226, 214, 200)]
WOOD = [(104, 72, 54), (88, 62, 48), (120, 86, 62), (76, 56, 46)]
ROOF = [(66, 72, 88), (74, 78, 92), (60, 64, 76), (86, 74, 70), (70, 82, 92)]
CONCRETE = [(176, 172, 164), (190, 184, 172), (160, 160, 158), (196, 188, 178)]
GLASS = (52, 60, 74)
PAPER = (216, 208, 184)
WARM = (255, 206, 138)
COOL = (196, 216, 255)
VERMILION = (196, 64, 44)


def darker(c, f=0.8):
    return tuple(int(v * f) for v in c)


def season(month: int):
    """Deciduous canopy (base, highlight), or None when the trees are bare."""
    if month in (12, 1, 2):
        return None
    if month in (3, 4):
        return (226, 158, 182), (248, 204, 216)  # sakura
    if month == 10:
        return (196, 124, 52), (226, 168, 76)
    if month == 11:
        return (176, 66, 44), (214, 108, 60)  # momiji
    return (68, 116, 60), (102, 150, 72)


# --- props -----------------------------------------------------------------


def window(c: Canvas, x, y, w, h, rng, shoji=None):
    shoji = rng.random() < 0.5 if shoji is None else shoji
    rand = rng.random()
    tint = WARM if shoji or rng.random() < 0.75 else COOL
    frame = (70, 54, 44)
    c.rect(x - 1, y - 1, x + w + 1, y + h + 1, frame)
    if shoji:
        c.rect(x, y, x + w, y + h, PAPER, WINDOW, rand, tint)
        for gx in range(x + 2, x + w - 1, 3):
            c.rect(gx, y, gx + 1, y + h, darker(PAPER, 0.82), WINDOW, rand, darker(tint, 0.7))
        c.rect(x, y + h // 2, x + w, y + h // 2 + 1, darker(PAPER, 0.82), WINDOW, rand, darker(tint, 0.7))
    else:
        c.rect(x, y, x + w, y + h, GLASS, WINDOW, rand, tint)
        c.rect(x + w // 2, y, x + w // 2 + 1, y + h, frame, WINDOW, rand, darker(tint, 0.6))


def tiled_roof(c: Canvas, x, top, w, rh, color, overhang=3, gable=False):
    if gable:
        pts = [(x - overhang, top + 1), (x + w + overhang - 1, top + 1), (x + w // 2, top - rh - 3)]
    else:
        pts = [(x - overhang, top + 1), (x + w + overhang - 1, top + 1), (x + w - 4, top - rh), (x + 3, top - rh)]
    region, mask = c.poly(pts, color)
    c.recolor(region, mask, lambda i, y: darker(color, 0.82) if (top + 1 - y) % 2 == 0 else None)
    # upturned eave tips
    c.px(x - overhang, top, color)
    c.px(x + w + overhang - 1, top, color)
    if not gable:
        c.rect(x + 3, top - rh - 1, x + w - 3, top - rh + 1, darker(color, 0.7))
        c.rect(x + 2, top - rh - 2, x + 5, top - rh + 1, darker(color, 0.6))
        c.rect(x + w - 5, top - rh - 2, x + w - 2, top - rh + 1, darker(color, 0.6))


def house(c: Canvas, x, w, h, rng, base=SIDEWALK):
    top = base - h
    plaster = rng.choice(PLASTER)
    wood = rng.choice(WOOD)
    roof = rng.choice(ROOF)
    two = h >= 26
    mid = top + h // 2 if two else top
    c.rect(x, top, x + w, base, plaster)
    c.rect(x, mid, x + w, base, wood)
    for gx in range(x + 1, x + w - 1, 4):  # board joints
        c.rect(gx, mid, gx + 1, base, darker(wood, 0.85))
    if two:
        for px_ in (x, x + w - 1):
            c.rect(px_, top, px_ + 1, mid, darker(wood, 0.9))
        n = max(1, (w - 4) // 13)
        gap = (w - n * 8) // (n + 1)
        for i in range(n):
            window(c, x + gap + i * (8 + gap), top + 4, 8, 6, rng)
        c.rect(x - 2, mid - 1, x + w + 2, mid + 2, roof)  # pent roof between floors
        c.rect(x - 2, mid + 1, x + w + 2, mid + 2, darker(roof, 0.7))
    door_x = x + rng.randint(3, max(3, w - 13))
    c.rect(door_x, base - 13, door_x + 9, base, darker(wood, 0.7))
    c.rect(door_x + 1, base - 12, door_x + 4, base, PAPER, WINDOW, rng.random(), WARM)
    c.rect(door_x + 5, base - 12, door_x + 8, base, PAPER, WINDOW, rng.random(), WARM)
    if w > 30:
        wx = x + 4 if door_x > x + w // 2 else x + w - 14
        window(c, wx, base - 11, 9, 5, rng)
    tiled_roof(c, x, top, w, rng.randint(6, 9), roof, gable=rng.random() < 0.3)


def apartment(c: Canvas, x, w, floors, rng, base=SIDEWALK):
    wall = rng.choice(CONCRETE)
    fh = 12
    top = base - floors * fh - 3
    c.rect(x, top, x + w, base, wall)
    c.rect(x - 1, top - 2, x + w + 1, top, darker(wall, 1.08))  # parapet
    c.rect(x, top, x + w, top + 1, darker(wall, 0.8))
    for f in range(floors):
        fy = base - (f + 1) * fh
        unit_w = 16
        for ux in range(x + 3, x + w - unit_w + 2, unit_w):
            rand = rng.random()
            tint = WARM if rng.random() < 0.7 else COOL
            c.rect(ux, fy + 2, ux + 11, fy + 8, GLASS, WINDOW, rand, tint)
            c.rect(ux + 5, fy + 2, ux + 6, fy + 8, darker(wall, 0.6), WINDOW, rand, darker(tint, 0.6))
            if f > 0:  # balcony rail
                c.rect(ux - 1, fy + 7, ux + 14, fy + 8, darker(wall, 0.6))
                for bx in range(ux - 1, ux + 14, 2):
                    c.rect(bx, fy + 8, bx + 1, fy + 11, darker(wall, 0.6))
                if rng.random() < 0.5:
                    c.rect(ux + 11, fy + 8, ux + 14, fy + 10, (200, 200, 196))  # AC unit
        c.rect(x, fy + 11, x + w, fy + 12, darker(wall, 0.85))
    c.rect(x + w - 14, top - 8, x + w - 4, top - 2, (150, 150, 152))  # water tank
    c.rect(x + 6, top - 12, x + 7, top - 2, (80, 80, 84))  # antenna
    c.rect(x + 3, top - 10, x + 10, top - 9, (80, 80, 84))


def shop(c: Canvas, x, w, rng, awning, base=SIDEWALK, lanterns=True):
    top = base - 30
    plaster = rng.choice(PLASTER)
    wood = rng.choice(WOOD)
    c.rect(x, top, x + w, base, plaster)
    c.rect(x, base - 16, x + w, base, wood)
    rand = rng.random()
    c.rect(x + 3, base - 13, x + w - 3, base, (120, 104, 84), SHOPFRONT, rand, WARM)
    for gx in range(x + 3, x + w - 3, 7):
        c.rect(gx, base - 13, gx + 1, base, darker(wood, 0.8), SHOPFRONT, rand, darker(WARM, 0.6))
    # awning stripes
    for i, ax in enumerate(range(x - 1, x + w + 1, 3)):
        col = awning if i % 2 == 0 else (232, 228, 220)
        c.rect(ax, base - 17, min(ax + 3, x + w + 1), base - 14, col)
    # noren
    for nx in range(x + w // 2 - 7, x + w // 2 + 7, 5):
        c.rect(nx, base - 13, nx + 4, base - 8, (44, 56, 96))
    c.px(x + w // 2 - 1, base - 11, (220, 220, 220))
    # sign board on the facade
    c.rect(x + 4, top + 4, x + w - 4, top + 10, (60, 40, 34), SIGN, rng.random(), (255, 120, 90))
    for sx in range(x + 7, x + w - 7, 4):
        c.rect(sx, top + 6, sx + 2, top + 8, (230, 220, 200), SIGN, rng.random(), (255, 236, 200))
    if lanterns:
        for lx in (x + 2, x + w - 5):
            c.rect(lx + 1, base - 18, lx + 2, base - 16, (40, 30, 30))
            c.rect(lx, base - 16, lx + 3, base - 11, (200, 50, 40), LANTERN, 0.0, (255, 96, 60))
            c.rect(lx, base - 16, lx + 3, base - 15, (40, 30, 30))
            c.rect(lx, base - 12, lx + 3, base - 11, (40, 30, 30))
    tiled_roof(c, x, top, w, 6, rng.choice(ROOF))


def konbini(c: Canvas, x, w, base=SIDEWALK):
    top = base - 22
    c.rect(x, top, x + w, base, (232, 232, 228))
    c.rect(x, top + 2, x + w, top + 4, (70, 160, 150), SIGN, 0.0, (110, 230, 210))
    c.rect(x, top + 4, x + w, top + 6, (236, 150, 60), SIGN, 0.0, (255, 180, 90))
    c.rect(x + 3, base - 14, x + w - 3, base, (170, 186, 196), KONBINI, 0.0, (196, 214, 226))
    for gx in range(x + 3, x + w - 3, 9):
        c.rect(gx, base - 14, gx + 1, base, (120, 124, 130))
    for sx in range(x + 6, x + w - 6, 9):  # shelves seen through the glass
        c.rect(sx, base - 10, sx + 5, base - 9, (200, 160, 120), KONBINI, 0.0, (255, 210, 150))
        c.rect(sx, base - 6, sx + 5, base - 5, (150, 190, 200), KONBINI, 0.0, (180, 230, 255))
    c.rect(x - 1, top - 1, x + w + 1, top + 1, (200, 200, 198))


def vending(c: Canvas, x, body, base=SIDEWALK):
    c.rect(x, base - 21, x + 10, base, body)
    c.rect(x + 1, base - 19, x + 9, base - 7, (196, 214, 226), VENDING, 0.0, (220, 240, 255))
    drinks = [(220, 60, 50), (60, 120, 220), (240, 200, 60), (80, 180, 90), (240, 240, 240)]
    for row, yy in enumerate((base - 17, base - 13)):
        for i, xx in enumerate(range(x + 2, x + 8, 2)):
            col = drinks[(i + row * 2 + x) % len(drinks)]
            c.px(xx, yy, col, VENDING, 0.0, col)
    c.rect(x + 2, base - 5, x + 8, base - 3, (30, 30, 34))


def street_lamp(c: Canvas, x, base=SIDEWALK, facing=1):
    pole = (64, 66, 72)
    c.rect(x, base - 42, x + 1, base, pole)
    c.rect(x, base - 43, x + 5 * facing, base - 42, pole) if facing > 0 else c.rect(x - 4, base - 43, x + 1, base - 42, pole)
    hx = x + 3 if facing > 0 else x - 4
    c.rect(hx, base - 42, hx + 3, base - 41, (210, 214, 220), LAMP, 0.0, (236, 244, 255))


def utility_pole(c: Canvas, x, top):
    con = (146, 146, 140)
    c.rect(x, top, x + 3, SIDEWALK, con)
    c.rect(x + 2, top, x + 3, SIDEWALK, darker(con, 0.8))
    arm = (62, 62, 66)
    c.rect(x - 8, top + 5, x + 11, top + 6, arm)
    c.rect(x - 5, top + 13, x + 8, top + 14, arm)
    for ix in (x - 7, x + 1, x + 9):
        c.px(ix, top + 4, (226, 226, 220))
    for ix in (x - 4, x + 6):
        c.px(ix, top + 12, (226, 226, 220))
    c.rect(x + 3, top + 18, x + 7, top + 27, (118, 126, 118))  # transformer
    c.rect(x + 3, top + 18, x + 7, top + 19, (90, 96, 90))
    c.rect(x, SIDEWALK - 10, x + 3, SIDEWALK - 2, (226, 196, 60))  # yellow guard
    for sy in range(SIDEWALK - 10, SIDEWALK - 2, 3):
        c.rect(x, sy, x + 3, sy + 1, (40, 40, 40))
    return [(x - 7, top + 5), (x + 1, top + 5), (x + 9, top + 5), (x - 4, top + 13), (x + 6, top + 13)]


def wire(c: Canvas, a, b, sag):
    (x0, y0), (x1, y1) = a, b
    prev = None
    for xx in range(int(x0), int(x1) + 1):
        t = (xx - x0) / max(1, x1 - x0)
        yy = y0 + (y1 - y0) * t + sag * 4 * t * (1 - t)
        yy = int(round(yy))
        if prev is not None and abs(yy - prev) > 1:
            lo, hi = sorted((prev, yy))
            c.rect(xx, lo, xx + 1, hi, (34, 34, 40))
        c.px(xx, yy, (34, 34, 40))
        prev = yy


def pine(c: Canvas, cx, base, size, rng):
    trunk = (86, 64, 52)
    green = (40, 74, 58)
    light = (58, 96, 70)
    c.rect(cx - 1, base - size, cx + 1, base, trunk)
    for i in range(3 + size // 12):
        y = base - size + i * 5 - 4
        half = 5 + size // 6 + rng.randint(-2, 3) - i
        off = rng.randint(-4, 4)
        c.ellipse(cx + off - half, y - 3, cx + off + half, y + 3, green)
        c.rect(cx + off - half + 2, y - 3, cx + off + half - 2, y - 2, light)


def broadleaf(c: Canvas, cx, base, size, rng, month):
    trunk = (92, 70, 56)
    colors = season(month)
    c.rect(cx - 1, base - size // 2, cx + 1, base, trunk)
    if colors is None:
        branches = [(cx, base - size // 2, -math.pi / 2, size * 0.45, 3)]
        while branches:
            x, y, ang, length, depth = branches.pop()
            x2, y2 = x + math.cos(ang) * length, y + math.sin(ang) * length
            c.line([(x, y), (x2, y2)], trunk if depth > 1 else darker(trunk, 1.15))
            if depth:
                for spread in (-0.5, 0.45):
                    branches.append((x2, y2, ang + spread + rng.uniform(-0.2, 0.2), length * 0.68, depth - 1))
        return
    base_col, hi = colors
    r = size // 2
    for _ in range(5):
        ox, oy = rng.randint(-r // 2, r // 2), rng.randint(-r // 3, r // 4)
        rr = r // 2 + rng.randint(0, r // 3)
        c.ellipse(cx + ox - rr, base - size + r + oy - rr, cx + ox + rr, base - size + r + oy + rr, base_col)
    for _ in range(4):
        ox, oy = rng.randint(-r // 2, r // 3), rng.randint(-r // 2, -1)
        rr = max(2, r // 4)
        c.ellipse(cx + ox - rr, base - size + r + oy - rr, cx + ox + rr, base - size + r + oy + rr, hi)


def torii(c: Canvas, cx, base, h, half):
    red = VERMILION
    black = (36, 28, 28)
    c.rect(cx - half, base - h, cx - half + 3, base, red)
    c.rect(cx + half - 3, base - h, cx + half, base, red)
    c.rect(cx - half, base - 4, cx - half + 3, base, black)
    c.rect(cx + half - 3, base - 4, cx + half, base, black)
    c.rect(cx - half - 5, base - h + 6, cx + half + 5, base - h + 8, red)  # nuki
    c.rect(cx - half - 7, base - h - 2, cx + half + 7, base - h + 1, red)  # shimaki
    c.rect(cx - half - 9, base - h - 4, cx + half + 9, base - h - 2, black)  # kasagi
    c.rect(cx - half - 10, base - h - 5, cx - half - 6, base - h - 3, black)
    c.rect(cx + half + 6, base - h - 5, cx + half + 10, base - h - 3, black)
    c.rect(cx - 2, base - h + 1, cx + 2, base - h + 6, (40, 34, 30))  # plaque
    c.px(cx - 1, base - h + 2, (210, 180, 90))
    c.px(cx, base - h + 4, (210, 180, 90))


def stone_lantern(c: Canvas, cx, base):
    stone = (150, 148, 140)
    c.rect(cx - 1, base - 6, cx + 2, base, stone)
    c.rect(cx - 2, base - 2, cx + 3, base, darker(stone, 0.85))
    c.rect(cx - 2, base - 10, cx + 3, base - 6, stone)
    c.rect(cx - 1, base - 9, cx + 2, base - 7, (110, 90, 60), SHRINE, 0.0, (255, 190, 110))
    c.rect(cx - 3, base - 12, cx + 4, base - 10, darker(stone, 0.9))
    c.px(cx, base - 13, darker(stone, 0.9))


def pagoda(c: Canvas, cx, base):
    body = (150, 58, 44)
    roof = (52, 50, 58)
    y = base
    for i in range(5):
        bw = 34 - i * 5
        bh = 11
        c.rect(cx - bw // 2, y - bh, cx + bw // 2, y, body)
        for gx in range(cx - bw // 2 + 2, cx + bw // 2 - 1, 4):
            c.rect(gx, y - bh + 2, gx + 2, y - 2, darker(body, 0.7))
        y -= bh
        rw = bw + 14
        c.poly([(cx - rw // 2, y + 1), (cx + rw // 2, y + 1), (cx + bw // 2 + 2, y - 3), (cx - bw // 2 - 2, y - 3)], roof)
        c.px(cx - rw // 2, y, roof)
        c.px(cx + rw // 2, y, roof)
        c.rect(cx - rw // 2, y + 1, cx + rw // 2 + 1, y + 2, darker(roof, 0.7))
        y -= 3
    gold = (160, 138, 84)
    c.rect(cx - 1, y - 30, cx + 1, y, gold)
    for ry in range(y - 26, y - 4, 4):
        c.rect(cx - 2, ry, cx + 2, ry + 1, gold)
    c.rect(cx - 1, y - 33, cx + 1, y - 30, (190, 170, 100))


def shrine_hall(c: Canvas, cx, base):
    wall = (232, 224, 208)
    c.rect(cx - 22, base - 14, cx + 22, base, wall)
    for px_ in range(cx - 22, cx + 23, 8):
        c.rect(px_, base - 14, px_ + 2, base, VERMILION)
    rand = 0.0
    c.rect(cx - 4, base - 10, cx + 4, base - 3, (110, 80, 50), SHRINE, rand, (214, 150, 90))
    c.rect(cx, base - 10, cx + 1, base - 3, (80, 60, 40))
    roof = (78, 124, 110)  # copper patina
    c.poly([(cx - 32, base - 13), (cx + 32, base - 13), (cx + 20, base - 24), (cx - 20, base - 24)], roof)
    c.px(cx - 32, base - 14, roof)
    c.px(cx + 32, base - 14, roof)
    c.rect(cx - 21, base - 26, cx + 21, base - 24, darker(roof, 0.7))
    for ex in (cx - 20, cx + 18):  # chigi
        c.line([(ex - 2, base - 30), (ex + 4, base - 24)], (60, 50, 44))
        c.line([(ex + 4, base - 30), (ex - 2, base - 24)], (60, 50, 44))


# --- scene -----------------------------------------------------------------


def ridge(width, seed, base, amp, scale):
    rng = random.Random(seed)
    waves = [(rng.uniform(0.6, 1.4) / s, rng.uniform(0, 6.28), a) for s, a in scale]
    pts = []
    for x in range(width + 1):
        y = base - amp * sum(a * math.sin(x * f + ph) for f, ph, a in waves)
        pts.append((x, y))
    return pts


def build(width: int, height: int, month: int, seed: int = 7) -> Canvas:
    c = Canvas(width, height)
    rng = random.Random(seed)
    sx = width / 1536  # layout is designed at 1536 wide

    def X(v):
        return int(v * sx)

    # mountains across the lake
    c.cur = MOUNTAIN
    pts = ridge(width, seed, 178, 18, [(90, 1.0), (40, 0.5), (14, 0.15)])
    c.poly(pts + [(width, 240), (0, 240)], (84, 98, 120))
    if month in (11, 12, 1, 2, 3, 4):
        snowline = min(y for _, y in pts) + 9
        caps = (c.layer[:240] == MOUNTAIN) & (np.arange(240)[:, None] < snowline)
        c.alb[:240][caps] = (0.88, 0.9, 0.94)

    # distant rooftops
    c.cur = FAR
    x = 0
    while x < width:
        bw = rng.randint(6, 22)
        top = rng.randint(204, 226)
        col = darker((112, 116, 128), rng.uniform(0.85, 1.05))
        c.rect(x, top, x + bw, SIDEWALK, col)
        for wy in range(top + 3, 244, 5):
            for wx in range(x + 2, x + bw - 1, 4):
                if rng.random() < 0.5:
                    c.px(wx, wy, darker(col, 0.8), WINDOW, rng.random(), WARM)
        x += bw

    # shrine hill, left screen
    c.cur = BACK
    hill = [(X(0), 204), (X(40), 192), (X(110), 174), (X(165), 167), (X(330), 167), (X(395), 180), (X(450), 202),
            (X(482), 230), (X(490), SIDEWALK), (X(0), SIDEWALK)]
    c.poly(hill, (50, 70, 54))
    for _ in range(int(260 * sx)):
        bx = rng.uniform(X(0), X(486))
        by = rng.uniform(_hill_y(hill, int(bx)) + 3, SIDEWALK)
        rr = rng.uniform(2, 5)
        col = rng.choice([(42, 62, 48), (58, 80, 58), (46, 66, 50), (64, 84, 60)])
        c.ellipse(bx - rr * 1.6, by - rr, bx + rr * 1.6, by + rr, col)
    shrine_hall(c, X(245), 168)
    stone_lantern(c, X(213), 168)
    stone_lantern(c, X(277), 168)
    for tx in list(range(X(8), X(470), 13)):
        if X(205) < tx < X(290):
            continue
        y_on_hill = _hill_y(hill, tx)
        if rng.random() < 0.6:
            pine(c, tx + rng.randint(-3, 3), y_on_hill + 8, rng.randint(18, 30), rng)
        else:
            broadleaf(c, tx + rng.randint(-3, 3), y_on_hill + 8, rng.randint(20, 30), rng, month)
    # stairs up to the shrine
    region, mask = c.poly([(X(226), SIDEWALK), (X(264), SIDEWALK), (X(254), 168), (X(236), 168)], (150, 148, 140))
    c.recolor(region, mask, lambda i, y: (118, 116, 110) if y % 3 == 0 else None)

    pagoda(c, X(652), 244)

    # main row of buildings
    c.cur = MID
    pos = X(0)

    def row(until, tall=False):
        nonlocal pos
        while pos < until - 24:
            w = rng.randint(30, 52)
            if pos + w > until:
                w = until - pos
            if w >= 24:
                house(c, pos, w, rng.randint(26, 34) if tall or rng.random() < 0.6 else rng.randint(18, 22), rng)
            pos += w + rng.randint(1, 4)
        pos = until

    row(X(202))
    pos = X(290)
    row(X(512))
    pos = X(516)
    row(X(600), tall=True)
    shop(c, X(602), 44, rng, (180, 50, 50))
    pos = X(650)
    row(X(740), tall=True)
    pos = X(782)
    shop(c, X(784), 40, rng, (50, 80, 150), lanterns=False)
    shop(c, X(828), 50, rng, (200, 60, 50))
    pos = X(882)
    row(X(1020), tall=True)
    pos = X(1028)
    row(X(1150))
    apartment(c, X(1152), 64, 5, rng)
    pos = X(1222)
    row(X(1320))
    konbini(c, X(1324), 72)
    pos = X(1400)
    row(X(1536), tall=True)

    # street furniture
    c.cur = FRONT
    for tx, size in ((X(150), 34), (X(1100), 38), (X(1460), 30)):
        broadleaf(c, tx, SIDEWALK, size, rng, month)
    pine(c, X(1290), SIDEWALK, 30, rng)
    torii(c, X(245), SIDEWALK, 44, 17)
    stone_lantern(c, X(220), SIDEWALK)
    stone_lantern(c, X(270), SIDEWALK)
    vending(c, X(748), (230, 230, 226))
    vending(c, X(759), (190, 44, 44))
    vending(c, X(770), (60, 90, 170))
    vending(c, X(1402), (230, 230, 226))
    for lx, facing in ((X(320), 1), (X(560), 1), (X(700), -1), (X(950), 1), (X(1210), -1), (X(1500), -1)):
        street_lamp(c, lx, facing=facing)

    poles = [X(v) for v in (-60, 96, 400, 545, 720, 905, 1080, 1240, 1385, 1560)]
    anchors = []
    for i, px_ in enumerate(poles):
        top = 150 + (i * 7) % 9
        anchors.append(utility_pole(c, px_, top))
    for i in range(len(anchors) - 1):
        for j, (a, b) in enumerate(zip(anchors[i], anchors[i + 1])):
            wire(c, a, b, 7 + (i % 3) + j * 3)
    c.cur = STREET
    _street(c, width, height, rng)
    return c


def _hill_y(hill, x):
    for (x0, y0), (x1, y1) in zip(hill, hill[1:]):
        if x0 <= x <= x1 and x1 != x0:
            return int(y0 + (y1 - y0) * (x - x0) / (x1 - x0))
    return SIDEWALK


def _street(c: Canvas, width, height, rng):
    c.rect(0, SIDEWALK, width, CURB, (140, 138, 134))
    for x in range(0, width, 10):
        c.rect(x, SIDEWALK, x + 1, CURB, (122, 120, 118))
    c.rect(0, CURB, width, ROAD, (172, 170, 164))
    c.rect(0, ROAD, width, height, (64, 66, 72))
    c.rect(0, ROAD, width, ROAD + 1, (54, 56, 62))
    y = (ROAD + height) // 2
    for x in range(0, width, 24):
        c.rect(x, y, x + 14, y + 1, (206, 204, 194))
    for mx in (180, 610, 1010, 1330):
        c.rect(mx, height - 6, mx + 9, height - 4, (48, 50, 54))

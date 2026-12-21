"""Passers-by on the path: a fox girl with her fox, and a cat that sits on the railing.

Drawn as small canvases with albedo and normals like everything else, so shade() lights
them with the scene. Side view, facing right; mirror for the other way. The walk frame is
the distance walked in art px, so a foot on the ground stays where it is.

Proportions are measured off photos: a miko from behind (the hakama starts a third of the
way down, the hem is a third as wide as she is tall), a walking Ezo red fox (body and head
1.67 x the shoulder height, legs half of it, head at the height of the back), a cat sitting
at a window (1.6 x as tall as wide). Only her head is larger than life, or no face would fit.
"""

import math

import numpy as np

from .canvas import LAMP, SKY, SOLID, Canvas, norm

# faces up, but not enough to collect snow (shade() puts it on normals above 0.45)
TOP = norm((0.0, -0.44, 0.9))
BACK, FACE = norm((-0.7, -0.1, 0.7)), norm((0.7, -0.1, 0.7))  # turned to the left / right
FRONT = (0.0, 0.0, 1.0)

GIRL_SIZE, GIRL_FOOT, GIRL_CYCLE = (38, 34), (21, 33), 16
FOX_SIZE, FOX_FOOT, FOX_CYCLE = (28, 16), (15, 15), 12
CAT_SIZE, CAT_FOOT, CAT_CYCLE = (24, 24), (12, 15), 8

LOOKS = {  # hair and fur (light, mid, dark), ear and leg tips, tail tip
    "ginger": {"fur": [(246, 168, 92), (222, 126, 58), (162, 82, 44)], "tip": (74, 48, 46), "white": (250, 240, 226)},
    "silver": {"fur": [(250, 250, 255), (216, 218, 232), (160, 162, 188)], "tip": (128, 120, 150), "white": (255, 255, 255)},
    "black": {"fur": [(104, 98, 124), (62, 58, 78), (38, 36, 50)], "tip": (30, 28, 40), "white": (236, 232, 236)},
}
SKIN, SKIN_DARK, BLUSH = (255, 222, 196), (226, 174, 152), (246, 172, 156)
HAORI, HAORI_DARK, HAORI_FOLD = (248, 244, 238), (206, 204, 218), (172, 170, 192)
HAKAMA, HAKAMA_DARK, HAKAMA_LIGHT = (204, 48, 44), (150, 30, 40), (228, 78, 62)
CATS = {
    "calico": {"body": (246, 238, 226), "dark": (204, 194, 190), "a": (224, 138, 66), "b": (66, 56, 58)},
    "black": {"body": (66, 62, 74), "dark": (44, 42, 52), "a": (66, 62, 74), "b": (44, 42, 52)},
}


def _canvas(size):
    c = Canvas(*size)
    c.t = SKY
    c.tag[:] = SKY
    c.depth[:] = 0.04  # close behind: shade()'s own rim light would turn one-pixel tails white
    c.t, c.z = SOLID, 0.0
    return c


def _stamp(c, x, y, rows, colors):
    """Draw a pixel map; colors maps a letter to (colour, normal)."""
    for j, row in enumerate(rows):
        for i, ch in enumerate(row):
            if ch in colors:
                col, n = colors[ch]
                c.px(x + i, y + j, col, normal=n)


def _stride(phase, half):
    """Foot offset and lift at phase 0..1: on the ground from +half to -half at walking
    speed, then swung forward again."""
    stance = 0.5
    if phase < stance:
        return half - phase / stance * 2 * half, 0
    u = (phase - stance) / (1 - stance)
    return -half + 2 * half * (0.5 - 0.5 * math.cos(math.pi * u)), 1 if 0.15 < u < 0.85 else 0


def _tail(c, pts, radii, shades, white, tip_share):
    """A bushy tail along a curve: lit above, dark below, with a pale tip."""
    light, mid, dark = shades
    cells = {}
    n = len(pts)
    for i, ((x, y), r) in enumerate(zip(pts, radii)):
        for yy in range(math.floor(y - r), math.ceil(y + r) + 1):
            for xx in range(math.floor(x - r), math.ceil(x + r) + 1):
                if (xx - x) ** 2 + (yy - y) ** 2 <= r * r + 0.2:
                    cells[xx, yy] = i / (n - 1)
    for (x, y), t in cells.items():
        above, below = (x, y - 1) in cells, (x, y + 1) in cells
        if t > 1 - tip_share:
            col = white if below else tuple(int(v * 0.84) for v in white)
        else:
            col = light if not above else dark if not below else mid
        c.px(x, y, col, normal=TOP if not above else FRONT)


def girl(step: int, look: str = "ginger", lantern: bool = False) -> Canvas:
    """One step of the walk; after dark she carries a paper lantern."""
    c = _canvas(GIRL_SIZE)
    fx, g = GIRL_FOOT
    k = LOOKS[look]
    light, mid, dark = k["fur"]
    p = (step % GIRL_CYCLE) / GIRL_CYCLE
    near, near_up = _stride(p, 4)
    far, far_up = _stride((p + 0.5) % 1, 4)
    bob = 1 if min(abs(near), abs(far)) < 1.6 else 0  # tallest as the legs pass
    # the near foot is furthest forward at p = 0 and furthest back at p = 0.5; arms swing
    # against their own leg, so the near one is back when the near foot is in front
    swing = -math.cos(2 * math.pi * p)
    lag = math.sin(2 * math.pi * p * 2 - 1.2)  # cloth and hair swing with every step
    top = g - 27 - bob  # crown of the head

    # tail: out from under the haori, down and up again
    n = 15
    pts, radii = [], []
    for i in range(n):
        t = i / (n - 1)
        pts.append((fx - 3 - 12.5 * t, g - 11 - bob + 5.2 * math.sin(t * 2.5) - 6.5 * t * t + 1.3 * t * lag))
        radii.append(0.8 + 2.3 * math.sin(math.pi * min(1, t * 0.86 + 0.06)) ** 0.8)
    _tail(c, pts, radii, k["fur"], k["white"], 0.27)

    # feet: white tabi in zori
    def foot(off, up, shade):
        x, y = round(fx + off), g - 1 - up
        c.rect(x - 1, y - 1, x + 2, y, (240, 236, 232) if not shade else (176, 172, 186))
        c.rect(x - 1, y, x + 3, y + 1, (120, 72, 56) if not shade else (84, 54, 50))
    foot(far, far_up, True)
    foot(near, near_up, False)

    # hakama: from the high waist to a hem carried along by the legs
    waist, hem = top + 14, g - 2
    front = max(near, far) * 0.75 + 3.2
    back = min(near, far) * 0.75 - 2.6 - 0.4 * lag
    for y in range(waist, hem):
        t = (y - waist) / (hem - 1 - waist)
        x0, x1 = round(fx - 2.6 + (back + 2.6) * t ** 0.8), round(fx + 2.6 + (front - 2.6) * t ** 0.9)
        for x in range(x0, x1 + 1):
            u = (x - x0) / max(1, x1 - x0)
            col = HAKAMA
            if t > 0.12 and any(abs(x - (x0 + q * (x1 - x0))) < 0.5 for q in (0.3, 0.62)):
                col = HAKAMA_DARK  # pleats
            if u < 0.12 or (y == hem - 1 and u < 0.5):
                col = HAKAMA_DARK
            elif u > 0.9 and t > 0.1:
                col = HAKAMA_LIGHT
            c.px(x, y, col, normal=BACK if u < 0.25 else FACE if u > 0.75 else FRONT)
    c.rect(fx - 3, waist, fx + 4, waist + 1, HAKAMA_DARK)  # its band

    # far sleeve: swings the other way, so it shows in front of her when the near arm is back
    if not lantern:
        for j in range(7):
            t = j / 6
            mx = fx + 0.5 - swing * 2.4 * t
            c.rect(round(mx - 1 - t), top + 9 + j, round(mx + 1 + t) + 1, top + 10 + j, HAORI_FOLD)
        c.px(round(fx + 1.5 - swing * 2.4), top + 16, SKIN_DARK)

    # haori
    for j, (a, b) in enumerate([(-2, 2), (-3, 3), (-3, 3), (-3, 3), (-3, 3), (-3, 3)]):
        y = top + 8 + j
        c.rect(fx + a, y, fx + b + 1, y + 1, HAORI, normal=TOP if j == 0 else FRONT)
        c.px(fx + a, y, HAORI_DARK)
    c.px(fx + 2, top + 8, HAKAMA)  # the red under-collar
    c.px(fx + 3, top + 9, HAKAMA)

    # hair down the back, tied low with a white band
    for j in range(11):
        x = fx - 4 - round(0.10 * j + 0.8 * lag * (j / 11) ** 1.5)
        y = top + 6 + j
        if j == 4:
            c.rect(x, y, x + 2, y + 1, HAKAMA)
            continue
        w = 2 if j in (3, 5, 10) else 3
        c.rect(x, y, x + w, y + 1, mid)
        c.px(x, y, dark if j > 4 else mid, normal=BACK)
        if j in (6, 7):
            c.px(x + 1, y, light)
    # near arm: a wide sleeve that swings, the hand at its front corner; with the lantern
    # it is held out in front instead
    reach = 4.5 if lantern else swing * 2.4
    for j in range(8):
        t = j / 7
        mx = fx + reach * t
        w = 1.2 + 1.7 * t
        x0, x1 = round(mx - w), round(mx + w)
        y = top + 9 + (j if not lantern else round(j * 0.75))
        c.rect(x0, y, x1 + 1, y + 1, HAORI)
        c.px(x0, y, HAORI_FOLD)
        if j == 7:
            c.rect(x0, y, x1 + 1, y + 1, HAORI_DARK)
    if lantern:
        hx, hy = fx + 7, top + 12
        c.px(hx, hy, SKIN)
        c.rect(hx + 1, hy - 1, hx + 5, hy, (92, 62, 48))  # the stick
        lx = hx + 3 + round(0.6 * lag)
        c.px(hx + 4, hy, (60, 48, 48))
        c.rect(lx, hy + 1, lx + 3, hy + 2, (60, 40, 40))
        glow = (255, 186, 104)
        for j, (a, b) in enumerate([(0, 3), (-1, 4), (-1, 4), (-1, 4), (0, 3)]):
            c.rect(lx + a, hy + 2 + j, lx + b, hy + 3 + j, (240, 206, 160), kind=LAMP,
                   ecol=glow if j != 2 else (255, 222, 156))
        c.rect(lx, hy + 7, lx + 3, hy + 8, (60, 40, 40))
        c.lights.append((lx + 1.5, hy + 4.5, (255, 190, 120), 24))
    else:
        c.px(round(fx + reach + 1), top + 17, SKIN)

    # head
    colors = {
        "t": (k["tip"], TOP), "i": (BLUSH, FRONT), "h": (mid, FRONT), "u": (mid, TOP), "H": (light, TOP),
        "d": (dark, BACK), "D": (dark, FRONT), "s": (SKIN, FACE), "S": (SKIN_DARK, FRONT), "e": (52, 40, 52),
        "c": (BLUSH, FACE),
    }
    colors["e"] = ((52, 40, 52), FRONT)
    _stamp(c, fx - 4, top - 2, [
        ".t...t..",
        ".hi..hi.",
        ".uuHHuu.",
        "huHHHHuh",
        "hhhhhhhh",
        "hhhhDhhs",
        "dhhhsess",
        "dhhDsecs",
        ".dhDsss.",
        "...dSS..",
    ], colors)
    return c


def _legs(c, legs, hip_y, ground, cycle, step, half, near_col, far_col, sock, sock_len):
    """Four legs of a walking animal; legs are (x, phase, near) and move one after another."""
    for near in (False, True):
        for x, phase, is_near in legs:
            if is_near != near:
                continue
            off, up = _stride(((step / cycle) + phase) % 1, half)
            foot_y = ground - up
            for y in range(hip_y, foot_y):
                t = (y - hip_y) / max(1, ground - 1 - hip_y)
                xx = round(x + off * t)
                low = foot_y - y <= sock_len
                col = near_col if near else far_col
                c.px(xx, y, sock if low else col)
                if y == hip_y and near:
                    c.px(xx - 1, y, col)


def fox(step: int, look: str = "ginger", night: bool = False) -> Canvas:
    """One step of the fox's walk. At night her lantern lights it from behind and its
    foxfire from above."""
    c = _canvas(FOX_SIZE)
    fx, g = FOX_FOOT
    k = LOOKS[look]
    light, mid, dark = k["fur"]
    p = (step % FOX_CYCLE) / FOX_CYCLE
    lag = math.sin(2 * math.pi * p)
    # tail: straight out behind, low, as in the photo
    n = 9
    pts = [(fx - 5 - 8 * i / 8, g - 6 + 1.9 * (i / 8) ** 0.9 + 0.7 * lag * i / 8) for i in range(n)]
    radii = [0.9 + 1.0 * math.sin(math.pi * min(1, i / 8 * 0.85 + 0.08)) for i in range(n)]
    _tail(c, pts, radii, k["fur"], k["white"], 0.25)
    _legs(c, [(fx - 4, 0.0, True), (fx + 3, 0.25, True), (fx - 3, 0.5, False), (fx + 2, 0.75, False)],
          g - 4, g, FOX_CYCLE, step, 3, mid, dark, k["tip"], 2)
    colors = {
        "u": (light, TOP), "o": (mid, FRONT), "d": (dark, FRONT), "w": (k["white"], FRONT), "t": (k["tip"], TOP),
        "e": ((36, 30, 34), FRONT), "n": ((36, 30, 34), FACE),
    }
    _stamp(c, fx - 6, g - 9, [
        "..........t..t..",
        "..........ooouo.",
        ".uuuuuuuuuooeoo.",
        "uooooooooooowwwn",
        "oooooooooowww...",
        ".ooddwwwooo.....",
    ], colors)
    if night:
        c.lights.append((fx - 16, g - 12, (255, 190, 120), 26))
        c.lights.append((fx + 2, g - 19, (90, 150, 220), 20))
    return c


def _cat_colors(kind):
    k = CATS[kind]
    return {"u": (k["body"], TOP), "o": (k["body"], FRONT), "d": (k["dark"], FRONT), "a": (k["a"], TOP),
            "b": (k["b"], TOP), "e": ((40, 34, 38), FRONT), "p": (BLUSH, FRONT)}


def _line_tail(c, pts, col):
    for x, y in pts:
        c.px(round(x), round(y), col)


def cat_walk(step: int, kind: str = "calico") -> Canvas:
    """Trotting along, tail up."""
    c = _canvas(CAT_SIZE)
    fx, g = CAT_FOOT
    k = CATS[kind]
    lag = math.sin(2 * math.pi * step / CAT_CYCLE)
    _line_tail(c, [(fx - 5 - (0.9 if i > 1 else 0) + 0.8 * lag * (i / 5) ** 2, g - 5 - i) for i in range(6)], k["b"])
    _legs(c, [(fx - 3, 0.0, True), (fx + 2, 0.5, True), (fx - 2, 0.5, False), (fx + 1, 0.0, False)],
          g - 3, g, CAT_CYCLE, step, 2, k["body"], k["dark"], k["body"], 1)
    _stamp(c, fx - 5, g - 8, [
        ".......b.a.",
        ".......baau",
        ".uaauubuueo",
        "ooaaobboooo",
        "ooooooooo..",
    ], _cat_colors(kind))
    return c


def cat_crouch(kind="calico") -> Canvas:
    """Haunches down, looking up at the rail."""
    c = _canvas(CAT_SIZE)
    fx, g = CAT_FOOT
    k = CATS[kind]
    _line_tail(c, [(fx - 5 - i, g - 1 - (i > 3)) for i in range(5)], k["b"])
    _stamp(c, fx - 5, g - 8, [
        ".......b.a.",
        ".......baae",
        ".......uuuo",
        "..aauubboo.",
        ".oaaobbo...",
        "ooooooooo..",
        "oodoooodo..",
        "ooo...oo...",
    ], _cat_colors(kind))
    return c


def cat_leap(kind="calico") -> Canvas:
    """Stretched out on the way up."""
    c = _canvas(CAT_SIZE)
    fx, g = CAT_FOOT
    k = CATS[kind]
    _line_tail(c, [(fx - 5 - i * 0.6, g - 1 + i) for i in range(5)], k["b"])
    _stamp(c, fx - 6, g - 10, [
        "........b.a..",
        "........baa.o",
        "........uueoo",
        "......bbuuoo.",
        ".....bbooo...",
        "...aaooo.....",
        "..aaooo......",
        ".oooo........",
        ".oo..........",
        "oo...........",
    ], _cat_colors(kind))
    return c


def cat_drop(kind="calico") -> Canvas:
    """On the way down, front paws first."""
    c = _canvas(CAT_SIZE)
    fx, g = CAT_FOOT
    _line_tail(c, [(fx - 6 - i * 0.5, g - 10 - i) for i in range(4)], CATS[kind]["b"])
    _stamp(c, fx - 6, g - 9, [
        "oo...........",
        ".ooo.........",
        "..aaoo.......",
        "...aaobb.a.b.",
        "....oobbbaau.",
        ".....ooouueoo",
        "......oo.uuo.",
        ".......oo....",
        "........oo...",
    ], _cat_colors(kind))
    return c


def cat_sit(kind="calico", tail: float = 0.0, look: int = 0, ear: bool = False) -> Canvas:
    """On the rail with its back to us, looking out over the city. The bottom row of the
    body stands on the rail; the tail hangs down in front of it. look -1/0/1 turns the head."""
    c = _canvas(CAT_SIZE)
    fx, g = CAT_FOOT
    k = CATS[kind]
    colors = _cat_colors(kind)
    _stamp(c, fx - 3, g - 5, [
        ".ooooo.",
        ".oaaoo.",
        "ooaaooo",
        "ooooobb",
        "ooooobb",
    ], colors)
    _stamp(c, fx - 2 + look, g - 9, [
        ("." if ear else "a") + "...b",
        "aauub",
        "auuuu",
        ".uuu.",
    ], colors)
    pts = [(fx + 1 + (tail * 1.8) * (i / 6) ** 1.6, g - 1 + i) for i in range(7)]
    _line_tail(c, pts, k["b"])
    if tail:  # the tip curls after the swing
        x, y = pts[-1]
        c.px(round(x) + (1 if tail > 0 else -1), round(y), k["b"])
    return c


SKIN_SOFT = 0.6  # how much of the sunny side's light a face turned from the sun still gets


def _skin(c: Canvas) -> np.ndarray:
    alb = np.round(c.alb * 255)
    return np.any([np.all(np.abs(alb - tone) < 1.5, axis=2) for tone in (SKIN, SKIN_DARK, BLUSH)], axis=0)


def lit(c: Canvas, L, rim: float = 0.5):
    """Shade a figure for the moment L: (h, w, 4) in 0..1. The outline is softer than on the
    houses and skips one-pixel parts (tails, legs), which are nothing but edge. A face is
    only a few pixels, so in full shade it turned plain grey: skin is shaded softly and
    keeps its warmth, and the dark outline leaves it out."""
    from .render import apply_rim, mix, rim_edges, shade  # render imports the scene, not this
    own = c.tag != SKY
    col, _, _, _ = shade(c, L)
    skin = _skin(c) & own
    if skin.any():
        nrm = c.nrm.copy()
        c.nrm[skin, 0] = np.abs(nrm[skin, 0]) * (1 if L.sun_dir[0] > 0 else -1)
        sunny = shade(c, L)[0]
        c.nrm[:] = nrm
        col[skin] = mix(col[skin], sunny[skin], SKIN_SOFT)
    left = np.zeros_like(own)
    right = np.zeros_like(own)
    left[:, 1:], right[:, :-1] = own[:, :-1], own[:, 1:]
    sun_edge, dark_edge = rim_edges(c.depth, c.tag, own & (left | right), L)
    col = mix(col, apply_rim(col, sun_edge, dark_edge & ~skin, L), rim)
    return np.dstack([np.clip(col, 0, 1) * own[..., None], own.astype(np.float32)])


def _mirrored(c: Canvas) -> Canvas:
    """The figure facing left. Flipped before shading, so the light keeps its side."""
    m = Canvas(c.w, c.h)
    for name in ("alb", "nrm", "depth", "occ", "tag", "ekind", "erand", "ecol", "sun", "puddle"):
        setattr(m, name, getattr(c, name)[:, ::-1].copy())
    m.nrm[..., 0] *= -1
    m.lights = [(c.w - 1 - x, *rest) for x, *rest in c.lights]
    return m


# the sheet the live layer reads: CELL-sized cells, every figure's foot at ANCHOR.
# rows: girl right, left, girl with lantern right, left (16 steps each), fox right, left
# (12), then per cat (calico, black): moving right, left (8 steps, crouch, leap, drop),
# sitting with ears up, sitting with an ear flicked (5 tail positions x 3 head turns)
CELL, ANCHOR, COLS, ROWS = (44, 42), (22, 33), 16, 14


def sheet(L, look: str = "ginger") -> np.ndarray:
    out = np.zeros((ROWS * CELL[1], COLS * CELL[0], 4), np.float32)

    def place(c, foot, col, row, rim, flip=False):
        if flip:
            c, foot = _mirrored(c), (c.w - 1 - foot[0], foot[1])
        x, y = col * CELL[0] + ANCHOR[0] - foot[0], row * CELL[1] + ANCHOR[1] - foot[1]
        out[y:y + c.h, x:x + c.w] = lit(c, L, rim)

    for flip in (False, True):
        for k in range(GIRL_CYCLE):
            place(girl(k, look), GIRL_FOOT, k, 0 + flip, 0.5, flip)
            place(girl(k, look, True), GIRL_FOOT, k, 2 + flip, 0.5, flip)
        for k in range(FOX_CYCLE):
            place(fox(k, look, True), FOX_FOOT, k, 4 + flip, 0.3, flip)
        for i, kind in enumerate(("calico", "black")):
            poses = [cat_walk(k, kind) for k in range(CAT_CYCLE)] + [cat_crouch(kind), cat_leap(kind), cat_drop(kind)]
            for k, c in enumerate(poses):
                place(c, CAT_FOOT, k, 6 + 4 * i + flip, 0.3, flip)
    for i, kind in enumerate(("calico", "black")):
        for ear in (False, True):
            for head in range(3):
                for tail in range(5):
                    place(cat_sit(kind, tail / 2 - 1, head - 1, ear), CAT_FOOT, head * 5 + tail, 8 + 4 * i + ear, 0.3)
    return out


def cat_spots(img, rail_clear, rail: int, screen: int, kind: str, per_screen: int = 3) -> list[int]:
    """Where on the railing the cat shows best: free rail (no pole or vending machine in
    front) with the calmest background that differs most from its fur, so a lit window at
    night and a plain wall by day. A few per screen, apart from each other; only the good
    ones, so a screen may have none."""
    w = img.shape[1]
    lum = img @ np.array([0.3, 0.59, 0.11], np.float32)
    # the moment's own light on the fur is in img too, so compare with a fur this bright here
    fur = float(np.quantile(lum[rail - 40:rail], 0.9)) if kind == "calico" else 0.0
    spots = []
    for x0 in range(0, w, screen):
        scored = []
        for x in range(x0 + 24, x0 + screen - 24):
            if rail_clear[x - 7:x + 8].all():
                patch = lum[rail - 10:rail, x - 5:x + 6]
                scored.append((abs(float(patch.mean()) - fur) - 0.8 * float(patch.std()), x))
        chosen = []
        for score, x in sorted(scored, reverse=True):
            if all(abs(x - o) > 30 for _, o in chosen):
                chosen.append((score, x))
            if len(chosen) == per_screen:
                break
        spots += chosen
    best = max((score for score, _ in spots), default=0.0)
    return [x for score, x in spots if score >= 0.6 * best]

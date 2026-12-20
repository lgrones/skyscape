"""Light the town for a given moment: sky, sun, moon, stars, clouds, weather, lamps."""

import math
import random
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from PIL import Image, ImageFilter

from . import astro
from .canvas import (
    BACK, FAR, FRONT, KONBINI, LAMP, LANTERN, MID, MOUNTAIN, SHOPFRONT, SHRINE, SIGN, SKY, STREET, VENDING, WINDOW,
)
from .town import CURB, ROAD, SIDEWALK, build
from .weather import Weather

HORIZON = 228  # true horizon row; the town hides everything below it
AZ_LEFT, AZ_RIGHT = 45, 315  # facing south: east on the left screen, west on the right

BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) + 0.5) / 16

# Keyframes by sun elevation (deg).
ELEV = [-90, -18, -12, -6, -3, 0, 3, 8, 20, 90]
ZENITH = [(6, 8, 22), (6, 8, 22), (12, 16, 42), (30, 40, 92), (50, 62, 128), (66, 92, 160), (84, 128, 200),
          (78, 140, 220), (62, 135, 230), (55, 125, 228)]
HORIZ = [(14, 18, 40), (14, 18, 40), (26, 30, 66), (96, 74, 128), (200, 110, 110), (250, 150, 95), (250, 190, 140),
         (200, 218, 236), (176, 212, 244), (170, 208, 244)]
GLOW = [(0, 0, 0), (0, 0, 0), (20, 8, 20), (120, 50, 60), (230, 110, 60), (255, 140, 60), (255, 180, 100),
        (255, 230, 180), (255, 245, 220), (255, 250, 235)]
AMBIENT = [(0.2, 0.22, 0.38), (0.2, 0.22, 0.38), (0.23, 0.24, 0.4), (0.36, 0.34, 0.52), (0.6, 0.45, 0.5),
           (0.85, 0.6, 0.5), (0.95, 0.8, 0.68), (1.0, 0.95, 0.9), (1.0, 1.0, 1.0), (1.0, 1.0, 1.0)]
CLOUD_LIT = [(40, 44, 70), (40, 44, 70), (56, 58, 96), (120, 100, 150), (230, 140, 130), (255, 170, 120),
             (255, 215, 175), (250, 248, 245), (252, 252, 255), (252, 252, 255)]
CLOUD_DARK = [(26, 30, 52), (26, 30, 52), (36, 40, 72), (80, 70, 115), (150, 90, 120), (190, 110, 120),
              (210, 170, 170), (205, 212, 228), (200, 210, 230), (200, 210, 230)]
SUN_COLOR = [(255, 110, 70)] * 5 + [(255, 130, 70), (255, 170, 90), (255, 220, 160), (255, 248, 225), (255, 252, 235)]

FOG = {SKY: 0, MOUNTAIN: 0.6, FAR: 0.42, BACK: 0.2, MID: 0.06, FRONT: 0, STREET: 0}
FOG_HEAVY = {SKY: 0, MOUNTAIN: 1.0, FAR: 0.9, BACK: 0.62, MID: 0.36, FRONT: 0.16, STREET: 0.1}

# Share of windows lit by local hour.
WINDOW_HOURS = [0, 1, 5, 6.5, 8, 16, 18, 22, 23, 24]
WINDOW_SHARE = [0.3, 0.14, 0.1, 0.35, 0.15, 0.15, 0.6, 0.74, 0.48, 0.3]


def key(table, elev):
    """Interpolate a keyframe table at a sun elevation; returns floats 0..1 (or raw for AMBIENT)."""
    arr = np.asarray(table, np.float32)
    out = np.array([np.interp(elev, ELEV, arr[:, i]) for i in range(3)], np.float32)
    return out if table is AMBIENT else out / 255


def mix(a, b, t):
    return a + (b - a) * t


def luminance(c):
    return c[..., 0] * 0.3 + c[..., 1] * 0.59 + c[..., 2] * 0.11


@dataclass
class Sky:
    """Everything the lighting needs about the sky at one moment."""

    sun: astro.Body
    moon: astro.Moon
    weather: Weather
    hour: float
    cloudiness: float  # 0..1, how grey the sky is
    darkness: float  # 0 broad day .. 1 night
    ambient: np.ndarray


def place(width, body: astro.Body):
    """Screen position of a body: azimuth to x across the panorama, elevation to y."""
    x = (body.azimuth - AZ_LEFT) / (AZ_RIGHT - AZ_LEFT) * width
    e = math.radians(max(-20.0, min(90.0, body.elevation)))
    s = math.copysign(abs(math.sin(e)) ** 0.6, e)
    y = HORIZON - (HORIZON - 14) * s
    return x, y


def disc(r):
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    return (xx * xx + yy * yy) <= r * r + r * 0.6, xx, yy


def stamp(img, cx, cy, mask, color, alpha=1.0):
    h, w = img.shape[:2]
    r = mask.shape[0] // 2
    x0, y0 = int(round(cx)) - r, int(round(cy)) - r
    for dy in range(mask.shape[0]):
        y = y0 + dy
        if not 0 <= y < h:
            continue
        for dx in range(mask.shape[1]):
            x = x0 + dx
            if 0 <= x < w and mask[dy, dx]:
                c = color[dy, dx] if np.ndim(color) == 3 else color
                img[y, x] = mix(img[y, x], np.asarray(c, np.float32), alpha)


def dither(img, levels, ox=0):
    h, w = img.shape[:2]
    t = np.tile(BAYER, (h // 4 + 1, w // 4 + 2))[:h, ox % 4 : ox % 4 + w]
    return np.floor(img * levels + t[..., None]) / levels


def sky_state(when: datetime, lat, lon, weather: Weather) -> Sky:
    sun = astro.sun(when, lat, lon)
    moon = astro.moon(when, lat, lon)
    cloudiness = float(np.clip((weather.cloud_cover - 35) / 65, 0, 1))
    if weather.fog:
        cloudiness = 1.0
    darkness = float(np.clip((6 - sun.elevation) / 12, 0, 1))
    darkness = min(1.0, darkness + 0.18 * cloudiness * (1 - darkness) + (0.12 if weather.storm else 0))
    ambient = key(AMBIENT, sun.elevation)
    if moon.elevation > 0 and sun.elevation < -6:
        ambient = ambient + np.array([0.05, 0.06, 0.09], np.float32) * moon.fraction * min(1, moon.elevation / 25)
    grey = luminance(ambient)
    ambient = mix(ambient, np.array([grey] * 3, np.float32) * 0.82, 0.55 * cloudiness)
    if weather.rain or weather.snow:
        ambient = ambient * (0.9 - 0.12 * weather.intensity)
    ambient = np.maximum(ambient, np.array([0.17, 0.18, 0.26], np.float32))
    return Sky(sun, moon, weather, when.hour + when.minute / 60, cloudiness, darkness, ambient.astype(np.float32))


def paint_sky(w, h, s: Sky, when: datetime, seed: int):
    el = s.sun.elevation
    zen, hor, glow = key(ZENITH, el), key(HORIZ, el), key(GLOW, el)
    yy = np.arange(h, dtype=np.float32)[:, None, None]
    t = np.clip(yy / HORIZON, 0, 1) ** 1.6
    img = np.broadcast_to(mix(zen, hor, t), (h, w, 3)).copy()

    sx, sy = place(w, s.sun)
    xx = np.arange(w, dtype=np.float32)[None, :, None]
    low = float(np.clip(1 - abs(el - 1) / 16, 0, 1))
    g = np.exp(-(((xx - sx) / (w * 0.2)) ** 2) - ((yy - sy) / 110) ** 2) * (0.25 + 0.6 * low)
    if el > -12:
        img = 1 - (1 - img) * (1 - glow * g * (1 - 0.7 * s.cloudiness))

    # overcast: grey it out
    grey = luminance(img)[..., None] * np.array([0.93, 0.95, 1.0], np.float32)
    img = mix(img, grey * (0.92 - 0.2 * s.weather.intensity), 0.8 * s.cloudiness)
    # town lights bounce off low clouds at night
    glow_city = np.array([0.2, 0.14, 0.13], np.float32) * s.cloudiness * s.darkness
    img = img + glow_city * (0.35 + 0.65 * t)

    _stars(img, s, when, seed)
    _sun(img, s)
    _moon(img, s)
    _clouds(img, s, when, seed)
    return np.clip(img, 0, 1)


def _stars(img, s: Sky, when, seed):
    vis = float(np.clip((-5 - s.sun.elevation) / 8, 0, 1)) * (1 - min(1, s.weather.cloud_cover / 85))
    if vis <= 0:
        return
    h, w = img.shape[:2]
    rng = random.Random(seed)
    # the field turns with the sky: one full panorama width per sidereal day and a half
    drift = (when.timestamp() / 86164 * w / 1.5) % w
    for _ in range(int(w * 0.45)):
        x = int((rng.uniform(0, w) - drift) % w)
        y = int(rng.uniform(0, HORIZON - 30) ** 1.0)
        b = rng.random() ** 2.2
        tint = np.array(rng.choice([(1, 1, 1), (0.85, 0.9, 1), (1, 0.92, 0.8)]), np.float32)
        fade = 1 - y / (HORIZON - 30) * 0.6
        img[y, x] = mix(img[y, x], tint, min(1, 0.35 + b) * vis * fade)
        if b > 0.75 and 1 <= x < w - 1 and y >= 1:
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                img[y + dy, x + dx] = mix(img[y + dy, x + dx], tint, 0.45 * vis * fade)


def _sun(img, s: Sky):
    if s.sun.elevation < -2:
        return
    w = img.shape[1]
    x, y = place(w, s.sun)
    color = key(SUN_COLOR, s.sun.elevation)
    alpha = 1 - float(np.clip((s.weather.cloud_cover - 70) / 30, 0, 1)) * 0.85
    halo, _, _ = disc(9)
    behind = img[min(max(int(y), 0), img.shape[0] - 1), min(max(int(x), 0), w - 1)]
    stamp(img, x, y, halo, mix(behind, color, 0.35), 0.6 * alpha)
    core, _, _ = disc(6)
    stamp(img, x, y, core, color, alpha)


def _moon(img, s: Sky):
    m = s.moon
    if m.elevation < -2 or m.fraction < 0.03:
        return
    h, w = img.shape[:2]
    x, y = place(w, m)
    r = 5
    mask, xx, yy = disc(r)
    u, v = xx / (r + 0.5), yy / (r + 0.5)
    edge = np.cos(2 * np.pi * m.phase) * np.sqrt(np.clip(1 - v * v, 0, 1))
    lit = (u > edge) if m.phase < 0.5 else (u < -edge)
    bright = np.array([0.93, 0.92, 0.86], np.float32)
    dark = img[min(max(int(y), 0), h - 1), min(max(int(x), 0), w - 1)] * 1.1 + np.array([0.04, 0.05, 0.08], np.float32)
    colors = np.where(lit[..., None], bright, dark)
    craters = [(-2, -1), (1, 2), (2, -2), (-1, 2)]
    for cx, cy in craters:
        colors[cy + r, cx + r] = colors[cy + r, cx + r] * 0.88
    day = float(np.clip((s.sun.elevation + 2) / 8, 0, 1))
    alpha = (1 - 0.55 * day) * (1 - float(np.clip((s.weather.cloud_cover - 70) / 30, 0, 1)) * 0.9)
    stamp(img, x, y, mask, colors, alpha)


def _clouds(img, s: Sky, when: datetime, seed):
    cover = s.weather.cloud_cover
    if cover < 3:
        return
    if s.weather.fog:
        cover = 0
    h, w = img.shape[:2]
    el = s.sun.elevation
    lit, dark = key(CLOUD_LIT, el), key(CLOUD_DARK, el)
    if s.moon.elevation > 0 and el < -6:
        lit = lit * (1 + 0.5 * s.moon.fraction)
    grey_lit = luminance(lit) * np.array([0.9, 0.91, 0.95], np.float32)
    lit = mix(lit, grey_lit * 0.85, s.cloudiness)
    dark = mix(dark, luminance(dark) * np.array([0.82, 0.84, 0.9], np.float32) * 0.8, s.cloudiness)
    if s.weather.rain or s.weather.snow:
        lit, dark = lit * (0.85 - 0.15 * s.weather.intensity), dark * (0.8 - 0.15 * s.weather.intensity)
    sun_x, _ = place(w, s.sun)

    day_rng = random.Random(f"{seed}-{when:%Y-%m-%d}")
    hours = when.hour + when.minute / 60
    clouds = []
    for _ in range(26):
        clouds.append((
            day_rng.uniform(0, w + 400),  # x at midnight
            day_rng.uniform(16, HORIZON - 70),  # base
            day_rng.uniform(0.6, 1.4),  # size
            day_rng.uniform(18, 46),  # px per hour
            day_rng.random(),  # shape seed
        ))
    n = int(round(cover / 100 * 22))
    paint = np.zeros((h, w), np.int8)  # 1 lit, 2 shadow
    for x0, base, size, speed, shape in clouds[:n]:
        size *= 0.7 + 0.6 * cover / 100
        size *= 0.55 + 0.45 * (1 - base / HORIZON) + 0.3
        cx = (x0 + speed * hours) % (w + 400) - 200
        r_main = 8 * size
        srng = random.Random(shape)
        # puffs as (dx, dy, radius): a wide flat base row and a few bumps on top
        span = srng.uniform(2.5, 4.5) * r_main
        puffs = []
        for i in range(srng.randint(4, 7)):
            off = (i / 3 - 1) * span * 0.5 + srng.uniform(-0.3, 0.3) * r_main
            puffs.append((off, -r_main * 0.35, r_main * srng.uniform(0.55, 0.8)))
        for _ in range(srng.randint(2, 4)):
            off = srng.uniform(-0.45, 0.45) * span
            rr = r_main * srng.uniform(0.6, 1.0) * (1 - abs(off) / span)
            puffs.append((off, -r_main * 0.55 - rr * 0.35, max(2.0, rr)))
        x_lo = int(cx + min(p[0] - p[2] * 1.3 for p in puffs)) - 1
        x_hi = int(cx + max(p[0] + p[2] * 1.3 for p in puffs)) + 2
        y_lo = int(base + min(p[1] - p[2] for p in puffs)) - 1
        x_lo, x_hi, y_lo = max(x_lo, 0), min(x_hi, w), max(y_lo, 0)
        y_hi = min(int(base), h)
        if x_lo >= x_hi or y_lo >= y_hi:
            continue
        gy, gx = np.mgrid[y_lo:y_hi, x_lo:x_hi].astype(np.float32)
        inside = np.zeros(gx.shape, bool)
        glint = np.zeros(gx.shape, bool)
        side = 1 if sun_x > cx else -1
        for ox, oy, rr in puffs:
            dx, dy = (gx - (cx + ox)) / 1.3, gy - (base + oy)
            inside |= dx * dx + dy * dy <= rr * rr
            # sun-side upper rim catches the light
            glint |= (dx * dx + dy * dy <= rr * rr) & ((dx - side * rr * 0.25) ** 2 + (dy + rr * 0.35) ** 2 > rr * rr * 0.75) & (dy < 0) & (dx * side > -rr * 0.2)
        height_ = base - y_lo
        shade = gy >= base - max(2, height_ * 0.28)
        region = paint[y_lo:y_hi, x_lo:x_hi]
        region[inside & ~shade] = 1
        region[inside & shade] = 2
        region[inside & glint & ~shade] = 3
    img[paint == 1] = mix(lit, dark, 0.25)
    img[paint == 2] = dark
    img[paint == 3] = lit
    if cover >= 85:  # stratus streaks
        srng = random.Random(f"{seed}-{when:%Y-%m-%d-%H}")
        for _ in range(int(22 * (s.weather.cloud_cover - 80) / 20)):
            y = int(srng.uniform(6, HORIZON - 40))
            x0 = (srng.uniform(0, w) + hours * 20) % w
            length = int(srng.uniform(50, 160))
            thick = srng.randint(2, 4)
            col = dark if srng.random() < 0.6 else lit * 0.95
            for row in range(thick):  # lens shape: shorter rows at the edges
                inset = int(length * 0.2 * abs(row - (thick - 1) / 2))
                xs = np.arange(int(x0) + inset, int(x0) + length - inset) % w
                img[y + row, xs] = mix(img[y + row, xs], col, 0.4)


def light_state(kind, rand, s: Sky):
    """Per-pixel emissive strength 0..1."""
    hour = s.hour
    dark = s.darkness
    share = float(np.interp(hour, WINDOW_HOURS, WINDOW_SHARE))
    night_on = float(np.clip((dark - 0.35) / 0.3, 0, 1))
    open_ = 1.0 if 10 <= hour < 22 else 0.0
    evening = 1.0 if (hour >= 17 or hour < 1) else 0.0
    out = np.zeros(kind.shape, np.float32)
    out[(kind == WINDOW) & (rand < share)] = night_on
    out[kind == LAMP] = night_on
    out[kind == VENDING] = 0.3 + 0.7 * dark
    out[kind == LANTERN] = night_on * evening
    out[kind == SHRINE] = night_on
    out[kind == SHOPFRONT] = (0.2 + 0.8 * dark) * open_
    out[kind == KONBINI] = 0.35 + 0.65 * dark
    out[kind == SIGN] = night_on * (1.0 if (hour >= 17 or hour < 2) else 0.0)
    return out


def render(when: datetime, lat, lon, weather: Weather, width=1536, height=288, seed=7) -> np.ndarray:
    s = sky_state(when, lat, lon, weather)
    town = build(width, height, when.month, seed)
    img = paint_sky(width, height, s, when, seed)
    haze = img[HORIZON - 30].copy()  # sky colour near the horizon, per column

    layer = town.layer
    alb = town.alb.copy()

    # snow on everything that faces up
    snow = weather.snow_depth > 0.005 or weather.snow
    if snow:
        exposed = (layer >= FAR) & (np.roll(layer, 1, axis=0) < layer)
        exposed[0] = False
        thick = exposed | (np.roll(exposed, 1, axis=0) & (layer >= BACK) & (weather.snow_depth > 0.05))
        alb[thick & (town.ekind == 0)] = (0.9, 0.92, 0.96)
        street = (layer == STREET)
        rows = np.arange(height)[:, None]
        side = street & (rows < CURB)
        alb[side] = mix(alb[side], np.array([0.9, 0.92, 0.96], np.float32), 0.85)
        road = street & (rows >= ROAD)
        tracks = ((rows - ROAD) % 6 < 2) & road
        alb[road & ~tracks] = mix(alb[road & ~tracks], np.array([0.82, 0.84, 0.88], np.float32), 0.6)

    wet = weather.rain and not snow
    if wet:
        road = (layer == STREET)
        alb[road] *= 0.72

    lit = alb * s.ambient

    # sun-facing edges and sky-lit tops
    sx, _ = place(width, s.sun)
    cols = np.arange(width)[None, :]
    toward = np.where(sx > cols, -1, 1)  # roll direction that brings the sun-side neighbour here
    neigh = np.where(toward == -1, np.roll(layer, -1, axis=1), np.roll(layer, 1, axis=1))
    rim = (layer >= BACK) & (neigh < layer)
    sun_rim = float(np.clip(1 - abs(s.sun.elevation - 6) / 16, 0, 1)) * (1 - s.cloudiness)
    if sun_rim > 0:
        lit[rim] += key(SUN_COLOR, s.sun.elevation) * 0.35 * sun_rim
    top = (layer >= BACK) & (np.roll(layer, 1, axis=0) < layer)
    lit[top] += key(ZENITH, s.sun.elevation) * 0.18

    # lights
    on = light_state(town.ekind, town.erand, s)
    emit = town.ecol * on[..., None]
    lit = np.maximum(lit, mix(lit, emit, np.clip(on * 1.4, 0, 1)[..., None]))

    # fog per layer, towards the horizon sky
    fog_table = FOG_HEAVY if weather.fog else FOG
    fog = np.zeros(layer.shape, np.float32)
    for lyr, f in fog_table.items():
        fog[layer == lyr] = f
    if weather.rain or weather.snow:
        fog = np.clip(fog * (1.3 + 0.4 * weather.intensity), 0, 1)
    lit = mix(lit, np.broadcast_to(haze, lit.shape), fog[..., None])

    out = np.where((layer == SKY)[..., None], img, lit)
    if weather.fog:
        out = mix(out, np.broadcast_to(haze, out.shape), 0.25)

    # bloom around lights, banded so it stays pixel art
    if s.darkness > 0.05:
        e8 = Image.fromarray((np.clip(emit * (layer != SKY)[..., None], 0, 1) * 255).astype(np.uint8))
        near = np.asarray(e8.filter(ImageFilter.GaussianBlur(3)), np.float32) / 255
        far = np.asarray(e8.filter(ImageFilter.GaussianBlur(10)), np.float32) / 255
        bloom = (near * 0.8 + far * 0.9) * s.darkness
        bloom = dither(np.clip(bloom - 0.035, 0, 1), 12)
        out = 1 - (1 - out) * (1 - bloom)

    if wet:
        mirror = 2 * ROAD - np.arange(ROAD, height)
        mirror = np.clip(mirror, 0, height - 1)
        refl = out[mirror]
        refl_strength = np.linspace(0.45, 0.15, height - ROAD, dtype=np.float32)[:, None, None]
        out[ROAD:] = 1 - (1 - out[ROAD:]) * (1 - refl * refl_strength * (0.5 + 0.5 * s.darkness))

    _precip(out, s, when, seed)
    return np.clip(out, 0, 1)


def _precip(out, s: Sky, when, seed):
    w = s.weather
    if not (w.rain or w.snow):
        return
    h, width = out.shape[:2]
    rng = random.Random(f"{seed}-{when:%Y%m%d%H%M}")
    light = float(luminance(s.ambient)) * 0.8 + 0.2
    slant = 0.35 if (w.wind_direction % 360) > 180 else -0.35
    if w.rain:
        color = np.array([0.72, 0.76, 0.86], np.float32) * light
        for _ in range(int(width * h / 140 * w.intensity)):
            x, y = rng.uniform(0, width), rng.uniform(0, h)
            for i in range(4):
                xx, yy = int(x + slant * i), int(y + i)
                if 0 <= xx < width and 0 <= yy < h:
                    out[yy, xx] = mix(out[yy, xx], color, 0.4)
    if w.snow:
        color = np.array([0.95, 0.96, 1.0], np.float32) * max(light, 0.55)
        for _ in range(int(width * h / 260 * w.intensity)):
            x, y = int(rng.uniform(0, width)), int(rng.uniform(0, h))
            out[y, x] = mix(out[y, x], color, 0.9)
            if rng.random() < 0.15 and x + 1 < width and y + 1 < h:
                out[y : y + 2, x : x + 2] = mix(out[y : y + 2, x : x + 2], color, 0.9)
    if w.storm and rng.random() < 0.5:
        x = rng.uniform(width * 0.1, width * 0.9)
        y = 0.0
        bolt = np.array([0.95, 0.95, 1.0], np.float32)
        while y < HORIZON - 20:
            nx, ny = x + rng.uniform(-6, 6), y + rng.uniform(4, 9)
            for i in range(10):
                t = i / 10
                xx, yy = int(mix(x, nx, t)), int(mix(y, ny, t))
                if 0 <= xx < width and 0 <= yy < h:
                    out[yy, xx] = bolt
            x, y = nx, ny


def to_image(arr: np.ndarray, scale: int) -> Image.Image:
    img = Image.fromarray((np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8))
    return img.resize((img.width * scale, img.height * scale), Image.Resampling.NEAREST)

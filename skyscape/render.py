"""Light a scene for one moment of real sky.

The look follows hand-made pixel art: light comes in steps (shadow, checker,
lit) rather than smooth ramps, shadows take the sky's blue instead of just
going dark, sun-facing edges get a rim, and distance fades into the horizon
colour.
"""

import math
import random
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from PIL import Image, ImageFilter

from . import astro
from .canvas import BEACON, CLOUD, FOLIAGE, GLASS, GROUND, LAMP, PEAK, SIGN, SKY, TWIG, VENDING, WATER, WINDOW, WIRE, Canvas
from . import city, figures, foreground, frontrow, poles
from .scene import Lookout, fireworks, meteor_shower
from .weather import Weather

# 2x2 thresholds: below .3 stays, .3-.7 is a checkerboard, above .7 steps up
CHECK = np.array([[0.3, 0.7], [0.7, 0.3]], np.float32)

ELEV = [-90, -18, -12, -6, -3, 0, 3, 8, 20, 90]
ZENITH = [(10, 14, 34), (10, 14, 34), (16, 24, 58), (36, 52, 112), (54, 70, 140), (62, 92, 168), (64, 112, 196),
          (48, 116, 206), (36, 110, 200), (30, 104, 196)]
HORIZ = [(20, 28, 58), (20, 28, 58), (34, 44, 88), (110, 90, 140), (214, 120, 112), (246, 152, 98), (248, 190, 140),
         (206, 220, 232), (196, 220, 240), (190, 216, 240)]
GLOW = [(0, 0, 0), (0, 0, 0), (24, 10, 24), (130, 56, 64), (236, 116, 64), (255, 146, 66), (255, 184, 110),
        (255, 230, 186), (255, 246, 226), (255, 250, 236)]
SUN = [(255, 110, 70)] * 5 + [(255, 132, 72), (255, 164, 92), (255, 200, 138), (255, 238, 212), (255, 250, 236)]
SUMMER_ZENITH = (22, 88, 214)
SUMMER_HORIZ = (240, 234, 214)  # hot, hazy, almost white
SUMMER_SUN = (255, 234, 190)
AMB = [0.17, 0.17, 0.24, 0.52, 0.74, 0.74, 0.66, 0.56, 0.48, 0.48]  # sky light strength
# the same under full overcast: by day it stands in for the hidden sun, but with no glow left
# in the sky it falls steadily through dusk, where a clear sky stays bright well past sunset
AMB_OVERCAST = [0.23, 0.23, 0.25, 0.3, 0.4, 0.52, 0.6, 0.66, 0.65, 0.65]
OVERCAST_DIM = [1, 1, 1, 0.6, 0.6, 0.72, 0.85, 1, 1, 1]  # and how bright the sky itself is, against a clear one
CLOUD_LIT = [(46, 52, 84), (46, 52, 84), (62, 66, 108), (150, 120, 168), (250, 160, 136), (255, 178, 124),
             (255, 206, 160), (255, 232, 204), (255, 255, 255), (255, 255, 255)]
CLOUD_DARK = [(24, 30, 56), (24, 30, 56), (34, 42, 80), (76, 74, 128), (130, 96, 142), (150, 110, 150),
              (150, 150, 196), (150, 178, 222), (156, 190, 232), (160, 194, 234)]

WINDOW_HOURS = [0, 1, 5, 6.5, 8, 16, 18, 22, 23, 24]
WINDOW_SHARE = [0.3, 0.14, 0.1, 0.35, 0.12, 0.2, 0.72, 0.8, 0.5, 0.3]


def key(table, elev):
    arr = np.asarray(table, np.float32)
    if arr.ndim == 1:
        return float(np.interp(elev, ELEV, arr))
    return np.array([np.interp(elev, ELEV, arr[:, i]) for i in range(3)], np.float32) / 255


def mix(a, b, t):
    return a + (b - a) * t


def lum(c):
    return c[..., 0] * 0.3 + c[..., 1] * 0.59 + c[..., 2] * 0.11


def checker(shape, x0=0):
    h, w = shape
    return np.tile(CHECK, (h // 2 + 1, w // 2 + 2))[:h, x0 % 2 : x0 % 2 + w]


def steps(v, n, shape=None, strip=1 / 3):
    """Quantise 0..1 into n flat steps. Only a thin strip where two steps meet is
    checkered (`strip`, as a share of a step), so gradients read as bands, not grain."""
    shape = shape or v.shape[:2]
    t = checker(shape)
    if v.ndim == 3:
        t = t[..., None]
    q = np.clip(v, 0, 1) * n
    base = np.floor(q)
    frac = np.clip((q - base - 0.5) / strip + 0.5, 0, 1)
    return np.clip(base + (frac > t), 0, n) / n


@dataclass
class Sky:
    sun: astro.Body
    moon: astro.Moon
    weather: Weather
    hour: float
    cloudiness: float
    darkness: float
    summer: float = 0.0  # how far into summer the daylight is: 0 at night or in mid-winter, 1 at a July noon

    def zenith(self):
        return mix(key(ZENITH, self.sun.elevation), np.array(SUMMER_ZENITH, np.float32) / 255, self.summer)

    def horiz(self):
        return mix(key(HORIZ, self.sun.elevation), np.array(SUMMER_HORIZ, np.float32) / 255, self.summer)

    def dim(self):
        """How much clouds darken the sky around sunset and sunrise."""
        return mix(1.0, key(OVERCAST_DIM, self.sun.elevation), self.cloudiness)

    def sun_col(self):
        return mix(key(SUN, self.sun.elevation), np.array(SUMMER_SUN, np.float32) / 255, self.summer)


def sky_state(when, lat, lon, weather) -> Sky:
    sun = astro.sun(when, lat, lon)
    moon = astro.moon(when, lat, lon)
    cloudiness = 1.0 if weather.fog else float(np.clip((weather.cloud_cover - 35) / 65, 0, 1))
    darkness = float(np.clip((6 - sun.elevation) / 12, 0, 1))
    darkness = min(1.0, darkness + 0.18 * cloudiness * (1 - darkness) + (0.12 if weather.storm else 0))
    # summer days: deep saturated blue overhead, warm haze at the horizon, a yellower sun;
    # only in full daylight, so dawn, dusk and night keep their colours all year
    doy = when.timetuple().tm_yday
    season = 0.5 + 0.5 * math.cos(2 * math.pi * (doy - 196) / 365)
    day = float(np.clip((sun.elevation - 4) / 14, 0, 1))
    return Sky(sun, moon, weather, when.hour + when.minute / 60, cloudiness, darkness, season * day)


class View:
    """Maps sky directions to canvas pixels; the canvas spans `fov` degrees of azimuth, centred on south."""

    def __init__(self, width, height, horizon, fov):
        self.w, self.h, self.horizon = width, height, horizon
        self.left = 180 - fov / 2
        self.fov = fov

    def place(self, body):
        x = (body.azimuth - self.left) / self.fov * self.w
        e = math.radians(max(-20.0, min(90.0, body.elevation)))
        y = self.horizon - (self.horizon - 6) * math.copysign(abs(math.sin(e)) ** 0.6, e)
        return x, y

    @staticmethod
    def light_dir(body):
        """Toward a light in view space, plus a fill toward the viewer so fronts aren't always in shadow."""
        e = math.radians(body.elevation)
        dx = math.sin(math.radians(body.azimuth - 180)) * math.cos(e)
        # the view faces south, so the midday sun stands behind the buildings; light them
        # partly from the front anyway, as a painter would, or every facade is in shadow
        v = np.array([dx, -math.sin(e) * 1.2, 0.3], np.float32)
        return v / np.linalg.norm(v)


# --- sky ----------------------------------------------------------------------


def paint_sky(view: View, s: Sky, when: datetime, seed, star_mask=None):
    w, h, hz = view.w, view.h, view.horizon
    el = s.sun.elevation
    zen, hor, glow = s.zenith(), s.horiz(), key(GLOW, el)
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    t = np.broadcast_to(np.clip(yy / hz, 0, 1) ** 1.5, (h, w))
    sx, sy = view.place(s.sun)
    low = float(np.clip(1 - abs(el - 1) / 16, 0, 1))
    g = np.exp(-(((xx - sx) / (w * 0.9)) ** 2) - ((yy - max(sy, hz * 0.7)) / (h * 0.22)) ** 2) * (0.15 + 0.75 * low)
    g = g * (1 - 0.7 * s.cloudiness) * (el > -12)
    # the sky is a wide flat area: a dither strip as wide as on a round object makes rows
    # of dots across it (codixel), so here only about one row where two bands meet
    t = steps(t, 12, strip=0.12)
    g = steps(g, 14, strip=0.12)
    img = mix(zen, hor, t[..., None])
    img = 1 - (1 - img) * (1 - glow * g[..., None])
    grey = lum(img)[..., None] * np.array([0.92, 0.95, 1.0], np.float32)
    img = mix(img, grey * (0.95 - 0.2 * s.weather.intensity), 0.8 * s.cloudiness) * s.dim()
    city = np.array([0.2, 0.14, 0.13], np.float32) * s.cloudiness * s.darkness
    img = img + city * (0.3 + 0.7 * t[..., None])
    stars(img, view, s, when, seed, star_mask)
    sun_disc(img, view, s)
    moon_disc(img, view, s)
    return np.clip(img, 0, 1)


def stars(img, view, s, when, seed, mask=None):
    vis = float(np.clip((-5 - s.sun.elevation) / 8, 0, 1)) * (1 - min(1, s.weather.cloud_cover / 85))
    if vis <= 0:
        return
    h, w = img.shape[:2]
    rng = random.Random(seed)
    drift = (when.timestamp() / 86164 * w * 4) % w
    white = np.array([0.95, 0.96, 1.0], np.float32)
    for _ in range(int(w * 0.25)):
        x = int((rng.uniform(0, w) - drift) % w)
        y = int(rng.uniform(0, view.horizon - 12))
        b = rng.random() ** 2.5
        fade = vis * (1 - y / view.horizon * 0.7)
        img[y, x] = mix(img[y, x], white, min(1, 0.3 + b) * fade)
        if mask is not None:
            mask[y, x] = True
        if b > 0.8 and 1 <= x < w - 1 and 1 <= y < h - 1:  # plus-shaped bright star
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                img[y + dy, x + dx] = mix(img[y + dy, x + dx], white, 0.55 * fade)


def _stamp(img, cx, cy, mask, colors, alpha):
    h, w = img.shape[:2]
    r = mask.shape[0] // 2
    for dy in range(mask.shape[0]):
        for dx in range(mask.shape[1]):
            x, y = int(round(cx)) - r + dx, int(round(cy)) - r + dy
            if mask[dy, dx] and 0 <= x < w and 0 <= y < h:
                c = colors[dy, dx] if np.ndim(colors) == 3 else colors
                img[y, x] = mix(img[y, x], c, alpha)


def _disc(r):
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    return (xx * xx + yy * yy) <= r * r + r * 0.8, xx, yy


def _at(img, x, y):
    return img[int(np.clip(y, 0, img.shape[0] - 1)), int(np.clip(x, 0, img.shape[1] - 1))]


def morning_mist(out, c, s, scene):
    """A humid, still morning with the air near its dew point: soft bands of mist lie
    between the rows of the city, dithered at their edges, thinning as the sun climbs."""
    w = s.weather
    spread = w.temperature - w.dew_point
    if not (w.humidity >= 90 and spread <= 2.5 and 4 <= s.hour < 11 and w.wind_speed < 14 and not w.rain):
        return
    el = s.sun.elevation
    m = float(np.clip((w.humidity - 88) / 9, 0, 1)) * float(np.clip(1 - (el + 2) / 18, 0, 1))
    if m <= 0.02:
        return
    mist = np.clip(L_mist_colour(out, scene), 0, 1)
    h, wd = out.shape[:2]
    chk = (np.add.outer(np.arange(h), np.arange(wd)) % 2).astype(bool)
    for r in range(1, scene.rows - 2):
        y0 = int(scene.row_base(r)) - 2
        th = 2 + r  # thicker the nearer
        for k in range(-1, th + 1):
            y = y0 - k
            if not 0 <= y < h:
                continue
            edge = k in (-1, th)
            a = m * (0.55 if not edge else 0.3)
            row = (c.depth[y] > 0.35) & (c.tag[y] != SKY)
            if edge:
                row &= chk[y]
            out[y, row] = mix(out[y, row], mist, a)


def L_mist_colour(out, scene):
    """Mist takes the light of the sky just above the horizon, a little paler."""
    sky_row = out[max(0, scene.horizon - 8)].mean(0)
    return mix(sky_row, np.array([0.92, 0.93, 0.95], np.float32), 0.35)


def sky_directions(view, h, w):
    """Azimuth and elevation (degrees) of every pixel: the inverse of View.place."""
    xs = np.arange(w, dtype=np.float32)[None, :] + 0.5
    ys = np.arange(h, dtype=np.float32)[:, None] + 0.5
    az = np.broadcast_to(view.left + xs / view.w * view.fov, (h, w))
    u = (view.horizon - ys) / (view.horizon - 6)
    el = np.degrees(np.arcsin(np.clip(np.sign(u) * np.abs(u) ** (1 / 0.6), -1, 1)))
    return az, np.broadcast_to(el, (h, w))


def angle_to(az, el, az0, el0):
    """Angular distance in degrees from each direction to (az0, el0)."""
    a, e, a0, e0 = np.radians(az), np.radians(el), math.radians(az0), math.radians(el0)
    c = np.sin(e) * math.sin(e0) + np.cos(e) * math.cos(e0) * np.cos(a - a0)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


RAINBOW = [(236, 70, 60), (246, 150, 60), (246, 224, 90), (110, 200, 100), (80, 170, 220), (90, 100, 210), (140, 80, 190)]


def rainbow(img, view, s):
    """Rain falling while the sun shines low: a rainbow 42 degrees around the point opposite
    the sun, red outside to violet inside, one pixel per colour, faint."""
    w = s.weather
    el = s.sun.elevation
    if not ((w.rain or w.precipitation > 0) and 1 < el < 40 and w.cloud_cover <= 85):
        return
    # drawn in screen space, not on the sphere: the panorama squeezes the sky vertically,
    # so the true 42 degree circle came out flat; the eye sees a rainbow round
    h, w = img.shape[:2]
    pxdeg = view.w / view.fov  # px per degree across
    x0 = ((s.sun.azimuth + 180 - view.left) % 360) / view.fov * view.w
    y0 = view.horizon + el * pxdeg * 0.8
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
    rx, ry = 42 * pxdeg, 42 * pxdeg * 0.8
    d = 42 * np.hypot((gx - x0) / rx, (gy - y0) / ry)
    strength = 0.3 * min(1.0, (40 - el) / 10) * (1 - 0.5 * s.cloudiness)
    for i, col in enumerate(RAINBOW):
        lo = 42.5 - (i + 1) * (2.0 / len(RAINBOW))
        band = (d >= lo) & (d < lo + 2.0 / len(RAINBOW))
        img[band] = mix(img[band], np.array(col, np.float32) / 255, strength)


def moon_halo(img, view, s):
    """Thin high cloud on a moonlit night: a faint 22 degree ring around the moon, its inner
    edge a touch red."""
    m = s.moon
    if not (s.darkness > 0.6 and m.elevation > 3 and m.fraction > 0.35 and 20 <= s.weather.cloud_cover <= 70):
        return
    az, e = sky_directions(view, *img.shape[:2])
    d = angle_to(az, e, m.azimuth, m.elevation)
    ring = (d > 21.2) & (d < 22.8)
    inner = (d > 21.2) & (d < 21.7)
    img[ring] = mix(img[ring], np.array([0.85, 0.88, 0.95], np.float32), 0.14 * m.fraction)
    img[inner] = mix(img[inner], np.array([0.95, 0.75, 0.7], np.float32), 0.08)


def diamond_fuji(out, view, s, scene):
    """The sun setting (or rising) right into Fuji's summit: a radiant star of light on it."""
    fx, fy = scene.fuji_summit
    if fx < 0 or s.sun.elevation < -1 or s.weather.cloud_cover > 60:
        return
    x, y = view.place(s.sun)
    if abs(x - fx) > 5 or abs(y - fy) > 4:
        return
    cx, cy = int(round(fx)), int(round(fy))
    core, ray = np.array([1.0, 0.98, 0.9], np.float32), np.array([1.0, 0.9, 0.65], np.float32)
    h, w = out.shape[:2]
    for k in range(-9, 10):  # long rays left-right and up-down, short diagonals
        for (dx, dy, n) in ((k, 0, 9), (0, k, 6), (k, k, 4), (k, -k, 4)):
            if abs(k) <= n and 0 <= cy + dy < h and 0 <= cx + dx < w:
                a = 1.0 - abs(k) / (n + 1)
                out[cy + dy, cx + dx] = mix(out[cy + dy, cx + dx], ray, a)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if abs(dx) + abs(dy) < 2:
                out[cy + dy, cx + dx] = core


def iss_path(when, lat, lon, view) -> list[float]:
    """The visible stretch of an ISS pass in the next 12 minutes, for the live layer:
    [start s, end s (after this render), then three points x, y on its path], or []."""
    try:
        from . import iss
        pts = iss.next_pass(when, lat, lon)
    except Exception:
        return []
    if not pts or len(pts) < 2:
        return []

    class _At:
        def __init__(self, e, a):
            self.elevation, self.azimuth = e, a
    xy = [view.place(_At(e, a)) for _, e, a in pts]
    mid = len(pts) // 2
    out = [pts[0][0], pts[-1][0]]
    for k in (0, mid, len(pts) - 1):
        out += [float(xy[k][0]), float(xy[k][1])]
    return out


PLANET_COLOURS = {"venus": (1.0, 0.98, 0.9), "jupiter": (1.0, 0.97, 0.9), "mars": (1.0, 0.62, 0.45),
                  "saturn": (0.98, 0.9, 0.7)}


def planets(img, view, s, when, lat, lon):
    """Venus, Mars, Jupiter and Saturn at their real places: steady points (planets don't
    twinkle), Venus the brightest with a small glow and out from dusk, the others once
    it's darker."""
    h = img.shape[0]
    for p in astro.planets(when, lat, lon):
        if p.elevation < 1:
            continue
        need = 0.3 if p.name == "venus" else 0.6
        a = float(np.clip((s.darkness - need) / 0.25, 0, 1)) * (1 - 0.9 * s.cloudiness)
        if a <= 0:
            continue
        x, y = view.place(p)
        x, y = int(x), int(y)
        if not (1 <= x < view.w - 1 and 1 <= y < view.horizon - 2):
            continue
        col = np.array(PLANET_COLOURS[p.name], np.float32)
        img[y, x] = mix(img[y, x], col, a)
        if p.magnitude < -2:  # Venus and Jupiter: a faint cross of glow
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                img[y + dy, x + dx] = mix(img[y + dy, x + dx], col, a * (0.45 if p.name == "venus" else 0.25))


def sun_disc(img, view, s):
    if s.sun.elevation < -2:
        return
    x, y = view.place(s.sun)
    color = s.sun_col()
    alpha = 1 - float(np.clip((s.weather.cloud_cover - 70) / 30, 0, 1)) * 0.85
    halo, _, _ = _disc(5)
    _stamp(img, x, y, halo, mix(_at(img, x, y), color, 0.3), 0.7 * alpha)
    core, _, _ = _disc(3)
    _stamp(img, x, y, core, color, alpha)


def moon_disc(img, view, s):
    m = s.moon
    if m.elevation < -2 or m.fraction < 0.03:
        return
    x, y = view.place(m)
    r = 3
    mask, xx, yy = _disc(r)
    u, v = xx / (r + 0.5), yy / (r + 0.5)
    edge = np.cos(2 * np.pi * m.phase) * np.sqrt(np.clip(1 - v * v, 0, 1))
    lit = (u > edge) if m.phase < 0.5 else (u < -edge)
    colors = np.where(lit[..., None], np.array([0.96, 0.94, 0.86], np.float32), _at(img, x, y) * 1.08 + 0.02)
    day = float(np.clip((s.sun.elevation + 2) / 8, 0, 1))
    alpha = (1 - 0.6 * day) * (1 - float(np.clip((s.weather.cloud_cover - 70) / 30, 0, 1)) * 0.9)
    _stamp(img, x, y, mask, colors, alpha)


CLOUD_MARGIN = 80  # clouds live on a strip wider than the view and wrap around it


def cloud_speed(weather: Weather) -> float:
    """Art pixels per hour the clouds drift; positive is to the right. The view faces
    south, so wind from the east (sin > 0) pushes clouds to the right."""
    side = math.sin(math.radians(weather.wind_direction))
    side = math.copysign(max(abs(side), 0.4), side or 1)
    return float(np.clip(weather.wind_speed, 3, 40)) * 90 * side


def draw_clouds(c: Canvas, view: View, s: Sky, when: datetime, seed):
    """Draw onto a strip `view.w + 2 * CLOUD_MARGIN` wide; strip x = view x + CLOUD_MARGIN.
    Positions follow the clock, so a strip rendered later lines up with one shifted live.
    Mostly long flat streaks; in summer some heap up into cumulus."""
    cover = 0 if s.weather.fog else s.weather.cloud_cover
    if cover < 3:
        return
    span = c.w
    rng = np.random.default_rng([seed, when.year, when.timetuple().tm_yday])
    drift = cloud_speed(s.weather) * when.timestamp() / 3600
    c.z, c.t = 1.0, CLOUD
    rain_clouds(c, view, s, when, seed, drift)
    pool = int(4 + view.w / 40)
    count = int(round(cover / 100 * pool))
    heap_share = 0.45 if when.month in (5, 6, 7, 8, 9) else 0.15
    for i in range(pool):
        x0 = rng.uniform(0, span)
        hfrac = rng.uniform(0.06, 0.8)
        base = view.horizon * hfrac
        size = rng.uniform(0.7, 1.3) * (0.45 + 0.75 * (1 - hfrac))  # lower clouds are farther away
        heaped = rng.random() < heap_share
        length = rng.uniform(40, 130) * size * (0.6 if heaped else 1)
        if i >= count:
            continue
        cx = (x0 + drift) % span
        size *= 0.6 + 0.5 * cover / 100
        puffs = []
        for _ in range(int(6 + length / 2.2)):  # the streak: puffs on a flat base, thickest mid-way
            u = rng.uniform(-0.5, 0.5)
            r = rng.uniform(2.5, 6.0) * size * (1.25 - abs(u) * 1.4)
            puffs.append((cx + u * length, base - r * 0.75, r * 1.5, r, 0.3))
        if heaped:
            hx = cx + rng.uniform(-0.25, 0.25) * length
            for _ in range(6):
                r = rng.uniform(3, 7) * size * (1.6 if when.month in (6, 7, 8) else 1.1)
                puffs.append((hx + rng.uniform(-length / 5, length / 5), base - r * 0.9 - rng.uniform(0, 3) * size, r, r, 0.3))
        state = rng.bit_generator.state
        for shift in (-span, 0, span):  # drawn three times so a cloud crossing the seam wraps
            rng.bit_generator.state = state
            for px, py, rx, ry, ragged in puffs:
                c.blob(px + shift, py, rx, ry, (255, 255, 255), rng, ragged=ragged, flat_below=base)
    thunderheads(c, view, s, when, seed, drift)
    c.t = SKY


def rain_clouds(c: Canvas, view: View, s: Sky, when: datetime, seed, drift):
    """What the rain and snow fall from: broad dark banks behind the ordinary clouds, the
    heavier the fall the more of them, until they close over the upper sky. Their own random
    stream, and always all rolled, so clouds come and go one by one and none jumps."""
    w = s.weather
    wet = w.intensity * float(np.clip((w.cloud_cover - 50) / 40, 0, 1))  # a shower in sunshine has few
    if wet <= 0:
        return
    rng = np.random.default_rng([seed, when.year, when.timetuple().tm_yday, 78])
    pool = int(view.w / 12)
    for i in range(pool):
        x0, u = rng.uniform(0, c.w), rng.uniform(0, 1)
        base = view.horizon * (0.08 + 0.62 * u**1.5)  # most of them high up
        size = rng.uniform(0.8, 1.2) * (1.5 - 0.9 * u)
        length = rng.uniform(90, 190) * size
        tone = (170, 195, 220)[rng.integers(3)]
        blobs = np.random.default_rng(rng.integers(2**32))
        if i >= round(pool * wet):
            continue
        cx = (x0 + drift) % c.w
        puffs = []
        for _ in range(int(10 + length / 4)):
            v = blobs.uniform(-0.5, 0.5)
            r = blobs.uniform(4, 9) * size * (1.25 - abs(v) * 1.5)
            puffs.append((cx + v * length, base - r * 0.7, r * 1.7, r))
        state = blobs.bit_generator.state
        for shift in (-c.w, 0, c.w):
            blobs.bit_generator.state = state
            for px, py, rx, ry in puffs:
                c.blob(px + shift, py, rx, ry, (tone * 0.96, tone * 0.99, tone * 1.05), blobs, ragged=0.3, flat_below=base)


def thunderheads(c: Canvas, view: View, s: Sky, when: datetime, seed, drift):
    """Unstable air on a summer afternoon: one or two cumulonimbus far off on the horizon,
    a tall stack of puffs with a wide flat anvil on top. Their own random stream, so the
    other clouds stay where they are."""
    w = s.weather
    if w.cape < 800 or not (11 <= when.hour <= 20) or w.cloud_cover < 15 or w.cloud_cover > 92 or w.fog:
        return
    rng = np.random.default_rng([seed, when.year, when.timetuple().tm_yday, 77])
    span = c.w
    c.z, c.t = 1.0, CLOUD
    for _ in range(1 + int(w.cape > 1500)):
        cx = (rng.uniform(0, span) + drift * 0.3) % span
        base = view.horizon * 0.86
        top = view.horizon * rng.uniform(0.12, 0.22)
        width = rng.uniform(50, 76)
        lean = 1 if rng.random() < 0.5 else -1  # which way the anvil spreads
        puffs = []
        y = base
        while y > top + 6:  # the tower: lumpy and broad at the base, narrowing as it climbs
            u = (base - y) / (base - top)
            r = width * (0.36 - 0.14 * u) * rng.uniform(0.85, 1.15)
            for _ in range(4):
                puffs.append((cx + rng.uniform(-0.32, 0.32) * width * (1 - 0.45 * u), y - r * 0.5, r, r * 0.85))
            y -= r * 0.65
        for k in range(22):  # the anvil: flat, about three times the tower's width, overhanging downwind
            u = k / 21
            ax = cx + lean * (u - 0.3) * width * 2.9
            puffs.append((ax, top + 2 + rng.uniform(-1, 1.5), width * 0.27, width * 0.085))
        state = rng.bit_generator.state
        for shift in (-span, 0, span):
            rng.bit_generator.state = state
            for px, py, rx, ry in puffs:
                c.blob(px + shift, py, rx, ry, (255, 255, 255), rng, ragged=0.3, flat_below=base)


def shade_clouds(c: Canvas, s: Sky) -> np.ndarray:
    """RGBA strip: two tones, lit side toward the sun, blue undersides."""
    el, weather = s.sun.elevation, s.weather
    out = np.zeros((c.h, c.w, 4), np.float32)
    cloud_px = c.tag == CLOUD
    if not cloud_px.any():
        return out
    sun_dir = View.light_dir(s.sun)
    cl_dir = np.array([sun_dir[0], sun_dir[1], 0.6], np.float32)
    # one smooth normal field over each whole cloud (not one ball per puff): tops face up,
    # flat bases face down
    m = Image.fromarray((cloud_px * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2.2))
    m = np.asarray(m, np.float32) / 255
    gy, gx = np.gradient(m)
    nrm = np.dstack([-gx * 3, -gy * 3 - 0.08, np.full_like(m, 0.35)])
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    cl_lam = np.clip(np.einsum("hwc,c->hw", nrm, cl_dir / np.linalg.norm(cl_dir)), 0, 1)
    q = steps(cl_lam * (0.35 + 0.65 * (1 - s.cloudiness)) * 1.25, 2)
    dark_c, lit_c = key(CLOUD_DARK, el), key(CLOUD_LIT, el)
    grey = 0.75 * s.cloudiness
    dark_c = mix(dark_c, np.full(3, float(lum(dark_c)) * 0.9, np.float32), grey)
    lit_c = mix(lit_c, np.full(3, float(lum(lit_c)) * 0.85, np.float32), grey)
    if weather.rain or weather.snow:
        dark_c, lit_c = dark_c * (0.8 - 0.15 * weather.intensity), lit_c * (0.85 - 0.15 * weather.intensity)
    out[cloud_px, :3] = mix(dark_c, lit_c, q[cloud_px][..., None]) * s.dim() * c.alb[cloud_px]
    out[cloud_px, 3] = 1
    return out


def street_lamps(c: Canvas) -> np.ndarray:
    return (c.ekind == LAMP) & np.isclose(c.erand, poles.STREET)


PANEL_BLOOM = 0.55  # drinks machine, konbini and store sign are large bright panels: at full strength they drown their frames


CITY_BLOOM = 0.6  # the city's windows stand close: at full strength their halos merge into grey fog on the walls


def shaped_vending(c: Canvas) -> np.ndarray:
    return (c.ekind == VENDING) & np.isclose(c.erand, foreground.SHAPED)


def shop_lights(c: Canvas) -> np.ndarray:
    return (c.ekind == VENDING) & np.isclose(c.erand, city.OPEN)


def store_signs(c: Canvas) -> np.ndarray:
    return (c.ekind == SIGN) & np.isclose(c.erand, city.STORE_SIGN)


def light_state(c: Canvas, s: Sky):
    hour, dark = s.hour, s.darkness
    share = float(np.interp(hour, WINDOW_HOURS, WINDOW_SHARE))
    night_on = float(np.clip((dark - 0.25) / 0.25, 0, 1))
    k, r = c.ekind, c.erand
    out = np.zeros(k.shape, np.float32)
    out[(k == WINDOW) & (r < share)] = night_on
    out[(k == LAMP) & (r < 0.85)] = night_on
    out[street_lamps(c)] = float(night_on > 0.5)  # on or off, with the porch lamps
    out[k == VENDING] = 0.3 + 0.7 * dark
    out[shaped_vending(c) | shop_lights(c)] = night_on  # drawn ones: from dusk to dawn, by day as painted
    out[(k == SIGN) & (r < 0.8)] = night_on * (1.0 if (hour >= 16 or hour < 2) else 0.0)
    out[store_signs(c)] = night_on * (16 <= hour < 22)
    out[k == BEACON] = night_on
    return out


@dataclass
class Light:
    """Everything shade() needs that depends only on the moment, not the canvas."""
    s: Sky
    sky: np.ndarray
    haze_col: np.ndarray
    horizon: int
    sun_dir: np.ndarray
    sun_col: np.ndarray
    sun_vis: float
    sky_light: np.ndarray
    sky_warm: np.ndarray  # sky light from the glowing horizon on the sun's side
    sky_cool: np.ndarray  # and from the rest of the sky
    glow_dir: np.ndarray  # toward that glow, in view space


def light_for(s: Sky, sky: np.ndarray, horizon: int) -> Light:
    weather, el = s.weather, s.sun.elevation
    amb_strength = mix(key(AMB, el), key(AMB_OVERCAST, el), s.cloudiness)
    sky_light = mix(s.zenith(), s.horiz(), 0.35)
    sky_light = sky_light / max(1e-3, float(sky_light.max())) * amb_strength
    sky_light = mix(sky_light, np.full(3, float(lum(sky_light)), np.float32), 0.6 * s.cloudiness)
    # by day shade also gets light bounced off the warm ground and walls, not just the blue
    # sky; without it greens go black and every shadow cold blue (wintry). More in summer.
    day = float(np.clip((el - 4) / 14, 0, 1))
    bounce = day * (0.35 + 0.2 * s.summer)
    sky_light = mix(sky_light, np.full(3, float(sky_light.mean()), np.float32) * np.array([1.08, 1.0, 0.9], np.float32), bounce)
    if weather.rain or weather.snow:
        sky_light = sky_light * (0.9 - 0.12 * weather.intensity)
    sun_vis = float(np.clip((el + 1) / 6, 0, 1)) * (1 - 0.8 * s.cloudiness)
    # distance fades toward the sky a little above the horizon band: lavender at dusk, not
    # the orange of the band itself
    haze_col = sky[max(0, horizon - 45)].copy()
    # summer heat: the distance fades into the warm white haze right at the horizon
    haze_col = mix(haze_col, sky[max(0, horizon - 4)], 0.6 * s.summer)
    # the sky doesn't light everything alike: the horizon on the sun's side glows warm and
    # bright, the rest of the sky is cooler and dimmer. Faces toward the glow take the warm
    # light, faces away the cool one, so every ramp shifts in hue (codixel), above all at
    # dusk when the sky is the only light. Same average brightness as one sky colour.
    def tinted(col):
        return col / max(1e-3, float(lum(col))) * float(lum(sky_light))
    # by day the sun already splits warm from cool; this is for when the sky is the light
    split = 0.22 * (1 - 0.8 * s.cloudiness) * min(1.0, s.darkness * 1.6)
    sky_warm = mix(sky_light, tinted(s.horiz()), split) * (1 + 0.15 * split)
    sky_cool = mix(sky_light, tinted(s.zenith()), split) * (1 - 0.15 * split)
    a = math.radians(s.sun.azimuth - 180)
    # mostly sideways: fronts facing us stay neutral (the lavender of the painting), the
    # walls turned to the sun's side warm up, the ones turned away cool down
    glow_dir = np.array([math.sin(a), -0.25, -0.3 * math.cos(a)], np.float32)
    glow_dir /= np.linalg.norm(glow_dir)
    return Light(s, sky, haze_col, horizon, View.light_dir(s.sun), s.sun_col(), sun_vis, sky_light,
                 sky_warm, sky_cool, glow_dir)


def air_light(lit, c: Canvas, L: Light, lamps):
    """Aerial perspective: mix the horizon's sky into the city, each layer by its own share
    (Lookout.AIR_FAR to AIR_NEAR), a little more through rain or fog. A building takes one
    flat colour, from the sky above its middle, so its planes stay clean. `lamps` marks
    pixels giving light, 0..1: those carry through the air better than walls do."""
    if not c.air.any():
        return lit
    w = L.s.weather
    air = np.minimum(c.air * (1.4 if w.fog else 1 + 0.3 * w.intensity if w.rain else 1.0), 0.85)
    # the band just over the horizon, smoothed along it: no sun disc or dither in a wall
    band = np.median(L.sky[L.horizon - 12 : L.horizon - 2], axis=0)
    r = 24
    kernel = np.hanning(2 * r + 1)[:, None] / np.hanning(2 * r + 1).sum()
    pad = np.pad(band, ((r, r), (0, 0)), mode="edge")
    band = np.stack([np.convolve(pad[:, i], kernel[:, 0], mode="valid") for i in range(3)], -1).astype(np.float32)
    if L.sky.shape[1] != c.w:  # the train, somewhere along it
        band = np.broadcast_to(band.mean(0), (c.w, 3))
    carry = np.where((c.ekind == LAMP) & (c.depth == city.TOWER_DEPTH), 1, c.carry).astype(np.float32)
    return mix(lit, band[c.air_x], (air * (1 - carry * lamps))[..., None])


def snow_lies(weather: Weather) -> bool:
    return bool(weather.snow_depth > 0.005 or weather.snow)


def snow_on(c: Canvas, weather: Weather) -> np.ndarray:
    """Where snow lies: on everything that faces up."""
    solid = (c.tag != SKY) & (c.tag != CLOUD)
    return (c.nrm[..., 1] < -0.45) & solid & snow_lies(weather)


def snow_light(L: Light) -> np.ndarray:
    """How much brighter snow is than its light alone would make it, per colour: it throws back
    the little there is, so it stays the brightest ground at night and in a snowfall. In full
    sun next to nothing is added. At night it's also paler than the blue light on it, and under
    clouds it takes on their glow over the city."""
    s = L.s
    sky = float(lum(L.sky_light))
    level = sky + 0.45 * L.sun_vis * float(lum(L.sun_col))
    if s.moon.elevation > 0 and s.sun.elevation < -4:
        level += 0.13 * s.moon.fraction * (1 - 0.8 * s.cloudiness)
    gain = float(np.clip((0.85 / max(level, 1e-3)) ** 0.5, 1, 2.3))
    clouds = L.haze_col.mean(0)
    clouds = clouds / max(1e-3, float(lum(clouds))) * sky
    pale = mix(L.sky_light, np.full(3, sky, np.float32), 0.5)
    seen = mix(L.sky_light, mix(pale, clouds, 0.5 * s.cloudiness), s.darkness)
    return (gain * seen / np.maximum(L.sky_light, 1e-3)).astype(np.float32)


def puddles_out(weather: Weather) -> bool:
    """Puddles stand in rain and when snow melts; in the cold they lie under the snow."""
    return bool(weather.rain or (weather.snow_depth > 0.02 and weather.temperature > 0.5))


def shade(c: Canvas, L: Light):
    """Light every non-sky pixel of a canvas. Returns (lit, emit, on, alt): `alt` is
    what each light-emitting pixel looks like with its light toggled, for the live
    wallpaper to flicker and switch lights."""
    s, weather, el = L.s, L.s.weather, L.s.sun.elevation
    n = c.nrm
    solid = (c.tag != SKY) & (c.tag != CLOUD)

    lam = np.clip(np.einsum("hwc,c->hw", n, L.sun_dir), 0, 1) * L.sun_vis * c.sun
    # three tones of sun: none, a little (walls facing us), full (what faces up into it).
    # Flat planes take one tone each; only round things (foliage) dither at the band edge,
    # or a wall whose one normal lands in the strip comes out as a checkerboard.
    band = np.round(lam * 2)
    sunlit = np.where((c.tag == FOLIAGE) & (c.depth <= 0.6), steps(lam, 2) * 2, band)
    # summer sun is harsher: both lit tones brighter, the shade stays where it is
    su = s.summer
    sunlit = np.choose(np.clip(sunlit, 0, 2).astype(np.int8), [0.0, 0.45 + 0.15 * su, 0.8 + 0.2 * su]).astype(np.float32)
    # sky light comes from above: what faces up gets more of it (lit tree tops at dusk)
    hemi = 1 + 0.3 * np.round(np.clip(-n[..., 1], 0, 1) * 2) / 2  # three steps, not a smooth ramp
    # sunlit faces take the sun's warm colour, shade the sky's cool one: where the sun hits,
    # less of the blue sky light, or sunny roofs go pale blue and read as snow
    sky_part = c.occ * hemi * (1 - 0.5 * sunlit)
    toward = np.round(np.clip(0.5 + 0.5 * np.einsum("hwc,c->hw", n, L.glow_dir), 0, 1) * 2) / 2  # three steps
    skycol = mix(L.sky_cool, L.sky_warm, toward[..., None])
    shadecol = sky_part[..., None] * skycol + sunlit[..., None] * L.sun_col * 0.85
    if s.moon.elevation > 0 and el < -4:
        mlam = np.clip(np.einsum("hwc,c->hw", n, View.light_dir(s.moon)), 0, 1)
        # like the sun: flat planes one tone each, only foliage dithers at a band edge
        mband = np.where((c.tag == FOLIAGE) & (c.depth <= 0.6), steps(mlam, 2), np.round(mlam * 2) / 2)
        moon = mband * 0.16 * s.moon.fraction * (1 - 0.8 * s.cloudiness)
        shadecol = shadecol + moon[..., None] * np.array([0.62, 0.7, 0.95], np.float32)
    lit = c.alb * shadecol

    if snow_lies(weather):  # snow on anything facing up
        up = snow_on(c, weather)
        lit[up] = mix(lit[up], np.array([0.95, 0.96, 1.0], np.float32) * shadecol[up] * snow_light(L), 0.85)
    elif weather.temperature < 0 and s.hour < 11 and s.cloudiness < 0.5:  # hoarfrost on a clear morning
        up = (n[..., 1] < -0.45) & solid
        k = 0.45 * min(1.0, -weather.temperature / 4)
        lit[up] = mix(lit[up], np.array([0.86, 0.9, 0.97], np.float32) * shadecol[up], k)

    if L.sun_vis > 0 and el < 25:  # rim light where an edge faces the sun over something farther away
        side = 1 if L.sun_dir[0] > 0 else -1
        rim = (np.roll(c.depth, -side, axis=1) - c.depth > 0.08) & solid
        lit[rim] = mix(lit[rim], L.sun_col * 1.05, 0.55 * L.sun_vis * max(0.0, 1 - abs(el - 5) / 25))

    if L.sun_vis > 0 and -1 < el < 14:  # glassy towers catch the low sun
        glint = (c.tag == GLASS) & (c.erand < 0.5)
        lit[glint] = mix(lit[glint], L.sun_col, 0.8 * L.sun_vis)

    # water mirrors the sky above the horizon; puddles only exist in the wet
    hz = L.horizon
    mirror_rows = np.clip(2 * hz - np.arange(c.h) * 1.0 - hz * 0.15, 0, hz - 1).astype(int)
    reflect = L.sky[mirror_rows][:, : c.w]
    water = c.tag == WATER
    if puddles_out(weather):
        water = water | c.puddle
    if water.any():
        ripple = (np.arange(c.w)[None, :] + np.arange(c.h)[:, None] * 3) % 7 == 0
        refl = mix(reflect * 0.78, np.array([0.2, 0.28, 0.36], np.float32), 0.3)
        refl = np.where(ripple[..., None], refl * 1.12, refl)
        lit[water] = mix(lit[water], refl[water], 0.85)

    lamps_on = float(np.clip((s.darkness - 0.35) / 0.3, 0, 1))
    if lamps_on and c.lights:  # pools of lamp light on nearby surfaces
        yy, xx = np.mgrid[0 : c.h, 0 : c.w].astype(np.float32)
        near = (c.depth < 0.25) & solid
        for light in c.lights:
            lx, ly, col, radius = light[:4]
            d = np.hypot(xx - lx, (yy - ly) * 0.75) / radius
            f = steps(np.clip(1 - d, 0, 1) ** 1.6, 4) * lamps_on * near
            if len(light) > 4:  # a box the light skips: the lamp or machine that casts it
                x0, y0, x1, y1 = light[4]
                f = f * ~((xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1))
            lit = lit + c.alb * np.asarray(col, np.float32)[None, None] / 255 * f[..., None] * 0.9

    on = light_state(c, s)
    emit_full = np.clip(c.ecol * 1.15, 0, 1)
    emit = emit_full * on[..., None]
    lit_on = mix(lit, emit_full, np.clip(np.maximum(on, 0.85) * 1.3, 0, 1)[..., None])
    lit_off = lit * 0.9
    lit = np.where((on > 0.02)[..., None], mix(lit, emit, np.clip(on * 1.3, 0, 1)[..., None]), lit)
    alt = np.where((on > 0.5)[..., None], lit_off, lit_on)

    # haze toward the horizon colour, stronger in fog and rain
    haze_k = 0.7 + 0.15 * s.summer + (0.2 if weather.fog else 0) + (0.12 * weather.intensity if (weather.rain or weather.snow) else 0)
    # visibility: the default 30 km leaves this as it was; a hazy 6 km day swallows Fuji,
    # a crisp 70 km winter morning shows it sharp
    d = math.log10(max(500.0, weather.visibility) / 30000)
    haze_k *= float(np.clip(1 - 0.8 * d, 0.6, 1.8))
    expo = 0.7 if weather.fog else 2.4 * float(np.clip(1 + 0.5 * d, 0.6, 1.4))
    haze = np.clip((c.depth - 0.12) / 0.88, 0, 1) ** expo * haze_k
    # far silhouettes take one flat haze level each; the checker between levels is for
    # near surfaces only, where it reads as texture rather than noise
    haze = np.where((c.tag == FOLIAGE) & (c.depth <= 0.6), steps(haze, 5), np.round(haze * 5) / 5)
    haze = (haze * solid)[..., None]
    hc = L.haze_col if L.haze_col.shape[0] == c.w else L.haze_col.mean(0)  # sprites take the average
    lit = mix(lit, np.broadcast_to(hc, lit.shape), haze)
    alt = mix(alt, np.broadcast_to(hc, alt.shape), haze)
    lit = air_light(lit, c, L, np.clip(on, 0, 1))
    alt = air_light(alt, c, L, ((c.ekind > 0) & (on <= 0.5)).astype(np.float32))  # lights toggled

    # alpenglow: high snow keeps the sun's last light a while after sunset, pink-orange,
    # bright enough to cut through the haze
    glow = max(0.0, 1 - abs(el + 2) / 5) * (1 - 0.8 * s.cloudiness)
    if glow > 0:
        peak = c.tag == PEAK
        # brighter than the sky behind it, and the flank turned from the sun a step darker
        side = np.where(c.nrm[peak][:, 0] * L.sun_dir[0] >= 0, 1.0, 0.93)[:, None]
        lit[peak] = mix(lit[peak], c.alb[peak] * np.array([1.1, 0.8, 0.7], np.float32) * side, 0.95 * glow)
    return lit, emit, on, alt


# live-wallpaper effect kinds, stored in the red channel of fx.png with the depth level (live._pack_fx)
FX_WINDOW, FX_LAMP, FX_VENDING, FX_SIGN, FX_BEACON, FX_STAR, FX_WATER, FX_PUDDLE, FX_GROUND = range(1, 10)


@dataclass
class Layers:
    base: np.ndarray  # (h, w, 4) sky and scene; alpha 1 where the scene covers the sky
    clouds: np.ndarray  # (h, w + 2 * CLOUD_MARGIN, 4), wraps horizontally
    leaves: np.ndarray  # (h, w, 4) framing-tree foliage, swayed live
    fx: np.ndarray  # (h, w, 4) uint8: kind, random, light level, depth level
    alt: np.ndarray  # (h, w, 3) light-emitting pixels with their light toggled
    train: np.ndarray  # (th, tw, 4) the train sprite, run along the viaduct live
    params: dict
    figures: np.ndarray | None = None  # sprite sheet of the passers-by (figures.sheet)
    lamps: np.ndarray | None = None  # (h, w, 3) light of street lamps and drinks machine, screened over everything; None when off


RIM_NEAR = (0.03, 0.31)  # depths that get the rim: the front houses, trees and props
# the path and its grass, and the fence: too thin or flat for an outline; the drawn things have one
RIM_SKIP = (0.04, foreground.FENCE_DEPTH, foreground.HOUSE_DEPTH, foreground.PROP_DEPTH, poles.DEPTH)


def rim_edges(depth, tag, own, L):
    """Silhouette edges of near things (codixel's rim light + selout): pixels of `own`
    with a 4-neighbour farther away. Returns (lit, shade) masks: the edge facing the light,
    and the rest. By day the light is the sun; with the sun down it comes from above,
    from the side where the sun set."""
    h, w = depth.shape
    d = np.where(tag == SKY, 9.0, depth)
    ex = np.zeros((h, w), np.float32)
    ey = np.zeros((h, w), np.float32)
    edge = np.zeros((h, w), bool)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nb = np.full((h, w), 9.0, np.float32)
        nb[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)] = d[max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)]
        farther = own & (nb > d + 0.03)
        edge |= farther
        ex += dx * farther
        ey += dy * farther
    sd = L.sun_dir
    lx, ly = (sd[0], sd[1]) if L.s.sun.elevation > 0 else (math.copysign(0.5, sd[0]), -1.0)
    lit = edge & ((ex * lx + ey * ly) > 0)
    return lit, edge & ~lit


def apply_rim(col, lit, shade, L):
    """The lit edge one step lighter and warmer, the shaded edge darker and cooler; as
    strong as the light there is, so it fades at night instead of outlining the roofs."""
    k = float(np.clip(lum(L.sky_light) / 0.35, 0.2, 1))
    col = col.copy()
    col[shade] = np.clip(col[shade] * 0.48 + np.array([0.03, 0.036, 0.072], np.float32) * k, 0, 1)
    col[lit] = np.clip(col[lit] * 1.04 + np.array([0.26, 0.22, 0.156], np.float32) * k, 0, 1)
    return col


def near_mask(c):
    return ((c.depth > RIM_NEAR[0]) & (c.depth <= RIM_NEAR[1]) & (c.tag != WIRE) & (c.tag != GROUND)
            & ~np.any([np.isclose(c.depth, z) for z in RIM_SKIP], axis=0) & (c.tag != SKY))


def render_layers(when: datetime, lat, lon, weather: Weather, width=320, height=180, fov=None, seed=11,
                  screen=320, houses=None, iss: bool = True) -> Layers:
    fov = fov or 90 * width / 320
    s = sky_state(when, lat, lon, weather)
    scene = Lookout(width, height, when, seed, screen, detailed=(houses or frontrow.style()) == "detailed")
    view = View(width, height, scene.horizon, fov)

    c = Canvas(width, height)
    c.t = SKY
    leaves = Canvas(width, height)
    scene.leaves = leaves
    scene.sun_x = view.place(s.sun)[0]
    scene.snowy = snow_lies(weather)
    # laundry out on a dry, bright day, more at the weekend
    dry = not (weather.rain or weather.snow or weather.fog) and weather.cloud_cover < 70
    if dry and 8 <= when.hour < 16:
        scene.laundry = 0.75 if when.weekday() >= 5 else 0.4
    scene.build(c)
    star_mask = np.zeros((height, width), bool)
    sky = paint_sky(view, s, when, seed, star_mask)
    rainbow(sky, view, s)
    moon_halo(sky, view, s)
    planets(sky, view, s, when, lat, lon)
    L = light_for(s, sky, scene.horizon)

    lit, emit, on, alt = shade(c, L)
    sky_px = c.tag == SKY
    out = np.where(sky_px[..., None], sky, lit)
    out = light_rays(out, c, view, s)
    no_glow = out.copy()  # the sky before the glow, for the live layer to put clouds on
    if s.darkness > 0.05:
        # the street lamps bring their own light, drawn as shapes
        source = np.where(street_lamps(c)[..., None], 0, emit)
        panels = shaped_vending(c) | shop_lights(c) | store_signs(c)
        source = np.where(panels[..., None], source * PANEL_BLOOM, source)
        if scene.detailed:
            source = np.where(city.windows(c)[..., None], source * CITY_BLOOM, source)
            source = np.where(city.lanterns(c)[..., None], 0, source)  # they bring their own glow
            # and so does the tower: its glow goes behind it
            panels |= city.is_tower(c)
            source = np.where(city.is_tower(c)[..., None], 0, source)
        e8 = Image.fromarray((np.clip(source, 0, 1) * 255).astype(np.uint8))
        near = np.asarray(e8.filter(ImageFilter.GaussianBlur(1)), np.float32) / 255
        far = np.asarray(e8.filter(ImageFilter.GaussianBlur(3)), np.float32) / 255
        # and a wide soft halo: big or close lights (house windows, the vending machine,
        # lamps, signs) spread a warm pool into the dark; in stepped rings that dither only
        # where two rings meet (codixel's effects), the brightest part small at the source
        wide = np.asarray(e8.filter(ImageFilter.GaussianBlur(8)), np.float32) / 255
        glow = near * 0.55 + far * 0.6 + wide * 1.1
        # step the brightness as one value and colour it after, or each channel steps at its
        # own radius and every light gets a red fringe
        amount = glow.max(-1)
        hue = glow / np.maximum(amount, 1e-4)[..., None]
        bloom = steps(np.clip(amount * s.darkness - 0.05, 0, 1), 6)[..., None] * hue
        # white ground catches more of it: warm snow under a lit window
        bloom = np.where(snow_on(c, weather)[..., None], np.clip(bloom * 1.7, 0, 1), bloom)
        bloom[panels] = 0  # their colours are final: they glow, but stay readable themselves
        out = 1 - (1 - out) * (1 - bloom)
        if scene.detailed:
            out = 1 - (1 - out) * (1 - city.lantern_glow(c) * float(on[city.lanterns(c)].max(initial=0)))
            lit_up = float(on[city.is_tower(c)].max())
            out = 1 - (1 - out) * (1 - city.tower_glow(c, when, scene.christmas_tree()) * lit_up)
            if scene.christmas_tree():
                for (x, y), colour in city.christmas_chain().items():
                    if c.depth[y, x] > city.TOWER_DEPTH:  # nothing stands in front of the tower here
                        out[y, x] = mix(out[y, x], np.array(colour, np.float32) / 255, lit_up)
    rl, rs = rim_edges(c.depth, c.tag, near_mask(c), L)
    out = apply_rim(out, rl, rs, L)
    diamond_fuji(out, view, s, scene)
    morning_mist(out, c, s, scene)
    if weather.snow_depth > 0.005:  # snow overhangs the near eaves: a lip instead of the dark eave line
        for x0, x1, y, _, z in scene.eaves:
            for x in range(max(0, int(x0)), min(width, int(x1))):
                # only where this roof itself shows, not something nearer in front of it
                if 2 <= y - 1 < height and abs(c.depth[y - 1, x] - z) < 1e-3:
                    out[y - 1, x] = out[y - 2, x] * 0.9
    if weather.temperature <= -2 and weather.snow_depth > 0.005:  # icicles under the near eaves
        # pale blue ice with a darker tip, so it reads against a snowy wall; longer the
        # nearer the house
        ice = np.clip(L.sky_light * 1.5 * snow_light(L) + L.sun_col * L.sun_vis * 0.35, 0, 1) * np.array([0.82, 0.93, 1.08], np.float32)
        tip = ice * 0.72
        irng = np.random.default_rng(seed + 7)
        for x0, x1, y, size, z in scene.eaves:
            for x in range(int(x0) + 1, int(x1) - 1):
                if irng.random() < 0.28 and 0 <= x < width:
                    n = max(1, round(int(irng.choice([1, 1, 2, 2, 3, 4])) * size))
                    for k in range(n):
                        # hidden where something nearer (a pole, the vending machine) stands in front
                        if y + k < height and c.depth[y + k, x] >= z - 1e-3:
                            out[y + k, x] = np.clip(tip if (k == n - 1 and n > 1) else ice, 0, 1)
    base = np.dstack([np.clip(out, 0, 1), (~sky_px).astype(np.float32)])

    tc, train_y, train_z = scene.train
    tlit, _, _, _ = shade(tc, L)
    train = np.dstack([np.clip(tlit, 0, 1), (tc.tag != SKY).astype(np.float32)])

    llit, _, _, _ = shade(leaves, L)
    leaf_px = leaves.tag != SKY
    # tree edges count against what's behind them on the main canvas
    ld = np.where(leaf_px, leaves.depth, np.where(c.tag == SKY, 9.0, c.depth))
    lt = np.where(leaf_px, FOLIAGE, c.tag)
    rl, rs = rim_edges(ld, lt, leaf_px & (leaves.depth <= RIM_NEAR[1]), L)
    llit = apply_rim(llit, rl, rs, L)
    # twigs are marked for the shader by an alpha one step short of opaque
    alpha = np.where(leaves.tag == TWIG, 254 / 255, leaf_px).astype(np.float32)
    leaf_rgba = np.dstack([np.clip(llit, 0, 1) * leaf_px[..., None], alpha])

    cc = Canvas(width + 2 * CLOUD_MARGIN, height)
    draw_clouds(cc, view, s, when, seed)
    clouds = shade_clouds(cc, s)

    kind = np.zeros((height, width), np.uint8)
    k = c.ekind
    kind[k == WINDOW] = FX_WINDOW
    kind[k == LAMP] = FX_LAMP
    kind[k == VENDING] = FX_VENDING
    kind[k == SIGN] = FX_SIGN
    kind[k == BEACON] = FX_BEACON
    kind[star_mask & sky_px] = FX_STAR
    kind[c.tag == WATER] = FX_WATER
    if weather.rain:
        kind[c.puddle] = FX_PUDDLE
        kind[(c.tag == GROUND) & ~c.puddle] = FX_GROUND
    # alpha: how far back a pixel is, so live layers know what they may cover
    # 255 sky, 170 behind the train, 85 behind the tree row, 0 in front
    depth_level = np.where(sky_px, 255, np.where(c.depth > train_z + 0.001, 170,
                                                 np.where(c.depth > scene.bush_depth, 85, 0))).astype(np.uint8)
    fx = np.dstack([kind, (c.erand * 255).astype(np.uint8), (on * 255).astype(np.uint8), depth_level])
    fx[..., 1][kind == FX_STAR] = np.random.default_rng(seed).integers(0, 256, int((kind == FX_STAR).sum()), dtype=np.uint8)
    params = {
        "time": when.timestamp(),
        "cloud_speed": cloud_speed(weather),
        "cloud_margin": CLOUD_MARGIN,
        "wind": float(weather.wind_speed),
        "rain": float(weather.intensity if weather.rain else 0),
        "snow": float(weather.intensity if weather.snow else 0),
        "storm": bool(weather.storm),
        "slant": 1 if (weather.wind_direction % 360) > 180 else -1,
        "darkness": s.darkness,
        "trunks": scene.trunks,
        "train_y": int(train_y),
        "train_on": train_headway(when) > 0,
        "train_period": train_headway(when) or TRAIN_PERIOD,
        "train_speed": TRAIN_SPEED,
        "precip_color": [0.7, 0.76, 0.88],
        "month": when.month,  # petals in spring, falling leaves in autumn, fireflies in summer
        "cloudiness": s.cloudiness,
        "path_y": float(scene.path_y(0)),
        "chimney": [float(v) for v in scene.chimney],
        "hour": when.hour + when.minute / 60 + when.second / 3600,  # the bathhouse smokes from afternoon to midnight
        "temperature": float(weather.temperature),  # heat shimmer from 28 degrees
        "horizon": float(scene.horizon),
        "fireworks": fireworks(when, s.darkness),
        "meteors": 4.0 if meteor_shower(when) else 1.0,  # shooting stars: more on shower nights
        "koinobori": [v for xy in (scene.koinobori + [(-1.0, -1.0)] * 3)[:3] for v in xy],
        "iss": iss_path(when, lat, lon, view) if iss else [],
        "clock": list(city.clock()) if scene.detailed else [-1000, -1000],  # its hands move live
    }
    # sky pixels carry no light to toggle, so `alt` holds the sky without glow there: the
    # live layer draws the clouds onto that and puts the glow back on top, or a cloud
    # drifting behind the tower would hide its halo
    alt = np.where(sky_px[..., None], no_glow, alt)
    alt[c.steady] = base[c.steady, :3]
    result = Layers(base, clouds, leaf_rgba, fx, np.clip(alt, 0, 1), train, params, figures.sheet(L))
    params["lamps_on"] = bool((on[street_lamps(c)] > 0.5).any())
    params["lamps_x"] = poles.light_starts()  # the machine's light, left of here, doesn't blink with them
    machine = on[shaped_vending(c)]
    if machine.any():
        result.lamps = foreground.light() * float(machine.max())
        if params["lamps_on"]:
            result.lamps = 1 - (1 - result.lamps) * (1 - poles.light(weather))
    rail = scene.rail_top()
    params["figures"] = {
        "cell": list(figures.CELL), "anchor": list(figures.ANCHOR), "rail": rail, "path": int(scene.path_y(0)) + 5,
        "spots": figures.cat_spots(composite(result), np.isclose(c.depth[rail + 1], foreground.FENCE_DEPTH), rail, screen,
                                   "black" if s.darkness > 0.5 else "calico"),
    }
    return result


TRAIN_PERIOD = 240.0  # seconds between trains; divides an hour so the live clock can wrap
TRAIN_SPEED = 24.0  # art px per second


def train_headway(when) -> float:
    """Seconds between trains, as on a Tokyo commuter line: every 2.5 minutes in the rush
    hours on weekdays, 4 by day, 6 in the evening, 10 late, none from 0:40 to 5:00
    (0 means none). Each divides an hour, so the live clock can wrap."""
    t = when.hour + when.minute / 60
    if 0.67 <= t < 5:
        return 0.0
    if when.weekday() < 5 and (7 <= t < 9.5 or 17 <= t < 19.5):
        return 150.0
    if 20 <= t < 23:
        return 360.0
    if t >= 23 or t < 0.67:
        return 600.0
    return 240.0


def train_x(t: float, width: int, length: int, period: float = TRAIN_PERIOD) -> float | None:
    """Left edge of the train at clock second t (wrapped to the hour), or None between runs.
    Trains alternate direction; the live shader uses the same timetable."""
    tt = t % period
    run = (width + length) / TRAIN_SPEED
    if tt > run:
        return None
    leftward = int(t // period) % 2 == 1
    return width - TRAIN_SPEED * tt if leftward else -length + TRAIN_SPEED * tt


def composite(layers: Layers, cloud_shift: float = 0.0) -> np.ndarray:
    """Flatten the layers the way the live wallpaper does at the moment of rendering."""
    base, clouds, fx = layers.base, layers.clouds, layers.fx
    h, w = base.shape[:2]
    m = layers.params["cloud_margin"]
    xs = (np.arange(w) + m - int(round(cloud_shift))) % clouds.shape[1]
    cl = clouds[:, xs]
    out = base[..., :3].copy()
    level = fx[..., 3]
    sky = level == 255
    glow = np.clip(out - layers.alt, 0, 1)  # on sky pixels: the halo of lights over the sky
    out[sky] = mix(out[sky] - glow[sky], cl[sky][:, :3], cl[sky][:, 3:4]) + glow[sky]
    tx = (train_x(layers.params["time"] % 3600, w, layers.train.shape[1], layers.params["train_period"])
          if layers.params["train_on"] else None)
    if tx is not None:
        th, tw = layers.train.shape[:2]
        ty = layers.params["train_y"]
        leftward = int(layers.params["time"] % 3600 // layers.params["train_period"]) % 2 == 1
        for i in range(tw):
            x, col = int(tx) + i, tw - 1 - i if leftward else i  # white lights lead, red ones follow
            if 0 <= x < w:
                for j in range(th):
                    if level[ty + j, x] >= 170 and layers.train[j, col, 3] > 0:
                        out[ty + j, x] = layers.train[j, col, :3]
    cx, cy = layers.params["clock"]
    for (dx, dy), left in city.clock_hands(layers.params["hour"]).items():
        if 0 <= cx + dx < w:
            out[cy + dy, cx + dx] *= left
    lv = layers.leaves
    behind = (level >= 85)[..., None]
    out = np.where(behind, mix(out, lv[..., :3], lv[..., 3:4]), out)
    if layers.lamps is not None:
        out = 1 - (1 - np.clip(out, 0, 1)) * (1 - layers.lamps)
    return out


def sky_colours(layers: Layers, size: int = 128) -> np.ndarray | None:
    """(size, size, 3) samples of the bare sky and its clouds, top to bottom: no town, no glow of
    its lights. None for a painting, which doesn't say where its sky is."""
    m = layers.params["cloud_margin"]
    sky = layers.fx[..., 3] == 255
    if not sky.any():
        return None
    cl = layers.clouds[:, m:m + sky.shape[1]][sky]
    px = mix(layers.alt[sky], cl[:, :3], cl[:, 3:4])
    return px[np.linspace(0, len(px) - 1, size * size).astype(int)].reshape(size, size, 3)


def render(when: datetime, lat, lon, weather: Weather, width=320, height=180, fov=None, seed=11, screen=320) -> np.ndarray:
    layers = render_layers(when, lat, lon, weather, width, height, fov, seed, screen)
    out = composite(layers)
    s = sky_state(when, lat, lon, weather)
    precip(out, s, when, seed)
    return np.clip(out, 0, 1)


def light_rays(img, c: Canvas, view: View, s: Sky):
    """Parallel shafts slanting down from the sun's side, drawn as a 50% screen like the references."""
    el = s.sun.elevation
    if not (4 < el < 30) or s.cloudiness > 0.5 or not (15 <= s.weather.cloud_cover <= 75):
        return img
    h, w = img.shape[:2]
    sx, sy = view.place(s.sun)
    # always slanted, never straight down: shafts read as columns otherwise
    side = 1 if sx < w / 2 else -1
    dx, dy = side * 0.75, 0.66
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = (xx - sx) * -dy + (yy - sy) * dx  # distance across the shafts
    along = (xx - sx) * dx + (yy - sy) * dy
    bands = (np.sin(u * 0.11) + 0.8 * np.sin(u * 0.037 + 1.7)) > 1.05
    fade = np.clip(1 - along / (w * 0.8), 0, 1) * (along > 0)
    strength = 0.18 * (1 - s.cloudiness) * min(1, (s.weather.cloud_cover - 15) / 30)
    a = bands * fade * strength * (c.depth > 0.1) * (checker((h, w)) < 0.5)
    return 1 - (1 - img) * (1 - s.sun_col() * a[..., None])


def precip(out, s: Sky, when, seed):
    w = s.weather
    if not (w.rain or w.snow):
        return
    h, width = out.shape[:2]
    rng = random.Random(f"{seed}-{when:%Y%m%d%H%M}")
    slant = 1 if (w.wind_direction % 360) > 180 else -1
    if w.rain:
        color = np.array([0.7, 0.76, 0.88], np.float32)
        for _ in range(int(width * h / 90 * w.intensity)):
            x, y = int(rng.uniform(0, width)), int(rng.uniform(0, h))
            for i in range(3):
                xx, yy = x + (slant if i == 2 else 0), y + i
                if 0 <= xx < width and 0 <= yy < h:
                    out[yy, xx] = mix(out[yy, xx], color, 0.35)
    if w.snow:
        color = np.array([0.96, 0.97, 1.0], np.float32)
        for _ in range(int(width * h / 180 * w.intensity)):
            x, y = int(rng.uniform(0, width)), int(rng.uniform(0, h))
            out[y, x] = mix(out[y, x], color, 0.9)
    if w.storm and rng.random() < 0.5:
        x, y = rng.uniform(width * 0.1, width * 0.9), 0.0
        while y < h * 0.5:
            nx, ny = x + rng.uniform(-3, 3), y + rng.uniform(2, 5)
            for i in range(6):
                t = i / 6
                xx, yy = int(mix(x, nx, t)), int(mix(y, ny, t))
                if 0 <= xx < width and 0 <= yy < h:
                    out[yy, xx] = (0.95, 0.95, 1.0)
            x, y = nx, ny


def to_image(arr: np.ndarray, scale: int) -> Image.Image:
    img = Image.fromarray((np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8))
    return img.resize((img.width * scale, img.height * scale), Image.Resampling.NEAREST)

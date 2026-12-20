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
from .canvas import BEACON, CLOUD, GLASS, GROUND, LAMP, SIGN, SKY, VENDING, WATER, WINDOW, Canvas
from .scene import Lookout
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
AMB = [0.17, 0.17, 0.22, 0.34, 0.42, 0.48, 0.52, 0.58, 0.62, 0.64]  # sky light strength
CLOUD_LIT = [(46, 52, 84), (46, 52, 84), (62, 66, 108), (150, 120, 168), (250, 160, 136), (255, 178, 124),
             (255, 206, 160), (255, 232, 204), (255, 255, 255), (255, 255, 255)]
CLOUD_DARK = [(24, 30, 56), (24, 30, 56), (34, 42, 80), (76, 74, 128), (130, 96, 142), (150, 110, 150),
              (150, 150, 196), (150, 178, 222), (156, 190, 232), (160, 194, 234)]

WINDOW_HOURS = [0, 1, 5, 6.5, 8, 16, 18, 22, 23, 24]
WINDOW_SHARE = [0.3, 0.14, 0.1, 0.35, 0.12, 0.12, 0.6, 0.74, 0.48, 0.3]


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


def steps(v, n, shape=None):
    """Quantise 0..1 into n steps with a checkerboard between neighbouring steps."""
    shape = shape or v.shape[:2]
    t = checker(shape)
    if v.ndim == 3:
        t = t[..., None]
    q = np.clip(v, 0, 1) * n
    base = np.floor(q)
    return np.clip(base + (q - base > t), 0, n) / n


@dataclass
class Sky:
    sun: astro.Body
    moon: astro.Moon
    weather: Weather
    hour: float
    cloudiness: float
    darkness: float


def sky_state(when, lat, lon, weather) -> Sky:
    sun = astro.sun(when, lat, lon)
    moon = astro.moon(when, lat, lon)
    cloudiness = 1.0 if weather.fog else float(np.clip((weather.cloud_cover - 35) / 65, 0, 1))
    darkness = float(np.clip((6 - sun.elevation) / 12, 0, 1))
    darkness = min(1.0, darkness + 0.18 * cloudiness * (1 - darkness) + (0.12 if weather.storm else 0))
    return Sky(sun, moon, weather, when.hour + when.minute / 60, cloudiness, darkness)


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
        v = np.array([dx, -math.sin(e) * 1.2, 0.45], np.float32)
        return v / np.linalg.norm(v)


# --- sky ----------------------------------------------------------------------


def paint_sky(view: View, s: Sky, when: datetime, seed):
    w, h, hz = view.w, view.h, view.horizon
    el = s.sun.elevation
    zen, hor, glow = key(ZENITH, el), key(HORIZ, el), key(GLOW, el)
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    t = np.broadcast_to(np.clip(yy / hz, 0, 1) ** 1.5, (h, w))
    sx, sy = view.place(s.sun)
    low = float(np.clip(1 - abs(el - 1) / 16, 0, 1))
    g = np.exp(-(((xx - sx) / (w * 0.9)) ** 2) - ((yy - max(sy, hz * 0.7)) / (h * 0.22)) ** 2) * (0.15 + 0.75 * low)
    g = g * (1 - 0.7 * s.cloudiness) * (el > -12)
    t = steps(t, 12)
    g = steps(g, 14)
    img = mix(zen, hor, t[..., None])
    img = 1 - (1 - img) * (1 - glow * g[..., None])
    grey = lum(img)[..., None] * np.array([0.92, 0.95, 1.0], np.float32)
    img = mix(img, grey * (0.95 - 0.2 * s.weather.intensity), 0.8 * s.cloudiness)
    city = np.array([0.2, 0.14, 0.13], np.float32) * s.cloudiness * s.darkness
    img = img + city * (0.3 + 0.7 * t[..., None])
    stars(img, view, s, when, seed)
    sun_disc(img, view, s)
    moon_disc(img, view, s)
    return np.clip(img, 0, 1)


def stars(img, view, s, when, seed):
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


def sun_disc(img, view, s):
    if s.sun.elevation < -2:
        return
    x, y = view.place(s.sun)
    color = key(SUN, s.sun.elevation)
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


def draw_clouds(c: Canvas, view: View, s: Sky, when: datetime, seed):
    cover = 0 if s.weather.fog else s.weather.cloud_cover
    if cover < 3:
        return
    w = view.w
    rng = np.random.default_rng([seed, when.year, when.timetuple().tm_yday])
    hours = when.hour + when.minute / 60
    c.z, c.t = 1.0, CLOUD
    pool = int(3 + w / 30)
    count = int(round(cover / 100 * pool))
    tall = when.month in (5, 6, 7, 8, 9)  # summer cumulus towers
    span = w + 160
    for i in range(pool):
        x0, base = rng.uniform(0, span), rng.uniform(view.horizon * 0.2, view.horizon * 0.58)
        size, speed = rng.uniform(0.7, 1.4), rng.uniform(3, 8)
        heap = (rng.uniform(1.4, 2.6) if tall else rng.uniform(0.6, 1.2)) * size
        if i >= count:
            continue
        cx = (x0 + speed * hours) % span - 80
        size *= 0.6 + 0.5 * cover / 100
        width = rng.uniform(14, 34) * size
        for _ in range(int(3 + width / 6)):  # flat base row
            px = cx + rng.uniform(-width / 2, width / 2)
            r = rng.uniform(3, 6) * size
            c.blob(px, base - r * 0.4, r * 1.3, r, (255, 255, 255), rng, ragged=0.35, flat_below=base)
        for _ in range(int(2 + width / 9)):  # heaped top
            px = cx + rng.uniform(-width / 3, width / 3)
            r = rng.uniform(4, 8) * heap
            c.blob(px, base - r * 0.9 - rng.uniform(0, 4) * heap, r, r, (255, 255, 255), rng, ragged=0.3, flat_below=base)
    c.t = SKY


# --- lighting -----------------------------------------------------------------


def light_state(c: Canvas, s: Sky):
    hour, dark = s.hour, s.darkness
    share = float(np.interp(hour, WINDOW_HOURS, WINDOW_SHARE))
    night_on = float(np.clip((dark - 0.35) / 0.3, 0, 1))
    k, r = c.ekind, c.erand
    out = np.zeros(k.shape, np.float32)
    out[(k == WINDOW) & (r < share)] = night_on
    out[(k == LAMP) & (r < 0.85)] = night_on
    out[k == VENDING] = 0.3 + 0.7 * dark
    out[(k == SIGN) & (r < 0.8)] = night_on * (1.0 if (hour >= 16 or hour < 2) else 0.0)
    out[k == BEACON] = night_on
    return out


def render(when: datetime, lat, lon, weather: Weather, width=320, height=180, fov=None, seed=11, screen=320) -> np.ndarray:
    fov = fov or 90 * width / 320
    s = sky_state(when, lat, lon, weather)
    scene = Lookout(width, height, when, seed, screen)
    view = View(width, height, scene.horizon, fov)

    c = Canvas(width, height)
    c.t = SKY
    draw_clouds(c, view, s, when, seed)
    scene.build(c)
    sky = paint_sky(view, s, when, seed)
    haze_col = sky[scene.horizon - 4].copy()

    el = s.sun.elevation
    sun_dir = View.light_dir(s.sun)
    sun_col = key(SUN, el)
    sun_vis = float(np.clip((el + 1) / 6, 0, 1)) * (1 - 0.8 * s.cloudiness)
    amb_strength = key(AMB, el) * (1 + 0.35 * s.cloudiness)
    sky_light = mix(key(ZENITH, el), key(HORIZ, el), 0.35)
    sky_light = sky_light / max(1e-3, float(sky_light.max())) * amb_strength
    sky_light = mix(sky_light, np.full(3, float(lum(sky_light)), np.float32), 0.6 * s.cloudiness)
    if weather.rain or weather.snow:
        sky_light = sky_light * (0.9 - 0.12 * weather.intensity)

    n = c.nrm
    sky_px = c.tag == SKY
    cloud_px = c.tag == CLOUD
    solid = ~sky_px & ~cloud_px

    lam = np.clip(np.einsum("hwc,c->hw", n, sun_dir), 0, 1) * sun_vis * c.sun
    shade = c.occ[..., None] * sky_light + steps(lam, 2)[..., None] * sun_col * 0.85
    if s.moon.elevation > 0 and el < -4:
        mlam = np.clip(np.einsum("hwc,c->hw", n, View.light_dir(s.moon)), 0, 1)
        moon = steps(mlam, 2) * 0.16 * s.moon.fraction * (1 - 0.8 * s.cloudiness)
        shade = shade + moon[..., None] * np.array([0.62, 0.7, 0.95], np.float32)
    lit = c.alb * shade

    if weather.snow_depth > 0.005 or weather.snow:  # snow on anything facing up
        up = (n[..., 1] < -0.45) & solid
        lit[up] = mix(lit[up], np.array([0.95, 0.96, 1.0], np.float32) * shade[up], 0.85)

    if sun_vis > 0 and el < 25:  # rim light where an edge faces the sun over something farther away
        side = 1 if sun_dir[0] > 0 else -1
        rim = (np.roll(c.depth, -side, axis=1) - c.depth > 0.08) & solid
        lit[rim] = mix(lit[rim], sun_col * 1.05, 0.55 * sun_vis * max(0.0, 1 - abs(el - 5) / 25))

    if sun_vis > 0 and -1 < el < 14:  # glassy towers catch the low sun
        glint = (c.tag == GLASS) & (c.erand < 0.5)
        lit[glint] = mix(lit[glint], sun_col, 0.8 * sun_vis)

    if cloud_px.any():  # clouds: two tones, lit side toward the sun, blue undersides
        cl_dir = np.array([sun_dir[0], sun_dir[1], 0.6], np.float32)
        cl_lam = np.clip(np.einsum("hwc,c->hw", n, cl_dir / np.linalg.norm(cl_dir)), 0, 1)
        q = steps(cl_lam * (0.35 + 0.65 * (1 - s.cloudiness)) * 1.25, 2)
        dark_c, lit_c = key(CLOUD_DARK, el), key(CLOUD_LIT, el)
        grey = 0.75 * s.cloudiness
        dark_c = mix(dark_c, np.full(3, float(lum(dark_c)) * 0.9, np.float32), grey)
        lit_c = mix(lit_c, np.full(3, float(lum(lit_c)) * 0.85, np.float32), grey)
        if weather.rain or weather.snow:
            dark_c, lit_c = dark_c * (0.8 - 0.15 * weather.intensity), lit_c * (0.85 - 0.15 * weather.intensity)
        lit[cloud_px] = mix(dark_c, lit_c, q[cloud_px][..., None])

    # water mirrors the sky above the horizon; puddles only exist when it rains
    mirror_rows = np.clip(2 * scene.horizon - np.arange(c.h) * 1.0 - scene.horizon * 0.15, 0, scene.horizon - 1).astype(int)
    reflect = sky[mirror_rows]
    water = c.tag == WATER
    if weather.rain or weather.snow_depth > 0.02:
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
        for lx, ly, col, radius in c.lights:
            d = np.hypot(xx - lx, (yy - ly) * 0.75) / radius
            f = steps(np.clip(1 - d, 0, 1) ** 1.6, 4) * lamps_on * near
            lit = lit + c.alb * np.asarray(col, np.float32)[None, None] / 255 * f[..., None] * 0.9

    on = light_state(c, s)
    emit = np.clip(c.ecol * on[..., None] * 1.15, 0, 1)
    lit = np.where((on > 0.02)[..., None], mix(lit, emit, np.clip(on * 1.3, 0, 1)[..., None]), lit)

    # haze toward the horizon colour, stronger in fog and rain
    haze_k = 0.7 + (0.2 if weather.fog else 0) + (0.12 * weather.intensity if (weather.rain or weather.snow) else 0)
    haze = np.clip((c.depth - 0.12) / 0.88, 0, 1) ** (0.7 if weather.fog else 2.4) * haze_k
    haze = steps(haze, 8) * solid
    lit = mix(lit, np.broadcast_to(haze_col, lit.shape), haze[..., None])
    out = np.where(sky_px[..., None], sky, lit)

    out = light_rays(out, c, view, s)

    if s.darkness > 0.05:
        e8 = Image.fromarray((np.clip(emit, 0, 1) * 255).astype(np.uint8))
        near = np.asarray(e8.filter(ImageFilter.GaussianBlur(1)), np.float32) / 255
        far = np.asarray(e8.filter(ImageFilter.GaussianBlur(3)), np.float32) / 255
        bloom = steps(np.clip((near * 0.85 + far * 0.6) * s.darkness - 0.06, 0, 1), 6)
        out = 1 - (1 - out) * (1 - bloom)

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
    return 1 - (1 - img) * (1 - key(SUN, el) * a[..., None])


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

"""The painted panorama (art/dusk960.png) as the scene, instead of the procedural one.

The painting is a dusk frame with the light baked in. Its sky (clouds, moon,
cables) is masked out and replaced by the live procedural sky; at the
painted sun angle the sky blends into the painting's own gradient. The rest
is the city as painted, re-coloured per time of day through its palette.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .canvas import CLOUD, Canvas
from .render import (CLOUD_MARGIN, FX_STAR, FX_WINDOW, Layers, View, cloud_speed, draw_clouds, mix, paint_sky, shade_clouds,
                     sky_state)

ART = Path(__file__).resolve().parent.parent / "art"
DUSK = ART / "dusk960.png"
SCALE = 8  # 960 x 180 art at 8x, 320 x 180 per monitor
HORIZON = 106  # where the painted sky meets the hills
EL_PAINT = -3.0  # the sun's elevation the painting shows
POLES = (111.5, 870.5)  # painted pole centres
SEED = 11
CLOUD_LINE = 82  # painted clouds stay above this row; Fuji's lit snow starts below it


def available() -> bool:
    return DUSK.exists()


def _dilate(m):
    d = m.copy()
    d[1:] |= m[:-1]
    d[:-1] |= m[1:]
    d[:, 1:] |= m[:, :-1]
    d[:, :-1] |= m[:, 1:]
    return d


@lru_cache(maxsize=1)
def painting():
    """(palette indices, palette 0..1, sky mask, painted sky colour per row)."""
    im = Image.open(DUSK)
    idx = np.asarray(im)
    n = int(idx.max()) + 1
    pal = np.asarray(im.getpalette()[: 3 * n], np.float32).reshape(-1, 3) / 255
    h, w = idx.shape
    rgb = pal[idx]
    lum = rgb @ np.array([0.3, 0.59, 0.11], np.float32)
    # the painted sky is one exact colour per row (banded). Below the cloud line the
    # warm horizon glow is told apart from the purple hills by r > b.
    ramp = np.zeros((h, 3), np.float32)
    for y in range(HORIZON + 10):
        ok = np.ones(w, bool) if y < CLOUD_LINE else rgb[y, :, 0] > rgb[y, :, 2]
        ramp[y] = pal[np.bincount(idx[y][ok], minlength=n).argmax()] if ok.any() else ramp[y - 1]
    ramp[HORIZON + 10 :] = ramp[HORIZON + 9]
    # sky: matches its row's band colour (or a neighbour row's) and connects to the top.
    # Clouds and the moon are sky too: warm and bright, above the hills and Fuji.
    near = np.zeros((h, w), bool)
    for d in range(-2, 3):
        band = ramp[np.clip(np.arange(h) + d, 0, h - 1)]
        near |= np.abs(rgb - band[:, None, :]).max(-1) < 0.03
    cloud = (rgb[..., 0] > rgb[..., 2]) & (lum > 0.5)
    cloud[CLOUD_LINE:] = False
    allowed = near | cloud
    allowed[HORIZON + 10 :] = False
    sky = np.zeros((h, w), bool)
    sky[:CLOUD_LINE] = allowed[:CLOUD_LINE]  # seeds on both sides of the painted cables
    while True:
        grown = _dilate(sky) & allowed
        if (grown == sky).all():
            break
        sky = grown
    # painted cables: thin dark runs with sky just above and below; away from the poles
    near_pole = np.zeros(w, bool)
    for px in POLES:
        near_pole[int(px - 12) : int(px + 13)] = True
    for _ in range(2):
        above = np.zeros_like(sky)
        below = np.zeros_like(sky)
        above[2:] = sky[1:-1] | sky[:-2]
        above[1] |= sky[0]
        below[:-2] = sky[1:-1] | sky[2:]
        below[-2] |= sky[-1]
        wire = ~sky & above & below & ~near_pole[None, :]
        wire[HORIZON - 4 :] = False
        sky |= wire
    # leftover bits of painted cable: anything solid in the sky that is not attached to
    # the city, the poles or the corner house
    solid = ~sky
    held = np.zeros((h, w), bool)
    held[HORIZON - 20 :] = solid[HORIZON - 20 :]
    held[:, :24] = solid[:, :24]
    held[:, near_pole] = solid[:, near_pole]
    while True:
        grown = _dilate(held) & solid
        if (grown == held).all():
            break
        held = grown
    sky |= solid & ~held
    # foreground that must not take the distance haze: the poles and the corner house
    near = np.zeros((h, w), bool)
    near[:, near_pole] = True
    near[:, :24] = True
    near &= ~sky
    # lit windows: warm bright pixels of the city (by position: the sky shares these colours)
    windows = ~sky & (rgb[..., 0] > rgb[..., 2] * 1.05) & (rgb @ np.array([0.3, 0.59, 0.11], np.float32) > 0.45)
    windows[: HORIZON + 4] = False  # the hills are warm too
    # the far glow between buildings is a long warm run; window panes are short
    for y in range(HORIZON + 4, HORIZON + 16):
        run = 0
        for x in range(w + 1):
            if x < w and windows[y, x]:
                run += 1
                continue
            if run > 5:
                windows[y, x - run : x] = False
            run = 0
    # for each window pixel, the nearest wall pixel in its row (the pane takes the wall's colour)
    wall = idx.copy()
    for y, x in zip(*np.nonzero(windows)):
        for d in range(1, 12):
            for xx in (x - d, x + d):
                if 0 <= xx < w and not windows[y, xx] and not sky[y, xx]:
                    wall[y, x] = idx[y, xx]
                    break
            else:
                continue
            break
    # the painting's light tint: mean colour of the unlit city, normalised
    city = ~sky & ~windows
    tint = rgb[city].mean(0)
    tint = tint / tint.mean()
    return idx, pal, sky, ramp, windows, tint, wall, near


# sun elevation -> (brightness, light tint) for the city; at EL_PAINT the tint is the
# painting's own, so dusk stays exactly as painted
KEY_EL = [-90, -12, -6, EL_PAINT, 0, 4, 12, 30, 90]
KEY_GAIN = [0.5, 0.5, 0.78, 1.0, 1.06, 1.15, 1.28, 1.36, 1.38]
KEY_TINT = [(0.7, 0.8, 1.15), (0.7, 0.8, 1.15), (0.82, 0.86, 1.1), None, (1.08, 0.92, 0.96), (1.14, 1.0, 0.88),
            (1.06, 1.02, 0.95), (1.0, 1.02, 1.0), (1.0, 1.02, 1.0)]
KEY_SAT = [0.55, 0.55, 0.75, 1.0, 1.0, 0.95, 0.85, 0.8, 0.8]


def relight(pal: np.ndarray, tint: np.ndarray, s) -> np.ndarray:
    """Palette for the city at this moment: take the painting's dusk tint out, put this
    moment's light in. Dusk is the painting itself."""
    el = float(np.clip(s.sun.elevation, -90, 90))
    tints = np.array([tint if t is None else t for t in KEY_TINT], np.float32)
    t = np.array([np.interp(el, KEY_EL, tints[:, i]) for i in range(3)], np.float32)
    gain = float(np.interp(el, KEY_EL, KEY_GAIN))
    sat = float(np.interp(el, KEY_EL, KEY_SAT))
    w = s.weather
    gain *= 1 - 0.25 * s.cloudiness - (0.12 * w.intensity if (w.rain or w.snow) else 0)
    sat *= 1 - 0.45 * s.cloudiness
    contrast = float(np.interp(el, KEY_EL, [0.9, 0.9, 0.95, 1.0, 1.0, 1.05, 1.12, 1.18, 1.18]))
    out = pal / tint * t * gain
    grey = (out @ np.array([0.3, 0.59, 0.11], np.float32))[:, None]
    out = grey + (out - grey) * sat
    mean = float((pal @ np.array([0.3, 0.59, 0.11], np.float32)).mean()) * gain
    return np.clip(mean + (out - mean) * contrast, 0, 1)


def cables(base: np.ndarray, color) -> np.ndarray:
    """Redraw the two cables pole to pole and off both edges; returns their mask."""
    c = Canvas(base.shape[1], base.shape[0])
    w = c.w
    (a, b) = POLES
    for top, sag in ((11.5, 6), (18.5, 6)):
        c.curve((a + 6, top), (b - 6, top), sag, (0, 0, 0))
        c.curve((a - 6, top), (-2, top + 9), 2, (0, 0, 0))
        c.curve((b + 6, top), (w + 2, top + 5), 2, (0, 0, 0))
    mask = c.tag != 0
    base[mask] = color
    return mask


def render_layers(when, lat, lon, weather, width: int, height: int) -> Layers:
    idx, pal, sky_mask, ramp, windows, tint, wall, near = painting()
    h, w = idx.shape
    if (w, h) != (width, height):
        raise SystemExit(f"art is {w}x{h}, the monitors want {width}x{height}")
    s = sky_state(when, lat, lon, weather)
    view = View(w, h, HORIZON, 90 * w / 320)
    star_mask = np.zeros((h, w), bool)
    sky = paint_sky(view, s, when, SEED, star_mask)
    # near the painted sun angle, the sky becomes the painting's own gradient
    k = float(np.clip(1 - abs(s.sun.elevation - EL_PAINT) / 5, 0, 1)) * (1 - s.cloudiness)
    sky = mix(sky, np.broadcast_to(ramp[:, None, :], sky.shape), k)

    relit = relight(pal, tint, s)
    city = relit[idx]
    lit = pal[idx]  # windows keep their painted glow while lit
    on = float(np.clip((s.darkness - 0.25) / 0.25, 0, 1))
    glass = relit[wall] * 0.62  # unlit: the pane, darker than the wall around it
    city = np.where(windows[..., None], mix(glass, lit, on), city)
    # far rows fade into this moment's horizon; the painting carries its own dusk haze
    away = float(np.clip(abs(s.sun.elevation - EL_PAINT) / 5, 0, 1))
    rows = np.arange(h, dtype=np.float32)
    fade = np.clip((HORIZON + 34 - rows) / 34, 0, 1)[:, None] ** 1.6 * 0.4 * away
    fade = np.where(near, 0, fade)
    fade = (fade * np.where(windows, 0.25 * (1 - on) + 0.15, 1.0))[..., None]  # lights cut through haze
    city = mix(city, np.broadcast_to(sky[HORIZON - 3][None, :, :], city.shape), fade)
    alt = np.where(on > 0.5, glass, lit)  # each window's other state, for the live wallpaper
    base = np.where(sky_mask[..., None], sky, city)
    wire_col = city[int(np.clip(20, 0, h - 1)), int(POLES[0])] * 0.75  # pole colour, a shade darker
    wires = cables(base, wire_col)

    cc = Canvas(w + 2 * CLOUD_MARGIN, h)
    draw_clouds(cc, view, s, when, SEED)
    clouds = shade_clouds(cc, s)

    open_sky = sky_mask & ~wires
    kind = np.zeros((h, w), np.uint8)
    kind[star_mask & open_sky] = FX_STAR
    kind[windows] = FX_WINDOW
    rnd = np.random.default_rng(SEED).integers(0, 256, (h, w), dtype=np.uint8)
    # a window is a few pixels; give each 3 x 2 cell one id so it switches whole
    cell = np.random.default_rng(SEED + 1).integers(0, 256, (h // 2 + 1, w // 3 + 1), dtype=np.uint8)
    rnd = np.where(windows, np.repeat(np.repeat(cell, 2, 0), 3, 1)[:h, :w], rnd)
    level = np.where(windows, int(on * 255), 0).astype(np.uint8)
    fx = np.dstack([kind, rnd, level, np.where(open_sky, 255, 0).astype(np.uint8)])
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
        "trunks": [],
        "train_y": -100,
        "train_on": False,
        "train_period": 240.0,
        "train_speed": 24.0,
        "precip_color": [0.7, 0.76, 0.88],
    }
    return Layers(
        base=np.dstack([np.clip(base, 0, 1), (~open_sky).astype(np.float32)]),
        clouds=clouds,
        leaves=np.zeros((h, w, 4), np.float32),
        fx=fx,
        alt=np.clip(np.where(windows[..., None], alt, 0), 0, 1),
        train=np.zeros((1, 1, 4), np.float32),
        params=params,
    )

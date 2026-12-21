"""Low-res paint buffer. Each pixel stores what the renderer needs to light it:

albedo, surface normal (view space: x right, y down, z toward the viewer),
depth (0 at the viewer .. 1 at the horizon), ambient occlusion, a tag, and
emissive data. Nothing here knows the time of day.
"""

import math

import numpy as np
from PIL import Image, ImageDraw

# tags
# PEAK catches alpenglow; TWIG sways by a pixel at most (leaves layer)
SKY, SOLID, FOLIAGE, GLASS, CLOUD, WIRE, GROUND, WATER, PEAK, TWIG = range(10)

# emissive kinds: what decides when a light is on (see render.light_state)
WINDOW, LAMP, VENDING, SIGN, BEACON = range(1, 6)

FRONT = (0.0, 0.0, 1.0)
UP = (0.0, -0.8, 0.6)


def rgb(c) -> np.ndarray:
    return np.asarray(c, dtype=np.float32) / 255


def norm(v):
    x, y, z = v
    m = math.sqrt(x * x + y * y + z * z) or 1.0
    return (x / m, y / m, z / m)


class Canvas:
    def __init__(self, width: int, height: int):
        self.w, self.h = width, height
        self.alb = np.zeros((height, width, 3), np.float32)
        self.nrm = np.zeros((height, width, 3), np.float32)
        self.nrm[..., 2] = 1
        self.depth = np.ones((height, width), np.float32)
        self.occ = np.ones((height, width), np.float32)
        self.tag = np.zeros((height, width), np.uint8)
        self.ekind = np.zeros((height, width), np.uint8)
        self.erand = np.zeros((height, width), np.float32)
        self.ecol = np.zeros((height, width, 3), np.float32)
        self.sun = np.ones((height, width), np.float32)  # 0 where something casts shade
        self.air = np.zeros((height, width), np.float32)  # share of horizon sky mixed in, for city layers
        self.air_x = np.zeros((height, width), np.int16)  # the column whose sky it takes: one per building
        self.puddle = np.zeros((height, width), bool)  # where rain collects on the ground
        self.lights = []  # (x, y, colour, radius): point lights that light the ground at night
        self.steady = np.zeros((height, width), bool)  # windows the live layer must not switch
        self.carry = 0.7  # how much better light carries through that air than walls do
        # drawing state
        self.z = 0.5
        self.t = SOLID
        self.a, self.ax = 0.0, 0  # air and air_x

    # -- core -------------------------------------------------------------

    def _region(self, x0, y0, x1, y1):
        x0, y0 = max(int(x0), 0), max(int(y0), 0)
        x1, y1 = min(int(x1), self.w), min(int(y1), self.h)
        if x0 >= x1 or y0 >= y1:
            return None
        return slice(y0, y1), slice(x0, x1)

    def _apply(self, region, mask, color, normal, occ, kind, rand, ecol, normals=None):
        ys, xs = region
        sel = (ys, xs)
        m = np.ones((ys.stop - ys.start, xs.stop - xs.start), bool) if mask is None else mask
        self.alb[sel][m] = rgb(color)
        if normals is not None:
            self.nrm[sel][m] = normals[m]
        else:
            self.nrm[sel][m] = norm(normal)
        self.depth[sel][m] = self.z
        self.occ[sel][m] = occ
        self.tag[sel][m] = self.t
        self.air[sel][m] = self.a
        self.air_x[sel][m] = self.ax
        self.ekind[sel][m] = kind
        self.erand[sel][m] = rand
        if kind:
            self.ecol[sel][m] = rgb(ecol)

    def _shape(self, bbox, draw_fn):
        x0, y0 = int(math.floor(bbox[0])), int(math.floor(bbox[1]))
        x1, y1 = int(math.ceil(bbox[2])) + 1, int(math.ceil(bbox[3])) + 1
        region = self._region(x0, y0, x1, y1)
        if not region:
            return None, None
        img = Image.new("L", (x1 - x0, y1 - y0), 0)
        draw_fn(ImageDraw.Draw(img), x0, y0)
        mask = np.asarray(img, dtype=bool)
        ys, xs = region
        return region, mask[ys.start - y0 : ys.stop - y0, xs.start - x0 : xs.stop - x0]

    # -- primitives -------------------------------------------------------

    def rect(self, x0, y0, x1, y1, color, normal=FRONT, occ=1.0, kind=0, rand=0.0, ecol=(0, 0, 0)):
        """Fill [x0, x1) x [y0, y1)."""
        region = self._region(round(x0), round(y0), round(x1), round(y1))
        if region:
            self._apply(region, None, color, normal, occ, kind, rand, ecol)

    def px(self, x, y, color, normal=FRONT, occ=1.0, kind=0, rand=0.0, ecol=(0, 0, 0)):
        self.rect(x, y, x + 1, y + 1, color, normal, occ, kind, rand, ecol)

    def poly(self, pts, color, normal=FRONT, occ=1.0, kind=0, rand=0.0, ecol=(0, 0, 0)):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        region, mask = self._shape(
            (min(xs), min(ys), max(xs), max(ys)),
            lambda d, ox, oy: d.polygon([(x - ox, y - oy) for x, y in pts], fill=255),
        )
        if region:
            self._apply(region, mask, color, normal, occ, kind, rand, ecol)
        return region, mask

    def line(self, pts, color, width=1, normal=FRONT):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        region, mask = self._shape(
            (min(xs) - width, min(ys) - width, max(xs) + width, max(ys) + width),
            lambda d, ox, oy: d.line([(x - ox, y - oy) for x, y in pts], fill=255, width=width),
        )
        if region:
            self._apply(region, mask, color, normal, 1.0, 0, 0.0, (0, 0, 0))

    def blob(self, cx, cy, rx, ry, color, rng=None, ragged=0.0, flat_below=None, occ=1.0):
        """Ellipse with sphere normals, so it shades like a ball of leaves or cloud.

        ragged > 0 chews the edge with noise; flat_below cuts it off at a y.
        """
        region = self._region(math.floor(cx - rx - 1), math.floor(cy - ry - 1), math.ceil(cx + rx + 2), math.ceil(cy + ry + 2))
        if not region:
            return
        ys, xs = region
        gy, gx = np.mgrid[ys, xs].astype(np.float32)
        u = (gx + 0.5 - cx) / max(rx, 0.5)
        v = (gy + 0.5 - cy) / max(ry, 0.5)
        d2 = u * u + v * v
        if ragged and rng is not None:
            d2 = d2 + (rng.random(d2.shape, dtype=np.float32) - 0.5) * ragged  # rng: numpy Generator
        mask = d2 <= 1
        if flat_below is not None:
            mask &= gy < flat_below
        if not mask.any():
            return
        nz = np.sqrt(np.clip(1 - u * u - v * v, 0.05, 1))
        normals = np.stack([u, v, nz], -1)
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
        self._apply(region, mask, color, FRONT, occ, 0, 0.0, (0, 0, 0), normals=normals)

    def fill(self, mask, colors, normal=FRONT, occ=1.0):
        """Paint a whole-canvas mask at once; colors is (H, W, 3) in 0..255 or one colour."""
        if np.ndim(colors) == 3:
            self.alb[mask] = np.asarray(colors, np.float32)[mask] / 255
        else:
            self.alb[mask] = rgb(colors)
        self.nrm[mask] = norm(normal)
        self.depth[mask] = self.z
        self.occ[mask] = occ
        self.tag[mask] = self.t
        self.air[mask] = self.a
        self.air_x[mask] = self.ax
        self.ekind[mask] = 0

    def curve(self, a, b, sag, color):
        """A hanging wire from a to b, one pixel thick and gap-free."""
        (x0, y0), (x1, y1) = a, b
        if x1 < x0:
            (x0, y0), (x1, y1) = (x1, y1), (x0, y0)
        prev = None
        for x in range(int(math.floor(x0)), int(math.ceil(x1)) + 1):
            t = (x - x0) / max(1e-6, x1 - x0)
            y = int(round(y0 + (y1 - y0) * t + sag * 4 * t * (1 - t)))
            if prev is not None and abs(y - prev) > 1:
                lo, hi = sorted((prev, y))
                self.rect(x, lo + 1, x + 1, hi, color)
            self.px(x, y, color)
            prev = y

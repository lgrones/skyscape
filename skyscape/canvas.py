"""Low-res paint buffer: albedo, depth layer and emissive data per pixel.

Shapes are drawn back to front. Nothing here knows about time of day; the
renderer lights these buffers afterwards, so one town can be lit for any sky.
"""

import numpy as np
from PIL import Image, ImageDraw

SKY, MOUNTAIN, FAR, BACK, MID, FRONT, STREET = range(7)

# Emissive kinds: what decides when a light is on (see render.light_state).
WINDOW, LAMP, VENDING, LANTERN, SHRINE, SHOPFRONT, KONBINI, SIGN = range(1, 9)


def rgb(c) -> np.ndarray:
    return np.asarray(c, dtype=np.float32) / 255


class Canvas:
    def __init__(self, width: int, height: int):
        self.w, self.h = width, height
        self.alb = np.zeros((height, width, 3), np.float32)
        self.layer = np.zeros((height, width), np.int8)
        self.ekind = np.zeros((height, width), np.uint8)
        self.erand = np.zeros((height, width), np.float32)
        self.ecol = np.zeros((height, width, 3), np.float32)
        self.cur = SKY

    def _region(self, x0, y0, x1, y1):
        x0, y0 = max(int(x0), 0), max(int(y0), 0)
        x1, y1 = min(int(x1), self.w), min(int(y1), self.h)
        if x0 >= x1 or y0 >= y1:
            return None
        return slice(y0, y1), slice(x0, x1)

    def _apply(self, region, mask, color, kind, rand, ecol):
        ys, xs = region
        sel = (ys, xs) if mask is None else None
        if mask is None:
            self.alb[ys, xs] = rgb(color)
            self.layer[ys, xs] = self.cur
            self.ekind[ys, xs] = kind
            self.erand[ys, xs] = rand
            if kind:
                self.ecol[ys, xs] = rgb(ecol)
            return sel
        self.alb[ys, xs][mask] = rgb(color)
        self.layer[ys, xs][mask] = self.cur
        self.ekind[ys, xs][mask] = kind
        self.erand[ys, xs][mask] = rand
        if kind:
            self.ecol[ys, xs][mask] = rgb(ecol)
        return sel

    def rect(self, x0, y0, x1, y1, color, kind=0, rand=0.0, ecol=(0, 0, 0)):
        """Fill [x0, x1) x [y0, y1)."""
        region = self._region(x0, y0, x1, y1)
        if region:
            self._apply(region, None, color, kind, rand, ecol)

    def px(self, x, y, color, kind=0, rand=0.0, ecol=(0, 0, 0)):
        self.rect(x, y, x + 1, y + 1, color, kind, rand, ecol)

    def _shape(self, bbox, draw_fn):
        x0, y0, x1, y1 = (int(np.floor(bbox[0])), int(np.floor(bbox[1])), int(np.ceil(bbox[2])) + 1, int(np.ceil(bbox[3])) + 1)
        region = self._region(x0, y0, x1, y1)
        if not region:
            return None, None
        img = Image.new("L", (x1 - x0, y1 - y0), 0)
        draw_fn(ImageDraw.Draw(img), x0, y0)
        mask = np.asarray(img, dtype=bool)
        ys, xs = region
        mask = mask[ys.start - y0 : ys.stop - y0, xs.start - x0 : xs.stop - x0]
        return region, mask

    def poly(self, pts, color, kind=0, rand=0.0, ecol=(0, 0, 0)):
        """Fill a polygon; returns (region, mask) so callers can texture it."""
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        region, mask = self._shape(
            (min(xs), min(ys), max(xs), max(ys)),
            lambda d, ox, oy: d.polygon([(x - ox, y - oy) for x, y in pts], fill=255),
        )
        if region:
            self._apply(region, mask, color, kind, rand, ecol)
        return region, mask

    def ellipse(self, x0, y0, x1, y1, color, kind=0, rand=0.0, ecol=(0, 0, 0)):
        region, mask = self._shape((x0, y0, x1, y1), lambda d, ox, oy: d.ellipse((x0 - ox, y0 - oy, x1 - ox, y1 - oy), fill=255))
        if region:
            self._apply(region, mask, color, kind, rand, ecol)
        return region, mask

    def line(self, pts, color, width=1):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        region, mask = self._shape(
            (min(xs) - width, min(ys) - width, max(xs) + width, max(ys) + width),
            lambda d, ox, oy: d.line([(x - ox, y - oy) for x, y in pts], fill=255, width=width),
        )
        if region:
            self._apply(region, mask, color, 0, 0.0, (0, 0, 0))

    def recolor(self, region, mask, row_fn):
        """Retexture a drawn shape: row_fn(row_index_from_top) -> color or None."""
        if region is None:
            return
        ys, xs = region
        for i in range(ys.stop - ys.start):
            color = row_fn(i, ys.start + i)
            if color is not None:
                self.alb[ys.start + i, xs][mask[i]] = rgb(color)

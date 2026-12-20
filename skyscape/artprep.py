"""Turn the 1920 x 360 painted panorama into a true 960 x 180 pixel grid.

GPT pixel art is soft: features straddle 2 x 2 blocks. Each block takes its
majority palette index; ties go to the colour that stands out most from the
surrounding blocks, so one-pixel cables and lone lit windows survive.

    python3 -m skyscape.artprep          # art/dusk.png -> art/dusk960.png
"""

import numpy as np
from PIL import Image

from .artwork import ART


def snap(src: Image.Image) -> Image.Image:
    idx = np.asarray(src)
    pal = np.asarray(src.getpalette()[: 3 * 256], np.float32).reshape(-1, 3)
    h, w = idx.shape[0] // 2, idx.shape[1] // 2
    blocks = idx[: h * 2, : w * 2].reshape(h, 2, w, 2).transpose(0, 2, 1, 3).reshape(h, w, 4)
    # context: mean colour of the 3 x 3 blocks around each block
    rgb = pal[idx[: h * 2, : w * 2]]
    mean = rgb.reshape(h, 2, w, 2, 3).mean(axis=(1, 3))
    pad = np.pad(mean, ((1, 1), (1, 1), (0, 0)), mode="edge")
    ctx = sum(pad[dy : dy + h, dx : dx + w] for dy in range(3) for dx in range(3)) / 9
    out = np.empty((h, w), np.uint8)
    for y in range(h):
        for x in range(w):
            vals, counts = np.unique(blocks[y, x], return_counts=True)
            top = vals[counts == counts.max()]
            if len(top) == 1:
                out[y, x] = top[0]
            else:
                out[y, x] = max(top, key=lambda i: float(np.abs(pal[i] - ctx[y, x]).sum()))
    img = Image.fromarray(out, "P")
    img.putpalette(src.getpalette())
    return img


def main():
    src = Image.open(ART / "dusk.png")
    snap(src).save(ART / "dusk960.png")
    print(ART / "dusk960.png")


if __name__ == "__main__":
    main()

"""Error Level Analysis (ELA).

Re-saves the image as JPEG at a known quality and measures the difference.
Regions that were edited / pasted from another source recompress differently
from the rest of the page and stand out statistically.
"""
import io

import cv2
import numpy as np
from PIL import Image

from utils import (block_reduce, content_flags, flag_clusters, grid_to_mask,
                   score_from_grid, stratified_z)


def run_ela(bgr, quality=90, block=32, z_thr=5.0):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=quality)
    buf.seek(0)
    resaved = np.asarray(Image.open(buf).convert("RGB"))
    diff = np.abs(rgb.astype(np.int16) - resaved.astype(np.int16)).max(axis=2).astype(np.float32)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    means = block_reduce(diff, block)
    flags = content_flags(gray, block)
    z = stratified_z(means, flags, min_scale=0.75)
    flagged = flag_clusters(z > z_thr, min_cells=3)

    grid = np.clip(z / (2 * z_thr), 0, 1) * flagged
    scale = max(np.percentile(diff, 99.5), 1.0)
    visual = np.clip(diff * (255.0 / scale), 0, 255).astype(np.uint8)
    return {
        "name": "ela",
        "score": score_from_grid(flagged),
        "mask": grid_to_mask(grid, bgr.shape, block),
        "visual": cv2.applyColorMap(visual, cv2.COLORMAP_INFERNO),
        "details": f"{int(flagged.sum())} of {flagged.size} blocks recompress abnormally",
    }

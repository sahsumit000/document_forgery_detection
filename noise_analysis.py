"""Noise-inconsistency analysis.

Every scanner / camera / renderer leaves a characteristic noise level. A patch
pasted from elsewhere, or content that was blurred/cleaned, usually has a
different noise level than the rest of the page.
"""
import cv2
import numpy as np

from utils import (block_reduce, content_flags, flag_clusters, grid_to_mask,
                   score_from_grid, stratified_z)


def run_noise(bgr, block=32, z_thr=3.0):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    resid = gray - cv2.GaussianBlur(gray, (0, 0), 1.2)
    resid[np.abs(resid) > 15] = 0  # ignore strong edges (text strokes)
    noise = np.sqrt(block_reduce(resid ** 2, block))
    flags = content_flags(gray, block)
    z = stratified_z(noise, flags, min_scale=0.25)
    flagged = flag_clusters(np.abs(z) > z_thr, min_cells=3)

    grid = np.clip(np.abs(z) / (2 * z_thr), 0, 1) * flagged
    vis = np.clip(noise / max(np.percentile(noise, 99), 1e-3) * 255, 0, 255).astype(np.uint8)
    vis = cv2.resize(vis, (noise.shape[1] * block, noise.shape[0] * block), interpolation=cv2.INTER_NEAREST)
    return {
        "name": "noise",
        "score": score_from_grid(flagged, full_at=0.008),
        "mask": grid_to_mask(grid, bgr.shape, block),
        "visual": cv2.applyColorMap(vis, cv2.COLORMAP_VIRIDIS),
        "details": f"{int(flagged.sum())} of {flagged.size} blocks have inconsistent noise",
    }

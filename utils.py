"""Shared helpers: loading documents, block statistics, robust outlier scoring."""
from pathlib import Path

import cv2
import numpy as np


def load_pages(path, dpi=150):
    """Return a list of BGR images: one for an image file, one per page for a PDF."""
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        import pymupdf as fitz  # PyMuPDF

        pages = []
        with fitz.open(str(p)) as doc:
            for page in doc:
                img = _page_scan(doc, page)
                if img is None:
                    pix = page.get_pixmap(dpi=dpi, alpha=False)
                    arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
                    if pix.n == 1:
                        img = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
                    else:
                        img = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
                pages.append(img)
        return pages
    img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return [img]


def _page_scan(doc, page):
    """If the page is essentially one embedded image (a scanned PDF), return it at native
    resolution so noise/compression traces are not destroyed by re-rendering."""
    area = page.rect.width * page.rect.height
    for info in page.get_image_info(xrefs=True):
        x0, y0, x1, y1 = info["bbox"]
        if info.get("xref") and (x1 - x0) * (y1 - y0) > 0.8 * area:
            data = doc.extract_image(info["xref"])["image"]
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                return img
    return None


def block_reduce(a, block, fn=np.mean):
    """Reduce a 2-D array to a grid of per-block values."""
    h, w = a.shape
    H, W = h // block, w // block
    if H == 0 or W == 0:
        raise ValueError("Image is smaller than one analysis block")
    a = a[: H * block, : W * block].reshape(H, block, W, block)
    return fn(a, axis=(1, 3))


def content_flags(gray, block, ink_std=12.0):
    """True for blocks that contain ink/texture, False for flat paper background."""
    return block_reduce(gray.astype(np.float32), block, np.std) > ink_std


def robust_z(x, min_scale):
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return (x - med) / max(1.4826 * mad, min_scale)


def stratified_z(values, flags, min_scale):
    """Robust z-score computed separately for ink blocks and blank-paper blocks."""
    z = np.zeros_like(values, dtype=np.float32)
    for f in (True, False):
        sel = flags == f
        if sel.sum() >= 8:
            z[sel] = robust_z(values[sel], min_scale)
    return z


def flag_clusters(cond, min_cells=2):
    """Keep only connected groups of flagged blocks (isolated blocks are usually noise)."""
    cond = cond.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cond, connectivity=8)
    out = np.zeros_like(cond, dtype=bool)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_cells:
            out[labels == i] = True
    return out


def score_from_grid(flagged, full_at=0.03):
    """Map the fraction of flagged blocks to 0-100 (3% of the page flagged => 100)."""
    return float(min(100.0, 100.0 * flagged.mean() / full_at))


def grid_to_mask(grid, shape, block):
    """Upsample a block grid (float 0-1) to a smooth full-size mask."""
    h, w = shape[:2]
    mask = np.zeros((h, w), np.float32)
    big = cv2.resize(grid.astype(np.float32), (grid.shape[1] * block, grid.shape[0] * block),
                     interpolation=cv2.INTER_NEAREST)
    mask[: big.shape[0], : big.shape[1]] = big[:h, :w]
    return cv2.GaussianBlur(mask, (0, 0), block / 4)

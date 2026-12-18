"""Copy-move (clone) detection using SIFT keypoints.

Matches the image against itself. If many keypoint pairs share the same
displacement vector, a region was probably duplicated (e.g. a stamp, a
signature, or digits copied over other content).
"""
from collections import Counter

import cv2
import numpy as np


def run_copy_move(bgr, min_matches=20, min_dist=90, ratio=0.6, bin_px=6):
    h, w = bgr.shape[:2]
    mask = np.zeros((h, w), np.float32)
    result = {"name": "copy_move", "score": 0.0, "mask": mask, "visual": None,
              "details": "no cloned regions found"}

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    kps, desc = cv2.SIFT_create(nfeatures=5000).detectAndCompute(gray, None)
    if desc is None or len(kps) < 20:
        result["details"] = "too few keypoints to analyse"
        return result

    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc, desc, k=3)
    seen, pairs = set(), []
    for m in knn:
        if len(m) < 3:
            continue
        a, b = m[1], m[2]  # m[0] is the keypoint matching itself
        if a.distance < ratio * b.distance:
            i, j = a.queryIdx, a.trainIdx
            key = (min(i, j), max(i, j))
            if key in seen:
                continue
            p1, p2 = np.array(kps[i].pt), np.array(kps[j].pt)
            if np.hypot(*(p2 - p1)) >= min_dist:
                seen.add(key)
                pairs.append((p1, p2))
    if not pairs:
        return result

    # Canonical displacement direction, then vote on quantised vectors.
    disp = []
    for p1, p2 in pairs:
        d = p2 - p1
        if d[0] < 0 or (d[0] == 0 and d[1] < 0):
            d = -d
        disp.append(d)
    disp = np.array(disp)
    bins = Counter(map(tuple, np.round(disp / bin_px).astype(int)))
    votes = {b: sum(bins.get((b[0] + dx, b[1] + dy), 0) for dx in (-1, 0, 1) for dy in (-1, 0, 1))
             for b in bins}
    best = max(votes, key=votes.get)
    centre = np.array(best) * bin_px
    keep = [k for k, d in enumerate(disp) if np.linalg.norm(d - centre) <= 2 * bin_px]
    count = len(keep)

    pts = np.array([pairs[k][0] for k in keep]) if keep else np.zeros((0, 2))
    spread = (pts.max(0) - pts.min(0)).max() if count else 0
    if count < min_matches or spread < 25:
        result["score"] = min(20.0, 20.0 * count / min_matches)
        result["details"] = f"best displacement cluster has only {count} matches"
        return result

    for k in keep:
        for p in pairs[k]:
            cv2.circle(mask, (int(p[0]), int(p[1])), 25, 1.0, -1)
    result["mask"] = cv2.GaussianBlur(mask, (0, 0), 8)
    result["score"] = float(min(100.0, 50.0 + 3.0 * (count - min_matches)))
    result["details"] = f"{count} keypoint pairs share displacement ~({centre[0]:.0f}, {centre[1]:.0f}) px"
    return result

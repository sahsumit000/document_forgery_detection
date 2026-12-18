"""Orchestrator: runs every analysis and writes the evidence images + JSON report."""
import json
from pathlib import Path

import cv2
import numpy as np

from copy_move import run_copy_move
from ela import run_ela
from metadata_check import check_metadata
from noise_analysis import run_noise
from scoring import combine
from utils import load_pages


def _overlay(bgr, masks):
    heat = np.max(np.stack(masks), axis=0)
    heat = np.clip(heat, 0, 1)
    red = np.zeros_like(bgr)
    red[:, :, 2] = 255
    a = (heat * 0.65)[:, :, None]
    out = (bgr * (1 - a) + red * a).astype(np.uint8)
    return out


def analyze(path, out_dir="results", block=32, save=True):
    path = Path(path)
    out = Path(out_dir)
    if save:
        out.mkdir(parents=True, exist_ok=True)

    meta = check_metadata(path)
    per_method = {"ela": 0.0, "copy_move": 0.0, "noise": 0.0}
    pages, artifacts = [], {}

    for i, img in enumerate(load_pages(path), start=1):
        res = [run_ela(img, block=block), run_copy_move(img), run_noise(img, block=block)]
        for r in res:
            per_method[r["name"]] = max(per_method[r["name"]], r["score"])
        overlay = _overlay(img, [r["mask"] for r in res])
        pages.append({"page": i, **{r["name"]: {"score": round(r["score"], 1), "details": r["details"]} for r in res}})
        artifacts[i] = {"overlay": overlay, "ela": res[0]["visual"], "noise": res[2]["visual"]}
        if save:
            stem = f"{path.stem}_p{i}"
            cv2.imwrite(str(out / f"{stem}_overlay.png"), overlay)
            cv2.imwrite(str(out / f"{stem}_ela.png"), res[0]["visual"])
            cv2.imwrite(str(out / f"{stem}_noise.png"), res[2]["visual"])

    scores = {**per_method, "metadata": meta["score"]}
    final, verdict = combine(scores)
    report = {
        "file": str(path), "risk_score": final, "verdict": verdict,
        "scores": {k: round(v, 1) for k, v in scores.items()},
        "metadata_findings": meta["findings"], "pages": pages,
    }
    if save:
        (out / f"{path.stem}_report.json").write_text(json.dumps(report, indent=2))
    return report, artifacts

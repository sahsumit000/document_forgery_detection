"""Command-line interface.

    python main.py samples/forged_splice.png
    python main.py samples/ --out results
    python main.py scan.pdf --json
"""
import argparse
import json
import sys
from pathlib import Path

from detector import analyze

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".pdf"}


def main():
    ap = argparse.ArgumentParser(description="Document Forgery Detection")
    ap.add_argument("path", help="image / PDF file, or a folder of them")
    ap.add_argument("--out", default="results", help="output folder (default: results)")
    ap.add_argument("--block", type=int, default=32, help="analysis block size in px (default: 32)")
    ap.add_argument("--json", action="store_true", help="print full JSON report")
    args = ap.parse_args()

    p = Path(args.path)
    files = sorted(f for f in p.iterdir() if f.suffix.lower() in EXTS) if p.is_dir() else [p]
    if not files:
        sys.exit("No supported files found.")

    print(f"{'FILE':32} {'RISK':>5}  {'ELA':>4} {'CLONE':>5} {'NOISE':>5} {'META':>4}  VERDICT")
    for f in files:
        try:
            rep, _ = analyze(f, args.out, args.block)
        except Exception as e:  # noqa: BLE001
            print(f"{f.name:32} ERROR: {e}")
            continue
        s = rep["scores"]
        print(f"{f.name[:32]:32} {rep['risk_score']:5.1f}  {s['ela']:4.0f} {s['copy_move']:5.0f} "
              f"{s['noise']:5.0f} {s['metadata']:4.0f}  {rep['verdict']}")
        if args.json:
            print(json.dumps(rep, indent=2))
    print(f"\nEvidence images and JSON reports saved in: {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()

# Document Forgery Detection

Detects signs of tampering in scanned documents, document photos and PDFs
(invoices, certificates, IDs, receipts, contracts). Everything lives in this one folder.

## Files

| File | Purpose |
|---|---|
| `main.py` | Command-line tool (single file or whole folder) |
| `app.py` | Streamlit web UI |
| `detector.py` | Runs all tests, writes evidence images + JSON |
| `ela.py` | Error Level Analysis (recompression differences) |
| `copy_move.py` | Cloned-region detection (SIFT keypoint matching) |
| `noise_analysis.py` | Noise-level inconsistency between regions |
| `metadata_check.py` | EXIF / PDF metadata and incremental-update checks |
| `scoring.py` | Weighted combination into a 0-100 risk score + verdict |
| `utils.py` | Loading (images + PDF pages), block statistics |
| `make_samples.py` | Creates a genuine and two forged test documents |

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python make_samples.py            # create demo files in samples/
python main.py samples            # analyse a folder
python main.py invoice.pdf --json # one file, full JSON
streamlit run app.py              # web interface
```

Output (in `results/`): `*_overlay.png` (suspicious areas in red), `*_ela.png`,
`*_noise.png`, `*_report.json`.

## How it works

1. **ELA** - re-saves the image as JPEG and measures the error. Pasted/edited
   regions recompress differently. Robust z-scores are computed per block, separately
   for ink and blank-paper blocks.
2. **Copy-move** - SIFT keypoints are matched against the same image; many matches
   sharing one displacement vector reveal a duplicated stamp, signature or digits.
3. **Noise analysis** - high-pass residual variance per block; spliced content
   usually has a different noise fingerprint.
4. **Metadata** - editing software in EXIF/PDF Producer, modified-after-created
   dates, multiple `%%EOF` markers (incremental saves).

Risk = 0.5 x weighted average + 0.5 x strongest single test.
Verdicts: <20 likely genuine, 20-45 review, 45-70 suspicious, >=70 likely forged.

## Limitations

* Indicators, not proof. Heavy recompression, resizing or screenshots erase most traces.
* Repetitive layouts (tables, repeated logos) can cause copy-move false positives.
* PDFs are rendered to images, so pixel tests are weaker on digitally generated
  PDFs; metadata and structure checks matter more there.
* Thresholds are tuned on synthetic samples; calibrate on your own genuine
  documents (see `ela.py`, `noise_analysis.py`, `copy_move.py`, `scoring.py`).

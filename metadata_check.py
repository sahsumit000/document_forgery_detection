"""Metadata / structure checks for images (EXIF) and PDFs."""
import re
from pathlib import Path

from PIL import Image

EDITORS = ["photoshop", "gimp", "canva", "paint.net", "pixlr", "snapseed", "lightroom",
           "picsart", "affinity", "illustrator", "coreldraw", "inkscape", "acrobat pro",
           "foxit phantom", "pdf-xchange editor", "sejda", "ilovepdf", "smallpdf", "pdfescape"]


def _hit(text):
    t = (text or "").lower()
    return next((e for e in EDITORS if e in t), None)


def _pdf_date(s):
    m = re.search(r"(\d{14})", str(s or ""))
    return m.group(1) if m else None


def check_image(path):
    findings, score = [], 0
    try:
        exif = Image.open(path).getexif()
    except Exception as e:  # noqa: BLE001
        return 0, [f"Could not read EXIF: {e}"]
    if not exif:
        return 10, ["No EXIF metadata (stripped or re-saved image) - common after editing, but also after sharing apps"]
    sw = str(exif.get(305, ""))
    if _hit(sw):
        score += 60
        findings.append(f"Edited with image-editing software: '{sw}'")
    elif sw:
        findings.append(f"Software tag: '{sw}'")
    sub = exif.get_ifd(0x8769) if hasattr(exif, "get_ifd") else {}
    modified, original = str(exif.get(306, "")), str(sub.get(36867, ""))
    if modified and original and modified != original:
        score += 25
        findings.append(f"File modified after capture (captured {original}, modified {modified})")
    return min(score, 100), findings or ["EXIF present, nothing unusual"]


def check_pdf(path):
    from pypdf import PdfReader

    findings, score = [], 0
    raw = Path(path).read_bytes()
    eofs = raw.count(b"%%EOF")
    if eofs > 1:
        score += 30
        findings.append(f"{eofs} %%EOF markers: file was saved with incremental updates (edited after creation)")
    try:
        info = PdfReader(path).metadata or {}
    except Exception as e:  # noqa: BLE001
        return score, findings + [f"Could not read PDF metadata: {e}"]
    for key in ("/Producer", "/Creator"):
        val = info.get(key)
        if val and _hit(str(val)):
            score += 50
            findings.append(f"{key[1:]} indicates an editor: '{val}'")
    c, m = _pdf_date(info.get("/CreationDate")), _pdf_date(info.get("/ModDate"))
    if c and m and m > c:
        score += 20
        findings.append(f"Modified after creation (created {c}, modified {m})")
    if not info:
        findings.append("No PDF metadata present")
    return min(score, 100), findings or ["PDF metadata present, nothing unusual"]


def check_metadata(path):
    ext = Path(path).suffix.lower()
    score, findings = check_pdf(path) if ext == ".pdf" else check_image(path)
    return {"name": "metadata", "score": float(score), "details": "; ".join(findings), "findings": findings}

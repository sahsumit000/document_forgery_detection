"""Generate a genuine synthetic invoice plus two tampered versions for testing.

    python make_samples.py   ->  samples/genuine.jpg
                                 samples/forged_splice.jpg     (amount overwritten)
                                 samples/forged_copymove.jpg   (stamp cloned)
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

rng = np.random.default_rng(7)
OUT = Path("samples")
OUT.mkdir(exist_ok=True)


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def build_invoice():
    img = Image.new("RGB", (1000, 1300), (246, 244, 238))
    d = ImageDraw.Draw(img)
    d.text((60, 50), "ACME TRADING CO.", fill=(20, 20, 60), font=font(46))
    d.text((60, 120), "INVOICE No. 2024-00871", fill=(40, 40, 40), font=font(28))
    d.text((60, 160), "Date: 12 March 2024", fill=(40, 40, 40), font=font(24))
    d.line((60, 215, 940, 215), fill=(60, 60, 60), width=3)
    items = [("Consulting services", "1,200.00"), ("Software licence", "850.00"),
             ("Hardware support", "430.00"), ("Training workshop", "600.00"),
             ("Travel expenses", "215.50")]
    y = 250
    for name, amt in items:
        d.text((60, y), name, fill=(30, 30, 30), font=font(26))
        d.text((760, y), amt, fill=(30, 30, 30), font=font(26))
        y += 70
    d.line((60, y, 940, y), fill=(60, 60, 60), width=2)
    d.text((560, y + 30), "TOTAL:", fill=(0, 0, 0), font=font(32))
    d.text((730, y + 30), "3,295.50", fill=(0, 0, 0), font=font(32))
    d.ellipse((120, 800, 360, 1040), outline=(30, 30, 190), width=6)
    d.text((165, 895), "APPROVED", fill=(30, 30, 190), font=font(30))
    d.text((60, 1180), "Thank you for your business.", fill=(80, 80, 80), font=font(22))
    arr = np.asarray(img).astype(np.float32) + rng.normal(0, 2.5, (1300, 1000, 3))  # scanner-like noise
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


genuine = build_invoice()
genuine.save(OUT / "genuine.jpg", quality=88)

# 1) Splice: overwrite the total with a patch rendered elsewhere (different noise level)
patch = Image.new("RGB", (190, 70), (246, 244, 238))
ImageDraw.Draw(patch).text((10, 10), "9,295.50", fill=(0, 0, 0), font=font(32))
pa = np.asarray(patch).astype(np.float32) + rng.normal(0, 7, (70, 190, 3))
patch = Image.fromarray(np.clip(pa, 0, 255).astype(np.uint8))
forged = Image.open(OUT / "genuine.jpg").copy()
forged.paste(patch, (715, 640))
forged.save(OUT / "forged_splice.jpg", quality=92)

# 2) Copy-move: clone the stamp to a second place on the page
cm = Image.open(OUT / "genuine.jpg").copy()
cm.paste(cm.crop((110, 790, 370, 1050)), (600, 800))
cm.save(OUT / "forged_copymove.jpg", quality=88)
print("Samples written to", OUT.resolve())

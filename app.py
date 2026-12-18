"""Web UI:  streamlit run app.py"""
import tempfile
from pathlib import Path

import cv2
import streamlit as st

from detector import analyze

st.set_page_config(page_title="Document Forgery Detection", layout="wide")
st.title("🕵️ Document Forgery Detection")
st.caption("Upload a scanned document, photo or PDF. Four independent tests are run: "
           "Error Level Analysis, copy-move detection, noise consistency and metadata.")

up = st.file_uploader("Document", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp", "pdf"])
block = st.sidebar.slider("Analysis block size (px)", 16, 64, 32, step=8)

if up:
    tmp = Path(tempfile.mkdtemp()) / up.name
    tmp.write_bytes(up.getvalue())
    with st.spinner("Analysing..."):
        report, art = analyze(tmp, save=False, block=block)

    c1, c2 = st.columns([1, 2])
    c1.metric("Risk score", f"{report['risk_score']} / 100")
    c1.subheader(report["verdict"])
    c2.write("**Per-test scores**")
    c2.bar_chart(report["scores"])

    st.write("**Metadata findings**")
    for f in report["metadata_findings"]:
        st.write("-", f)

    for i, a in art.items():
        st.divider()
        st.subheader(f"Page {i}")
        cols = st.columns(3)
        for col, (key, title) in zip(cols, [("overlay", "Suspicious regions (red)"),
                                            ("ela", "ELA map"), ("noise", "Noise map")]):
            col.image(cv2.cvtColor(a[key], cv2.COLOR_BGR2RGB), caption=title, use_container_width=True)
        with st.expander("Details"):
            st.json(report["pages"][i - 1])
st.sidebar.info("Results are indicators, not proof. Always confirm with the issuing source.")

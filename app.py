from pathlib import Path
from io import BytesIO
import hashlib
import json

import streamlit as st
from PIL import Image, UnidentifiedImageError
from src.faces import FaceEncoder
from src.predict import load_model, predict, predict_team, annotate, SIMILARITY_FLOOR

ROOT = Path(__file__).resolve().parent
# Theme styles are loaded from ui/theme.css.
st.set_page_config(page_title="CreaseVision | Cricket intelligence", page_icon="🏏", layout="wide")
st.markdown("<style>" + (ROOT / "ui/theme.css").read_text() + "</style>", unsafe_allow_html=True)


@st.cache_resource
def resources():
    return load_model(), FaceEncoder()


bundle, encoder = resources()
report = json.loads((ROOT / "reports/evaluation.json").read_text())
st.sidebar.markdown("""
<div class="cv-brand">
<svg viewBox="0 0 40 40" aria-hidden="true">
 <circle cx="20" cy="20" r="19" fill="#ae482e"/>
 <g fill="none" stroke="#ffe4c8" stroke-width="1.4" stroke-linecap="round">
  <path d="M11 5 Q27 19 29 35 M15 3 Q31 18 33 32"/>
  <path d="M13 10l5 -2 M17 15l5 -2 M20 20l5 -2 M23 25l5 -2 M25 30l5 -2"/>
 </g>
</svg><strong>CreaseVision</strong></div>
<div class="cv-brand-note">CRICKET VISION LAB</div>
""", unsafe_allow_html=True)
page = st.sidebar.radio("Workspace", ["Player identification", "Team photo scan", "Player library", "Model report"])
st.sidebar.divider()
st.sidebar.caption("Local inference · AIML project")

st.markdown("""
<div class="cv-hero">
<svg class="cv-ground" viewBox="0 0 250 160" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
 <g fill="none" stroke="#f7ab78" stroke-width="1.15">
  <g transform="rotate(-19 150 80)">
   <ellipse cx="150" cy="80" rx="128" ry="72"/>
   <ellipse cx="150" cy="80" rx="113" ry="62"/>
   <ellipse cx="150" cy="80" rx="98" ry="52"/>
   <ellipse cx="150" cy="80" rx="83" ry="43" stroke-dasharray="3 4"/>
   <rect x="140" y="48" width="20" height="64" rx="2"/>
   <path d="M135 59h30 M135 101h30 M146 55v8 M150 55v8 M154 55v8
            M146 97v8 M150 97v8 M154 97v8"/>
  </g>
 </g>
</svg>
<div class="cv-hero-copy"><div class="cv-kicker">CreaseVision / Computer Vision</div>
<h1>Cricket Vision Lab</h1>
<p>Explore player identification from individual portraits and team photographs.</p></div>
</div>
<div class="cv-meta"><span>YuNet detection</span><span>SFace embeddings</span>
<span>10 player classes</span><span>Local processing</span></div>
""", unsafe_allow_html=True)


def open_upload(upload):
    try:
        image = Image.open(upload)
        image.load()
        return image
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        st.error("This image could not be opened.")
        return None


if page == "Player identification":
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("01 · Choose a portrait")
        source = st.radio("Image source", ["Upload photo", "Held-out example"], horizontal=True)
        image = None
        if source == "Upload photo":
            upload = st.file_uploader("Single-person image", type=["jpg", "jpeg", "png", "webp"])
            if upload:
                image = open_upload(upload)
        else:
            sample = st.selectbox("Example image", report["test_files"])
            image = Image.open(ROOT / sample)
        if image is not None:
            st.image(image, width="stretch")
    with right:
        st.subheader("02 · Identification result")
        if image is None:
            st.info("Choose a photograph to run the model.")
        elif st.button("Identify player", type="primary"):
            try:
                with st.spinner("Extracting facial features…"):
                    result = predict(image, bundle, encoder)
                with st.container(border=True):
                    st.markdown('<div class="result-head">MODEL OUTPUT</div>', unsafe_allow_html=True)
                    if result["accepted"]:
                        st.markdown("### " + result["label"])
                    else:
                        st.warning("Uncertain match — below the similarity threshold.")
                    st.metric("Nearest reference similarity", f'{result["similarity"]:.3f}')
                    st.caption(f"Review threshold {SIMILARITY_FLOOR:.2f}. Similarity is not a probability.")
                    st.image(result["aligned"], caption="Aligned face used by SFace", width=112)
                st.markdown("#### Top model scores")
                for name, score in result["ranked"]:
                    st.write(name, f"{score:.1%}")
                    st.progress(score)
                st.caption("SVM scores are approximate and can be overconfident on unfamiliar faces.")
            except ValueError as exc:
                st.warning(str(exc))

elif page == "Team photo scan":
    st.subheader("Team photo scan")
    st.caption("Detect up to 20 faces, then review each suggested match against the numbered image.")
    source = st.radio("Team image source", ["Upload team photo", "Demo collage"], horizontal=True)
    image = None
    if source == "Upload team photo":
        upload = st.file_uploader("Photo with multiple people", type=["jpg", "jpeg", "png", "webp"])
        if upload:
            image = open_upload(upload)
    else:
        image = Image.open(ROOT / "examples/team_demo.png")
        st.caption("The demo is a collage of four held-out portraits.")
    if image is not None:
        key = hashlib.sha256(image.convert("RGB").tobytes() + str(image.size).encode()).hexdigest()
        if st.button("Scan team photo", type="primary"):
            with st.spinner("Detecting and comparing faces…"):
                results, count = predict_team(image, bundle, encoder)
                st.session_state["team_scan"] = (key, results, count)
        saved = st.session_state.get("team_scan")
        if saved and saved[0] == key:
            _, results, count = saved
            if not count:
                st.warning("No clear faces detected. Try a sharper, well-lit photo.")
                st.image(image, width="stretch")
            else:
                if count > len(results):
                    st.warning(f"Showing the first {len(results)} of {count} detected faces.")
                a,b,c = st.columns(3)
                a.metric("Faces detected", count)
                b.metric("Suggested matches", sum(r["accepted"] for r in results))
                c.metric("Needs review", sum(not r["accepted"] for r in results))
                marked = annotate(image, results)
                st.image(marked, caption="Green marks suggested matches. Amber marks uncertain faces.", width="stretch")
                output = BytesIO()
                marked.save(output, format="PNG")
                st.download_button("Download annotated image", output.getvalue(), "creasevision-scan.png", "image/png")
                st.markdown("#### Face-by-face results")
                for start in range(0, len(results), 4):
                    for col, result in zip(st.columns(4), results[start:start+4]):
                        with col.container(border=True):
                            st.image(result["aligned"], width="stretch")
                            st.caption(f'FACE {result["number"]:02d}')
                            st.markdown("**" + (result["label"] if result["accepted"] else "Uncertain match") + "**")
                            st.write(f'Similarity {result["similarity"]:.3f}')
                            st.caption(f'Top suggestion · {result["ranked"][0][1]:.1%} model score')
        else:
            st.image(image, width="stretch")

elif page == "Player library":
    st.subheader("Player library")
    st.caption("Browse the selected source photographs.")
    player = st.selectbox("Player", bundle["players"])
    paths = sorted((ROOT / "data/players" / player).glob("*"))
    st.write(f"{len(paths)} source images")
    for start in range(0, len(paths), 4):
        for col, path in zip(st.columns(4), paths[start:start+4]):
            col.image(str(path), caption=path.name, width="stretch")
else:
    st.subheader("Model report")
    a,b,c = st.columns(3)
    a.metric("Grouped holdout accuracy", f'{report["accuracy"]:.1%}')
    b.metric("Training images", report["train_images"])
    c.metric("Holdout images", report["test_images"])
    st.write(f'{len(report["players"])} players · {report["skipped_images"]} images skipped')
    st.caption(report["split"])
    st.markdown("#### Per-player results")
    rows = [{"Player": name, "Precision": round(report["classification_report"][name]["precision"], 3),
             "Recall": round(report["classification_report"][name]["recall"], 3),
             "F1": round(report["classification_report"][name]["f1-score"], 3),
             "Images": int(report["classification_report"][name]["support"])}
            for name in report["players"]]
    st.dataframe(rows, width="stretch", hide_index=True)
    st.warning("This small holdout contains known players only. Similar source photos may inflate results. Performance on strangers is unmeasured.")
    st.markdown("#### Confusion matrix")
    st.caption("Rows are actual players, columns are predicted players.")
    import pandas as pd
    st.dataframe(pd.DataFrame(report["confusion_matrix"], index=report["players"], columns=report["players"]), width="stretch")

st.caption("Use photographs you have permission to process. Images are handled locally by this app.")

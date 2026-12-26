from datetime import datetime
from pathlib import Path
import hashlib

import pandas as pd
import streamlit as st
from core import decode, quality, queue, FRUITS, LABELS
from inference import load_run, predict, gradcam

st.set_page_config(page_title="Smart Shelf AI", page_icon="🍏", layout="wide")
st.markdown("""<style>
h1,h2,h3 {letter-spacing:-.035em;color:#14532d}
[data-testid="stMetric"] {background:#eff8f2;border-radius:16px;padding:16px}
.block-container {max-width:1120px;padding-top:3.8rem}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def cached(folder, stamp):
    return load_run(folder)


st.sidebar.title("🍏 Smart Shelf AI")
st.sidebar.caption("SSUET   /   SE-314L   •   SECTION C")
page = st.sidebar.radio("Workspace", ["Scanner", "Dashboard", "Smart Shelf", "History", "Model analytics", "About"])
runs = sorted([f.parent for f in Path("runs").glob("*/metadata.json")],
              key=lambda d: (d / "metadata.json").stat().st_mtime_ns, reverse=True)
model = None
meta = {"fruits": FRUITS, "threshold": .7}
folder = None
stamp = ()
if runs:
    folder = st.sidebar.selectbox("Frozen run", runs, format_func=lambda p: p.name)
    try:
        stamp = tuple((folder / name).stat().st_mtime_ns for name in ("metadata.json", "shelf.keras"))
        model, meta = cached(folder, stamp)
    except Exception as exc:
        st.error(f"Could not load this run. Check the ML installation and files. {exc}")
if model is None:
    st.sidebar.info("Preview mode · No predictions")
else:
    st.sidebar.success(f"Model ready · {meta['threshold']:.0%} cutoff")
st.sidebar.caption("Session only. Export history before closing this tab.")
rows = st.session_state.setdefault("rows", [])
pending, retakes = queue(rows), queue(rows, True)
st.caption("FRUIT INSPECTION   /   " + page.upper())

if page == "Scanner":
    st.title("Check a fruit")
    st.write("Frame one fruit in even light. Choose its name for your records.")
    if model is None:
        st.info("Preview mode lets you check photos and lighting. Train and freeze a model to enable classification. See README.md.")
    left, right = st.columns(2, gap="large")
    with left:
        fruit = st.selectbox("Fruit", meta["fruits"], format_func=str.title)
        source = st.radio("Source", ["Upload", "Camera"], horizontal=True)
        if source == "Camera":
            st.caption("Camera blocked? Switch to Upload.")
            photo = st.camera_input("Capture one fruit")
        else:
            photo = st.file_uploader("JPEG or PNG · 8 MB · 16 MP maximum", type=["jpg","jpeg","png"])
        threshold = st.slider("Minimum score", .34, 1., meta["threshold"], .01,
                              key=f"threshold-{folder}", disabled=model is None)
        if threshold != meta["threshold"]:
            st.caption("Session override. The frozen model cutoff stays unchanged.")
    with right, st.container(border=True):
        st.subheader("Inspection")
        if not photo:
            st.write("Add a photo to preview the model input and check image quality.")
        else:
            raw = photo.getvalue()
            try:
                x = decode(raw)
            except Exception as exc:
                st.error(f"Cannot read this photo. {exc}")
            else:
                st.image(x, width=224, caption="224 × 224 RGB")
                for message in quality(x):
                    st.warning(message)
                key = (hashlib.sha256(raw).digest(), fruit, threshold, folder, stamp)
                if st.button("Analyse fruit", type="primary", disabled=model is None):
                    try:
                        label, tip, scores = predict(model, x, threshold)
                    except Exception as exc:
                        st.error(f"Prediction failed. {exc}")
                        st.session_state.pop("last", None)
                    else:
                        row = dict(item=f"S{len(rows)+1:04}", time=datetime.now().isoformat(timespec="seconds"),
                                   fruit=fruit, result=label, top_score=max(scores), threshold=threshold,
                                   run=folder.name, reviewed=False, **dict(zip(LABELS, scores)))
                        rows.append(row)
                        st.session_state.last = (key, row, tip, scores)
                last = st.session_state.get("last")
                if model is not None and last and last[0] == key:
                    _, row, tip, scores = last
                    st.subheader(f"{row['item']} · {row['result']}")
                    st.write(tip)
                    for name, score in zip(LABELS, scores):
                        st.progress(score, text=f"{name}   {score:.1%}")
                    if st.checkbox("Show Grad-CAM"):
                        try:
                            index = scores.index(max(scores))
                            overlay = gradcam(model, x, index)
                            if overlay is None:
                                st.info("No positive activation for this image.")
                            else:
                                st.image(overlay, width=224, caption=f"Influence on {LABELS[index]} · brighter regions contributed more")
                                st.caption("The overlay can highlight background cues. It does not locate decay.")
                        except Exception as exc:
                            st.warning(f"Heatmap unavailable. {exc}")
    st.caption("A photo cannot establish food safety. Unrelated objects may receive high scores.")

elif page == "Dashboard":
    st.title("Session overview")
    for col, (name, value) in zip(st.columns(4), [("Scans", len(rows)), ("To inspect", len(pending)),
                                                 ("Retakes", len(retakes)), ("Reviewed", sum(r["reviewed"] for r in rows))]):
        col.metric(name, value)
    if rows:
        table = pd.DataFrame(rows)
        selection = st.multiselect("Filter chart by fruit", sorted(table.fruit.unique()))
        if selection:
            table = table[table.fruit.isin(selection)]
        st.bar_chart(pd.crosstab(table.fruit, table.result).reindex(columns=LABELS+["Uncertain"], fill_value=0),
                     color=["#188550","#D8900C","#CE4444","#778395"])
        st.caption("Counts include repeat scans and all model runs in this session.")
    else:
        st.info("Complete a scan to see the breakdown by fruit.")

elif page == "Smart Shelf":
    st.title("Smart Shelf")
    for title, items in [("Inspect first", pending), ("Retake photo", retakes)]:
        st.subheader(title)
        if not items:
            st.caption("No pending items.")
        for row in items:
            a, b = st.columns([3, 1])
            a.write(f"**{row['item']} · {row['fruit'].title()}**  ·  {row['result']}  ·  {row['top_score']:.1%}")
            if b.button("Reviewed", key=row["item"]):
                row["reviewed"] = True
                st.rerun()
    st.caption("Review closes a task. The original result stays in History. Retakes create new scan IDs.")

elif page == "History":
    st.title("Scan history")
    if rows:
        fields = ["item", "time", "fruit", "result", "top_score", "threshold", "run", "reviewed", *LABELS]
        table = pd.DataFrame(rows).reindex(columns=fields)
        st.dataframe(table, hide_index=True)
        st.download_button("Export CSV", table.to_csv(index=False), "inspections.csv", "text/csv")
        if st.button("Clear session history"):
            rows.clear()
            st.session_state.pop("last", None)
            st.rerun()
    else:
        st.info("No scans this session. Photos are excluded from the CSV.")

elif page == "Model analytics":
    st.title("Model analytics")
    if model is None:
        st.info("No frozen model is loaded. Training creates learning curves and validation results.")
    else:
        st.image(str(folder / "learning.png")) if (folder / "learning.png").exists() else st.caption("Learning plot unavailable.")
        for file, title in [("cutoffs.csv", "Validation cutoffs"), ("test.csv", "Held-out test · before cutoff")]:
            if (folder / file).exists():
                st.subheader(title)
                st.dataframe(pd.read_csv(folder / file), hide_index=True)
        if (folder / "confusion.png").exists():
            st.image(str(folder / "confusion.png"))
        else:
            st.caption("Test results pending. Run the final evaluation once after freezing.")
else:
    st.title("About Smart Shelf AI")
    st.write("Muhammad Ahmed Rao · NASIR UDDIN MEHMOOD")
    st.write("MobileNetV2 uses a single RGB image to score three visual conditions. The manual fruit tag is excluded from inference. A low top score prompts a retake.")
    st.write("Prioritising inspections may help reduce waste. Measuring that effect requires recording what was actually discarded.")
    st.markdown("[FDA produce handling guidance](https://www.fda.gov/food/buy-store-serve-safe-food/selecting-and-serving-produce-safely)")

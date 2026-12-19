"""Vision AI Studio - Streamlit front-end for the CUB-200-2011 project (Team 14).

Run from the project root:
    streamlit run app.py
"""

import html
import sys
import time
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import inference as inf  # noqa: E402

st.set_page_config(page_title="Vision AI Studio", page_icon="✦", layout="wide",
                   initial_sidebar_state="expanded")

TASKS = {
    "classification": {"title": "Image Classification", "icon": "🔍",
                       "desc": "Identify the bird species (200 classes) with a fine-tuned ResNet-18.",
                       "train": "python -m src.cli train --task classification --config configs/cls_resnet18.yaml"},
    "colorization": {"title": "Image Colorization", "icon": "🎨",
                     "desc": "Turn the image into grayscale, then bring the colours back with a U-Net.",
                     "train": "python -m src.cli train --task colorization --config configs/color.yaml"},
    "caption": {"title": "Image Captioning", "icon": "✍️",
                "desc": "Describe the bird in a sentence with a Transformer decoder.",
                "train": "python -m src.cli train --task caption --config configs/caption.yaml"},
}
RUN_ALL = "Run all available tasks"

# --------------------------------------------------------------------------- style
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [data-testid="stAppViewContainer"], .stMarkdown, .stMarkdown *, button, label, input, textarea {
    font-family: 'Inter', sans-serif;
}
.stApp { background: #0b1020; color: #f4f5ff; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: #11182b; border-right: 1px solid #28334e; }
.main .block-container { max-width: 1350px; padding: 2.2rem 3rem 3rem; }
footer { visibility: hidden; }
hr { border-color: #28334e; }

.hero { background: linear-gradient(115deg, #202b4b 0%, #39265d 100%); border: 1px solid #485078;
        border-radius: 24px; padding: 34px 40px; margin-bottom: 26px; box-shadow: 0 12px 35px rgba(0,0,0,.22); }
.hero-tag { color: #d0baff; font-size: 12px; font-weight: 700; letter-spacing: 2px; text-transform: uppercase; }
.hero h1 { color: #fff; font-size: 36px; font-weight: 800; margin: 10px 0; padding: 0; }
.hero p { color: #d0d4e8; font-size: 16px; margin: 0; }

.section-title { font-size: 20px; font-weight: 700; color: #f4f2ff; margin: 8px 0 14px; }
.step { display:inline-block; background:#7655e8; color:#fff; border-radius:50%; width:26px; height:26px;
        line-height:26px; text-align:center; font-size:13px; font-weight:700; margin-right:10px; }

.card { background: #151e34; border: 1px solid #303d5d; border-radius: 18px; padding: 20px 22px; height: 100%; }
.card h3 { color: #d6c5ff; font-size: 17px; margin: 0 0 8px; }
.card p { color: #aeb9d2; font-size: 13px; line-height: 1.6; margin: 0; }
.card .icon { font-size: 26px; margin-bottom: 8px; }

.badge { display:inline-block; border-radius: 20px; padding: 3px 10px; font-size: 11px; font-weight: 700; }
.badge.ok { background:#1d3b33; color:#86efc1; border:1px solid #2f6b58; }
.badge.no { background:#422d35; color:#ffbdc5; border:1px solid #70404c; }

.result-card { background:#141d32; border:1px solid #303d5d; border-radius:18px; padding:22px 26px; margin-bottom:18px; }
.result-head { color:#d6c5ff; font-size:13px; font-weight:700; letter-spacing:1.5px; text-transform:uppercase; margin-bottom:10px; }
.big { color:#fff; font-size:30px; font-weight:800; line-height:1.2; }
.conf { color:#a8f0cd; font-size:15px; font-weight:600; margin-top:4px; }
.caption-text { color:#fff; font-size:24px; font-weight:600; line-height:1.45; }
.muted { color:#8f9bb8; font-size:12px; }

.bar-row { display:flex; align-items:center; gap:12px; margin:9px 0; }
.bar-label { width:230px; color:#dce1f2; font-size:14px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.bar-track { flex:1; background:#1f2a46; border-radius:10px; height:12px; overflow:hidden; }
.bar-fill { height:100%; border-radius:10px; background:linear-gradient(90deg,#7655e8,#a05be9); }
.bar-pct { width:58px; text-align:right; color:#aeb9d2; font-size:13px; font-variant-numeric: tabular-nums; }

div[data-testid="stFileUploader"] section { background:#151e34; border:1px dashed #7868a9; border-radius:16px; }
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(100deg, #7655e8, #a05be9); color:#fff; border:0; border-radius:12px;
    padding: 10px 22px; font-weight:700; min-height:46px; }
.stButton > button:hover, .stDownloadButton > button:hover { border:1px solid #d6c5ff; color:#fff; }
.stButton > button:disabled { background:#2a3350; color:#7b86a4; }
div[data-testid="stImage"] img { border-radius: 14px; }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- helpers
def show_image(img, caption=None):
    """st.image that works on old and new Streamlit versions."""
    try:
        st.image(img, caption=caption, width="stretch")
    except TypeError:
        st.image(img, caption=caption, use_container_width=True)


def bar_rows(items):
    rows = []
    for name, p in items:
        rows.append(
            f'<div class="bar-row"><div class="bar-label">{html.escape(name)}</div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{max(p * 100, 0.8):.1f}%"></div></div>'
            f'<div class="bar-pct">{p * 100:.1f}%</div></div>')
    return "".join(rows)


def png_bytes(img: Image.Image) -> bytes:
    import io
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@st.cache_resource(show_spinner="Loading classification model…")
def get_classifier():
    return inf.load_classifier()


@st.cache_resource(show_spinner="Loading colorization model…")
def get_colorizer():
    return inf.load_colorizer()


@st.cache_resource(show_spinner="Loading captioning model…")
def get_captioner():
    return inf.load_captioning()


def run_task(task: str, image: Image.Image, topk: int, beam: int):
    """Runs one task and returns (result, seconds)."""
    t0 = time.time()
    if task == "classification":
        model, names = get_classifier()
        result = inf.classify(model, names, image, topk=topk)
    elif task == "colorization":
        result = inf.colorize(get_colorizer(), image)
    else:
        model, vocab, cfg = get_captioner()
        result = inf.caption(model, vocab, cfg, image, beam_size=beam)
    return result, time.time() - t0


# --------------------------------------------------------------------------- sidebar
status = inf.checkpoint_status()
with st.sidebar:
    st.markdown("<h2 style='color:#d6c5ff;margin-bottom:0'>✦ Vision AI</h2>", unsafe_allow_html=True)
    st.caption("MULTIMODAL DEEP LEARNING")
    st.divider()
    page = st.radio("NAVIGATION", ["Studio", "About Project"])
    st.divider()

    st.markdown("**MODEL STATUS**")
    for key, info in TASKS.items():
        ready = status[key]["ready"]
        st.markdown(f'{info["icon"]} {info["title"]}<br>'
                    f'<span class="badge {"ok" if ready else "no"}">{"READY" if ready else "CHECKPOINT MISSING"}</span>',
                    unsafe_allow_html=True)
        st.write("")

    st.divider()
    st.markdown("**SETTINGS**")
    topk = st.slider("Classification: top-k species", 1, 10, 5)
    beam = st.slider("Captioning: beam size (1 = greedy)", 1, 5, 3)
    st.divider()
    st.caption(f"Running on: **{inf.get_device().type.upper()}**")
    st.caption("CUB-200-2011 · Team 14 · Deep Learning 2026")


# --------------------------------------------------------------------------- studio
if page == "Studio":
    st.markdown("""
    <div class="hero">
        <div class="hero-tag">TEAM 14 · DEEP LEARNING PROJECT</div>
        <h1>Vision AI Studio ✦</h1>
        <p>Upload a bird photo, pick a task, and let the trained models do the work:
        classify the species, restore its colours, or describe it in words.</p>
    </div>
    """, unsafe_allow_html=True)

    cols = st.columns(3, gap="medium")
    for col, (key, info) in zip(cols, TASKS.items()):
        with col:
            st.markdown(f'<div class="card"><div class="icon">{info["icon"]}</div>'
                        f'<h3>{info["title"]}</h3><p>{info["desc"]}</p></div>', unsafe_allow_html=True)
    st.write("")

    left, right = st.columns([1, 1], gap="large")

    # ---- step 1 + 2: image and task
    with left:
        st.markdown('<div class="section-title"><span class="step">1</span>Upload an image</div>',
                    unsafe_allow_html=True)
        uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"],
                                    label_visibility="collapsed")
        if st.button("🎲 Or try a random bird from the test set"):
            sample = inf.random_test_sample()
            if sample is None:
                st.warning("No processed test set found (run `python -m src.data.preprocessing` first).")
            else:
                st.session_state["sample"] = sample

        st.write("")
        st.markdown('<div class="section-title"><span class="step">2</span>What should the model do?</div>',
                    unsafe_allow_html=True)
        options = [info["title"] for info in TASKS.values()] + [RUN_ALL]
        choice = st.radio("Task", options, label_visibility="collapsed")

    # ---- resolve the current image
    image, image_key, truth = None, None, None
    if uploaded is not None:
        image = inf.prepare_image(Image.open(uploaded))
        image_key = ("upload", uploaded.name, uploaded.size)
    elif st.session_state.get("sample"):
        s = st.session_state["sample"]
        image = inf.prepare_image(Image.open(s["path"]))
        image_key, truth = ("sample", str(s["path"])), s["species"]

    if st.session_state.get("image_key") != image_key:  # new image -> forget old results
        st.session_state["image_key"] = image_key
        st.session_state["results"] = {}

    with right:
        st.markdown('<div class="section-title"><span class="step">3</span>Preview</div>', unsafe_allow_html=True)
        if image is not None:
            show_image(image)
            st.caption(f"{image.width} × {image.height} px" + (f" · true species: **{truth}**" if truth else ""))
        else:
            st.markdown('<div class="card" style="min-height:260px;display:flex;flex-direction:column;'
                        'justify-content:center;align-items:center;text-align:center">'
                        '<div style="font-size:48px">🖼️</div><h3>Your image will appear here</h3>'
                        '<p>Upload a photo or try a random test bird.</p></div>', unsafe_allow_html=True)

    # ---- run
    if choice == RUN_ALL:
        selected = [k for k in TASKS if status[k]["ready"]]
    else:
        selected = [k for k, v in TASKS.items() if v["title"] == choice]
    missing = [k for k in selected if not status[k]["ready"]]

    st.write("")
    run = st.button("✦ Run", disabled=image is None or not selected, type="primary")

    if image is not None and choice != RUN_ALL and missing:
        k = missing[0]
        st.error(f"The **{TASKS[k]['title']}** checkpoint is missing: `{status[k]['path'].relative_to(inf.ROOT)}`. "
                 f"Train it first:")
        st.code(TASKS[k]["train"], language="powershell")
    if choice == RUN_ALL and not selected:
        st.error("No trained checkpoints were found in `outputs/checkpoints/`.")

    if run and image is not None:
        for task in [k for k in selected if k not in missing]:
            with st.spinner(f"Running {TASKS[task]['title']}…"):
                try:
                    st.session_state["results"][task] = run_task(task, image, topk, beam)
                except Exception as exc:  # show the problem instead of crashing the page
                    st.session_state["results"][task] = (exc, 0.0)

    # ---- results
    results = st.session_state.get("results", {})
    if results:
        st.divider()
        st.markdown('<div class="section-title">Results</div>', unsafe_allow_html=True)

    for task in TASKS:
        if task not in results:
            continue
        result, secs = results[task]
        info = TASKS[task]
        if isinstance(result, Exception):
            st.error(f"{info['title']} failed: {result}")
            continue

        if task == "classification":
            name, p = result[0]
            verdict = ""
            if truth:
                verdict = " ✅ correct" if name.lower() == truth.lower() else f" ❌ true species: {html.escape(truth)}"
            st.markdown(
                f'<div class="result-card"><div class="result-head">{info["icon"]} {info["title"]}</div>'
                f'<div class="big">{html.escape(name)}</div>'
                f'<div class="conf">{p * 100:.1f}% confidence{verdict}</div><br>'
                f'{bar_rows(result)}<div class="muted">Top-{len(result)} predictions · {secs:.2f}s</div></div>',
                unsafe_allow_html=True)

        elif task == "colorization":
            gray, color = result
            st.markdown(f'<div class="result-head" style="margin-top:8px">{info["icon"]} {info["title"]}</div>',
                        unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            with c1:
                show_image(gray, "Grayscale input")
            with c2:
                show_image(color, "Colorized by the model")
            with c3:
                show_image(image, "Original")
            st.download_button("⬇ Download colorized image", png_bytes(color), "colorized.png", "image/png")
            st.markdown(f'<div class="muted" style="margin-bottom:18px">{secs:.2f}s</div>', unsafe_allow_html=True)

        else:
            st.markdown(
                f'<div class="result-card"><div class="result-head">{info["icon"]} {info["title"]}</div>'
                f'<div class="caption-text">“{html.escape(result)}”</div>'
                f'<div class="muted" style="margin-top:10px">Beam size {beam} · {secs:.2f}s</div></div>',
                unsafe_allow_html=True)

# --------------------------------------------------------------------------- about
else:
    st.markdown("""
    <div class="hero">
        <div class="hero-tag">ABOUT THE PROJECT</div>
        <h1>Vision AI Studio ✦</h1>
        <p>A multimodal deep learning application built around the CUB-200-2011 bird dataset.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Tasks")
    st.markdown("""
- **Image Classification:** fine-tuned ImageNet ResNet-18 predicts one of 200 bird species.
- **Image Colorization:** a ResNet-18 U-Net predicts the Lab *a/b* colour channels from the lightness channel.
- **Image Captioning:** the frozen ResNet-18 encoder feeds 49 visual tokens to a 3-layer Transformer decoder
  that generates the description word by word (greedy or beam search).
""")
    st.markdown("### Dataset")
    st.write("CUB-200-2011 · 200 bird categories · 10 captions per image (`Multimodal-Fatima/CUB_train` & `CUB_test`).")
    st.markdown("### Team")
    st.write("Team 14 · Faculty of Engineering, Ain Shams University")

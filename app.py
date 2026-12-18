
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="Vision AI Studio",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- STYLE ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

* { font-family: 'Inter', sans-serif; }

.stApp {
    background: #0b1020;
    color: #f4f5ff;
}

[data-testid="stSidebar"] {
    background: #11182b;
    border-right: 1px solid #28334e;
}

[data-testid="stSidebar"] .block-container {
    padding-top: 2rem;
}

.main .block-container {
    max-width: 1450px;
    padding: 2.5rem 3rem;
}

.hero {
    background: linear-gradient(115deg, #202b4b 0%, #39265d 100%);
    border: 1px solid #485078;
    border-radius: 24px;
    padding: 38px 42px;
    margin-bottom: 30px;
    box-shadow: 0 12px 35px rgba(0,0,0,.22);
}

.hero-tag {
    color: #d0baff;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero h1 {
    color: white;
    font-size: 38px;
    font-weight: 800;
    margin: 12px 0;
}

.hero p {
    color: #d0d4e8;
    font-size: 16px;
    margin: 0;
}

.section-title {
    font-size: 21px;
    font-weight: 700;
    color: #f4f2ff;
    margin: 25px 0 16px;
}

.task-card {
    background: #151e34;
    border: 1px solid #303d5d;
    border-radius: 18px;
    padding: 22px;
    min-height: 150px;
}

.task-icon {
    font-size: 25px;
    margin-bottom: 12px;
}

.task-card h3 {
    color: #d6c5ff;
    font-size: 17px;
    margin: 0 0 9px;
}

.task-card p {
    color: #aeb9d2;
    font-size: 13px;
    line-height: 1.6;
}

.panel {
    background: #141d32;
    border: 1px solid #303d5d;
    border-radius: 18px;
    padding: 22px;
    min-height: 180px;
}

.panel-title {
    color: #e7e1ff;
    font-size: 17px;
    font-weight: 700;
    margin-bottom: 15px;
}

.status {
    display: inline-block;
    background: #422d35;
    color: #ffbdc5;
    border: 1px solid #70404c;
    border-radius: 20px;
    padding: 5px 11px;
    font-size: 11px;
    font-weight: 700;
}

div[data-testid="stFileUploader"] {
    background: #151e34;
    border: 1px dashed #7868a9;
    border-radius: 16px;
    padding: 15px;
}

.stButton > button {
    background: linear-gradient(100deg, #7655e8, #a05be9);
    color: white;
    border: 0;
    border-radius: 12px;
    padding: 12px 22px;
    font-weight: 700;
    min-height: 48px;
}

.stButton > button:hover {
    border: 1px solid #d6c5ff;
    color: white;
}

.stRadio label, .stSelectbox label {
    color: #dce1f2 !important;
}

div[data-testid="stImage"] img {
    border-radius: 14px;
}

hr {
    border-color: #28334e;
}

footer { visibility: hidden; }

</style>
""", unsafe_allow_html=True)


# ---------- SIDEBAR ----------
with st.sidebar:
    st.markdown(
        "<h2 style='color:#d6c5ff;margin-bottom:0'>✦ Vision AI</h2>",
        unsafe_allow_html=True
    )
    st.caption("MULTIMODAL DEEP LEARNING")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["Dashboard", "About Project"],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("**PROJECT**")
    st.caption("CUB-200-2011 Dataset")
    st.caption("Team 14")
    st.write("")
    st.caption("Deep Learning Project · 2026")


# ---------- DASHBOARD ----------
if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">TEAM 14 · DEEP LEARNING PROJECT</div>
        <h1>Vision AI Studio ✦</h1>
        <p>One workspace. Three intelligent vision tasks.
        Explore image classification, colorization and caption generation.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Explore AI Capabilities</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    cards = [
        ("01", "Image Classification",
         "Identify the bird species from a CUB image.", "🔍"),
        ("02", "Image Colorization",
         "Transform grayscale images into colorful images.", "🎨"),
        ("03", "Image Captioning",
         "Generate a natural language description of an image.", "✍️")
    ]

    for col, item in zip([c1, c2, c3], cards):
        with col:
            st.markdown(f"""
            <div class="task-card">
                <div class="task-icon">{item[3]}</div>
                <h3>{item[0]} · {item[1]}</h3>
                <p>{item[2]}</p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Try the Studio</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown('<div class="panel-title">① Choose your task</div>',
                    unsafe_allow_html=True)

        task = st.selectbox(
            "Select an AI task",
            [
                "Image Classification",
                "Image Colorization",
                "Image Captioning"
            ],
            label_visibility="collapsed"
        )

        st.write("")
        st.markdown('<div class="panel-title">② Upload your image</div>',
                    unsafe_allow_html=True)

        uploaded = st.file_uploader(
            "Choose an image from your device",
            type=["jpg", "jpeg", "png", "webp"]
        )

        st.caption("Supported formats: JPG, JPEG, PNG, WEBP")

    with right:
        st.markdown('<div class="panel-title">③ Image Preview</div>',
                    unsafe_allow_html=True)

        if uploaded:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, use_container_width=True)
            st.caption(f"Image size: {image.width} × {image.height}")
        else:
            st.markdown("""
            <div class="panel" style="height:290px;display:flex;
            flex-direction:column;justify-content:center;
            align-items:center;text-align:center">
                <div style="font-size:48px">🖼️</div>
                <h3 style="color:#d6c5ff">Your image will appear here</h3>
                <p style="color:#aeb9d2;font-size:13px">
                Upload an image to preview it before running the model.
                </p>
            </div>
            """, unsafe_allow_html=True)

    st.write("")
    st.divider()

    st.markdown(
        '<div class="section-title">Model Availability</div>',
        unsafe_allow_html=True
    )

    m1, m2, m3 = st.columns(3)

    for col, name in zip(
        [m1, m2, m3],
        ["Classification", "Colorization", "Captioning"]
    ):
        with col:
            st.markdown(f"""
            <div class="panel">
                <div class="panel-title">{name}</div>
                <span class="status">CHECKPOINT MISSING</span>
                <p style="color:#aeb9d2;font-size:13px;margin-top:14px">
                A trained model file is required to run this task.
                </p>
            </div>
            """, unsafe_allow_html=True)

    if uploaded:
        st.warning(
            "The interface is ready, but trained model checkpoints "
            "have not been found. Model predictions will be enabled "
            "after the trained weights are added."
        )


# ---------- ABOUT ----------
else:
    st.markdown("""
    <div class="hero">
        <div class="hero-tag">ABOUT THE PROJECT</div>
        <h1>Vision AI Studio ✦</h1>
        <p>A multimodal deep learning application built around
        the CUB-200-2011 bird dataset.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Project Overview")
    st.write(
        "The project explores three computer vision and "
        "multimodal learning tasks using bird images."
    )

    st.markdown("### Main Tasks")

    st.markdown("""
    - **Image Classification:** Predict the bird species.
    - **Image Colorization:** Restore colors in grayscale images.
    - **Image Captioning:** Generate textual descriptions of images.
    """)

    st.markdown("### Dataset")
    st.write("CUB-200-2011 · 200 bird categories")

    st.markdown("### Team")
    st.write("Team 14")

import streamlit as st
import streamlit.components.v1 as components
import tempfile
import cv2
import numpy as np
import os
import json

# ==========================================================
# 1. PAGE CONFIG & WELCOME VOICE
# ==========================================================
st.set_page_config(
    page_title="MuteSense | Lip-Reading AI",
    page_icon="💜",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Subtle browser AI voice greeting ("Welcome to MuteSense")
if "greeted" not in st.session_state:
    st.session_state.greeted = True
    components.html(
        """
        <script>
            try {
                const msg = new SpeechSynthesisUtterance("Welcome to MuteSense");
                msg.rate = 0.95;
                msg.pitch = 1.0;
                window.speechSynthesis.speak(msg);
            } catch (e) {}
        </script>
        """,
        height=0,
    )

# ==========================================================
# 2. PURPLE & BLACK THEME + ENTRANCE ANIMATION
# ==========================================================
st.markdown("""
<style>
    @keyframes fadeSlideIn {
        0% { opacity: 0; transform: translateY(-12px); }
        100% { opacity: 1; transform: translateY(0); }
    }
    @keyframes purpleGlow {
        0%, 100% { text-shadow: 0 0 12px rgba(168, 85, 247, 0.55); }
        50% { text-shadow: 0 0 26px rgba(192, 132, 252, 0.95); }
    }
    .stApp, header[data-testid="stHeader"], .main, .block-container {
        background-color: #09060e !important;
        color: #f3e8ff !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #100b1a !important;
        border-right: 1px solid #a855f744;
    }
    section[data-testid="stSidebar"] * { color: #f3e8ff !important; }
    .ms-hero {
        text-align: center;
        padding: 10px 0 6px 0;
        animation: fadeSlideIn 0.8s ease-out;
    }
    .ms-title {
        font-size: 3rem !important;
        font-weight: 900 !important;
        color: #c084fc !important;
        letter-spacing: 1px;
        margin-bottom: 2px;
        animation: purpleGlow 3s ease-in-out infinite;
    }
    .ms-author {
        font-size: 1rem;
        color: #d8b4fe;
        letter-spacing: 0.6px;
        margin-top: 0;
        margin-bottom: 10px;
    }
    .ms-badge {
        display: inline-block;
        background-color: #1e1033;
        color: #d8b4fe;
        border: 1px solid #a855f777;
        border-radius: 999px;
        padding: 3px 14px;
        font-size: 0.78rem;
        font-weight: 600;
        margin: 0 4px;
    }
    h2, h3, h4 { color: #c084fc !important; font-weight: 600 !important; }
    p, label, span, .stMarkdown, .stCaption { color: #e9d5ff !important; }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px; border-bottom: 1px solid #a855f733; padding-bottom: 6px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #140d21 !important; color: #d8b4fe !important;
        border: 1px solid #a855f755 !important; border-radius: 8px !important;
        padding: 8px 20px !important; font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #9333ea, #a855f7) !important;
        color: #ffffff !important; border-color: #c084fc !important;
        box-shadow: 0 0 16px rgba(168, 85, 247, 0.5);
    }
    .stTabs [aria-selected="true"] * { color: #ffffff !important; }
    div[role="radiogroup"] label, div[role="radiogroup"] span { color: #f3e8ff !important; }
    .stTextInput input {
        background-color: #140d21 !important; color: #e9d5ff !important;
        border: 1px solid #a855f777 !important; border-radius: 8px !important;
    }
    [data-testid="stFileUploaderDropzone"] {
        background-color: #140d21 !important;
        border: 1.5px dashed #a855f788 !important;
        border-radius: 10px !important;
    }
    [data-testid="stFileUploaderDropzone"] * { color: #e9d5ff !important; }
    .stButton > button,
    [data-testid="stFileUploaderDropzone"] button,
    [data-testid="stBaseButton-secondary"] {
        background: linear-gradient(90deg, #9333ea, #a855f7) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 700 !important;
        padding: 8px 20px !important;
        box-shadow: 0 0 14px rgba(168, 85, 247, 0.4) !important;
        transition: all 0.2s ease;
    }
    .stButton > button:hover,
    [data-testid="stFileUploaderDropzone"] button:hover {
        background: linear-gradient(90deg, #a855f7, #c084fc) !important;
        box-shadow: 0 0 22px rgba(192, 132, 252, 0.75) !important;
    }
    .stButton > button *,
    [data-testid="stFileUploaderDropzone"] button *,
    [data-testid="stBaseButton-secondary"] * { color: #ffffff !important; }
    div[data-testid="stAlert"],
    [data-testid="stSidebar"] [data-testid="stAlert"],
    [data-testid="stSidebar"] div[role="alert"] {
        background-color: #1a102b !important;
        border: 1px solid #a855f766 !important;
        border-radius: 10px !important;
    }
    div[data-testid="stAlert"] *,
    [data-testid="stSidebar"] div[role="alert"] * { color: #f3e8ff !important; }
    .studio-card {
        background-color: #140d21;
        border: 1px solid #a855f755;
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================================
# 3. CONSTANTS & SAFE MODEL INITIALIZATION
# ==========================================================
DATA_FILE = "lip_training_data.json"
FRAMES_DIR = "learned_words"
os.makedirs(FRAMES_DIR, exist_ok=True)

HAS_CASCADE = hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data")
FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml") if HAS_CASCADE else None
SMILE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_smile.xml") if HAS_CASCADE else None

# ==========================================================
# 4. DATA PERSISTENCE HELPERS
# ==========================================================
def load_dataset():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_dataset(dataset):
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False)

def save_lip_frames(word, lip_crops, tag):
    out_dir = os.path.join(FRAMES_DIR, f"{word.strip()}_{tag}")
    os.makedirs(out_dir, exist_ok=True)
    for idx, img in enumerate(lip_crops[:16], start=1):
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(out_dir, f"frame_{idx:02d}.jpg"), bgr)
    return out_dir

# ==========================================================
# 5. COMPUTER VISION & LIP SCANNING ENGINE
# ==========================================================
def detect_face_lip_expression(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    annotated = rgb.copy()

    # Safe fallback if OpenCV CascadeClassifier is unavailable on cloud build
    if not HAS_CASCADE or FACE_CASCADE is None:
        h, w, _ = frame.shape
        lx1, lx2 = int(w * 0.25), int(w * 0.75)
        ly1, ly2 = int(h * 0.45), int(h * 0.85)
        cv2.rectangle(annotated, (lx1, ly1), (lx2, ly2), (168, 85, 247), 2)
        return rgb[ly1:ly2, lx1:lx2], gray[ly1:ly2, lx1:lx2], annotated, "Active Speaking"

    faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    if len(faces) == 0:
        return None, None, annotated, "No face detected"

    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    cv2.rectangle(annotated, (x, y), (x + w, y + h), (168, 85, 247), 2)

    lx1, lx2 = x + int(w * 0.25), x + int(w * 0.75)
    ly1, ly2 = y + int(h * 0.55), y + int(h * 0.85)
    cv2.rectangle(annotated, (lx1, ly1), (lx2, ly2), (192, 132, 252), 2)

    smiles = SMILE_CASCADE.detectMultiScale(gray[y:y + h, x:x + w], scaleFactor=1.7, minNeighbors=20)
    expression = "Smiling / Happy" if len(smiles) > 0 else "Neutral / Focused"

    lip_rgb, lip_gray = rgb[ly1:ly2, lx1:lx2], gray[ly1:ly2, lx1:lx2]
    if lip_rgb.size == 0:
        return None, None, annotated, expression
    return lip_rgb, lip_gray, annotated, expression

def build_motion_vector(frame_diffs):
    diffs_arr = np.array(frame_diffs)
    idxs = np.linspace(0, len(diffs_arr) - 1, 16).astype(int)
    features = [v for step in diffs_arr[idxs] for v in cv2.resize(step, (4, 2)).flatten().tolist()]
    vec = np.array(features, dtype=np.float32)
    return (vec / (np.linalg.norm(vec) + 1e-8)).tolist()

def extract_from_video(video_path):
    cap = cv2.VideoCapture(video_path)
    total_frames = 0
    lip_crops, frame_diffs, motion_scores, expressions = [], [], [], []
    sample_annotated, prev_lip = None, None

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        total_frames += 1

        lip_rgb, lip_gray, annotated, expr = detect_face_lip_expression(frame)
        if lip_rgb is not None:
            lip_crops.append(lip_rgb)
            expressions.append(expr)
            if sample_annotated is None:
                sample_annotated = annotated

            lip_small = cv2.resize(lip_gray, (16, 8)).astype(np.float32) / 255.0
            if prev_lip is not None:
                diff = np.abs(lip_small - prev_lip)
                frame_diffs.append(diff)
                motion_scores.append(float(np.mean(diff) * 100.0))
            prev_lip = lip_small

    cap.release()
    if len(frame_diffs) < 2:
        return None, total_frames, lip_crops, motion_scores, sample_annotated, "Unknown"

    avg_motion = float(np.mean(motion_scores))
    if "Smiling / Happy" in expressions:
        dominant_expr = "😊 Smiling / Happy"
    elif avg_motion > 4.0:
        dominant_expr = "🗣️ Actively Speaking"
    else:
        dominant_expr = "😐 Neutral / Quiet"

    return build_motion_vector(frame_diffs), total_frames, lip_crops, motion_scores, sample_annotated, dominant_expr

def extract_from_images(image_bytes_list):
    lip_crops, frame_diffs, motion_scores = [], [], []
    prev_lip = None
    for raw in image_bytes_list:
        frame = cv2.imdecode(np.asarray(bytearray(raw), dtype=np.uint8), 1)
        if frame is None:
            continue
        lip_rgb, lip_gray, _, _ = detect_face_lip_expression(frame)
        if lip_rgb is None:
            lip_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            lip_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lip_crops.append(lip_rgb)
        lip_small = cv2.resize(lip_gray, (16, 8)).astype(np.float32) / 255.0
        if prev_lip is not None:
            diff = np.abs(lip_small - prev_lip)
            frame_diffs.append(diff)
            motion_scores.append(float(np.mean(diff) * 100.0))
        prev_lip = lip_small
    if not frame_diffs:
        return None, lip_crops, motion_scores
    return build_motion_vector(frame_diffs), lip_crops, motion_scores

def predict_word(vec, dataset):
    query = np.array(vec, dtype=np.float32)
    word_scores = {}
    for item in dataset:
        ref = np.array(item["features"], dtype=np.float32)
        word_scores.setdefault(item["word"], []).append(float(np.dot(query, ref)))
    best_word = max(word_scores, key=lambda w: np.mean(word_scores[w]))
    confidence = max(0.0, min(100.0, float(np.mean(word_scores[best_word])) * 100.0))
    return best_word, confidence

# ==========================================================
# 6. UI TELEMETRY DASHBOARD
# ==========================================================
def render_telemetry_dashboard(annotated, crops, motions, expression, status_msg=None):
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown('<div class="studio-card"><h4>🎭 Face & Expression Scan</h4></div>', unsafe_allow_html=True)
        if annotated is not None:
            st.image(annotated, use_container_width=True)
        st.info(f"**Detected Expression:** {expression}")
        if status_msg:
            st.success(status_msg)
    with right:
        st.markdown('<div class="studio-card"><h4>👄 Lip Motion Telemetry</h4></div>', unsafe_allow_html=True)
        if crops:
            st.image(crops[len(crops) // 2], caption="01 / MOUTH TRACK", width=260)
        if motions:
            st.caption("02 / LIP MOTION WAVEFORM")
            st.line_chart(motions)
        if len(crops) >= 4:
            st.caption("03 / KEY FRAME SEQUENCE")
            cols = st.columns(4)
            for col, fi in zip(cols, np.linspace(0, len(crops) - 1, 4).astype(int)):
                col.image(crops[fi], use_container_width=True)

# ==========================================================
# 7. ANIMATED HEADER, LOGO & SIDEBAR
# ==========================================================
logo_path = next((p for p in ["logo.jpg", "logo.png", "MuteSense.png"] if os.path.exists(p)), None)
if logo_path:
    col_l, col_c, col_r = st.columns([1.6, 1, 1.6])
    with col_c:
        st.image(logo_path, width=170)

st.markdown("""
<div class="ms-hero">
    <div class="ms-title">MuteSense</div>
    <p class="ms-author">Made by <strong>Muhammad Mehrose Amin</strong></p>
    <span class="ms-badge">URDU &amp; ENGLISH</span>
    <span class="ms-badge">LIP SCAN &amp; TRACK</span>
    <span class="ms-badge">EXPRESSION AI</span>
</div>
""", unsafe_allow_html=True)

# Backup voice button in case mobile browser blocks autoplay
col_v1, col_v2, col_v3 = st.columns([1.8, 1, 1.8])
with col_v2:
    if st.button("🔊 Play Welcome Voice"):
        components.html(
            '<script>window.speechSynthesis.speak(new SpeechSynthesisUtterance("Welcome to MuteSense"));</script>',
            height=0,
        )

dataset = load_dataset()
with st.sidebar:
    if logo_path:
        st.image(logo_path, use_container_width=True)
    st.header("💜 Learned Words")
    if not dataset:
        st.info("No words learned yet. Train your first word in the Upload tab!")
    else:
        counts = {}
        for item in dataset:
            counts[item["word"]] = counts.get(item["word"], 0) + 1
        for w, c in counts.items():
            st.write(f"▸ **{w}** ({c} sample{'s' if c > 1 else ''})")
        st.caption(f"Saved lip frames: `{FRAMES_DIR}/`")
        if st.button("Clear All Learned Data"):
            if os.path.exists(DATA_FILE):
                os.remove(DATA_FILE)
            st.rerun()

# ==========================================================
# 8. MAIN WORKSPACE TABS (UPLOAD & LIVE)
# ==========================================================
tab_upload, tab_live = st.tabs(["📁 UPLOAD (TRAIN & TEST)", "📷 LIVE CAMERA (TRAIN & TEST)"])

with tab_upload:
    mode = st.radio(
        "Select Phase:",
        ["Train from Video", "Train from Urdu/English Image Collection", "Test / Predict Video"],
        horizontal=True
    )

    if mode == "Train from Video":
        word = st.text_input("Word Label (e.g., Salam, Pani, Hello)")
        vid = st.file_uploader("Upload a short silent video", type=["mp4", "mov", "avi"], key="tr_vid")
        if vid and word.strip() and st.button("Scan, Track & Save Word"):
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(vid.read())
            with st.spinner("Scanning lip movement frame by frame..."):
                vec, total, crops, motions, ann, expr = extract_from_video(tfile.name)
            if vec is None:
                st.error("Not enough clear lip frames detected. Try a brighter, front-facing video.")
            else:
                sample_num = sum(1 for d in dataset if d["word"] == word.strip()) + 1
                saved_dir = save_lip_frames(word, crops, f"vid_{sample_num}")
                dataset.append({"word": word.strip(), "features": vec, "expression": expr})
                save_dataset(dataset)
                render_telemetry_dashboard(ann, crops, motions, expr, f"✅ Trained & saved **{word.strip()}** to `{saved_dir}`")

    elif mode == "Train from Urdu/English Image Collection":
        word = st.text_input("Urdu / English Word Label (e.g., Shukriya, Madad, Water)")
        imgs = st.file_uploader(
            "Upload 2 or more lip-motion images FOR THIS ONE WORD in speaking order",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key="tr_imgs"
        )
        if imgs and len(imgs) >= 2 and word.strip() and st.button("Learn from Image Collection"):
            vec, crops, motions = extract_from_images([f.read() for f in imgs])
            if vec is None:
                st.error("Please upload at least 2 clear lip images.")
            else:
                sample_num = sum(1 for d in dataset if d["word"] == word.strip()) + 1
                saved_dir = save_lip_frames(word, crops, f"imgs_{sample_num}")
                dataset.append({"word": word.strip(), "features": vec, "expression": "Image Collection"})
                save_dataset(dataset)
                render_telemetry_dashboard(None, crops, motions, "Image Collection", f"✅ Learned **{word.strip()}** from {len(imgs)} images! Saved to `{saved_dir}`")

    else:
        vid = st.file_uploader("Upload a silent video to Scan & Predict", type=["mp4", "mov", "avi"], key="test_vid")
        if vid and st.button("Scan, Track & Answer"):
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(vid.read())
            with st.spinner("Scanning & tracking lips to predict..."):
                vec, total, crops, motions, ann, expr = extract_from_video(tfile.name)
            if vec is None:
                st.error("Could not detect clear lip motion.")
            elif not dataset:
                st.warning("No words learned yet! Switch to a Train phase first.")
            else:
                pred, conf = predict_word(vec, dataset)
                render_telemetry_dashboard(ann, crops, motions, expr, f"🗣️ **Predicted Word:** `{pred}` ({conf:.1f}% match)")

with tab_live:
    live_mode = st.radio(
        "Live Camera Phase:",
        ["Test Expression & Lip Track", "Save Lip Sample for Training"],
        horizontal=True
    )
    cam = st.camera_input("Face the camera clearly")
    if cam is not None:
        frame = cv2.imdecode(np.asarray(bytearray(cam.read()), dtype=np.uint8), 1)
        lip_rgb, _, ann, expr = detect_face_lip_expression(frame)
        if lip_rgb is None:
            st.error("No face detected. Ensure camera permission is allowed and lighting is bright.")
        elif live_mode == "Test Expression & Lip Track":
            render_telemetry_dashboard(ann, [lip_rgb], [], expr, "✅ Live lip & expression scanned!")
        else:
            live_word = st.text_input("Word label for this live lip capture")
            if live_word.strip() and st.button("Save Live Lip Image"):
                saved_dir = save_lip_frames(live_word, [lip_rgb], "live")
                st.success(f"✅ Saved live lip image to `{saved_dir}`!")

import streamlit as st
import streamlit.components.v1 as components
import tempfile
import cv2
import numpy as np
import os
import json
import base64

# ==========================================================
# 1. PAGE CONFIG & RELIABLE AI WELCOME VOICE
# ==========================================================
st.set_page_config(
    page_title="MuteSense | Lip-Reading AI",
    page_icon="💜",
    layout="wide",
    initial_sidebar_state="expanded"
)

components.html(
    """<script>
        (function() {
            const pWin = window.parent || window;
            if (pWin._msWelcomeDone) return;
            function playGreeting() {
                if (pWin._msWelcomeDone) return;
                try {
                    const synth = pWin.speechSynthesis || window.speechSynthesis;
                    if (!synth) return;
                    const msg = new SpeechSynthesisUtterance("Welcome to MuteSense");
                    msg.rate = 0.95; msg.pitch = 1.0; msg.volume = 1.0;
                    msg.onstart = () => { pWin._msWelcomeDone = true; };
                    synth.cancel(); synth.speak(msg);
                } catch (e) {}
            }
            playGreeting();
            try {
                pWin.document.addEventListener("pointerdown", playGreeting, { once: true });
                pWin.document.addEventListener("keydown", playGreeting, { once: true });
            } catch (e) {}
        })();
    </script>""",
    height=0,
)

bg_css = """
    background:
        radial-gradient(ellipse at 20% 0%, rgba(168, 85, 247, 0.42) 0%, transparent 50%),
        radial-gradient(ellipse at 80% 10%, rgba(59, 130, 246, 0.30) 0%, transparent 45%),
        radial-gradient(ellipse at 50% 35%, rgba(192, 38, 211, 0.25) 0%, transparent 55%),
        linear-gradient(160deg, #0b0214 0%, #050208 55%, #000000 100%) !important;
"""
if os.path.exists("bg.jpg"):
    with open("bg.jpg", "rb") as f:
        b64_bg = base64.b64encode(f.read()).decode()
    bg_css = f"""
        background-image: linear-gradient(rgba(5,2,10,0.45), rgba(0,0,0,0.85)), url("data:image/jpeg;base64,{b64_bg}") !important;
        background-size: cover !important; background-position: center !important; background-attachment: fixed !important;
    """

# ==========================================================
# 2. PURPLE WAVE THEME, GLASS BUTTONS & ANIMATIONS
# ==========================================================
st.markdown(f"""
<style>
    @keyframes fadeSlideIn {{ 0% {{ opacity: 0; transform: translateY(-12px); }} 100% {{ opacity: 1; transform: translateY(0); }} }}
    @keyframes purpleGlow {{ 0%, 100% {{ text-shadow: 0 0 14px rgba(192, 132, 252, 0.6); }} 50% {{ text-shadow: 0 0 28px rgba(168, 85, 247, 1); }} }}
    .stApp {{ {bg_css} color: #f5f3ff !important; }}
    header[data-testid="stHeader"], .main, .block-container {{ background: transparent !important; }}
    section[data-testid="stSidebar"] {{
        background: rgba(10, 5, 20, 0.88) !important; backdrop-filter: blur(12px);
        border-right: 1px solid rgba(168, 85, 247, 0.35);
    }}
    section[data-testid="stSidebar"] * {{ color: #f3e8ff !important; }}
    .ms-hero {{ text-align: center; padding: 6px 0 10px 0; animation: fadeSlideIn 0.8s ease-out; }}
    .ms-title {{
        font-size: 3.1rem !important; font-weight: 900 !important;
        background: linear-gradient(90deg, #e9d5ff, #c084fc, #60a5fa);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0; animation: purpleGlow 3s ease-in-out infinite;
    }}
    .ms-author {{ font-size: 1rem; color: #d8b4fe; margin: 2px 0 10px 0; letter-spacing: 0.5px; }}
    .ms-badge {{
        display: inline-block; background: rgba(88, 28, 135, 0.45); color: #f3e8ff;
        border: 1px solid rgba(192, 132, 252, 0.55); border-radius: 999px;
        padding: 3px 14px; font-size: 0.76rem; font-weight: 600; margin: 0 4px;
    }}
    .stTabs [data-baseweb="tab-list"] {{ gap: 10px; border-bottom: 1px solid rgba(168, 85, 247, 0.25); padding-bottom: 8px; }}
    .stTabs [data-baseweb="tab"] {{
        background: rgba(20, 12, 36, 0.72) !important; color: #d8b4fe !important;
        border: 1px solid rgba(168, 85, 247, 0.4) !important; border-radius: 10px !important;
        padding: 8px 22px !important; font-weight: 600;
    }}
    .stTabs [aria-selected="true"] {{
        background: linear-gradient(135deg, #7e22ce, #a855f7, #3b82f6) !important;
        color: #ffffff !important; border: 1px solid #e9d5ff !important;
        box-shadow: 0 0 18px rgba(168, 85, 247, 0.55);
    }}
    .stTabs [aria-selected="true"] * {{ color: #ffffff !important; }}
    .stButton > button, [data-testid="stFileUploaderDropzone"] button, [data-testid="stBaseButton-secondary"] {{
        background: linear-gradient(135deg, #6b21a8, #9333ea, #4f46e5) !important;
        color: #ffffff !important; border: 1px solid rgba(216, 180, 254, 0.5) !important;
        border-radius: 10px !important; font-weight: 700 !important;
        padding: 9px 22px !important; box-shadow: 0 4px 16px rgba(147, 51, 234, 0.4) !important;
    }}
    .stButton > button *, [data-testid="stFileUploaderDropzone"] button *, [data-testid="stBaseButton-secondary"] * {{ color: #ffffff !important; }}
    h2, h3, h4 {{ color: #d8b4fe !important; }}
    p, label, span, .stMarkdown, .stCaption {{ color: #f3e8ff !important; }}
    .stTextInput input, div[data-baseweb="select"] > div {{
        background: rgba(18, 10, 32, 0.85) !important; color: #ffffff !important;
        border: 1px solid rgba(168, 85, 247, 0.55) !important; border-radius: 10px !important;
    }}
    [data-testid="stFileUploaderDropzone"] {{
        background: rgba(18, 10, 32, 0.72) !important;
        border: 1.5px dashed rgba(192, 132, 252, 0.65) !important; border-radius: 12px !important;
    }}
    div[data-testid="stAlert"], [data-testid="stSidebar"] [data-testid="stAlert"] {{
        background: rgba(24, 12, 46, 0.78) !important;
        border: 1px solid rgba(168, 85, 247, 0.45) !important; border-radius: 12px !important;
    }}
    .studio-card {{
        background: rgba(20, 10, 38, 0.72); border: 1px solid rgba(168, 85, 247, 0.45);
        border-radius: 12px; padding: 12px 16px; margin-bottom: 12px;
    }}
</style>
""", unsafe_allow_html=True)

# ==========================================================
# 3. PERSISTENT MEMORY DATABASE (WORDS + VIDEOS + FRAMES)
# ==========================================================
DATA_FILE = "lip_training_data.json"
MEMORY_DIR = "mutesense_memory"
FRAMES_DIR = os.path.join(MEMORY_DIR, "frames")
VIDEOS_DIR = os.path.join(MEMORY_DIR, "videos")
os.makedirs(FRAMES_DIR, exist_ok=True)
os.makedirs(VIDEOS_DIR, exist_ok=True)

HAS_CASCADE = hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data")
FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml") if HAS_CASCADE else None
SMILE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_smile.xml") if HAS_CASCADE else None

def load_dataset():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_dataset(dataset):
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False)

def save_training_video(word, video_bytes, tag):
    safe = "".join(c for c in word if c.isalnum() or c in ("_", "-")).strip() or "word"
    out_path = os.path.join(VIDEOS_DIR, f"{safe}_{tag}.mp4")
    with open(out_path, "wb") as f:
        f.write(video_bytes)
    return out_path

def save_lip_frames(word, lip_crops, tag):
    safe = "".join(c for c in word if c.isalnum() or c in ("_", "-")).strip() or "word"
    out_dir = os.path.join(FRAMES_DIR, f"{safe}_{tag}")
    os.makedirs(out_dir, exist_ok=True)
    for idx, img in enumerate(lip_crops[:16], start=1):
        cv2.imwrite(os.path.join(out_dir, f"frame_{idx:02d}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return out_dir

# ==========================================================
# 4. DLLM-VSR INSPIRED ENGINE (ALIGN + RERANK + REJECT)
# ==========================================================
def detect_face_lip_expression(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    annotated = rgb.copy()
    if not HAS_CASCADE or FACE_CASCADE is None:
        h, w, _ = frame.shape
        lx1, lx2, ly1, ly2 = int(w * 0.25), int(w * 0.75), int(h * 0.45), int(h * 0.85)
        cv2.rectangle(annotated, (lx1, ly1), (lx2, ly2), (192, 132, 252), 2)
        return rgb[ly1:ly2, lx1:lx2], gray[ly1:ly2, lx1:lx2], annotated, "Active Speaking"
    faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    if len(faces) == 0:
        return None, None, annotated, "No face detected"
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    cv2.rectangle(annotated, (x, y), (x + w, y + h), (168, 85, 247), 2)
    lx1, lx2, ly1, ly2 = x + int(w * 0.25), x + int(w * 0.75), y + int(h * 0.55), y + int(h * 0.85)
    cv2.rectangle(annotated, (lx1, ly1), (lx2, ly2), (96, 165, 250), 2)
    smiles = SMILE_CASCADE.detectMultiScale(gray[y:y+h, x:x+w], scaleFactor=1.7, minNeighbors=20)
    expr = "Smiling / Happy" if len(smiles) > 0 else "Neutral / Focused"
    lip_rgb, lip_gray = rgb[ly1:ly2, lx1:lx2], gray[ly1:ly2, lx1:lx2]
    return (None, None, annotated, expr) if lip_rgb.size == 0 else (lip_rgb, lip_gray, annotated, expr)

def build_motion_vector(frame_diffs):
    """Length Adapter: compresses variable-length lip motion into a 128-dim aligned embedding."""
    diffs_arr = np.array(frame_diffs)
    idxs = np.linspace(0, len(diffs_arr) - 1, 16).astype(int)
    features = [v for s in diffs_arr[idxs] for v in cv2.resize(s, (4, 2)).flatten().tolist()]
    vec = np.array(features, dtype=np.float32)
    return (vec / (np.linalg.norm(vec) + 1e-8)).tolist()

def extract_from_video(video_path):
    cap = cv2.VideoCapture(video_path)
    total_frames, lip_crops, frame_diffs, motion_scores, expressions = 0, [], [], [], []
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
    dom_expr = "😊 Good / Happy" if "Smiling / Happy" in expressions else ("🗣️ Actively Speaking" if avg_motion > 4.0 else "😐 Neutral / Calm")
    return build_motion_vector(frame_diffs), total_frames, lip_crops, motion_scores, sample_annotated, dom_expr

def extract_from_images(image_bytes_list):
    lip_crops, frame_diffs, motion_scores, prev_lip = [], [], [], None
    for raw in image_bytes_list:
        frame = cv2.imdecode(np.asarray(bytearray(raw), dtype=np.uint8), 1)
        if frame is None:
            continue
        lip_rgb, lip_gray, _, _ = detect_face_lip_expression(frame)
        if lip_rgb is None:
            lip_rgb, lip_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lip_crops.append(lip_rgb)
        lip_small = cv2.resize(lip_gray, (16, 8)).astype(np.float32) / 255.0
        if prev_lip is not None:
            diff = np.abs(lip_small - prev_lip)
            frame_diffs.append(diff)
            motion_scores.append(float(np.mean(diff) * 100.0))
        prev_lip = lip_small
    return (None, lip_crops, motion_scores) if not frame_diffs else (build_motion_vector(frame_diffs), lip_crops, motion_scores)

def predict_word_dllm(vec, query_len, dataset, lang_filter=None, min_conf=78.0):
    """
    DLLM-VSR Inspired Joint Candidate Reranking:
    Score = 75% visual cosine confidence + 25% length plausibility.
    Strictly rejects low-confidence / wrong lip movements.
    """
    pool = [d for d in dataset if (not lang_filter or d.get("language", "English") == lang_filter)] or dataset
    if not pool:
        return None, 0.0, False
    query = np.array(vec, dtype=np.float32)
    word_scores = {}
    for item in pool:
        ref = np.array(item["features"], dtype=np.float32)
        visual_conf = max(0.0, float(np.dot(query, ref)))
        ref_len = max(1, item.get("num_frames", query_len))
        len_ratio = min(query_len, ref_len) / max(query_len, ref_len)
        joint_score = (0.75 * visual_conf + 0.25 * len_ratio) * 100.0
        label = f"[{item.get('language', 'English')}] {item['word']}"
        word_scores.setdefault(label, []).append(joint_score)

    best_label = max(word_scores, key=lambda w: np.mean(word_scores[w]))
    best_conf = float(np.mean(word_scores[best_label]))
    if best_conf < min_conf:
        return f"Unknown / Unrecognized ({best_conf:.1f}% < {min_conf:.0f}%)", best_conf, False
    return best_label, best_conf, True

def render_telemetry_dashboard(annotated, crops, motions, expression, status_msg=None, is_match=True):
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown('<div class="studio-card"><h4>🎭 Face & Expression Scan</h4></div>', unsafe_allow_html=True)
        if annotated is not None:
            st.image(annotated, use_container_width=True)
        st.info(f"**Detected Mood / Expression:** {expression}")
        if status_msg:
            (st.success if is_match else st.error)(status_msg)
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
# 5. INLINE SVG LOGO, ANIMATED HEADER & SIDEBAR MEMORY
# ==========================================================
st.markdown("""
<div class="ms-hero">
    <div style="text-align:center; margin-bottom:2px;">
        <svg width="115" height="72" viewBox="0 0 220 140" xmlns="http://www.w3.org/2000/svg">
            <defs>
                <linearGradient id="msGrad" x1="0%" y1="0%" x2="100%" y2="0%">
                    <stop offset="0%" style="stop-color:#9333ea"/>
                    <stop offset="50%" style="stop-color:#c084fc"/>
                    <stop offset="100%" style="stop-color:#60a5fa"/>
                </linearGradient>
            </defs>
            <path d="M25,70 Q65,20 110,42 Q155,20 195,70 Q155,118 110,118 Q65,118 25,70 Z" fill="none" stroke="url(#msGrad)" stroke-width="5"/>
            <path d="M40,70 Q110,55 180,70 Q110,88 40,70 Z" fill="none" stroke="#c084fc" stroke-width="3"/>
            <line x1="10" y1="70" x2="25" y2="70" stroke="#a855f7" stroke-width="4" stroke-linecap="round"/>
            <line x1="195" y1="70" x2="210" y2="70" stroke="#60a5fa" stroke-width="4" stroke-linecap="round"/>
            <line x1="80" y1="54" x2="80" y2="86" stroke="#e9d5ff" stroke-width="3" stroke-linecap="round"/>
            <line x1="110" y1="48" x2="110" y2="92" stroke="#c084fc" stroke-width="3" stroke-linecap="round"/>
            <line x1="140" y1="54" x2="140" y2="86" stroke="#60a5fa" stroke-width="3" stroke-linecap="round"/>
        </svg>
    </div>
    <div class="ms-title">MuteSense</div>
    <p class="ms-author">Made by <strong>Muhammad Mehrose Amin</strong></p>
    <span class="ms-badge">DLLM-VSR RERANKING</span>
    <span class="ms-badge">URDU &amp; ENGLISH</span>
    <span class="ms-badge">STRICT REJECTION</span>
</div>
""", unsafe_allow_html=True)

_, c_voice, _ = st.columns([1.8, 1, 1.8])
with c_voice:
    if st.button("🔊 Play Welcome Voice"):
        components.html(
            '<script>const s = (window.parent||window).speechSynthesis; s.cancel(); s.speak(new SpeechSynthesisUtterance("Welcome to MuteSense"));</script>',
            height=0,
        )

dataset = load_dataset()
with st.sidebar:
    st.header("🧠 MuteSense Memory DB")
    if not dataset:
        st.info("No words in memory yet. Train your first word!")
    else:
        counts = {}
        for item in dataset:
            key = f"[{item.get('language', 'English')}] {item['word']}"
            counts[key] = counts.get(key, 0) + 1
        for w, c in counts.items():
            st.write(f"▸ **{w}** ({c} sample{'s' if c > 1 else ''})")
        st.caption(f"Videos saved in: `{VIDEOS_DIR}/`")
        if st.button("Clear Memory Database"):
            if os.path.exists(DATA_FILE):
                os.remove(DATA_FILE)
            st.rerun()

# ==========================================================
# 6. TABS: UPLOAD & AI LIVE LIP TRACKER
# ==========================================================
tab_upload, tab_live = st.tabs(["📁 UPLOAD (TRAIN & TEST)", "📡 LIVE AI LIP TRACKER"])

with tab_upload:
    col_lang, col_mode = st.columns([1, 2.5])
    with col_lang:
        up_lang = st.selectbox("🌐 Select Language:", ["English", "Urdu", "Other"], key="up_lang")
    with col_mode:
        mode = st.radio("Select Phase:", ["Train from Video", "Train from Urdu/English Image Collection", "Test / Predict Video"], horizontal=True)

    if mode == "Train from Video":
        word = st.text_input(f"{up_lang} Word Label (e.g., Salam, Pani, Hello)")
        vid = st.file_uploader("Upload a short silent video", type=["mp4", "mov", "avi"], key="tr_vid")
        if vid and word.strip() and st.button("Scan, Track & Save to Memory"):
            raw_bytes = vid.read()
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(raw_bytes)
            with st.spinner("Scanning & storing in memory..."):
                vec, total, crops, motions, ann, expr = extract_from_video(tfile.name)
            if vec is None:
                st.error("Not enough clear lip frames detected.")
            else:
                n = sum(1 for d in dataset if d["word"] == word.strip()) + 1
                tag = f"{up_lang}_vid_{n}"
                saved_vid = save_training_video(word, raw_bytes, tag)
                saved_dir = save_lip_frames(word, crops, tag)
                dataset.append({
                    "word": word.strip(),
                    "language": up_lang,
                    "features": vec,
                    "num_frames": len(crops),
                    "expression": expr,
                    "video_path": saved_vid
                })
                save_dataset(dataset)
                render_telemetry_dashboard(ann, crops, motions, expr, f"✅ Saved **[{up_lang}] {word.strip()}** + video to `{saved_vid}`")
    elif mode == "Train from Urdu/English Image Collection":
        word = st.text_input(f"{up_lang} Word Label (e.g., Shukriya, Madad, Water)")
        imgs = st.file_uploader("Upload 2+ lip-motion images FOR THIS ONE WORD in speaking order", type=["jpg", "jpeg", "png"], accept_multiple_files=True, key="tr_imgs")
        if imgs and len(imgs) >= 2 and word.strip() and st.button("Learn from Image Collection"):
            vec, crops, motions = extract_from_images([f.read() for f in imgs])
            if vec is None:
                st.error("Please upload at least 2 clear lip images.")
            else:
                n = sum(1 for d in dataset if d["word"] == word.strip()) + 1
                saved_dir = save_lip_frames(word, crops, f"{up_lang}_imgs_{n}")
                dataset.append({
                    "word": word.strip(),
                    "language": up_lang,
                    "features": vec,
                    "num_frames": len(crops),
                    "expression": "Image Collection"
                })
                save_dataset(dataset)
                render_telemetry_dashboard(None, crops, motions, "Image Collection", f"✅ Learned **[{up_lang}] {word.strip()}** from {len(imgs)} images!")
    else:
        min_conf = st.slider("🎯 Strict Match Threshold (%) — rejects wrong lip movements", 50, 95, 78)
        vid = st.file_uploader("Upload a silent video to Scan & Predict", type=["mp4", "mov", "avi"], key="test_vid")
        if vid and st.button("Scan, Track & Answer"):
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(vid.read())
            with st.spinner("Running DLLM-VSR joint reranking..."):
                vec, total, crops, motions, ann, expr = extract_from_video(tfile.name)
            if vec is None:
                st.error("Could not detect clear lip motion.")
            elif not dataset:
                st.warning("Memory database is empty! Train a word first.")
            else:
                pred, conf, matched = predict_word_dllm(vec, len(crops), dataset, lang_filter=up_lang, min_conf=min_conf)
                if matched:
                    render_telemetry_dashboard(ann, crops, motions, expr, f"🗣️ **Predicted Word:** `{pred}` ({conf:.1f}% joint score)", True)
                else:
                    render_telemetry_dashboard(ann, crops, motions, expr, f"❌ **{pred}** — Lip motion did not match any learned word.", False)

with tab_live:
    st.markdown(
        '<div class="studio-card"><h4>📡 AI Live Lip Tracker — Strict Rejection & Auto-Save Memory</h4>'
        '<p><b>Train Live</b> auto-saves after 60 frames (~2s). <b>Test Live</b> strictly rejects wrong lip movements instead of guessing!</p></div>',
        unsafe_allow_html=True
    )
    components.html("""
    <div style="font-family:sans-serif; color:#f3e8ff; background:rgba(15,8,28,0.88); border:1px solid #a855f766; border-radius:14px; padding:16px; text-align:center;">
        <div style="margin-bottom:10px; display:flex; flex-wrap:wrap; justify-content:center; gap:8px;">
            <button id="startBtn" style="background:linear-gradient(135deg,#7e22ce,#a855f7,#3b82f6); color:#fff; border:none; padding:9px 20px; border-radius:9px; font-weight:700; cursor:pointer;">▶ Start AI Tracker</button>
            <button id="stopBtn" style="background:rgba(40,20,70,0.9); color:#e9d5ff; border:1px solid #a855f788; padding:9px 18px; border-radius:9px; font-weight:700; cursor:pointer;">⏹ Stop</button>
            <button id="clearDbBtn" style="background:rgba(90,20,40,0.85); color:#fecdd3; border:1px solid #fb718566; padding:9px 14px; border-radius:9px; font-weight:600; cursor:pointer;">🗑 Clear Live DB</button>
        </div>

        <div style="display:flex; flex-wrap:wrap; justify-content:center; gap:12px; margin-bottom:12px;">
            <div style="background:rgba(88,28,135,0.28); border:1px solid #a855f766; border-radius:10px; padding:8px 12px; display:flex; flex-wrap:wrap; gap:6px; align-items:center;">
                <span style="font-size:11px; color:#c084fc; font-weight:700;">TRAIN (2s Auto-Save):</span>
                <select id="langSelect" style="background:#140d21; color:#e9d5ff; border:1px solid #a855f788; padding:6px 8px; border-radius:7px;">
                    <option value="English">🌐 English</option>
                    <option value="Urdu">🌐 Urdu</option>
                    <option value="Other">🌐 Other</option>
                </select>
                <input id="wordInput" type="text" placeholder="Word (e.g. Hello)" style="background:#140d21; color:#fff; border:1px solid #a855f788; padding:6px 10px; border-radius:7px; width:130px;" />
                <button id="trainBtn" style="background:#6d28d9; color:#fff; border:1px solid #c084fc; padding:7px 14px; border-radius:7px; font-weight:700; cursor:pointer;">🎓 Train Live</button>
            </div>
            <div style="background:rgba(30,58,138,0.28); border:1px solid #60a5fa66; border-radius:10px; padding:8px 12px; display:flex; gap:8px; align-items:center;">
                <span style="font-size:11px; color:#93c5fd; font-weight:700;">TEST:</span>
                <button id="testBtn" style="background:#2563eb; color:#fff; border:1px solid #93c5fd; padding:7px 16px; border-radius:7px; font-weight:700; cursor:pointer;">🔍 Test Live (Strict Match)</button>
            </div>
        </div>

        <video id="vid" autoplay playsinline style="display:none;"></video>
        <canvas id="canvas" width="640" height="390" style="width:100%; max-width:640px; border-radius:12px; border:2px solid #a855f7; box-shadow:0 0 24px rgba(168,85,247,0.35); background:#050208;"></canvas>

        <div style="display:flex; flex-wrap:wrap; justify-content:center; gap:20px; margin:12px 0; font-size:15px;">
            <div>Mood: <strong id="moodEl" style="color:#c084fc;">Waiting...</strong></div>
            <div>Lip Open: <strong id="openEl" style="color:#60a5fa;">0.000</strong></div>
            <div>Live Result: <strong id="predEl" style="color:#34d399;">Ready</strong></div>
        </div>

        <div style="max-width:640px; margin:0 auto;">
            <div style="font-size:11px; color:#d8b4fe; text-align:left; margin-bottom:4px; letter-spacing:1px;">LIVE LIP MOTION WAVEFORM</div>
            <canvas id="graph" width="640" height="110" style="width:100%; border-radius:10px; background:#090512; border:1px solid #a855f766;"></canvas>
        </div>

        <div style="max-width:640px; margin:10px auto 0; background:rgba(20,10,38,0.85); border:1px solid #a855f755; border-radius:10px; padding:8px 12px; text-align:left;">
            <div style="font-size:11px; color:#c084fc; letter-spacing:1px;">SPOKEN WORDS TRANSCRIPT</div>
            <div id="transcriptEl" style="font-size:14px; color:#f3e8ff; min-height:20px; margin-top:4px;">—</div>
        </div>
        <div id="trainedList" style="max-width:640px; margin:10px auto 0;"></div>
    </div>

    <script type="module">
        import { FaceLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

        const vid = document.getElementById('vid');
        const canvas = document.getElementById('canvas');
        const ctx = canvas.getContext('2d');
        const gCanvas = document.getElementById('graph');
        const gCtx = gCanvas.getContext('2d');
        const moodEl = document.getElementById('moodEl');
        const openEl = document.getElementById('openEl');
        const predEl = document.getElementById('predEl');
        const transcriptEl = document.getElementById('transcriptEl');
        const wordInput = document.getElementById('wordInput');
        const langSelect = document.getElementById('langSelect');
        const trainedList = document.getElementById('trainedList');

        let landmarker = null, stream = null, running = false;
        let history = new Array(80).fill(0);
        let captureMode = null, captureFrames = [], sessionWords = [], lastAutoPred = "";
        let liveDB = JSON.parse(localStorage.getItem('mutesense_live_db') || '[]');

        function updateDBList() {
            const counts = {};
            liveDB.forEach(d => counts[d.word] = (counts[d.word] || 0) + 1);
            const items = Object.entries(counts)
                .map(([w, c]) => `<span style="display:inline-block; background:#1e1033; border:1px solid #a855f777; padding:3px 10px; border-radius:999px; margin:3px; color:#f3e8ff; font-size:12px;"><b>${w}</b> • ${c} sample${c>1?'s':''}</span>`)
                .join('');
            trainedList.innerHTML = items
                ? `<div style="margin-top:6px;"><div style="font-size:11px; color:#c084fc; margin-bottom:4px; letter-spacing:1px;">LIVE MEMORY DATABASE</div>${items}</div>`
                : '<div style="margin-top:6px; color:#d8b4fe; font-size:12px;">No live words saved yet. Click <b>Train Live</b> above!</div>';
        }
        updateDBList();

        async function initModel() {
            if (landmarker) return;
            moodEl.textContent = "Loading AI...";
            const vision = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
            landmarker = await FaceLandmarker.createFromOptions(vision, {
                baseOptions: { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" },
                outputFaceBlendshapes: true, runningMode: "VIDEO", numFaces: 1
            });
        }

        function detectMood(blendshapes) {
            if (!blendshapes || !blendshapes.length) return "😐 Neutral / Calm";
            const map = {};
            blendshapes[0].categories.forEach(c => map[c.categoryName] = c.score);
            const smile = ((map.mouthSmileLeft || 0) + (map.mouthSmileRight || 0)) / 2;
            const browDown = ((map.browDownLeft || 0) + (map.browDownRight || 0)) / 2;
            const blink = ((map.eyeBlinkLeft || 0) + (map.eyeBlinkRight || 0)) / 2;
            const browUp = map.browInnerUp || 0;
            if (smile > 0.35) return "😊 Good / Happy";
            if (browDown > 0.30) return "😠 Angry / Intense";
            if (blink > 0.45) return "😴 Tired / Sleepy";
            if (browUp > 0.40) return "😳 Shy / Surprised";
            return "😐 Neutral / Calm";
        }

        function resample(arr, n = 16) {
            const out = [];
            for (let i = 0; i < n; i++) out.push(arr[Math.floor(i * (arr.length - 1) / (n - 1))] || 0);
            const mag = Math.sqrt(out.reduce((s, v) => s + v * v, 0)) + 1e-6;
            return out.map(v => v / mag);
        }

        function cosine(a, b) { return a.reduce((s, v, i) => s + v * (b[i] || 0), 0); }

        function predictFromFrames(frames) {
            if (!liveDB.length || frames.length < 8) return null;
            const vec = resample(frames, 16);
            let bestW = "", bestS = -1;
            liveDB.forEach(item => {
                const s = cosine(vec, item.vec);
                if (s > bestS) { bestS = s; bestW = item.word; }
            });
            const conf = bestS * 100;
            if (conf < 78) return { word: "❌ Unknown", conf, matched: false };
            return { word: bestW, conf, matched: true };
        }

        function drawGraph() {
            const w = gCanvas.width, h = gCanvas.height;
            gCtx.clearRect(0, 0, w, h);
            gCtx.strokeStyle = "rgba(168, 85, 247, 0.16)"; gCtx.lineWidth = 1;
            for (let y = 22; y < h; y += 22) { gCtx.beginPath(); gCtx.moveTo(0, y); gCtx.lineTo(w, y); gCtx.stroke(); }
            const pts = history.map((v, i) => ({ x: (i / (history.length - 1)) * w, y: h - Math.min(1, v * 10) * (h - 18) - 8 }));
            const fillGrad = gCtx.createLinearGradient(0, 0, 0, h);
            fillGrad.addColorStop(0, "rgba(192, 132, 252, 0.45)");
            fillGrad.addColorStop(1, "rgba(59, 130, 246, 0.03)");
            gCtx.beginPath(); gCtx.moveTo(pts[0].x, h); pts.forEach(p => gCtx.lineTo(p.x, p.y)); gCtx.lineTo(pts[pts.length - 1].x, h); gCtx.closePath();
            gCtx.fillStyle = fillGrad; gCtx.fill();
            const lineGrad = gCtx.createLinearGradient(0, 0, w, 0);
            lineGrad.addColorStop(0, "#7e22ce"); lineGrad.addColorStop(0.5, "#c084fc"); lineGrad.addColorStop(1, "#60a5fa");
            gCtx.strokeStyle = lineGrad; gCtx.lineWidth = 2.6;
            gCtx.beginPath(); pts.forEach((p, i) => i === 0 ? gCtx.moveTo(p.x, p.y) : gCtx.lineTo(p.x, p.y)); gCtx.stroke();
            const tip = pts[pts.length - 1];
            gCtx.fillStyle = "#e9d5ff"; gCtx.beginPath(); gCtx.arc(tip.x - 2, tip.y, 4, 0, Math.PI * 2); gCtx.fill();
        }

        const lipOuter = [61,146,91,181,84,17,314,405,321,375,291,409,270,269,267,0,37,39,40,185,61];

        function loop() {
            if (!running) return;
            ctx.drawImage(vid, 0, 0, canvas.width, canvas.height);
            if (landmarker && vid.readyState >= 2) {
                const res = landmarker.detectForVideo(vid, performance.now());
                if (res.faceLandmarks && res.faceLandmarks.length > 0) {
                    const lm = res.faceLandmarks[0];
                    ctx.strokeStyle = "#c084fc"; ctx.lineWidth = 3;
                    ctx.beginPath();
                    lipOuter.forEach((idx, i) => {
                        const px = lm[idx].x * canvas.width, py = lm[idx].y * canvas.height;
                        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
                    });
                    ctx.stroke();

                    const openVal = Math.abs(lm[14].y - lm[13].y);
                    openEl.textContent = openVal.toFixed(3);
                    history.push(openVal); history.shift(); drawGraph();
                    moodEl.textContent = detectMood(res.faceBlendshapes);

                    if (captureMode === 'train') {
                        captureFrames.push(openVal);
                        predEl.textContent = `Recording (${captureFrames.length}/60 frames)...`;
                        if (captureFrames.length >= 60) {
                            const w = `[${langSelect.value}] ${(wordInput.value || 'Word').trim()}`;
                            liveDB.push({ word: w, vec: resample(captureFrames, 16) });
                            localStorage.setItem('mutesense_live_db', JSON.stringify(liveDB));
                            updateDBList();
                            predEl.textContent = `✅ Auto-saved "${w}"!`;
                            captureMode = null; captureFrames = [];
                        }
                    } else if (captureMode === 'test') {
                        captureFrames.push(openVal);
                        if (captureFrames.length >= 20) {
                            const maxOpen = Math.max(...captureFrames);
                            const minOpen = Math.min(...captureFrames);
                            if ((maxOpen - minOpen) > 0.002 || maxOpen > 0.005) {
                                const resP = predictFromFrames(captureFrames);
                                if (resP) {
                                    predEl.textContent = resP.matched ? `🗣️ ${resP.word} (${resP.conf.toFixed(0)}%)` : `❌ Unknown (${resP.conf.toFixed(0)}%)`;
                                    if (resP.matched && resP.word !== lastAutoPred) {
                                        sessionWords.push(resP.word);
                                        transcriptEl.textContent = sessionWords.join(" → ");
                                        lastAutoPred = resP.word;
                                    }
                                }
                            }
                            captureFrames = [];
                        }
                    }
                }
            }
            requestAnimationFrame(loop);
        }

        document.getElementById('startBtn').onclick = async () => {
            await initModel();
            if (stream) stream.getTracks().forEach(t => t.stop());
            stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
            vid.srcObject = stream;
            running = true;
            predEl.textContent = "Tracking Live";
            requestAnimationFrame(loop);
        };
        document.getElementById('stopBtn').onclick = () => {
            captureMode = null; captureFrames = [];
            running = false;
            if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
            moodEl.textContent = "Stopped";
            predEl.textContent = "Stopped";
        };
        document.getElementById('clearDbBtn').onclick = () => {
            liveDB = [];
            localStorage.removeItem('mutesense_live_db');
            updateDBList();
            predEl.textContent = "Live DB cleared";
        };
        document.getElementById('trainBtn').onclick = () => {
            if (!running) { predEl.textContent = "Click Start first!"; return; }
            if (!wordInput.value.trim()) { predEl.textContent = "Type a word first!"; return; }
            captureMode = 'train'; captureFrames = [];
            predEl.textContent = "Recording (0/60)...";
        };
        document.getElementById('testBtn').onclick = () => {
            if (!running) { predEl.textContent = "Click Start first!"; return; }
            if (!liveDB.length) { predEl.textContent = "Train a word first!"; return; }
            captureMode = 'test'; captureFrames = []; sessionWords = []; lastAutoPred = "";
            transcriptEl.textContent = "Listening to your lips (strict match active)...";
            predEl.textContent = "Scanning live...";
        };
    </script>
    """, height=740)

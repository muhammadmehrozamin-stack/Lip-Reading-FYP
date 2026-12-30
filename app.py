import streamlit as st
import streamlit.components.v1 as components
import tempfile
import cv2
import numpy as np
import os
import json
import base64

# ==========================================================
# 1. PAGE CONFIG & AI WELCOME VOICE
# ==========================================================
st.set_page_config(
    page_title="MuteSense | Lip-Reading AI",
    page_icon="💜",
    layout="wide",
    initial_sidebar_state="expanded"
)

if "greeted" not in st.session_state:
    st.session_state.greeted = True
    components.html(
        """<script>
            try {
                const msg = new SpeechSynthesisUtterance("Welcome to MuteSense");
                msg.rate = 0.95;
                window.speechSynthesis.speak(msg);
            } catch (e) {}
        </script>""",
        height=0,
    )

# Optional exact background image (upload your wallpaper as bg.jpg in GitHub)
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
        background-size: cover !important;
        background-position: center !important;
        background-attachment: fixed !important;
    """

# ==========================================================
# 2. PURPLE WAVE THEME, GLASS BUTTONS & ANIMATIONS
# ==========================================================
st.markdown(f"""
<style>
    @keyframes fadeSlideIn {{
        0% {{ opacity: 0; transform: translateY(-12px); }}
        100% {{ opacity: 1; transform: translateY(0); }}
    }}
    @keyframes purpleGlow {{
        0%, 100% {{ text-shadow: 0 0 14px rgba(192, 132, 252, 0.6); }}
        50% {{ text-shadow: 0 0 28px rgba(168, 85, 247, 1); }}
    }}
    .stApp {{ {bg_css} color: #f5f3ff !important; }}
    header[data-testid="stHeader"] {{ background: transparent !important; }}
    .main, .block-container {{ background: transparent !important; }}
    section[data-testid="stSidebar"] {{
        background: rgba(10, 5, 20, 0.88) !important;
        backdrop-filter: blur(12px);
        border-right: 1px solid rgba(168, 85, 247, 0.35);
    }}
    section[data-testid="stSidebar"] * {{ color: #f3e8ff !important; }}

    /* Hero Header */
    .ms-hero {{
        text-align: center;
        padding: 8px 0 12px 0;
        animation: fadeSlideIn 0.8s ease-out;
    }}
    .ms-title {{
        font-size: 3.1rem !important;
        font-weight: 900 !important;
        background: linear-gradient(90deg, #e9d5ff, #c084fc, #60a5fa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
        animation: purpleGlow 3s ease-in-out infinite;
    }}
    .ms-author {{
        font-size: 1rem;
        color: #d8b4fe;
        margin: 2px 0 10px 0;
        letter-spacing: 0.5px;
    }}
    .ms-badge {{
        display: inline-block;
        background: rgba(88, 28, 135, 0.45);
        color: #f3e8ff;
        border: 1px solid rgba(192, 132, 252, 0.55);
        border-radius: 999px;
        padding: 3px 14px;
        font-size: 0.76rem;
        font-weight: 600;
        margin: 0 4px;
        backdrop-filter: blur(6px);
    }}

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 10px; border-bottom: 1px solid rgba(168, 85, 247, 0.25); padding-bottom: 8px;
    }}
    .stTabs [data-baseweb="tab"] {{
        background: rgba(20, 12, 36, 0.72) !important;
        color: #d8b4fe !important;
        border: 1px solid rgba(168, 85, 247, 0.4) !important;
        border-radius: 10px !important;
        padding: 8px 22px !important;
        font-weight: 600;
        backdrop-filter: blur(8px);
    }}
    .stTabs [aria-selected="true"] {{
        background: linear-gradient(135deg, #7e22ce, #a855f7, #3b82f6) !important;
        color: #ffffff !important;
        border: 1px solid #e9d5ff !important;
        box-shadow: 0 0 18px rgba(168, 85, 247, 0.55);
    }}
    .stTabs [aria-selected="true"] * {{ color: #ffffff !important; }}

    /* Unified Sleek Buttons */
    .stButton > button,
    [data-testid="stFileUploaderDropzone"] button,
    [data-testid="stBaseButton-secondary"] {{
        background: linear-gradient(135deg, #6b21a8, #9333ea, #4f46e5) !important;
        color: #ffffff !important;
        border: 1px solid rgba(216, 180, 254, 0.5) !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        padding: 9px 22px !important;
        box-shadow: 0 4px 16px rgba(147, 51, 234, 0.4) !important;
        transition: all 0.2s ease;
    }}
    .stButton > button:hover,
    [data-testid="stFileUploaderDropzone"] button:hover {{
        background: linear-gradient(135deg, #9333ea, #c084fc, #6366f1) !important;
        box-shadow: 0 6px 24px rgba(192, 132, 252, 0.7) !important;
        transform: translateY(-1px);
    }}
    .stButton > button *,
    [data-testid="stFileUploaderDropzone"] button *,
    [data-testid="stBaseButton-secondary"] * {{ color: #ffffff !important; }}

    /* Inputs, Dropzone & Glass Cards */
    h2, h3, h4 {{ color: #d8b4fe !important; }}
    p, label, span, .stMarkdown, .stCaption {{ color: #f3e8ff !important; }}
    .stTextInput input {{
        background: rgba(18, 10, 32, 0.8) !important;
        color: #ffffff !important;
        border: 1px solid rgba(168, 85, 247, 0.55) !important;
        border-radius: 10px !important;
    }}
    [data-testid="stFileUploaderDropzone"] {{
        background: rgba(18, 10, 32, 0.72) !important;
        border: 1.5px dashed rgba(192, 132, 252, 0.65) !important;
        border-radius: 12px !important;
        backdrop-filter: blur(8px);
    }}
    div[data-testid="stAlert"],
    [data-testid="stSidebar"] [data-testid="stAlert"] {{
        background: rgba(24, 12, 46, 0.78) !important;
        border: 1px solid rgba(168, 85, 247, 0.45) !important;
        border-radius: 12px !important;
        backdrop-filter: blur(8px);
    }}
    .studio-card {{
        background: rgba(20, 10, 38, 0.72);
        border: 1px solid rgba(168, 85, 247, 0.45);
        border-radius: 12px;
        padding: 12px 16px;
        margin-bottom: 12px;
        backdrop-filter: blur(10px);
    }}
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
        cv2.imwrite(os.path.join(out_dir, f"frame_{idx:02d}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return out_dir

# ==========================================================
# 4. COMPUTER VISION ENGINE (VIDEO & IMAGE)
# ==========================================================
def detect_face_lip_expression(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    annotated = rgb.copy()
    if not HAS_CASCADE or FACE_CASCADE is None:
        h, w, _ = frame.shape
        lx1, lx2 = int(w * 0.25), int(w * 0.75)
        ly1, ly2 = int(h * 0.45), int(h * 0.85)
        cv2.rectangle(annotated, (lx1, ly1), (lx2, ly2), (192, 132, 252), 2)
        return rgb[ly1:ly2, lx1:lx2], gray[ly1:ly2, lx1:lx2], annotated, "Active Speaking"
    faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    if len(faces) == 0:
        return None, None, annotated, "No face detected"
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    cv2.rectangle(annotated, (x, y), (x + w, y + h), (168, 85, 247), 2)
    lx1, lx2 = x + int(w * 0.25), x + int(w * 0.75)
    ly1, ly2 = y + int(h * 0.55), y + int(h * 0.85)
    cv2.rectangle(annotated, (lx1, ly1), (lx2, ly2), (96, 165, 250), 2)
    smiles = SMILE_CASCADE.detectMultiScale(gray[y:y+h, x:x+w], scaleFactor=1.7, minNeighbors=20)
    expr = "Smiling / Happy" if len(smiles) > 0 else "Neutral / Focused"
    lip_rgb, lip_gray = rgb[ly1:ly2, lx1:lx2], gray[ly1:ly2, lx1:lx2]
    if lip_rgb.size == 0:
        return None, None, annotated, expr
    return lip_rgb, lip_gray, annotated, expr

def build_motion_vector(frame_diffs):
    diffs_arr = np.array(frame_diffs)
    idxs = np.linspace(0, len(diffs_arr) - 1, 16).astype(int)
    features = [v for s in diffs_arr[idxs] for v in cv2.resize(s, (4, 2)).flatten().tolist()]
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
    dom_expr = "😊 Smiling / Happy" if "Smiling / Happy" in expressions else ("🗣️ Actively Speaking" if avg_motion > 4.0 else "😐 Neutral / Quiet")
    return build_motion_vector(frame_diffs), total_frames, lip_crops, motion_scores, sample_annotated, dom_expr

def extract_from_images(image_bytes_list):
    lip_crops, frame_diffs, motion_scores = [], [], []
    prev_lip = None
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
    if not frame_diffs:
        return None, lip_crops, motion_scores
    return build_motion_vector(frame_diffs), lip_crops, motion_scores

def predict_word(vec, dataset):
    query = np.array(vec, dtype=np.float32)
    scores = {}
    for item in dataset:
        scores.setdefault(item["word"], []).append(float(np.dot(query, np.array(item["features"], dtype=np.float32))))
    best = max(scores, key=lambda w: np.mean(scores[w]))
    return best, max(0.0, min(100.0, float(np.mean(scores[best])) * 100.0))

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
# 5. HERO HEADER, LOGO & SIDEBAR
# ==========================================================
logo_path = next((p for p in ["logo.jpg", "logo.png", "MuteSense.png"] if os.path.exists(p)), None)
if logo_path:
    _, c_logo, _ = st.columns([1.7, 1, 1.7])
    with c_logo:
        st.image(logo_path, width=165)

st.markdown("""
<div class="ms-hero">
    <div class="ms-title">MuteSense</div>
    <p class="ms-author">Made by <strong>Muhammad Mehrose Amin</strong></p>
    <span class="ms-badge">URDU &amp; ENGLISH</span>
    <span class="ms-badge">LIVE LIP SCAN</span>
    <span class="ms-badge">EXPRESSION AI</span>
</div>
""", unsafe_allow_html=True)

_, c_voice, _ = st.columns([1.8, 1, 1.8])
with c_voice:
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
        if st.button("Clear All Learned Data"):
            if os.path.exists(DATA_FILE):
                os.remove(DATA_FILE)
            st.rerun()

# ==========================================================
# 6. TABS: UPLOAD & REAL-TIME LIVE SCANNER
# ==========================================================
tab_upload, tab_live = st.tabs(["📁 UPLOAD (TRAIN & TEST)", "📡 LIVE LIP SCANNER"])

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
                n = sum(1 for d in dataset if d["word"] == word.strip()) + 1
                saved_dir = save_lip_frames(word, crops, f"vid_{n}")
                dataset.append({"word": word.strip(), "features": vec, "expression": expr})
                save_dataset(dataset)
                render_telemetry_dashboard(ann, crops, motions, expr, f"✅ Trained & saved **{word.strip()}** to `{saved_dir}`")
    elif mode == "Train from Urdu/English Image Collection":
        word = st.text_input("Urdu / English Word Label (e.g., Shukriya, Madad, Water)")
        imgs = st.file_uploader("Upload 2+ lip-motion images FOR THIS ONE WORD in speaking order", type=["jpg", "jpeg", "png"], accept_multiple_files=True, key="tr_imgs")
        if imgs and len(imgs) >= 2 and word.strip() and st.button("Learn from Image Collection"):
            vec, crops, motions = extract_from_images([f.read() for f in imgs])
            if vec is None:
                st.error("Please upload at least 2 clear lip images.")
            else:
                n = sum(1 for d in dataset if d["word"] == word.strip()) + 1
                saved_dir = save_lip_frames(word, crops, f"imgs_{n}")
                dataset.append({"word": word.strip(), "features": vec, "expression": "Image Collection"})
                save_dataset(dataset)
                render_telemetry_dashboard(None, crops, motions, "Image Collection", f"✅ Learned **{word.strip()}** from {len(imgs)} images!")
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
    st.markdown('<div class="studio-card"><h4>📡 Real-Time Live Lip Tracking & Scanner</h4><p>Click <b>Start Live Scan</b> below to continuously track and scan your lip movement in real time — no photo button needed!</p></div>', unsafe_allow_html=True)
    components.html("""
    <div style="text-align:center; font-family:sans-serif; color:#f3e8ff; background:rgba(15,8,28,0.85); border:1px solid #a855f766; border-radius:14px; padding:16px;">
        <div style="margin-bottom:12px;">
            <button id="startBtn" style="background:linear-gradient(135deg,#7e22ce,#a855f7,#3b82f6); color:#fff; border:none; padding:10px 24px; border-radius:10px; font-weight:700; cursor:pointer; margin-right:8px;">▶ Start Live Scan</button>
            <button id="stopBtn" style="background:rgba(40,20,70,0.9); color:#e9d5ff; border:1px solid #a855f788; padding:10px 24px; border-radius:10px; font-weight:700; cursor:pointer;">⏹ Stop</button>
        </div>
        <video id="vid" autoplay playsinline style="display:none;"></video>
        <canvas id="canvas" width="640" height="400" style="width:100%; max-width:640px; border-radius:12px; border:2px solid #a855f7; box-shadow:0 0 24px rgba(168,85,247,0.35); background:#050208;"></canvas>
        <div style="display:flex; justify-content:center; gap:24px; margin-top:12px; font-size:16px;">
            <div>Motion Score: <strong id="score" style="color:#c084fc;">0.0</strong></div>
            <div>Status: <strong id="status" style="color:#60a5fa;">Idle</strong></div>
        </div>
    </div>
    <script>
        const vid = document.getElementById('vid');
        const canvas = document.getElementById('canvas');
        const ctx = canvas.getContext('2d');
        const scoreEl = document.getElementById('score');
        const statusEl = document.getElementById('status');
        let stream = null, running = false, prevFrame = null, scanY = 0;

        document.getElementById('startBtn').onclick = async () => {
            try {
                stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
                vid.srcObject = stream;
                running = true;
                requestAnimationFrame(loop);
            } catch (e) {
                statusEl.textContent = "Camera permission blocked";
            }
        };
        document.getElementById('stopBtn').onclick = () => {
            running = false;
            if (stream) stream.getTracks().forEach(t => t.stop());
            statusEl.textContent = "Stopped";
        };
        function loop() {
            if (!running) return;
            ctx.drawImage(vid, 0, 0, canvas.width, canvas.height);
            // Lip region box in center-lower frame
            const bx = canvas.width * 0.34, by = canvas.height * 0.50;
            const bw = canvas.width * 0.32, bh = canvas.height * 0.24;

            const imgData = ctx.getImageData(bx, by, bw, bh).data;
            if (prevFrame) {
                let diff = 0;
                for (let i = 0; i < imgData.length; i += 16) {
                    diff += Math.abs(imgData[i] - prevFrame[i]);
                }
                const score = (diff / (imgData.length / 16)).toFixed(1);
                scoreEl.textContent = score;
                statusEl.textContent = score > 8 ? "🗣️ Scanning Active Lip Movement" : "😐 Quiet / Waiting";
                statusEl.style.color = score > 8 ? "#c084fc" : "#60a5fa";
            }
            prevFrame = new Uint8ClampedArray(imgData);

            // Glowing purple lip-tracking box
            ctx.strokeStyle = "#c084fc";
            ctx.lineWidth = 3;
            ctx.strokeRect(bx, by, bw, bh);

            // Animated horizontal scan laser
            scanY = (scanY + 3) % bh;
            ctx.strokeStyle = "rgba(96, 165, 250, 0.9)";
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(bx, by + scanY);
            ctx.lineTo(bx + bw, by + scanY);
            ctx.stroke();

            ctx.fillStyle = "#e9d5ff";
            ctx.font = "bold 13px sans-serif";
            ctx.fillText("LIP SCAN ZONE", bx, by - 8);
            requestAnimationFrame(loop);
        }
    </script>
    """, height=520)

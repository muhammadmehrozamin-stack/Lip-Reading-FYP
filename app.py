import streamlit as st
import tempfile
import cv2
import numpy as np

st.set_page_config(page_title="Lip-Reading Chatbot", page_icon="🗣️")

st.title("🗣️ Silent Video Lip-Reading Chatbot")
st.write("Upload a short silent video to detect the face, crop the lips, and analyze lip movement.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "image" in message:
            st.image(message["image"], caption="Detected Lip Region", width=220)

uploaded_video = st.file_uploader("Upload a video (MP4, MOV, AVI)", type=["mp4", "mov", "avi"])

def analyze_lips(video_path):
    cap = cv2.VideoCapture(video_path)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    total_frames = 0
    detected_frames = 0
    sample_lip_crop = None
    prev_lip_gray = None
    motion_scores = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        total_frames += 1

        # Check every 3rd frame for speed
        if total_frames % 3 != 0:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))

        if len(faces) > 0:
            detected_frames += 1
            # Pick the largest face in frame
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])

            # Centered lip region
            lx1 = x + int(w * 0.25)
            lx2 = x + int(w * 0.75)
            ly1 = y + int(h * 0.55)
            ly2 = y + int(h * 0.85)

            lip_rgb = rgb[ly1:ly2, lx1:lx2]
            lip_gray = gray[ly1:ly2, lx1:lx2]

            if lip_rgb.size > 0:
                if sample_lip_crop is None:
                    sample_lip_crop = lip_rgb

                lip_resized = cv2.resize(lip_gray, (80, 40))
                if prev_lip_gray is not None:
                    diff = cv2.absdiff(lip_resized, prev_lip_gray)
                    motion_scores.append(float(np.mean(diff)))
                prev_lip_gray = lip_resized

    cap.release()
    return total_frames, detected_frames, sample_lip_crop, motion_scores

if uploaded_video is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile.write(uploaded_video.read())
    st.video(uploaded_video)

    if st.button("Analyze Lip Movements"):
        with st.spinner("Scanning video and detecting lips..."):
            total, detected, crop, motions = analyze_lips(tfile.name)

        user_msg = f"Uploaded video: **{uploaded_video.name}**"
        st.session_state.messages.append({"role": "user", "content": user_msg})

        if detected == 0:
            bot_msg = "I scanned the video, but couldn't find a clear front-facing face. Try a brighter, front-facing video."
            st.session_state.messages.append({"role": "assistant", "content": bot_msg})
        else:
            avg_motion = float(np.mean(motions)) if motions else 0.0
            speaking = "Yes — clear lip movement detected." if avg_motion > 4.0 else "Minimal lip movement detected."
            bot_msg = (
                f"✅ **Lips detected!**\n\n"
                f"- Total video frames: **{total}**\n"
                f"- Frames with face/lips tracked: **{detected}**\n"
                f"- Lip motion score: **{avg_motion:.2f}**\n"
                f"- Active speaking detected: **{speaking}**\n\n"
                f"*(Next step: connect the AI lip-to-text model to convert these cropped lip frames into exact words.)*"
            )
            entry = {"role": "assistant", "content": bot_msg}
            if crop is not None:
                entry["image"] = crop
            st.session_state.messages.append(entry)

        st.rerun()
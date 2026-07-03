import streamlit as st
import pandas as pd
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from datetime import datetime
import os
import google.generativeai as genai

st.set_page_config(page_title="MoodAI", layout="wide")

# ---------------- STATE ----------------
if "name" not in st.session_state:
    st.session_state.name = ""

if "page" not in st.session_state:
    st.session_state.page = "home"

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---------------- CLEAN CSS ----------------
st.markdown("""
<style>

/* BACKGROUND */
[data-testid="stAppViewContainer"] {
    background: radial-gradient(circle at 20% 30%, #1a2a6c, #0f2027, #000000);
}

/* FIXED STARS LAYER */
.stars {
    position: fixed;
    width: 100%;
    height: 100%;
    z-index: -1;
}

/* STAR */
.star {
    position: absolute;
    width: 2px;
    height: 2px;
    background: white;
    opacity: 0.8;
    animation: moveStars linear infinite;
}

@keyframes moveStars {
    from { transform: translateY(0); }
    to { transform: translateY(-100vh); }
}

/* CENTER CONTENT */
.main-center {
    display: flex;
    justify-content: center;
    align-items: center;
    height: 70vh;
}

/* CARD */
.card {
    background: rgba(255,255,255,0.15);
    padding: 30px;
    border-radius: 15px;
    backdrop-filter: blur(15px);
    box-shadow: 0 10px 40px rgba(0,0,0,0.3);
    text-align: center;
    color: white;
}

/* BUTTON */
.stButton>button {
    width: 100%;
    border-radius: 10px;
    padding: 12px;
    background: linear-gradient(45deg, #84fab0, #8fd3f4);
    color: black;
    font-weight: bold;
    margin-top: 10px;
}

</style>

<div class="stars"></div>
""", unsafe_allow_html=True)

# --------- GENERATE STARS ONCE ----------
if "stars_generated" not in st.session_state:
    star_html = ""
    for i in range(80):
        star_html += f"""
        <div class="star" style="
            left:{np.random.randint(0,100)}vw;
            top:{np.random.randint(0,100)}vh;
            animation-duration:{np.random.randint(5,10)}s;">
        </div>
        """
    st.session_state.stars_html = star_html
    st.session_state.stars_generated = True

st.markdown(st.session_state.stars_html, unsafe_allow_html=True)

# ---------------- GEMINI ----------------
genai.configure(api_key="YOUR_API_KEY")
chat_model = genai.GenerativeModel("gemini-pro")

# ---------------- MODEL ----------------
@st.cache_resource
def load_model_file():
    return load_model("emotion_model.hdf5")

model = load_model_file()

EMOTIONS = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

FILE = "user_mood.csv"
if not os.path.exists(FILE):
    pd.DataFrame(columns=["Name","Time","Mood","Reason"]).to_csv(FILE,index=False)

# ---------------- LOGIN ----------------
if st.session_state.name == "":

    st.markdown('<div class="main-center">', unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1,2,1])

    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.title("Enter Your Name 👋")

        name = st.text_input("Your Name")

        if st.button("Start"):
            if name:
                st.session_state.name = name
                st.rerun()

        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- MAIN ----------------
else:

    # -------- SIDEBAR --------
    st.sidebar.title("🤖 MoodAI")

    if st.sidebar.button("🏠 Home"):
        st.session_state.page = "home"

    if st.sidebar.button("💡 Recommend"):
        st.session_state.page = "recommend"

    if st.sidebar.button("👤 Profile"):
        st.session_state.page = "profile"

    page = st.session_state.page

    # -------- HOME --------
    if page == "home":

        st.markdown('<div class="main-center">', unsafe_allow_html=True)

        col1, col2, col3 = st.columns([1,2,1])

        with col2:
            st.markdown('<div class="card">', unsafe_allow_html=True)

            st.markdown(f"### Hey {st.session_state.name} 👋")

            if st.button("😊 Track Emotion"):
                st.session_state.page = "track"
                st.rerun()

            if st.button("🎥 Detect Emotion"):
                st.session_state.page = "detect"
                st.rerun()

            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    # -------- TRACK --------
    elif page == "track":

        st.markdown('<div class="main-center">', unsafe_allow_html=True)

        col1, col2, col3 = st.columns([1,2,1])

        with col2:
            st.markdown('<div class="card">', unsafe_allow_html=True)

            st.title("Track Mood")

            mood = st.selectbox("Mood", EMOTIONS)
            reason = st.text_area("Reason")

            if st.button("Save"):
                pd.DataFrame([[st.session_state.name, datetime.now(), mood, reason]],
                             columns=["Name","Time","Mood","Reason"])\
                    .to_csv(FILE, mode='a', header=False, index=False)

                st.success("Saved")

            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    # -------- DETECT --------
    elif page == "detect":

        st.title("Live Detection")

        run = st.checkbox("Start Camera")

        FRAME = st.image([])
        cap = cv2.VideoCapture(0)

        while run:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )

            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            for (x,y,w,h) in faces:
                face = cv2.resize(gray[y:y+h, x:x+w], (48,48))/255.0
                face = np.reshape(face, (1,48,48,1))

                pred = model.predict(face, verbose=0)
                emotion = EMOTIONS[np.argmax(pred)]

                cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
                cv2.putText(frame, emotion,(x,y-10),
                            cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,255,0),2)

            FRAME.image(frame, channels="BGR")

        cap.release()

    # -------- RECOMMEND --------
    elif page == "recommend":
        st.title("💡 Recommendations")

        user_input = st.text_input("Ask AI")

        if user_input:
            res = chat_model.generate_content(user_input)
            st.write(res.text)

    # -------- PROFILE --------
    elif page == "profile":
        st.title("👤 Profile")
        st.write("Name:", st.session_state.name)
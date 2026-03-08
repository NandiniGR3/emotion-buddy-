# app.py
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import librosa
import tempfile
import sounddevice as sd
import scipy.io.wavfile as wav
import speech_recognition as sr
from collections import defaultdict
from datetime import datetime
import pickle
import os

# ---------------------------
# Page Config
# ---------------------------
st.set_page_config(page_title="Emotion Buddy", layout="wide")
st.title("Emotion Buddy — Text, Audio & Microphone Emotion Analyzer")
st.write("Analyze emotions from text, uploaded audio, or live microphone input.")

# ---------------------------
# Persistent Memory
# ---------------------------
MEMORY_FILE = "emotion_memory.pkl"

if os.path.exists(MEMORY_FILE):
    with open(MEMORY_FILE, "rb") as f:
        st.session_state.memory = pickle.load(f)
else:
    st.session_state.memory = []

if "awaiting_reply" not in st.session_state:
    st.session_state.awaiting_reply = False

if "last_agent_emotion" not in st.session_state:
    st.session_state.last_agent_emotion = None

# ---------------------------
# Emotion Labels
# ---------------------------
emotion_labels = ["happy", "sad", "angry", "fear", "confused", "neutral"]

# ---------------------------
# Recommendations
# ---------------------------
recommendations = {
    "happy": {
        "songs": ["https://www.youtube.com/watch?v=ZbZSe6N_BXs"],
        "quotes": ["Happiness grows when shared."],
        "activities": ["Dance", "Celebrate small wins"]
    },
    "sad": {
        "songs": ["https://www.youtube.com/watch?v=RBumgq5yVrA"],
        "quotes": ["This too shall pass."],
        "activities": ["Meditation", "Talk to someone"]
    },
    "angry": {
        "songs": ["https://www.youtube.com/watch?v=8SbUC-UaAxE"],
        "quotes": ["Pause. Breathe. Respond calmly."],
        "activities": ["Walking", "Breathing exercise"]
    },
    "fear": {
        "songs": ["https://www.youtube.com/watch?v=vh1V5QXZ8o8"],
        "quotes": ["Courage begins with one step."],
        "activities": ["Yoga", "Mindfulness"]
    },
    "confused": {
        "songs": ["https://www.youtube.com/watch?v=2OEL4P1Rz04"],
        "quotes": ["Clarity comes with patience."],
        "activities": ["Write thoughts", "Relax"]
    },
    "neutral": {
        "songs": ["https://www.youtube.com/watch?v=DWcJFNfaw9c"],
        "quotes": ["Balance is power."],
        "activities": ["Reading", "Light music"]
    }
}

# ---------------------------
# Emotion Detection (Text)
# ---------------------------
def detect_emotion_from_text(text):
    text = text.lower()
    scores = defaultdict(int)
    keywords = {
        "happy": ["happy", "joy", "excited", "pleased", "delighted"],
        "sad": ["sad", "depressed", "unhappy", "down", "cry"],
        "angry": ["angry", "mad", "furious", "irritated"],
        "fear": ["fear", "scared", "nervous", "anxious"],
        "confused": ["confused", "confusion", "uncertain"],
        "neutral": ["okay", "fine", "normal"]
    }
    for emotion, words in keywords.items():
        for w in words:
            if w in text:
                scores[emotion] += 1
    if not scores:
        scores["neutral"] = 1
    total = sum(scores.values())
    return {k: float(v / total) for k, v in scores.items()}

# ---------------------------
# Emotion Detection (Audio)
# ---------------------------
def detect_emotion_from_audio(audio_path):
    y, sr_ = librosa.load(audio_path, duration=5)
    energy = float(np.mean(librosa.feature.rms(y=y)))
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr_)
    probs = {
        "happy": min(float(tempo) / 200, 1.0),
        "sad": max(0.4 - energy, 0.0),
        "angry": min(energy * 2, 1.0),
        "fear": max(0.3 - energy, 0.0),
        "confused": 0.1,
        "neutral": 0.2
    }
    total = sum(probs.values())
    return {k: float(v / total) for k, v in probs.items()}

# ---------------------------
# Speech to Text
# ---------------------------
def speech_to_text(audio_path):
    r = sr.Recognizer()
    try:
        with sr.AudioFile(audio_path) as source:
            audio = r.record(source)
        return r.recognize_google(audio)
    except Exception:
        return "(Speech features analyzed, no speech-to-text used)"

# ---------------------------
# Charts
# ---------------------------
def show_charts(probabilities):
    labels = list(probabilities.keys())
    values = np.array(list(probabilities.values()), dtype=float)
    col1, col2 = st.columns(2)

    # Pie Chart
    with col1:
        fig1, ax1 = plt.subplots()
        ax1.pie(values, labels=labels, autopct="%1.1f%%", startangle=140)
        ax1.set_title("Emotion Distribution")
        st.pyplot(fig1)

    # Radar Chart
    with col2:
        values_r = np.append(values, values[0])
        angles = np.append(np.linspace(0, 2*np.pi, len(labels), endpoint=False), 0)
        fig2, ax2 = plt.subplots(subplot_kw=dict(polar=True))
        ax2.plot(angles, values_r)
        ax2.fill(angles, values_r, alpha=0.25)
        ax2.set_thetagrids(np.degrees(angles[:-1]), labels)
        ax2.set_ylim(0, 1)
        ax2.set_title("Emotion Radar")
        st.pyplot(fig2)

# ---------------------------
# Agent Responses
# ---------------------------
def agent_response(current_emotion):
    if st.session_state.last_agent_emotion == current_emotion:
        st.session_state.awaiting_reply = True
        return "You’ve been feeling consistently " + current_emotion + ". Would you like support or suggestions?"
    else:
        st.session_state.last_agent_emotion = current_emotion
        return f"Noted. Your current emotion is **{current_emotion}**."

def handle_yes_no(reply, emotion):
    yes = ["yes", "y", "1"]
    no = ["no", "n", "0"]
    r = reply.lower().strip()
    if r in yes:
        rec = recommendations.get(emotion, recommendations["neutral"])
        return f"Try this:\n- {rec['quotes'][0]}\n- Activity: {rec['activities'][0]}"
    elif r in no:
        return "Okay. I am here whenever you need me."
    else:
        return "Please reply with yes / y / 1 or no / n / 0"

# ---------------------------
# Input Options
# ---------------------------
option = st.radio("Choose input type:", ["Text", "Upload Audio", "Microphone"])

def process_input(text, probs):
    main_emotion = max(probs, key=probs.get)
    st.session_state.memory.append({
        "time": datetime.now().strftime("%H:%M:%S"),
        "input": text,
        "emotion": main_emotion
    })
    # Display detected text
    st.write(f"Detected text: {text}")
    show_charts(probs)
    st.subheader("Agent Response")
    st.write(agent_response(main_emotion))
    return main_emotion

# ---------------------------
# TEXT INPUT
# ---------------------------
if option == "Text":
    text = st.text_area("Enter your feelings:")
    if st.button("Analyze Emotion"):
        probs = detect_emotion_from_text(text)
        main_emotion = process_input(text, probs)

# ---------------------------
# AUDIO UPLOAD
# ---------------------------
elif option == "Upload Audio":
    audio_file = st.file_uploader("Upload WAV audio", type=["wav"])
    if audio_file and st.button("Analyze Uploaded Audio"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(audio_file.read())
            tmp.flush()
            text = speech_to_text(tmp.name)
            probs = detect_emotion_from_audio(tmp.name)
            main_emotion = process_input(text, probs)

# ---------------------------
# MICROPHONE
# ---------------------------
elif option == "Microphone":
    if st.button("Record 10 seconds"):
        fs = 16000
        recording = sd.rec(int(10 * fs), samplerate=fs, channels=1, dtype="int16")
        sd.wait()
        wav.write("mic.wav", fs, recording)
        text = speech_to_text("mic.wav")
        probs = detect_emotion_from_audio("mic.wav")
        main_emotion = process_input(text, probs)

# ---------------------------
# Handle Follow-up Yes/No
# ---------------------------
if st.session_state.awaiting_reply:
    reply = st.text_input("Your reply (yes / no):")
    if reply:
        emotion = st.session_state.memory[-1]["emotion"]
        st.write(handle_yes_no(reply, emotion))
        st.session_state.awaiting_reply = False

# ---------------------------
# Emotion Trend Graph
# ---------------------------
if st.session_state.memory:
    times = [m["time"] for m in st.session_state.memory]
    emotions = [m["emotion"] for m in st.session_state.memory]
    counts = {e: [] for e in emotion_labels}

    for e in emotion_labels:
        total = 0
        for emo in emotions:
            if emo == e:
                total += 1
            counts[e].append(total)

    plt.figure(figsize=(10,4))
    for e in emotion_labels:
        plt.plot(times, counts[e], label=e)
    plt.xlabel("Time")
    plt.ylabel("Cumulative Count")
    plt.title("Emotion Trend Over Time")
    plt.xticks(rotation=45)
    plt.legend()
    st.pyplot(plt)

# ---------------------------
# Save Memory
# ---------------------------
with open(MEMORY_FILE, "wb") as f:
    pickle.dump(st.session_state.memory, f)

# ---------------------------
# Memory Viewer
# ---------------------------
with st.expander("Emotion Memory"):
    for m in st.session_state.memory:
        st.write(f"[{m['time']}] {m['emotion']} → {m['input']}")

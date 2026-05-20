import streamlit as st
import librosa
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder
import sounddevice as sd
import scipy.io.wavfile as wav
import tempfile
import ext_features

# Load model + encoder
model = load_model("emotion_model.keras")
encoder = LabelEncoder()
encoder.classes_ = np.load("classes.npy", allow_pickle=True)

# --- Record live audio ---
def record_audio(duration=5, sr=22050):
    st.info("Recording...")
    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1)
    sd.wait()
    temp_wav = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    wav.write(temp_wav.name, sr, audio)
    return temp_wav.name

# --- Streamlit UI ---
st.title("🎤 Speech Emotion Recognition App")
st.write("Upload a speech audio file or record live and get the predicted emotion.")

option = st.radio("Choose input method:", ["Upload file", "Record live"])

if option == "Upload file":
    uploaded_file = st.file_uploader("Choose an audio file", type=["wav"])
    if uploaded_file is not None:
        with open("temp.wav", "wb") as f:
            f.write(uploaded_file.getbuffer())
        file_path = "temp.wav"

elif option == "Record live":
    duration = st.slider("Recording duration (seconds)", 3, 10, 5)
    if st.button("Start Recording"):
        file_path = record_audio(duration=duration)
        st.audio(file_path, format="audio/wav")

# --- Run prediction if file_path exists ---
if "file_path" in locals():
    features = ext_features.extract_features(file_path).reshape(1, -1, 1)
    prediction = model.predict(features)
    emotion = encoder.inverse_transform([np.argmax(prediction)])
    st.success(f"Predicted Emotion: **{emotion[0]}**")

    y, sr = librosa.load(file_path, duration=3, offset=0.5)
    st.write("Spectrogram:")
    st.audio(file_path, format="audio/wav")
    import matplotlib.pyplot as plt
    import librosa.display
    fig, ax = plt.subplots()
    S = librosa.feature.melspectrogram(y=y, sr=sr)
    librosa.display.specshow(librosa.power_to_db(S, ref=np.max), sr=sr, ax=ax)
    st.pyplot(fig)

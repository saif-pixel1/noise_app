import streamlit as st
import sounddevice as sd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

st.title("AI-Based Noise Level Classifier")

duration = st.slider("Recording Duration (seconds)", 1, 5, 3)
sample_rate = 44100

if st.button("🎤 Record Audio"):
    st.write("Recording...")
    audio = sd.rec(int(duration * sample_rate),
                   samplerate=sample_rate,
                   channels=1,
                   dtype='float64')
    sd.wait()
    st.success("Recording Finished")

    rms = np.sqrt(np.mean(audio**2))
    loudness = rms * 1000
    st.write("Loudness Value:", loudness)

    # Training data
    X = np.array([[10], [20], [35], [50], [65], [80], [95]])
    y = np.array([0, 0, 0, 1, 1, 2, 2])

    model = KNeighborsClassifier(n_neighbors=3)
    model.fit(X, y)

    prediction = model.predict([[loudness]])
    labels = ["LOW", "MEDIUM", "HIGH"]

    st.subheader("Noise Level:")
    st.success(labels[prediction[0]])



import streamlit as st
import numpy as np
import soundfile as sf
from sklearn.neighbors import KNeighborsClassifier

st.title("AI-Based Noise Level Classifier")

uploaded_file = st.file_uploader("Upload an audio file (.wav)", type=["wav"])

if uploaded_file is not None:
    audio, sample_rate = sf.read(uploaded_file)

    if audio.ndim > 1:
        audio = audio[:, 0]  # convert to mono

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




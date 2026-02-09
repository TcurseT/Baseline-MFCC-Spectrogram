import os
import json
import librosa
import librosa.display
import numpy as np
import tensorflow as tf
import streamlit as st
import matplotlib.pyplot as plt
from streamlit_extras.add_vertical_space import add_vertical_space
from warnings import filterwarnings
filterwarnings('ignore')


def streamlit_config():

    st.set_page_config(page_title='Classification', layout='centered')

    page_background_color = """
    <style>
    [data-testid="stHeader"] {
        background: rgba(0,0,0,0);
    }
    </style>
    """
    st.markdown(page_background_color, unsafe_allow_html=True)

    st.markdown(
        '<h1 style="text-align: center;">Bird Sound Classification</h1>',
        unsafe_allow_html=True
    )
    add_vertical_space(4)


streamlit_config()


def prediction(audio_file):

    with open('prediction.json', mode='r') as f:
        prediction_dict = json.load(f)

    y, sr = librosa.load(audio_file, sr=22050)

    model = tf.keras.models.load_model('model.h5')

    window_size = 2 * sr
    hop_size = sr

    all_predictions = []

    for start in range(0, len(y) - window_size, hop_size):
        y_chunk = y[start:start + window_size]

        mel_spec = librosa.feature.melspectrogram(
            y=y_chunk,
            sr=sr,
            n_mels=128,
            n_fft=2048,
            hop_length=512
        )

        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

        mfcc = librosa.feature.mfcc(
            S=mel_spec_db,
            n_mfcc=13
        )

        mfcc = np.mean(mfcc, axis=1)
        mfcc = mfcc.reshape(1, -1)

        all_predictions.append(mfcc)

    if len(all_predictions) == 0:
        st.error("Audio too short for analysis.")
        return

    X = np.vstack(all_predictions)
    preds = model.predict(X)
    prediction = np.mean(preds, axis=0, keepdims=True)

    target_label = int(np.argmax(prediction))
    predicted_class = prediction_dict.get(
        str(target_label),
        f"Unknown Bird ({target_label})"
    )

    confidence = round(float(np.max(prediction) * 100), 2)

    add_vertical_space(1)
    st.markdown(
        f'<h4 style="text-align: center; color: orange;">Prediction Confidence: {confidence}%</h4>',
        unsafe_allow_html=True
    )

    st.markdown(
        "<h3 style='text-align:center;'>Top Predictions</h3>",
        unsafe_allow_html=True
    )

    top_indices = np.argsort(prediction[0])[::-1][:5]

    for idx in top_indices:
        bird_name = prediction_dict.get(str(idx), f"Unknown Bird ({idx})")
        prob = round(float(prediction[0][idx] * 100), 2)
        st.markdown(
            f"<p style='text-align:center;'>{bird_name} : <b>{prob}%</b></p>",
            unsafe_allow_html=True
        )

    add_vertical_space(1)

    st.markdown(
        f'<h3 style="text-align: center; color: green;">{predicted_class}</h3>',
        unsafe_allow_html=True
    )

    add_vertical_space(2)

    # ---- CORRECT SPECTROGRAM DISPLAY ----
    st.markdown("<h3 style='text-align:center;'>Mel Spectrogram</h3>", unsafe_allow_html=True)

    mel_full = librosa.feature.melspectrogram(y=y, sr=sr)
    mel_full_db = librosa.power_to_db(mel_full, ref=np.max)

    fig, ax = plt.subplots(figsize=(10, 4))
    img = librosa.display.specshow(
        mel_full_db,
        sr=sr,
        x_axis='time',
        y_axis='mel',
        ax=ax
    )
    fig.colorbar(img, ax=ax, format='%+2.0f dB')
    ax.set(title='Mel Spectrogram')

    st.pyplot(fig)
    plt.close(fig)


_, col2, _ = st.columns([0.1, 0.9, 0.1])
with col2:
    input_audio = st.file_uploader(
        label='Upload the Audio',
        type=['mp3', 'wav']
    )

if input_audio is not None:
    _, col2, _ = st.columns([0.2, 0.8, 0.2])
    with col2:
        prediction(input_audio)

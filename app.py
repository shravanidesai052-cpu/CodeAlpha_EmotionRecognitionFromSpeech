import json
from pathlib import Path
import io
import numpy as np
import librosa
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import streamlit as st
import tensorflow as tf
from src.audio_utils import load_audio, extract_mfcc, audio_summary, SAMPLE_RATE

st.set_page_config(page_title="VocalSense AI", page_icon="🎙️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:radial-gradient(circle at 8% 0%,#172554 0%,#0b1224 36%,#080d19 75%); color:#eef2ff;}
.block-container {padding-top:2rem; max-width:1320px;}
h1,h2,h3 {font-family:'Space Grotesk',sans-serif;color:#f8fafc;}
.hero {padding:28px 30px;border:1px solid rgba(148,163,184,.22);border-radius:24px;
background:linear-gradient(120deg,rgba(30,41,89,.92),rgba(15,23,42,.86));
box-shadow:0 20px 60px rgba(0,0,0,.22);margin-bottom:22px;}
.eyebrow {color:#67e8f9;text-transform:uppercase;letter-spacing:2px;font-size:12px;font-weight:800;}
.hero h1 {font-size:42px;margin:8px 0 4px;}
.hero p {color:#cbd5e1;font-size:16px;margin:0;}
.panel {background:rgba(15,23,42,.78);border:1px solid rgba(148,163,184,.18);
border-radius:20px;padding:20px 22px;margin-bottom:16px;}
.metric {background:linear-gradient(145deg,rgba(30,41,59,.95),rgba(15,23,42,.95));
border:1px solid rgba(148,163,184,.16);border-radius:17px;padding:17px;}
.metric small {color:#94a3b8;font-size:12px;text-transform:uppercase;letter-spacing:1px;}
.metric strong {display:block;color:#f8fafc;font-size:25px;margin-top:6px;}
div[data-testid="stFileUploader"], div[data-testid="stAudioInput"] {background:rgba(30,41,59,.5);border-radius:14px;}
.stButton>button {border-radius:12px;border:0;background:linear-gradient(90deg,#06b6d4,#6366f1);
color:white;font-weight:800;padding:.65rem 1.2rem;}
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_model():
    path = Path("models/emotion_cnn.keras")
    if not path.exists():
        return None
    return tf.keras.models.load_model(path)

def fig_theme(fig):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#dbeafe", margin=dict(l=10,r=10,t=35,b=10),
        xaxis=dict(gridcolor="rgba(148,163,184,.12)"),
        yaxis=dict(gridcolor="rgba(148,163,184,.12)")
    )
    return fig

st.markdown("""
<div class="hero">
  <div class="eyebrow">AI • Deep Learning • Audio Intelligence</div>
  <h1>🎙️ VocalSense AI</h1>
  <p>Understand the emotion behind the voice — analyze speech, explore acoustic signals, and view model confidence.</p>
</div>
""", unsafe_allow_html=True)

model = get_model()
if model is None:
    st.warning("The trained model is not installed yet. Follow the Training section in the sidebar/README, then restart the app. The audio explorer works now; emotion predictions activate after training.")

with st.sidebar:
    st.markdown("## ✨ VocalSense")
    st.caption("Speech Emotion Recognition")
    page = st.radio("Workspace", ["Analyze audio", "About the model", "Training guide"])
    st.divider()
    st.caption("Model: MFCC + 2D CNN")
    st.caption("Dataset: RAVDESS")
    st.caption("Classes: 8 emotions")

if page == "Analyze audio":
    left, right = st.columns([1.05, .95], gap="large")
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("01 · Add a voice sample")
        source_mode = st.segmented_control("Input method", ["Upload audio", "Record voice"], default="Upload audio")
        audio_file = None
        if source_mode == "Upload audio":
            audio_file = st.file_uploader("Choose WAV, MP3, or OGG", type=["wav","mp3","ogg","m4a"])
        else:
            audio_file = st.audio_input("Record a short voice sample")
        st.caption("Tip: use a clear 2–5 second speech clip with minimal background noise.")
        st.markdown('</div>', unsafe_allow_html=True)

    if audio_file is not None:
        try:
            y, sr = load_audio(audio_file)
            st.audio(audio_file)
            features = extract_mfcc(y, sr)
            summary = audio_summary(y, sr)
            with right:
                st.markdown('<div class="panel">', unsafe_allow_html=True)
                st.subheader("02 · Acoustic snapshot")
                c1,c2 = st.columns(2)
                c1.metric("Duration", f"{summary['Duration']:.2f} sec")
                c2.metric("Sample rate", f"{sr:,} Hz")
                c1.metric("RMS energy", f"{summary['RMS energy']:.4f}")
                c2.metric("Zero-crossing rate", f"{summary['Zero-crossing rate']:.4f}")
                st.markdown('</div>', unsafe_allow_html=True)

            st.markdown("### Audio intelligence")
            chart1, chart2 = st.columns(2, gap="large")
            with chart1:
                st.markdown('<div class="panel">', unsafe_allow_html=True)
                st.markdown("**Waveform**")
                times = np.arange(len(y))/sr
                fig = px.line(x=times[::100], y=y[::100], labels={"x":"Time (seconds)","y":"Amplitude"})
                st.plotly_chart(fig_theme(fig), use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)
            with chart2:
                st.markdown('<div class="panel">', unsafe_allow_html=True)
                st.markdown("**MFCC feature map**")
                fig, ax = plt.subplots(figsize=(7,3))
                fig.patch.set_alpha(0)
                ax.set_facecolor("#0f172a")
                ax.imshow(features, aspect="auto", origin="lower", cmap="magma")
                ax.set_xlabel("Time frames", color="#cbd5e1")
                ax.set_ylabel("MFCC coefficient", color="#cbd5e1")
                ax.tick_params(colors="#cbd5e1")
                for s in ax.spines.values(): s.set_color("#334155")
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
                st.markdown('</div>', unsafe_allow_html=True)

            st.markdown("### 03 · Emotion prediction")
            if model is not None:
                class_path = Path("models/class_names.json")
                if class_path.exists():
                    classes = json.loads(class_path.read_text())
                else:
                    classes = ["neutral","calm","happy","sad","angry","fearful","disgust","surprised"]
                if st.button("✨ Analyze emotion", type="primary", use_container_width=True):
                    with st.spinner("Reading vocal patterns..."):
                        probabilities = model.predict(features[np.newaxis,...,np.newaxis], verbose=0)[0]
                    idx = int(np.argmax(probabilities))
                    emotion = classes[idx].capitalize()
                    confidence = float(probabilities[idx])*100
                    st.session_state["last_prediction"] = (emotion, confidence, probabilities, classes)
                if "last_prediction" in st.session_state:
                    emotion, confidence, probs, classes = st.session_state["last_prediction"]
                    st.markdown('<div class="panel">', unsafe_allow_html=True)
                    st.markdown(f"**Detected vocal emotion**")
                    st.markdown(f"<h2 style='font-size:36px;margin:0'>{emotion}</h2>", unsafe_allow_html=True)
                    st.progress(min(confidence/100,1.0), text=f"Model confidence: {confidence:.1f}%")
                    st.caption("This is a model estimate from vocal patterns, not a reliable assessment of a person's true feelings.")
                    df = pd.DataFrame({"Emotion":[x.capitalize() for x in classes],"Confidence":probs})
                    fig = px.bar(df.sort_values("Confidence",ascending=True), x="Confidence", y="Emotion", orientation="h",
                                 range_x=[0,1], text=df.sort_values("Confidence",ascending=True)["Confidence"].map(lambda v:f"{v:.1%}"))
                    fig.update_traces(marker_color="#22d3ee", textposition="outside")
                    st.plotly_chart(fig_theme(fig), use_container_width=True)
                    st.markdown('</div>', unsafe_allow_html=True)
            else:
                st.info("Train and save the CNN model to enable emotion predictions. You can still inspect the waveform and MFCCs above.")
        except Exception as e:
            st.error(f"Could not process this audio file: {e}")
    else:
        with right:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.subheader("Your analysis will appear here")
            st.write("Upload or record speech to view acoustic metrics, waveform, MFCC features, and emotion predictions.")
            st.markdown('</div>', unsafe_allow_html=True)

elif page == "About the model":
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.header("How VocalSense works")
    st.write("The pipeline converts speech into Mel-Frequency Cepstral Coefficients (MFCCs), then a Convolutional Neural Network learns patterns associated with the dataset's emotion labels.")
    st.markdown("""
    1. **Audio preprocessing** — convert to mono, resample to 22.05 kHz, and standardize clip length.
    2. **Feature extraction** — calculate 40 MFCC coefficients over 130 time frames.
    3. **Deep learning** — a 2D CNN learns local time-frequency patterns.
    4. **Prediction** — softmax scores provide a probability distribution across eight RAVDESS labels.
    """)
    st.info("Emotion recognition from voice is imperfect. Accent, language, acting style, recording quality, and individual differences can affect predictions. Do not use it for hiring, diagnosis, surveillance, or other high-stakes decisions.")
    st.markdown('</div>', unsafe_allow_html=True)

else:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.header("Train your own model")
    st.markdown("""
    **1.** Download the RAVDESS *Audio_Speech_Actors_01-24* dataset and extract it into `data/ravdess/`.

    **2.** Install dependencies:
    ```bash
    python -m venv .venv
    # Windows PowerShell
    .venv\\Scripts\\Activate.ps1
    python -m pip install -r requirements.txt
    ```

    **3.** Train:
    ```bash
    python train.py --data data/ravdess --epochs 35
    ```

    **4.** Run the dashboard:
    ```bash
    streamlit run app.py
    ```
    """)
    st.write("The training script saves the best model, class names, and validation metrics in `models/`.")
    st.markdown('</div>', unsafe_allow_html=True)

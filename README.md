# 🎙️ VocalSense AI — Speech Emotion Recognition

A deep-learning application that analyzes speech audio and predicts one of eight emotion labels using **MFCC features + a 2D Convolutional Neural Network (CNN)**.

> This repository contains the complete application and training pipeline. You must train the model on RAVDESS before the prediction feature becomes available. No pretrained weights or fabricated predictions are included.

## ✨ Features

- Upload speech audio (WAV, MP3, OGG, M4A)
- Record a voice sample directly in the browser (Streamlit audio input)
- Audio preprocessing: mono, 22.05 kHz, fixed 3-second clips
- MFCC feature extraction and visualization
- Waveform visualization and acoustic summary
- CNN-based eight-class emotion prediction
- Confidence/probability chart for all classes
- Responsive dark dashboard with separate analysis, model, and training views

## 🧠 Emotion classes

RAVDESS labels used by this project:

| Code | Label |
|---|---|
| 01 | Neutral |
| 02 | Calm |
| 03 | Happy |
| 04 | Sad |
| 05 | Angry |
| 06 | Fearful |
| 07 | Disgust |
| 08 | Surprised |

## 🧰 Tech stack

Python · Streamlit · TensorFlow/Keras · Librosa · NumPy · Plotly · Matplotlib · Scikit-learn

## 📁 Project structure

```text
SpeechEmotionAI/
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── src/
│   ├── audio_utils.py
│   └── model.py
├── data/
│   └── ravdess/              # Add the extracted dataset here (not committed)
└── models/
    ├── .gitkeep
    ├── emotion_cnn.keras    # Created after training (not committed)
    ├── class_names.json
    └── training_metrics.json
```

## 🚀 Setup on Windows (VS Code / PowerShell)

### 1. Open the project folder

```powershell
cd path\to\SpeechEmotionAI
```

### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Install packages

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

TensorFlow wheel availability depends on your Python version and operating system. Python 3.10–3.12 is a practical starting point; use a compatible TensorFlow release if installation fails.

## 📦 Dataset

Use the **RAVDESS Audio_Speech_Actors_01-24** speech audio dataset. Download it from the official Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS) project page:

https://zenodo.org/records/1188976

Extract the speech audio actor folders into:

```text
data/ravdess/
```

The training script searches recursively for `.wav` files and reads the emotion code from the standard RAVDESS filename.

Please review the dataset's license/terms before redistributing any audio. Do not commit the dataset to GitHub.

## 🏋️ Train the CNN

```powershell
python train.py --data data/ravdess --epochs 35 --batch-size 32
```

Training performs an 80/20 stratified train-validation split, uses class weights, early stopping, and learning-rate reduction. The best checkpoint is saved to `models/emotion_cnn.keras`.

After training, you should see:

- `models/emotion_cnn.keras`
- `models/class_names.json`
- `models/training_metrics.json`

The validation score is dependent on the data split, environment, and training run. Report your measured score; do not assume a particular accuracy.

## ▶️ Run the app

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`).

## 🧪 Suggested testing

1. Upload a clear RAVDESS `.wav` sample.
2. Confirm the waveform and MFCC plot appear.
3. Run **Analyze emotion** and verify the probability distribution is shown.
4. Test a short browser recording.
5. Test a noisy or silent clip and note the limitations.

## 🔬 Methodology

```text
Speech audio
    ↓
Mono conversion + resampling + 3-second standardization
    ↓
40 MFCC coefficients × 130 time frames
    ↓
2D CNN + Batch Normalization + Pooling + Dropout
    ↓
Dense layer + Softmax
    ↓
8 emotion class scores
```

## ⚠️ Limitations and responsible use

- Emotion is complex; vocal expression is not proof of a person's internal emotional state.
- Predictions may be affected by speaker, language, accent, acted dataset speech, background noise, microphone, and recording conditions.
- Confidence is the model's score, not a calibrated probability of a person's actual emotion.
- This project is for educational experimentation. Do not use it for hiring, clinical diagnosis, policing, surveillance, or other high-stakes decisions.

## 📌 Future enhancements

- Speaker-independent evaluation (hold out actors during testing)
- LSTM/CRNN architecture comparison
- Data augmentation (noise, pitch shift, time stretch)
- Multilingual and cross-dataset evaluation (e.g., TESS / EMO-DB)
- Model explainability and calibrated confidence
- Export inference API with FastAPI and deploy the UI

## Screenshots

## Dashboard
<img width="1772" height="907" alt="image" src="https://github.com/user-attachments/assets/09de5eca-9772-4778-9faa-d5c3cfb03cf1" />

## Uploading Audio File
<img width="993" height="871" alt="image" src="https://github.com/user-attachments/assets/63737fb9-797a-4482-9cf7-eb21d6c51357" />

## Emption Prediction
<img width="1238" height="838" alt="image" src="https://github.com/user-attachments/assets/6ef3175a-d06c-4fcc-8e9b-071f4713dc5e" />


## 👩‍💻 Author

Shravani Dushil Desai
shravanidesai052@gmail.com

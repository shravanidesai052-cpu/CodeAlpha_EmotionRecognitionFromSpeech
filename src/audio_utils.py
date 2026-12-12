import numpy as np
import librosa

SAMPLE_RATE = 22050
DURATION = 3.0
N_MFCC = 40
MAX_LEN = 130

def load_audio(source, sr=SAMPLE_RATE, duration=DURATION):
    """Load audio from a file path or file-like object and standardize its length."""
    y, _ = librosa.load(source, sr=sr, mono=True, duration=duration)
    target_len = int(sr * duration)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]
    return y, sr

def extract_mfcc(y, sr=SAMPLE_RATE):
    """Return a fixed-size, per-clip normalized MFCC feature map."""
    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=N_MFCC, n_fft=2048, hop_length=512
    )
    if mfcc.shape[1] < MAX_LEN:
        mfcc = np.pad(mfcc, ((0, 0), (0, MAX_LEN - mfcc.shape[1])))
    else:
        mfcc = mfcc[:, :MAX_LEN]
    mean = mfcc.mean(axis=1, keepdims=True)
    std = mfcc.std(axis=1, keepdims=True) + 1e-6
    mfcc = (mfcc - mean) / std
    return mfcc.astype(np.float32)

def audio_summary(y, sr=SAMPLE_RATE):
    rms = librosa.feature.rms(y=y)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    return {
        "Duration": len(y) / sr,
        "RMS energy": float(np.mean(rms)),
        "Spectral centroid": float(np.mean(centroid)),
        "Zero-crossing rate": float(np.mean(zcr)),
    }

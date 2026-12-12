import argparse
import json
from pathlib import Path
import numpy as np
import librosa
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from src.audio_utils import SAMPLE_RATE, DURATION, extract_mfcc
from src.model import build_model

# RAVDESS filename emotion field: 01=neutral ... 08=surprised
EMOTIONS = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised",
}

def load_ravdess(dataset_dir):
    features, labels = [], []
    paths = list(Path(dataset_dir).rglob("*.wav"))
    if not paths:
        raise FileNotFoundError(
            f"No .wav files found under {dataset_dir}. "
            "Extract the RAVDESS audio speech dataset there first."
        )
    for i, path in enumerate(paths, 1):
        parts = path.stem.split("-")
        if len(parts) < 7 or parts[2] not in EMOTIONS:
            continue
        # RAVDESS includes a calm class. Keep all 8 task emotions.
        y, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True, duration=DURATION)
        target = int(SAMPLE_RATE * DURATION)
        y = np.pad(y, (0, max(0, target - len(y))))[:target]
        features.append(extract_mfcc(y))
        labels.append(int(parts[2]) - 1)
        if i % 250 == 0:
            print(f"Processed {i}/{len(paths)} files")

    if not features:
        raise ValueError("No valid RAVDESS filenames were found.")
    return np.asarray(features, dtype=np.float32)[..., np.newaxis], np.asarray(labels, dtype=np.int64)

def main():
    parser = argparse.ArgumentParser(description="Train the RAVDESS speech emotion CNN.")
    parser.add_argument("--data", default="data/ravdess", help="Folder containing extracted RAVDESS files")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    X, y = load_ravdess(args.data)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    weights = compute_class_weight(class_weight="balanced", classes=np.unique(y_train), y=y_train)
    class_weights = {int(k): float(v) for k, v in zip(np.unique(y_train), weights)}

    model = build_model(num_classes=len(EMOTIONS))
    Path("models").mkdir(exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=3, factor=0.5),
        tf.keras.callbacks.ModelCheckpoint("models/emotion_cnn.keras", monitor="val_accuracy", save_best_only=True),
    ]
    history = model.fit(
        X_train, y_train, validation_data=(X_val, y_val),
        epochs=args.epochs, batch_size=args.batch_size,
        class_weight=class_weights, callbacks=callbacks,
    )
    loss, accuracy = model.evaluate(X_val, y_val, verbose=0)
    class_names = [EMOTIONS[f"{i+1:02d}"] for i in range(8)]
    Path("models/class_names.json").write_text(json.dumps(class_names, indent=2))
    Path("models/training_metrics.json").write_text(json.dumps({
        "validation_accuracy": float(accuracy), "validation_loss": float(loss),
        "epochs_completed": len(history.history["loss"])
    }, indent=2))
    print(f"Validation accuracy: {accuracy:.3f}")
    print("Saved model and metadata in ./models")

if __name__ == "__main__":
    main()

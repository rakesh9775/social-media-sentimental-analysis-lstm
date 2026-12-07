import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "dataset" / "Tweets.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)
MAX_WORDS = 10000
MAX_LEN = 40

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"[^a-z0-9#' ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH).dropna(subset=["text", "sentiment"])
    df["text"] = df["text"].map(clean_text)

    encoder = LabelEncoder()
    y = encoder.fit_transform(df["sentiment"].astype(str))
    x_train, x_test, y_train, y_test = train_test_split(
        df["text"].tolist(), y, test_size=0.2, random_state=42, stratify=y
    )

    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(x_train)
    X_train = pad_sequences(tokenizer.texts_to_sequences(x_train), maxlen=MAX_LEN, padding="post", truncating="post")
    X_test = pad_sequences(tokenizer.texts_to_sequences(x_test), maxlen=MAX_LEN, padding="post", truncating="post")

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(MAX_LEN,)),
        tf.keras.layers.Embedding(MAX_WORDS, 64, mask_zero=True),
        tf.keras.layers.LSTM(64, dropout=0.2, recurrent_dropout=0.0),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(len(encoder.classes_), activation="softmax")
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(MODEL_DIR / "sentiment_lstm.keras", save_best_only=True, monitor="val_loss")
    ]
    history = model.fit(
        X_train, y_train, validation_split=0.2, epochs=12, batch_size=16,
        callbacks=callbacks, verbose=1
    )
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest accuracy: {accuracy:.4f}")
    probs = model.predict(X_test, verbose=0)
    preds = np.argmax(probs, axis=1)
    print("\nClassification report:\n", classification_report(y_test, preds, target_names=encoder.classes_))

    with open(MODEL_DIR / "tokenizer.json", "w", encoding="utf-8") as f:
        f.write(tokenizer.to_json())
    with open(MODEL_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(encoder.classes_.tolist(), f, indent=2)
    with open(MODEL_DIR / "training_info.json", "w", encoding="utf-8") as f:
        json.dump({"test_accuracy": float(accuracy), "max_len": MAX_LEN,
                   "dataset_rows": int(len(df)), "epochs_run": len(history.history["loss"])}, f, indent=2)
    print("\nSaved model and preprocessing files in the models/ folder.")

if __name__ == "__main__":
    main()

import json
import re
import sys
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
MAX_LEN = 40

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"[^a-z0-9#' ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def main():
    if len(sys.argv) < 2:
        print('Usage: python predict.py "Your social media post"')
        return
    model = tf.keras.models.load_model(MODEL_DIR / "sentiment_lstm.keras")
    tokenizer = tokenizer_from_json((MODEL_DIR / "tokenizer.json").read_text(encoding="utf-8"))
    labels = json.loads((MODEL_DIR / "labels.json").read_text(encoding="utf-8"))
    text = " ".join(sys.argv[1:])
    x = pad_sequences(tokenizer.texts_to_sequences([clean_text(text)]), maxlen=MAX_LEN, padding="post", truncating="post")
    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    print(f"Sentiment: {labels[idx].capitalize()} ({probs[idx]*100:.1f}%)")

if __name__ == "__main__":
    main()

import json
import re
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "sentiment_lstm.keras"
TOKENIZER_PATH = MODEL_DIR / "tokenizer.json"
LABELS_PATH = MODEL_DIR / "labels.json"
MAX_LEN = 40

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"[^a-z0-9#' ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model(MODEL_PATH)
    tokenizer = tokenizer_from_json(TOKENIZER_PATH.read_text(encoding="utf-8"))
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    return model, tokenizer, labels

st.set_page_config(page_title="Social Media Sentiment Analysis", page_icon="💬", layout="centered")
st.title("💬 Social Media Sentiment Analysis")
st.subheader("Sentiment prediction using LSTM")
st.write("Enter a social media post to classify it as Positive, Negative, or Neutral.")

if not all(p.exists() for p in [MODEL_PATH, TOKENIZER_PATH, LABELS_PATH]):
    st.warning("The trained model is not available yet. Run `python train.py` first.")
    st.stop()

model, tokenizer, labels = load_assets()
post = st.text_area("Enter your post", placeholder="Example: I really love this new app!")
if st.button("Analyze Sentiment", type="primary"):
    if not post.strip():
        st.error("Please enter some text.")
    else:
        seq = tokenizer.texts_to_sequences([clean_text(post)])
        padded = pad_sequences(seq, maxlen=MAX_LEN, padding="post", truncating="post")
        probabilities = model.predict(padded, verbose=0)[0]
        best = int(np.argmax(probabilities))
        st.success(f"Predicted sentiment: {labels[best].capitalize()}")
        st.write("Class probabilities")
        for label, score in zip(labels, probabilities):
            st.write(f"**{label.capitalize()}** — {score*100:.1f}%")
            st.progress(float(score))

st.caption("Academic demonstration project. Predictions depend on the training data and may not reflect real-world sentiment accurately.")

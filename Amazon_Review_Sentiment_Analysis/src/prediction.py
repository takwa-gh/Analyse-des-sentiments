"""Loading saved assets and predicting a rating for a review."""
from pathlib import Path
import json
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from src.preprocessing import clean_review


def load_assets(model_dir, model_choice="LSTM"):
    model_dir = Path(model_dir)
    model_path = model_dir / f"{model_choice.lower()}_model.keras"
    tokenizer_path = model_dir / "tokenizer.pkl"
    metadata_path = model_dir / "metadata.json"
    if not model_path.exists() or not tokenizer_path.exists():
        raise FileNotFoundError(
            f"Missing trained assets. Expected {model_path.name} and tokenizer.pkl in {model_dir}. "
            "Run the Kaggle training notebook first."
        )
    model = tf.keras.models.load_model(model_path)
    with tokenizer_path.open("rb") as f:
        tokenizer = pickle.load(f)
    max_len = 500
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        max_len = int(metadata.get("max_words", max_len))
    return model, tokenizer, max_len


def predict_review(model, tokenizer, text, max_words=500):
    tokens = clean_review(text)
    sequence = tokenizer.texts_to_sequences([tokens])
    padded = pad_sequences(sequence, maxlen=max_words)
    probabilities = model.predict(padded, verbose=0)[0]
    rating = int(np.argmax(probabilities)) + 1
    return {"rating": rating, "confidence": float(probabilities[rating - 1]),
            "probabilities": probabilities.tolist()}

"""Train SimpleRNN and LSTM models from the Amazon reviews CSV."""
import argparse
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from config import MAX_WORDS, BATCH_SIZE, RANDOM_STATE, MODEL_DIR
from src.preprocessing import clean_review
from src.model_utils import build_rnn, build_lstm


def find_dataset(path=None):
    if path:
        p = Path(path)
        if p.exists(): return p
        raise FileNotFoundError(f"Dataset path does not exist: {p}")
    candidates = [
        Path("data/Amazon-Product-Review-Sentiment-Analysis-Dataset.csv"),
        Path("Amazon-Product-Review-Sentiment-Analysis-Dataset.csv"),
    ]
    # Kaggle datasets are commonly mounted under /kaggle/input/<dataset>/...
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        candidates.extend(kaggle_input.rglob("Amazon-Product-Review-Sentiment-Analysis-Dataset.csv"))
        candidates.extend(kaggle_input.rglob("*.csv"))
    for candidate in candidates:
        if candidate.exists(): return candidate
    raise FileNotFoundError("CSV not found. Attach the dataset to Kaggle or provide --csv path.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=None, help="Path to source CSV")
    parser.add_argument("--models-dir", default=str(MODEL_DIR))
    parser.add_argument("--rnn-epochs", type=int, default=2)
    parser.add_argument("--lstm-epochs", type=int, default=3)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(RANDOM_STATE)
    data_path = find_dataset(args.csv)
    data = pd.read_csv(data_path).dropna(subset=["Review", "Sentiment"])
    data["Review"] = data["Review"].apply(clean_review)
    labels = data["Sentiment"].astype(int)
    # Fit tokenizer on the token lists, matching the original notebook.
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(data["Review"].tolist())
    sequences = tokenizer.texts_to_sequences(data["Review"].tolist())
    X = pad_sequences(sequences, maxlen=MAX_WORDS)
    y = tf.keras.utils.to_categorical(labels - 1, num_classes=5)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )
    output = Path(args.models_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "tokenizer.pkl").open("wb") as f:
        pickle.dump(tokenizer, f)

    results = {}
    for name, builder, epochs in [
        ("rnn", build_rnn, args.rnn_epochs),
        ("lstm", build_lstm, args.lstm_epochs),
    ]:
        model = builder(len(tokenizer.word_index) + 1, MAX_WORDS)
        history = model.fit(X_train, y_train, batch_size=BATCH_SIZE, epochs=epochs,
                          verbose=1, validation_data=(X_test, y_test))
        model.save(output / f"{name}_model.keras")
        y_true = np.argmax(y_test, axis=1) + 1
        y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1) + 1
        results[name] = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "classification_report": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[1,2,3,4,5]).tolist(),
            "history": {k: [float(x) for x in v] for k, v in history.history.items()},
            "epochs": int(epochs),
        }
        print(f"{name.upper()} accuracy: {results[name]['accuracy']:.4f}")
    metadata = {"max_words": MAX_WORDS, "classes": [1,2,3,4,5], "dataset_file": data_path.name,
                "dataset_rows_after_dropna": int(len(data)), "vocabulary_size": len(tokenizer.word_index)}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved models, tokenizer, metadata and metrics to: {output.resolve()}")

if __name__ == "__main__":
    main()

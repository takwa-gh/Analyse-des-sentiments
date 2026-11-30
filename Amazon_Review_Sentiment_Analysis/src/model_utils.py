"""Model construction and persistence helpers."""
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, LSTM, Dense, Dropout, BatchNormalization


def build_rnn(vocab_size, max_words=500):
    model = Sequential(name="Simple_RNN")
    model.add(Embedding(vocab_size, max_words, input_length=max_words))
    model.add(SimpleRNN(128, activation="relu", return_sequences=True))
    model.add(SimpleRNN(64, activation="relu", return_sequences=False))
    model.add(Dense(5, activation="softmax"))
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def build_lstm(vocab_size, max_words=500):
    model = Sequential(name="LSTM_Model")
    model.add(Embedding(vocab_size, max_words, input_length=max_words))
    model.add(LSTM(150, return_sequences=False))
    # The source notebook calls BatchNormalization() without model.add(); those layers
    # are therefore not part of its model. Keep the effective architecture here.
    model.add(Dropout(0.5))
    model.add(Dense(50, activation="relu"))
    model.add(Dropout(0.5))
    model.add(Dense(5, activation="softmax"))
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model

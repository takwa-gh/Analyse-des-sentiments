from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
MAX_WORDS = 500
NUM_CLASSES = 5
RNN_EPOCHS = 2
LSTM_EPOCHS = 3
BATCH_SIZE = 64
RANDOM_STATE = 42

# Dataset

The source CSV is not included in this project ZIP. Attach it as a Kaggle Dataset or add it locally.

Expected filename: `Amazon-Product-Review-Sentiment-Analysis-Dataset.csv`
Expected columns: `Review`, `Sentiment` (labels 1 through 5).

The training script searches the project `data/`, current directory, and Kaggle `/kaggle/input/` recursively. If your Kaggle dataset uses a different CSV name, pass its path with `--csv`.

# Model artifacts

After training, this folder is expected to contain:
- `rnn_model.keras`
- `lstm_model.keras`
- `tokenizer.pkl`
- `metadata.json`
- `metrics.json`

Model weights and tokenizer files are excluded from Git by `.gitignore` because they may be large. Store them in a Kaggle Dataset, or remove the ignore rules if small enough and you intentionally want to version them.

# Implementation report

## Delivered
- Original user notebook preserved in `notebooks/` without editing.
- Streamlit application with sentiment prediction, model performance, and model description pages.
- Reusable text preprocessing, model-building and prediction modules.
- Training script to train and save SimpleRNN and LSTM model files, tokenizer, metadata, and evaluation metrics.
- Kaggle notebook to clone repository, discover the attached CSV, train both architectures, and smoke-test a prediction.
- Kaggle notebook to attach saved model assets, test inference, start Streamlit, and optionally attempt Cloudflare Tunnel.
- README, requirements, `.gitignore`, dataset/model artifact instructions.

## Notes based on the original notebook
- CSV columns are expected to be `Review` and `Sentiment`.
- Labels are expected to be ratings 1–5; one-hot encoding uses five classes.
- The cleaning function's intended behavior is preserved.
- Sequence length is 500; split is 80/20 with random state 42; batch size 64; RNN 2 epochs; LSTM 3 epochs by default.
- The original notebook's `BatchNormalization()` calls in the LSTM section are not attached to the Sequential model (no `model.add`), so the effective model omits those layers. The implementation reproduces that effective architecture and records the issue.
- The source notebook's LSTM training comment says GRU, but the instantiated layer is LSTM.

## Not verified in this environment
- Dataset was not provided; training and actual metrics/predictions cannot be executed here.
- Pretrained/trained weights and tokenizer cannot be included without running training on the dataset.
- Kaggle GPU, network, and tunnel behavior must be verified inside Kaggle.
- The app and Python modules were checked for syntax and notebook JSON validity. Kaggle notebooks require changing the placeholder GitHub URL and attaching the dataset/model artifact inputs.

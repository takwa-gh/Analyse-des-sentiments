# Amazon Product Review Sentiment Analyzer (RNN / LSTM)

A Master's-level project based on the supplied notebook, with reusable training/prediction modules and a Streamlit demo. The app predicts a rating from 1 to 5 stars using a trained SimpleRNN or LSTM model.

## Project structure

- `notebooks/`: your original notebook, preserved unchanged.
- `src/preprocessing.py`: source notebook's text-cleaning rules.
- `src/model_utils.py`: effective SimpleRNN and LSTM architecture builders.
- `src/prediction.py`: asset loading and prediction helper.
- `train.py`: trains both models, evaluates them, and saves artifacts/metrics.
- `app.py`: Streamlit app (Sentiment Analysis, Model Performance, About pages).
- `kaggle/`: notebooks to clone/train and run Streamlit.
- `models/`: generated model/tokenizer/metrics assets (not committed by default).

## Dataset

Attach the original CSV as a Kaggle Dataset. It must contain `Review` and `Sentiment` columns, where labels are integer ratings 1–5. The CSV is not included in this ZIP because it was not supplied alongside the notebook.

## Run training locally

Python 3.10–3.11 recommended. Install dependencies:

```bash
pip install -r requirements.txt
python train.py --csv path/to/Amazon-Product-Review-Sentiment-Analysis-Dataset.csv
```

Trained assets and evaluation details will be saved to `models/`.

## Run Streamlit locally

Once `models/` contains the trained files:

```bash
streamlit run app.py
```

Select RNN or LSTM from the sidebar. The application loads saved artifacts and does not train on startup.

## Kaggle workflow

1. Create/choose a Kaggle Notebook and attach your review dataset as an Input Dataset.
2. Paste the repository URL in `kaggle/kaggle_setup_and_train.ipynb` and run the notebook.
3. Training outputs are written to `/kaggle/working/models`. Save the notebook output or create a Kaggle Dataset from this folder to reuse model files in other notebooks.
4. For the Streamlit notebook, clone the repo and attach the trained-artifacts Kaggle Dataset as an input. Copy the files into the project's `models/` directory before launching.

Kaggle environments and external tunnel availability vary. The Streamlit notebook uses Cloudflare Tunnel as an optional route to expose the demo; it may fail if outbound networking is restricted. Do not put secrets into public notebooks.

## GitHub upload

```bash
git init
git add .
git commit -m "Add Amazon review sentiment project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

The trained model files are ignored by Git by default. For large artifacts, create a Kaggle Dataset containing `models/` files and attach it to the Streamlit notebook. The dataset file itself should also be attached through Kaggle Inputs rather than committed if it is large or has redistribution restrictions.

## Source-notebook notes

- Original notebook retained in `notebooks/`.
- Original preprocessing is reproduced: strip HTML-like tags, special characters and digits; lowercase; NLTK word tokenization; English stopword removal.
- The tokenizer is fitted during training and serialized; inference reuses it, never refits.
- The original notebook uses a maximum sequence length of 500, a 20% test split with random state 42, RNN training for 2 epochs and LSTM for 3 epochs.
- In the source notebook, `BatchNormalization()` is called without `model.add(...)` in the LSTM section, so those layers are not included. The modular implementation reproduces the effective architecture and notes this.
- The notebook's LSTM section labels its training comment as GRU; it is actually LSTM.
- This project does not claim performance values before the dataset and training are run. Metrics are generated and saved from actual training.

## Troubleshooting

- Missing models/tokenizer: run the training notebook/script first, then place artifacts in `models/`.
- NLTK resource download error: ensure internet is enabled during the first run or install NLTK resources in a connected environment.
- TensorFlow version conflicts: use a clean Python environment and the versions available in Kaggle; Kaggle may already include TensorFlow, in which case avoid unnecessary downgrades.
- Streamlit tunnel unavailable: use Streamlit Community Cloud with the repository, or run Streamlit locally.

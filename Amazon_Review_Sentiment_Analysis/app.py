import json
from pathlib import Path
import streamlit as st
import pandas as pd

from config import MODEL_DIR
from src.prediction import load_assets, predict_review
from src.visualization import RATING_LABELS

st.set_page_config(page_title="Amazon Review Sentiment Analyzer", page_icon="🛍️", layout="wide")

st.title("🛍️ Amazon Product Review Sentiment Analyzer")
st.caption("Predict an Amazon review rating (1–5 stars) using a trained recurrent neural network.")

@st.cache_resource(show_spinner="Loading trained model and tokenizer…")
def cached_assets(model_choice):
    return load_assets(MODEL_DIR, model_choice)


model_choice = st.sidebar.selectbox("Model", ["LSTM", "RNN"], index=0)
page = st.sidebar.radio("Navigate", ["Sentiment Analysis", "Model Performance", "About"])

if page == "Sentiment Analysis":
    st.subheader("Analyze a review")
    examples = {
        "Select an example…": "",
        "Very positive": "This product is amazing. Excellent quality, works perfectly, and I absolutely love it!",
        "Very negative": "Terrible quality. It broke immediately and was a complete waste of money.",
        "Neutral": "The product arrived. It is similar to the description and does what it is supposed to do.",
    }
    chosen = st.selectbox("Try an example", list(examples.keys()))
    initial = examples[chosen]
    review = st.text_area("Review text", value=initial, height=150, placeholder="Paste or write your product review here…")
    if st.button("Analyze review", type="primary", use_container_width=False):
        if not review.strip():
            st.warning("Please enter a review before analyzing.")
        else:
            try:
                model, tokenizer, max_words = cached_assets(model_choice)
                result = predict_review(model, tokenizer, review, max_words)
                rating = result["rating"]
                left, right = st.columns([1, 2])
                with left:
                    st.metric("Predicted rating", f"{rating}/5 stars")
                    st.markdown(f"### {'⭐' * rating}{'☆' * (5-rating)}")
                    st.markdown(f"**Sentiment:** {RATING_LABELS[rating]}")
                    st.metric("Model confidence", f"{result['confidence']*100:.1f}%")
                with right:
                    st.markdown("**Probability distribution across ratings**")
                    chart_df = pd.DataFrame({"Rating": ["1 star", "2 stars", "3 stars", "4 stars", "5 stars"],
                                            "Probability": result["probabilities"]}).set_index("Rating")
                    st.bar_chart(chart_df)
            except FileNotFoundError as err:
                st.error(str(err))
                st.info("Train the models in the Kaggle training notebook first, then place the generated models folder beside app.py.")

elif page == "Model Performance":
    st.subheader("Model evaluation results")
    metrics_file = MODEL_DIR / "metrics.json"
    if not metrics_file.exists():
        st.info("Metrics are not yet available. Run the training notebook/script to generate models/metrics.json.")
    else:
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        selected = metrics.get(model_choice.lower())
        if not selected:
            st.warning(f"No saved evaluation metrics found for {model_choice}.")
        else:
            st.metric("Test accuracy", f"{selected.get('accuracy', 0)*100:.2f}%")
            report = selected.get("classification_report", {})
            cols = st.columns(3)
            for i, key in enumerate(["macro avg", "weighted avg", "accuracy"]):
                if key in report:
                    value = report[key] if isinstance(report[key], (float, int)) else report[key].get("f1-score", 0)
                    cols[i].metric(key.title(), f"{float(value)*100:.2f}%")
            cm = selected.get("confusion_matrix")
            if cm:
                st.write("Confusion matrix (true ratings × predicted ratings)")
                st.dataframe(pd.DataFrame(cm, index=[f"True {i}" for i in range(1,6)],
                                         columns=[f"Pred {i}" for i in range(1,6)]), use_container_width=True)
            hist = selected.get("history", {})
            if hist:
                if "loss" in hist:
                    st.write("Training and validation loss")
                    st.line_chart(pd.DataFrame({k: hist[k] for k in ["loss", "val_loss"] if k in hist}))
                if "accuracy" in hist:
                    st.write("Training and validation accuracy")
                    st.line_chart(pd.DataFrame({k: hist[k] for k in ["accuracy", "val_accuracy"] if k in hist}))

else:
    st.subheader("About this project")
    st.markdown("""
    **Dataset:** Amazon product reviews with sentiment labels from 1 to 5. The CSV should contain `Review` and `Sentiment` columns.

    **Preprocessing:** remove HTML-like tags, special characters and digits; lowercase text; tokenize; remove English stopwords; convert tokens to integer sequences and pad/truncate to 500 tokens.

    **Architectures:**
    - **SimpleRNN:** embedding layer, two recurrent layers (128 and 64 units), and a 5-class softmax output.
    - **LSTM:** embedding layer, 150-unit LSTM, dropout, dense hidden layer (50 units), dropout and 5-class softmax output.

    The tokenizer is fitted only during training and reused during inference. Training is not performed when the Streamlit app starts.
    """)
    st.warning("The source notebook calls BatchNormalization() without adding those layers to the LSTM model; those calls do not affect the trained architecture.")

st.sidebar.markdown("---")
st.sidebar.caption("Academic demonstration project · RNN / LSTM")

"""
Streamlit dashboard for Financial Sentiment Classification
(SimpleRNN / LSTM / GRU / BERT comparison project)

Run with:
    streamlit run app.py

Before running, edit the CONFIG section below to point at your
saved model and (optionally) a CSV of validation data.
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ------------------------------------------------------------------
# CONFIG — edit these to match your project
# ------------------------------------------------------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "bert-sentiment-model")  # resolves no matter where you launch streamlit from
VALIDATION_CSV = os.path.join(APP_DIR, "validation.csv")    # optional: csv with columns ["text", "label"]
LABEL_NAMES = {0: "Bearish", 1: "Bullish", 2: "Neutral"}
MAX_LEN = 128

# Fallback class counts (from your actual train split) used ONLY if no
# validation.csv is found, so the distribution chart always shows something.
FALLBACK_LABEL_COUNTS = {"Bearish": 1442, "Bullish": 1923, "Neutral": 6178}

# Comparison numbers from your notebook, used to render the results table
RESULTS = pd.DataFrame([
    {"Model": "SimpleRNN", "Accuracy": 0.5959, "Macro F1": 0.4782},
    {"Model": "LSTM",      "Accuracy": 0.6558, "Macro F1": 0.2640},
    {"Model": "GRU",       "Accuracy": 0.7848, "Macro F1": 0.7119},
    {"Model": "BERT",      "Accuracy": 0.8794, "Macro F1": 0.8461},
])

# ------------------------------------------------------------------
# Page setup
# ------------------------------------------------------------------
st.set_page_config(page_title="Financial Sentiment Classifier", layout="centered")
st.title("📈 Financial Sentiment Classifier")
st.caption("RNN / LSTM / GRU / BERT comparison — live BERT demo")


# ------------------------------------------------------------------
# Model loading (cached so it only happens once per session)
# ------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model...")
def load_model(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return tokenizer, model, device


def predict(text: str, tokenizer, model, device):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LEN,
    ).to(device)

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()

    pred_idx = int(np.argmax(probs))
    return LABEL_NAMES[pred_idx], {LABEL_NAMES[i]: float(p) for i, p in enumerate(probs)}


# ------------------------------------------------------------------
# Try to load model; show a friendly error if the path is wrong
# ------------------------------------------------------------------
try:
    tokenizer, model, device = load_model(MODEL_PATH)
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(
        f"Could not load model from '{MODEL_PATH}'.\n\n"
        f"Make sure the 'bert-sentiment-model' folder sits next to app.py.\n\nError: {e}"
    )

with st.expander("🛠️ Debug info (click if something isn't showing up)"):
    st.write("App directory:", APP_DIR)
    st.write("Looking for model at:", MODEL_PATH)
    st.write("Model folder exists:", os.path.isdir(MODEL_PATH))
    if os.path.isdir(MODEL_PATH):
        st.write("Files found:", os.listdir(MODEL_PATH))
    st.write("Model loaded successfully:", model_loaded)
    st.write("Looking for validation CSV at:", VALIDATION_CSV)
    st.write("Validation CSV exists:", os.path.isfile(VALIDATION_CSV))

# ------------------------------------------------------------------
# Section 1: Live prediction
# ------------------------------------------------------------------
st.header("🔍 Try it yourself")
user_text = st.text_area(
    "Enter a tweet / headline",
    placeholder="e.g. $AAPL beats earnings expectations, stock surges premarket",
    height=100,
)

if st.button("Predict sentiment", type="primary", disabled=not model_loaded):
    if not user_text.strip():
        st.warning("Please enter some text first.")
    else:
        label, probs = predict(user_text, tokenizer, model, device)

        color = {"Bullish": "green", "Bearish": "red", "Neutral": "gray"}[label]
        st.markdown(f"### Prediction: :{color}[{label}]")

        prob_df = pd.DataFrame(
            {"Sentiment": list(probs.keys()), "Probability": list(probs.values())}
        ).sort_values("Probability", ascending=True)

        fig, ax = plt.subplots(figsize=(5, 2.5))
        bar_colors = [
            {"Bullish": "#2ecc71", "Bearish": "#e74c3c", "Neutral": "#95a5a6"}[s]
            for s in prob_df["Sentiment"]
        ]
        ax.barh(prob_df["Sentiment"], prob_df["Probability"], color=bar_colors)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Probability")
        for i, v in enumerate(prob_df["Probability"]):
            ax.text(v + 0.01, i, f"{v:.2%}", va="center")
        st.pyplot(fig)

st.divider()

# ------------------------------------------------------------------
# Section 2: Validation set class distribution (optional CSV)
# ------------------------------------------------------------------
st.header("📊 Class Distribution")

if os.path.isfile(VALIDATION_CSV):
    val_df = pd.read_csv(VALIDATION_CSV)
    dist = val_df["label"].map(LABEL_NAMES).value_counts()
    chart_title = "Class distribution — validation set (from validation.csv)"
else:
    st.caption(
        "No validation.csv found next to app.py — showing the known train-set "
        "distribution instead. Add validation.csv (columns: text, label) to "
        "replace this with your real validation split."
    )
    dist = pd.Series(FALLBACK_LABEL_COUNTS)[["Bearish", "Bullish", "Neutral"]]
    chart_title = "Class distribution — training set"

fig2, ax2 = plt.subplots(figsize=(5, 3))
color_map = {"Bearish": "#e74c3c", "Bullish": "#2ecc71", "Neutral": "#95a5a6"}
ax2.bar(dist.index, dist.values, color=[color_map[c] for c in dist.index])
ax2.set_ylabel("Count")
ax2.set_title(chart_title)
for i, v in enumerate(dist.values):
    ax2.text(i, v + max(dist.values) * 0.01, str(v), ha="center")
st.pyplot(fig2)

st.divider()

# ------------------------------------------------------------------
# Section 3: Model comparison table
# ------------------------------------------------------------------
st.header("🏆 Model Comparison")
st.dataframe(
    RESULTS.style.format({"Accuracy": "{:.2%}", "Macro F1": "{:.4f}"}),
    hide_index=True,
    use_container_width=True,
)

fig3, ax3 = plt.subplots(figsize=(5, 3))
x = np.arange(len(RESULTS))
width = 0.35
ax3.bar(x - width / 2, RESULTS["Accuracy"], width, label="Accuracy", color="#3498db")
ax3.bar(x + width / 2, RESULTS["Macro F1"], width, label="Macro F1", color="#f39c12")
ax3.set_xticks(x)
ax3.set_xticklabels(RESULTS["Model"])
ax3.set_ylim(0, 1)
ax3.legend()
ax3.set_title("Accuracy vs Macro F1 across models")
st.pyplot(fig3)
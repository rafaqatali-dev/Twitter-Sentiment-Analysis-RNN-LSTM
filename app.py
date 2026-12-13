"""Optional local Streamlit demo — Twitter Sentiment Analysis (RNN vs LSTM).

Run locally:   streamlit run app.py
The primary deployment is the Vercel web app in web/ (in-browser ONNX inference).
"""

import json
from pathlib import Path

import streamlit as st
import torch

from src.model import build_model
from src.preprocessing import Vocab

ROOT = Path(__file__).resolve().parent

EXAMPLES = [
    "@SouthwestAir just had a great flight #4223 with Damion! He was the best #damionflight4223",
    "@united Thank you for the amazing flight and friendly crew today!",
    "@AmericanAir Do you happen to know if that plane will be repainted, or fly \"off into the sunset?\"",
    "@united what a joke. Hang up on customers!!",
    "@SouthwestAir my flight was delayed 4 hours and nobody helped us. Worst experience ever.",
]

LABEL_STYLE = {
    "negative": ("🔴", "#c0392b"),
    "neutral": ("⚪", "#7f8c8d"),
    "positive": ("🟢", "#27ae60"),
}


@st.cache_resource
def load_predictor():
    config = json.loads((ROOT / "models" / "config.json").read_text(
        encoding="utf-8"))
    vocab = Vocab.load(ROOT / "models" / "vocab.json")
    model = build_model(config["best_model"], config["vocab_size"],
                        config["embed_dim"], config["hidden_dim"],
                        len(config["labels"]), config["dropout"])
    model.load_state_dict(torch.load(ROOT / "models" / "best_model.pt",
                                     map_location="cpu"))
    model.eval()
    metrics = None
    metrics_path = ROOT / "results" / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return model, vocab, config, metrics


def predict(model, vocab, config, text):
    ids = vocab.encode(text)
    length = max(1, sum(1 for i in ids if i != 0))
    x = torch.tensor([ids], dtype=torch.long)
    lengths = torch.tensor([length], dtype=torch.long)
    with torch.no_grad():
        probs = torch.softmax(model(x, lengths), dim=1)[0].tolist()
    best = max(range(len(probs)), key=lambda i: probs[i])
    return config["labels"][best], probs


def main():
    st.set_page_config(page_title="Twitter Sentiment Analysis — RNN/LSTM",
                       page_icon="🐦", layout="centered")
    model, vocab, config, metrics = load_predictor()

    st.title("🐦 Twitter Sentiment Analysis")
    st.markdown(
        "Classifying tweets as **Positive**, **Neutral**, or **Negative** "
        f"with a **{config['best_model'].upper()}** model trained on the "
        "Twitter US Airline Sentiment dataset (14,640 tweets).")

    with st.sidebar:
        st.header("About this project")
        st.markdown(
            "- **Dataset:** Twitter US Airline Sentiment (14,640 tweets)\n"
            "- **Labels:** Negative / Neutral / Positive\n"
            "- **Models compared:** Simple RNN vs LSTM\n"
            f"- **Deployed model:** {config['best_model'].upper()} "
            "(best validation macro-F1)\n"
            "- **Framework:** PyTorch + Streamlit")
        if metrics:
            st.header("Test-set results")
            for cell in ("rnn", "lstm"):
                m = metrics["models"][cell]
                st.markdown(
                    f"**{cell.upper()}** — accuracy "
                    f"{m['test_accuracy']:.1%}, macro-F1 "
                    f"{m['test_macro_f1']:.3f}")

    st.subheader("Try an example")
    cols = st.columns(len(EXAMPLES))
    for col, example in zip(cols, EXAMPLES):
        if col.button(example[:28] + "…", help=example):
            st.session_state["tweet"] = example

    text = st.text_area("Enter a tweet", key="tweet", height=90,
                        placeholder="Type or paste a tweet here…")
    if st.button("Analyze sentiment", type="primary"):
        if not text.strip():
            st.warning("Please enter a tweet first.")
        else:
            label, probs = predict(model, vocab, config, text)
            icon, color = LABEL_STYLE[label]
            st.markdown(
                f"### {icon} Prediction: "
                f"<span style='color:{color}'>{label.title()}</span> "
                f"({max(probs):.1%} confidence)",
                unsafe_allow_html=True)
            for name, prob in zip(config["labels"], probs):
                st.write(f"{name.title()}: {prob:.1%}")
                st.progress(prob)


if __name__ == "__main__":
    main()

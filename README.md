# ✈️ Twitter Sentiment Analysis using RNN & LSTM

Classifying tweets as **Positive**, **Neutral**, or **Negative** with recurrent
neural networks — a Simple RNN and an LSTM trained and compared on real
Twitter data, with the better model deployed in a live web app on Vercel
(in-browser inference via ONNX Runtime Web).

The interface (both the Vercel site in `web/` and the local Streamlit demo in
`app.py`) uses a dark glassmorphism design over a rotating slideshow of
airplane photographs, with animated KPI cards, a live sentiment meter,
probability bars, a token preview showing exactly what the model sees, and a
recent-predictions feed. Background photos: [Unsplash](https://unsplash.com)
(bundled in `assets/` and `web/assets/`, so everything works offline).

**Project 02 · Deep Learning · Superior University, Lahore**
**Rafaqat Ali** · Roll No. SU92-BSCSM-F23-596 · Instructor: Prof. Dr. Munir Ahmad

## 🔗 Links

| Resource | Link |
|----------|------|
| 🌐 Live web app (Vercel) | https://twitter-sentiment-analysis-rnn-lstm.vercel.app |
| 💻 GitHub repository | https://github.com/rafaqatali-dev/Twitter-Sentiment-Analysis-RNN-LSTM |
| 🎥 Demo video (YouTube) | _Add YouTube URL after upload_ |
| 📄 Project report (PDF) | [docs/REPORT.pdf](docs/REPORT.pdf) |
| 📊 Presentation (PPTX) | [docs/PRESENTATION.pptx](docs/PRESENTATION.pptx) |
| 🗂️ Dataset (Kaggle) | https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment |
| ⚖️ Model weights | [models/](models/) — `best_model.pt`, `lstm_model.onnx`, `vocab.json`, `config.json` |

## 📊 Results

Both models share the same architecture — only the recurrent cell differs —
and were evaluated on a held-out test set (1,443 tweets). The winner was
selected by validation macro-F1.

| Metric | Simple RNN | **LSTM** |
|--------|-----------|----------|
| Validation accuracy | 75.3% | **77.6%** |
| Validation macro-F1 | 0.693 | **0.712** |
| **Test accuracy** | 74.5% | **78.2%** |
| **Test macro-F1** | 0.682 | **0.727** |

The **LSTM** is deployed in the live web app. Full per-class report:
[results/classification_report.txt](results/classification_report.txt) ·
Raw metrics: [results/metrics.json](results/metrics.json)

![Training curves](results/training_curves.png)

![LSTM confusion matrix](results/confusion_matrix_lstm.png)

## 🗂️ Dataset

**Twitter US Airline Sentiment** (CrowdFlower / Kaggle) — 14,640 tweets about
six US airlines, human-labelled Positive / Neutral / Negative
(62.7% negative, 21.2% neutral, 16.1% positive). Duplicate texts removed
before splitting → 14,427 tweets, stratified split
11,541 train / 1,443 validation / 1,443 test.
See [data/README.md](data/README.md) for source and licence
(CC BY-NC-SA 4.0, academic non-commercial use with attribution).

![Class distribution](results/class_distribution.png)

## 🧠 Methodology

- **Preprocessing:** lowercase → remove URLs & @mentions → keep hashtag
  words → strip punctuation/numbers. Vocabulary of 5,030 words built on the
  training split only (no test leakage); sequences padded to length 40.
- **Architecture:** Embedding (100-dim) → RNN/LSTM (128 hidden units) →
  Dropout (0.3) → Linear (3 classes). Packed sequences so padding never
  affects the hidden state.
- **Training:** PyTorch, Adam (lr 0.001), batch size 64, cross-entropy with
  **balanced class weights** for the imbalanced labels, gradient clipping,
  early stopping on validation macro-F1 (RNN: 15 epochs, LSTM: 12 epochs).
- **Evaluation:** accuracy **and** macro-F1 (a majority-class guess already
  scores ~63% accuracy), per-class precision/recall/F1, confusion matrices.
- **Deployment:** trained LSTM exported to ONNX
  (`models/lstm_model.onnx`); the Vercel web app (`web/`) runs it entirely
  in the browser with ONNX Runtime Web. Browser predictions were verified
  identical to the PyTorch model (300/300 agreement on sampled tweets).

## ▶️ How to Run Locally

```bash
pip install -r requirements.txt

python train.py            # train RNN + LSTM, save models & results
python predict.py "I love this airline, great service!"   # CLI prediction
streamlit run app.py       # optional local Streamlit demo

# Preview the Vercel web app locally:
python -m http.server 8000 --directory web
# then open http://localhost:8000
```

## 🚀 Deployment (Vercel)

The `web/` folder is a static site (HTML/CSS/JS + ONNX model). On
[vercel.com](https://vercel.com): **Add New → Project → Import this GitHub
repository → set Root Directory to `web` → Deploy.** No build command or
environment variables are needed.

## 🤖 Automated Evaluation — How to Load the Weights

Trained weights are in [`models/`](models/):

| File | Description |
|------|-------------|
| `best_model.pt` | Best model (LSTM) PyTorch `state_dict` |
| `lstm_model.pt` / `rnn_model.pt` | Individual model `state_dict`s |
| `lstm_model.onnx` | LSTM exported to ONNX (opset 17, dynamic sequence length) |
| `vocab.json` | Word → index vocabulary (5,030 words) + `max_len` |
| `config.json` | Architecture config + label order |

**Label order:** `0 = negative`, `1 = neutral`, `2 = positive`.

**PyTorch inference:**

```python
import json, torch
from src.model import build_model
from src.preprocessing import Vocab

config = json.load(open("models/config.json"))
vocab = Vocab.load("models/vocab.json")
model = build_model(config["best_model"], config["vocab_size"],
                    config["embed_dim"], config["hidden_dim"],
                    len(config["labels"]), config["dropout"])
model.load_state_dict(torch.load("models/best_model.pt", map_location="cpu"))
model.eval()

ids = vocab.encode("Thank you for the amazing flight!")   # padded to 40
length = max(1, sum(1 for i in ids if i != 0))
with torch.no_grad():
    logits = model(torch.tensor([ids]), torch.tensor([length]))
print(config["labels"][int(logits.argmax())])             # -> positive
```

**ONNX inference:** input `input_ids` (int64, shape `[1, n]`, unpadded token
indices using `vocab.json`, unknown words = 1, truncate to 40) → output
`logits` (shape `[1, 3]`, label order as above). Preprocessing:
lowercase, remove URLs/@mentions, `#` → space, remove non `a-z` characters,
split on whitespace (see `src/preprocessing.py`).

Or simply run: `python predict.py "your tweet here"`.

## 📁 Project Structure

```
Twitter-Sentiment-Analysis-RNN-LSTM/
├── web/                    # Vercel web app (static site + in-browser LSTM)
│   ├── index.html          #   showcase + live demo page
│   ├── styles.css
│   ├── app.js              #   ONNX Runtime Web inference
│   ├── model/              #   lstm_model.onnx + vocab.json
│   ├── assets/             #   result charts + airplane background photos
│   └── docs/               #   REPORT.pdf + PRESENTATION.pptx
├── app.py                  # Optional local Streamlit demo (same design)
├── assets/                 # Airplane background photos + logo (Unsplash)
├── train.py                # Train & compare RNN vs LSTM
├── predict.py              # Command-line prediction
├── requirements.txt
├── src/
│   ├── preprocessing.py    # Text cleaning + vocabulary
│   └── model.py            # RNN / LSTM classifiers (PyTorch)
├── data/
│   ├── Tweets.csv          # Twitter US Airline Sentiment dataset
│   └── README.md           # Source & licence
├── models/                 # Trained weights (.pt + .onnx), vocab, config
├── results/                # Metrics, plots, classification report
└── docs/
    ├── REPORT.pdf          # Full project report
    ├── PRESENTATION.pptx   # Presentation slides (+ speaker notes)
    ├── LINKEDIN_POST.md    # LinkedIn announcement draft
    └── YOUTUBE_DEMO_SCRIPT.md
```

## 🔭 Future Work

Pre-trained embeddings (GloVe), Bidirectional LSTM, attention mechanisms,
transformer models (BERT), and larger/more recent Twitter datasets.

## 👤 Author

**Rafaqat Ali** — BS Computer Science, Superior University, Lahore
GitHub: https://github.com/rafaqatali-dev

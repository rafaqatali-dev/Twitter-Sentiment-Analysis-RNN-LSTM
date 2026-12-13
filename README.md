# 🐦 Twitter Sentiment Analysis using RNN & LSTM

Classifying tweets as **Positive**, **Neutral**, or **Negative** with recurrent
neural networks — a Simple RNN and an LSTM trained and compared on real
Twitter data, with the better model deployed in a live web app.

**Project 02 · Deep Learning · Superior University, Lahore**
**Rafaqat Ali** · Roll No. SU92-BSCSM-F23-596 · Instructor: Prof. Dr. Munir Ahmad

## 🔗 Links

| Resource | Link |
|----------|------|
| GitHub repository | https://github.com/rafaqatali-dev/Twitter-Sentiment-Analysis-RNN-LSTM |
| Live demo app (Streamlit) | _Add Streamlit Cloud URL after deployment_ |
| Demo video (YouTube) | _Add YouTube URL after upload_ |
| Project report (PDF) | [docs/REPORT.pdf](docs/REPORT.pdf) |
| Presentation (PPTX) | [docs/PRESENTATION.pptx](docs/PRESENTATION.pptx) |
| Dataset (Kaggle) | https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment |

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

The **LSTM** is deployed in the demo app. Full per-class report:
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

## ▶️ How to Run

```bash
pip install -r requirements.txt

python train.py            # train RNN + LSTM, save models & results
streamlit run app.py       # launch the demo web app
python predict.py "I love this airline, great service!"   # CLI prediction
```

## 📁 Project Structure

```
Twitter-Sentiment-Analysis-RNN-LSTM/
├── app.py                  # Streamlit demo app
├── train.py                # Train & compare RNN vs LSTM
├── predict.py              # Command-line prediction
├── requirements.txt
├── src/
│   ├── preprocessing.py    # Text cleaning + vocabulary
│   └── model.py            # RNN / LSTM classifiers (PyTorch)
├── data/
│   ├── Tweets.csv          # Twitter US Airline Sentiment dataset
│   └── README.md           # Source & licence
├── models/                 # Trained weights, vocab, config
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

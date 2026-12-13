"""Command-line sentiment prediction.

Usage:
    python predict.py "I love this airline, great service!"
    python predict.py            (interactive mode)
"""

import json
import sys
from pathlib import Path

import torch

from src.model import build_model
from src.preprocessing import Vocab

ROOT = Path(__file__).resolve().parent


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
    return model, vocab, config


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
    model, vocab, config = load_predictor()
    print(f"model: {config['best_model'].upper()} | "
          f"labels: {config['labels']}")
    if len(sys.argv) > 1:
        texts = [" ".join(sys.argv[1:])]
    else:
        texts = []
        print("Type a tweet and press Enter (empty line to quit):")
        while True:
            line = input("> ").strip()
            if not line:
                break
            texts.append(line)
    for text in texts:
        label, probs = predict(model, vocab, config, text)
        print(f"\n{text!r}")
        print(f"  prediction: {label.upper()} "
              f"({max(probs):.1%} confidence)")
        for name, prob in zip(config["labels"], probs):
            print(f"    {name:9s} {prob:.1%}")


if __name__ == "__main__":
    main()

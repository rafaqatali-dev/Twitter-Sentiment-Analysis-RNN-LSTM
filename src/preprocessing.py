"""Text preprocessing utilities for Twitter sentiment analysis.

Pipeline (kept deliberately simple and explainable):
    1. Lowercase
    2. Remove URLs and @mentions
    3. Strip the '#' from hashtags but keep the word (#delayed -> delayed)
    4. Remove punctuation / numbers / emojis (keep a-z and spaces)
    5. Collapse repeated whitespace

The vocabulary is built from the TRAINING split only (no test leakage).
Index 0 is reserved for <pad>, index 1 for <unk> (unknown words).
"""

import json
import re
from collections import Counter
from pathlib import Path

LABELS = ["negative", "neutral", "positive"]  # fixed class order everywhere
LABEL_TO_IDX = {label: i for i, label in enumerate(LABELS)}

PAD_IDX = 0
UNK_IDX = 1

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MENTION_RE = re.compile(r"@\w+")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_SPACES_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Clean a raw tweet for tokenisation."""
    text = str(text).lower()
    text = _URL_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = text.replace("#", " ")          # keep the hashtag word itself
    text = _NON_ALPHA_RE.sub(" ", text)
    text = _SPACES_RE.sub(" ", text).strip()
    return text


def tokenize(text: str) -> list:
    """Clean + split into word tokens."""
    cleaned = clean_text(text)
    return cleaned.split() if cleaned else []


class Vocab:
    """Word -> index mapping with <pad> and <unk> reserved."""

    def __init__(self, word_to_idx: dict, max_len: int = 40):
        self.word_to_idx = word_to_idx
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.word_to_idx)

    @classmethod
    def build(cls, token_lists, max_size: int = 10000, min_freq: int = 2,
              max_len: int = 40) -> "Vocab":
        counter = Counter()
        for tokens in token_lists:
            counter.update(tokens)
        word_to_idx = {"<pad>": PAD_IDX, "<unk>": UNK_IDX}
        for word, freq in counter.most_common(max_size):
            if freq < min_freq:
                break
            if word not in word_to_idx:
                word_to_idx[word] = len(word_to_idx)
        return cls(word_to_idx, max_len=max_len)

    def encode(self, text: str) -> list:
        """Text -> fixed-length list of token indices (padded/truncated)."""
        tokens = tokenize(text)[: self.max_len]
        ids = [self.word_to_idx.get(tok, UNK_IDX) for tok in tokens]
        ids += [PAD_IDX] * (self.max_len - len(ids))
        return ids

    def encode_tokens(self, tokens) -> list:
        tokens = tokens[: self.max_len]
        ids = [self.word_to_idx.get(tok, UNK_IDX) for tok in tokens]
        ids += [PAD_IDX] * (self.max_len - len(ids))
        return ids

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(
            {"word_to_idx": self.word_to_idx, "max_len": self.max_len},
            ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "Vocab":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["word_to_idx"], max_len=data["max_len"])

"""RNN and LSTM sentiment classifiers (PyTorch).

Architecture (same for both, only the recurrent cell differs):
    Embedding(vocab, 100) -> RNN/LSTM(100 -> 128) -> Dropout(0.3)
    -> Linear(128 -> 3)   [negative / neutral / positive]

Sequences are packed with their true lengths, so padding tokens never
influence the final hidden state.
"""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class SentimentClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 100,
                 hidden_dim: int = 128, num_classes: int = 3,
                 dropout: float = 0.3, cell: str = "lstm"):
        super().__init__()
        if cell not in ("rnn", "lstm"):
            raise ValueError("cell must be 'rnn' or 'lstm'")
        self.cell = cell
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        rnn_cls = nn.LSTM if cell == "lstm" else nn.RNN
        self.recurrent = rnn_cls(embed_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, lengths):
        # x: (batch, seq_len) token indices; lengths: true token counts
        embedded = self.embedding(x)
        packed = pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.recurrent(packed)
        if self.cell == "lstm":
            hidden = hidden[0]              # (h_n, c_n) -> take h_n
        last_hidden = hidden[-1]            # final layer hidden state
        return self.fc(self.dropout(last_hidden))


def build_model(cell: str, vocab_size: int, embed_dim: int = 100,
                hidden_dim: int = 128, num_classes: int = 3,
                dropout: float = 0.3) -> SentimentClassifier:
    return SentimentClassifier(vocab_size, embed_dim, hidden_dim,
                               num_classes, dropout, cell=cell)

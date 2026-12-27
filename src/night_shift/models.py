"""PyTorch models matching Assignment 2 exact architecture specifications."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class CharURLCNN(nn.Module):
    """Task 2 exact specification:
    Embedding(V, 32) -> Conv1d(kernel_size=5, filters=128) -> ReLU ->
    global max pooling -> Dropout(0.3) -> Linear -> 1 logit.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 32,
        num_filters: int = 128,
        kernel_size: int = 5,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv = nn.Conv1d(embed_dim, num_filters, kernel_size=kernel_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L)
        emb = self.embedding(x).transpose(1, 2)  # (B, 32, L)
        feat = self.relu(self.conv(emb))         # (B, 128, L - 4)
        pooled = feat.max(dim=2).values          # (B, 128) global max pooling
        dropped = self.dropout(pooled)
        return self.fc(dropped).squeeze(-1)      # (B,) raw logits


class HDFSLogLSTM(nn.Module):
    """Task 4 exact specification:
    Embedding(E, 16) -> 1-layer LSTM (64 hidden units) with pack_padded_sequence ->
    last hidden state -> Linear -> 1 logit.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 16,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # x: (B, L), lengths: (B,)
        emb = self.embedding(x)
        packed = pack_padded_sequence(
            emb, lengths.detach().cpu(), batch_first=True, enforce_sorted=False
        )
        _, (h_n, _) = self.lstm(packed)
        last_hidden = h_n[-1]  # (B, 64)
        return self.fc(last_hidden).squeeze(-1)  # (B,) raw logits


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

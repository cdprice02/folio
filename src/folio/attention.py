"""Causal self-attention, built on basic tensor and autograd operations.

A position may use itself and earlier positions, never later ones. Shapes use
B for batch size, T for sequence length, C for embedding size and H for head
size.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class Head(nn.Module):
    """One head of causal self-attention."""

    query: nn.Linear
    key: nn.Linear
    value: nn.Linear
    dropout: nn.Dropout
    mask: Tensor

    def __init__(
        self, embed_dim: int, head_size: int, context_length: int, dropout: float = 0.0
    ) -> None:
        super().__init__()

        self.query = nn.Linear(embed_dim, head_size, bias=False)
        self.key = nn.Linear(embed_dim, head_size, bias=False)
        self.value = nn.Linear(embed_dim, head_size, bias=False)
        self.dropout = nn.Dropout(dropout)

        # Derived from context_length alone, so it stays out of the saved weights.
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(context_length, context_length)),
            persistent=False,
        )

    def forward(self, x: Tensor) -> Tensor:
        """Return each position's weighted mix of values (B, T, H) for `x` (B, T, C).

        T may be shorter than `context_length`, but not longer.
        """
        length = x.size(1)
        q: Tensor = self.query(x)
        k: Tensor = self.key(x)
        v: Tensor = self.value(x)
        # Scaling by the head size stops large scores from saturating the softmax.
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
        scores = scores.masked_fill(self.mask[:length, :length] == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        out: Tensor = weights @ v
        return out


class MultiHeadAttention(nn.Module):
    """Several heads side by side, concatenated and projected back to C."""

    heads: nn.ModuleList
    project: nn.Linear
    dropout: nn.Dropout

    def __init__(
        self, embed_dim: int, num_heads: int, context_length: int, dropout: float = 0.0
    ) -> None:
        super().__init__()

        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim must be divisible by num_heads, got {embed_dim} and {num_heads}"
            )

        head_size = embed_dim // num_heads
        self.heads = nn.ModuleList(
            Head(embed_dim, head_size, context_length, dropout)
            for _ in range(num_heads)
        )
        self.project = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        """Return (B, T, C) for `x` (B, T, C)."""
        joined = torch.cat([head(x) for head in self.heads], dim=-1)
        out: Tensor = self.project(joined)
        out = self.dropout(out)
        return out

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
    mask: Tensor

    def __init__(self, embed_dim: int, head_size: int, context_length: int) -> None:
        super().__init__()

        self.query = nn.Linear(embed_dim, head_size, bias=False)
        self.key = nn.Linear(embed_dim, head_size, bias=False)
        self.value = nn.Linear(embed_dim, head_size, bias=False)

        self.register_buffer(
            "mask", torch.tril(torch.ones(context_length, context_length))
        )

    def forward(self, x: Tensor) -> Tensor:
        """Return each position's weighted mix of values (B, T, H) for `x` (B, T, C).

        T may be shorter than `context_length`, but not longer.
        """
        q: Tensor = self.query(x)
        k: Tensor = self.key(x)
        v: Tensor = self.value(x)
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
        scores = scores.masked_fill(
            self.mask[: x.size(1), : x.size(1)] == 0, float("-inf")
        )
        weights = F.softmax(scores, dim=-1)
        return weights @ v


class MultiHeadAttention(nn.Module):
    """Several heads side by side, concatenated and projected back to C."""

    def __init__(self, embed_dim: int, num_heads: int, context_length: int) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        """Return (B, T, C) for `x` (B, T, C)."""
        raise NotImplementedError

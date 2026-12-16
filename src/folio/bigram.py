"""Bigram model: predict the next character from the current one.

The baseline that the transformer has to beat. Shapes use B for batch size,
T for sequence length and V for vocabulary size.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class Bigram(nn.Module):
    """A V by V table of next-token scores, one row per current token."""

    table: nn.Embedding
    # The number of most recent tokens a prediction depends on.
    block_size: int = 1

    def __init__(self, vocab_size: int) -> None:
        super().__init__()

        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, ids: Tensor) -> Tensor:
        """Return next-token logits (B, T, V) for token IDs (B, T)."""
        logits: Tensor = self.table(ids)
        return logits

    @torch.no_grad()
    def generate(self, ids: Tensor, max_new_tokens: int) -> Tensor:
        """Extend each sequence in `ids` (B, T) by sampling one token at a time.

        Returns (B, T + max_new_tokens), starting with `ids`.
        """
        for _ in range(max_new_tokens):
            logits = self(ids[:, -self.block_size :]).select(1, -1)
            probs = F.softmax(logits, dim=-1)
            next_ids = torch.multinomial(probs, num_samples=1)
            ids = torch.cat((ids, next_ids), dim=1)
        return ids

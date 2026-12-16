"""Behaviour shared by the language models.

A model maps token IDs (B, T) to next-token logits (B, T, V), where B is batch
size, T is sequence length and V is vocabulary size.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class LanguageModel(nn.Module):
    """Base class that adds sampling to a model's `forward`."""

    # The most tokens, counting back from the newest, a prediction can use.
    context_length: int

    def __init__(self, context_length: int) -> None:
        super().__init__()

        if context_length < 1:
            raise ValueError(f"context_length must be at least 1, got {context_length}")
        self.context_length = context_length

    @torch.no_grad()
    def generate(self, ids: Tensor, max_new_tokens: int) -> Tensor:
        """Extend each sequence in `ids` (B, T) by sampling one token at a time.

        Returns (B, T + max_new_tokens), starting with `ids`.
        """
        for _ in range(max_new_tokens):
            logits = self(ids[:, -self.context_length :]).select(1, -1)
            probs = F.softmax(logits, dim=-1)
            next_ids = torch.multinomial(probs, num_samples=1)
            ids = torch.cat((ids, next_ids), dim=1)
        return ids

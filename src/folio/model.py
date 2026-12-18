"""Behaviour shared by the language models.

A model maps token IDs (B, T) to next-token logits (B, T, V), where B is batch
size, T is sequence length and V is vocabulary size.
"""

import torch
import torch.nn.functional as F
from torch import nn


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
    def generate(
        self,
        ids: list[int],
        count: int,
        *,
        temperature: float = 1.0,
        stop: list[int] | None = None,
        generator: torch.Generator | None = None,
    ) -> list[int]:
        """Extend `ids` by up to `count` tokens, each drawn from the model's odds.

        The logits are divided by `temperature` before the softmax, so values
        below 1 favour the likeliest tokens and values above 1 flatten the
        odds. At 0 the likeliest token always wins (the lowest ID on a tie, as
        in the Rust `argmax`), the limit of ever lower temperatures. Draws use
        `generator`, so the same seed gives the same tokens. If `stop` is
        given, generation ends once the newly generated tokens end with it, and
        the result stops before it. A match that reaches back into `ids` does
        not count.

        Raises `ValueError` if `ids` is empty or `temperature` is negative.
        """
        if len(ids) == 0:
            raise ValueError("ids must not be empty")
        if temperature < 0:
            raise ValueError(f"temperature must not be negative, got {temperature}")

        # A model with no parameters has no device, so fall back to the CPU.
        device = next(self.parameters(), torch.empty(0)).device
        sequence = torch.tensor([ids], device=device)
        for _ in range(count):
            window = sequence[:, -self.context_length :]
            logits = self(window)[:, -1]
            if temperature == 0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                next_id = torch.multinomial(probs, 1, generator=generator)
            sequence = torch.cat((sequence, next_id), dim=1)

            generated = sequence.shape[1] - len(ids)
            if (
                stop
                and generated >= len(stop)
                and sequence[0, -len(stop) :].tolist() == stop
            ):
                return sequence[0, : -len(stop)].tolist()

        return sequence[0].tolist()

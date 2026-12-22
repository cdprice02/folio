"""Behaviour shared by the language models.

A model maps token IDs (B, T) to next-token logits (B, T, V), where B is batch
size, T is sequence length and V is vocabulary size.
"""

from collections.abc import Iterator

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

    def generate(
        self,
        ids: list[int],
        count: int,
        *,
        temperature: float = 1.0,
        stop: list[int] | None = None,
        generator: torch.Generator | None = None,
    ) -> list[int]:
        """Extend `ids` by up to `count` tokens; see `stream` for the options.

        Returns `ids` followed by the new tokens.
        """
        new = self.stream(
            ids, count, temperature=temperature, stop=stop, generator=generator
        )
        return [*ids, *new]

    @torch.no_grad()
    def stream(
        self,
        ids: list[int],
        count: int,
        *,
        temperature: float = 1.0,
        stop: list[int] | None = None,
        generator: torch.Generator | None = None,
    ) -> Iterator[int]:
        """Yield up to `count` new tokens after `ids`, each drawn from the model's odds.

        The logits are divided by `temperature` before the softmax, so values
        below 1 favour the likeliest tokens and values above 1 flatten the
        odds. At 0 the likeliest token always wins (the lowest ID on a tie, as
        in the Rust `argmax`), the limit of ever lower temperatures. Draws use
        `generator`, so the same seed gives the same tokens. If `stop` is
        given, generation ends once the newly generated tokens end with it, and
        the stop tokens are never yielded. A match that reaches back into `ids`
        does not count.

        Tokens are yielded as soon as they cannot be part of a stop, so a
        stop of N tokens delays each token by N - 1 steps. The checks run when
        the first token is requested, not when `stream` is called.

        The model is in evaluation mode (so dropout is off) from the first
        token until the stream ends or is closed, and then returns to the mode
        it was in. Do not train the model while a stream is still open.

        Raises `ValueError` if `ids` is empty or `temperature` is negative.
        """
        if len(ids) == 0:
            raise ValueError("ids must not be empty")
        if temperature < 0:
            raise ValueError(f"temperature must not be negative, got {temperature}")

        # A model with no parameters has no device, so fall back to the CPU.
        device = next(self.parameters(), torch.empty(0)).device
        sequence = torch.tensor([ids], device=device)
        new: list[int] = []
        yielded = 0
        # Tokens that could still turn out to be the start of the stop wait.
        holdback = len(stop) - 1 if stop else 0
        was_training = self.training
        self.eval()
        try:
            for _ in range(count):
                window = sequence[:, -self.context_length :]
                logits = self(window)[:, -1]
                if temperature == 0:
                    next_id = logits.argmax(dim=-1, keepdim=True)
                else:
                    probs = F.softmax(logits / temperature, dim=-1)
                    next_id = torch.multinomial(probs, 1, generator=generator)
                sequence = torch.cat((sequence, next_id), dim=1)
                new.append(int(next_id))

                if stop and new[-len(stop) :] == stop:
                    yield from new[yielded : -len(stop)]
                    return
                while yielded < len(new) - holdback:
                    yield new[yielded]
                    yielded += 1

            yield from new[yielded:]
        finally:
            self.train(was_training)

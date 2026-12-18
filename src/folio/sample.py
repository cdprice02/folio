"""Extend a prompt with a trained model, one token at a time."""

import torch
from torch import nn


@torch.no_grad()
def greedy(
    model: nn.Module, ids: list[int], count: int, context_length: int
) -> list[int]:
    """Extend `ids` by `count` most likely tokens, looking at the last window."""
    sequence = torch.tensor([ids])
    for _ in range(count):
        window = sequence[:, -context_length:]
        next_id = model(window)[:, -1].argmax(dim=-1, keepdim=True)
        sequence = torch.cat((sequence, next_id), dim=1)
    return [int(i) for i in sequence[0]]

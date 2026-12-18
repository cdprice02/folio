"""Tests for `folio.sample`, with a model whose next token is easy to predict."""

from pathlib import Path

import torch.nn.functional as F
from torch import Tensor, nn

from folio.export import load
from folio.parity.fixture import DIRECTORY, INPUTS
from folio.sample import greedy

ROOT = Path(__file__).parents[1]
VOCAB_SIZE = 5
CONTEXT_LENGTH = 4


class Counting(nn.Module):
    """Predicts that each token is followed by the next ID, wrapping around.

    The logits are sharp, so even a temperature of 1 follows the count. Inputs
    longer than `CONTEXT_LENGTH` are an error, like the real models.
    """

    def forward(self, ids: Tensor) -> Tensor:
        if ids.shape[1] > CONTEXT_LENGTH:
            raise ValueError("input longer than the context")
        return 100 * F.one_hot((ids + 1) % VOCAB_SIZE, VOCAB_SIZE).float()


def test_greedy_follows_the_most_likely_token() -> None:
    assert greedy(Counting(), [0], 6, CONTEXT_LENGTH) == [0, 1, 2, 3, 4, 0, 1]


def test_greedy_crops_to_the_context_length() -> None:
    # `Counting` rejects anything longer than the context, so a long prompt
    # only works if the window is cropped.
    ids = [0, 1, 2, 3, 4, 0, 1, 2]

    assert greedy(Counting(), ids, 2, CONTEXT_LENGTH) == [*ids, 3, 4]


def test_greedy_continues_from_its_own_output() -> None:
    model, config, _ = load(ROOT / DIRECTORY)
    ids = INPUTS[0]

    full = greedy(model, ids, 5, config.context_length)
    # A second call starting from the first call's output must agree: each
    # token depends only on the window before it.
    again = greedy(model, full[:-2], 2, config.context_length)

    assert len(full) == len(ids) + 5
    assert again == full

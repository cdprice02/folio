"""Tests for `folio.bigram`, on the CPU with a tiny vocabulary."""

import pytest
import torch

from folio.bigram import Bigram

VOCAB_SIZE = 5


@pytest.fixture
def model() -> Bigram:
    """A seeded, untrained model."""
    torch.manual_seed(0)
    return Bigram(VOCAB_SIZE)


@pytest.fixture
def ids() -> torch.Tensor:
    """Two sequences of three token IDs."""
    return torch.tensor([[0, 1, 2], [3, 4, 0]])


def test_table_scores_every_next_token_for_every_token(model: Bigram) -> None:
    assert model.table.weight.shape == (VOCAB_SIZE, VOCAB_SIZE)


def test_logits_depend_only_on_the_current_token(
    model: Bigram, ids: torch.Tensor
) -> None:
    logits = model(ids)
    assert logits.shape == (2, 3, VOCAB_SIZE)
    assert torch.equal(logits, model.table.weight[ids])

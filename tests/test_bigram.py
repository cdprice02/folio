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


@pytest.mark.parametrize("max_new_tokens", [0, 4])
def test_generate_appends_to_each_sequence(
    model: Bigram, ids: torch.Tensor, max_new_tokens: int
) -> None:
    result = model.generate(ids, max_new_tokens)
    assert result.shape == (2, 3 + max_new_tokens)
    assert torch.equal(result[:, :3], ids)
    assert result.min() >= 0
    assert result.max() < VOCAB_SIZE


def test_generate_follows_the_last_token(model: Bigram, ids: torch.Tensor) -> None:
    # Make "the next ID, wrapping round" all but certain after every token.
    with torch.no_grad():
        model.table.weight.copy_(torch.eye(VOCAB_SIZE).roll(1, dims=1) * 1000)
    assert model.generate(ids, 3).tolist() == [[0, 1, 2, 3, 4, 0], [3, 4, 0, 1, 2, 3]]


@pytest.mark.parametrize("context_length", [1, 2])
def test_generate_crops_to_the_context_length(
    model: Bigram, ids: torch.Tensor, context_length: int
) -> None:
    model.context_length = context_length
    seen: list[tuple[int, ...]] = []
    model.register_forward_pre_hook(lambda _, args: seen.append(args[0].shape))

    result = model.generate(ids, 2)

    assert seen == [(2, context_length)] * 2
    assert torch.equal(result[:, :3], ids)

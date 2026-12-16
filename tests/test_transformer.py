"""Tests for `folio.transformer`, on the CPU with a tiny model."""

import pytest
import torch

from folio.transformer import ModelConfig, Transformer

CONFIG = ModelConfig(
    vocab_size=5, context_length=6, embed_dim=8, num_heads=2, num_layers=2
)


@pytest.fixture
def model() -> Transformer:
    """A seeded, untrained model in evaluation mode."""
    torch.manual_seed(0)
    return Transformer(CONFIG).eval()


@pytest.fixture
def ids() -> torch.Tensor:
    """Two full-length sequences of token IDs."""
    return torch.tensor([[0, 1, 2, 3, 4, 0], [3, 4, 0, 1, 2, 3]])


@pytest.mark.parametrize("length", [1, CONFIG.context_length])
def test_logits_shape(model: Transformer, ids: torch.Tensor, length: int) -> None:
    assert model(ids[:, :length]).shape == (2, length, CONFIG.vocab_size)


def test_later_tokens_cannot_affect_earlier_logits(
    model: Transformer, ids: torch.Tensor
) -> None:
    changed = ids.clone()
    changed[:, 3:] = (changed[:, 3:] + 1) % CONFIG.vocab_size
    torch.testing.assert_close(model(changed)[:, :3], model(ids)[:, :3])


def test_position_changes_the_prediction(model: Transformer) -> None:
    logits = model(torch.zeros(1, 2, dtype=torch.long))
    assert not torch.allclose(logits[:, 0], logits[:, 1])

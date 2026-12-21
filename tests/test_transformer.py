"""Tests for `folio.transformer`, on the CPU with a tiny model."""

from dataclasses import replace

import pytest
import torch
from torch import nn

from folio.transformer import Block, FeedForward, ModelConfig, Transformer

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


@pytest.fixture
def x() -> torch.Tensor:
    """A seeded batch of embeddings."""
    torch.manual_seed(0)
    return torch.randn(2, CONFIG.context_length, CONFIG.embed_dim)


def test_feed_forward_treats_each_position_on_its_own(x: torch.Tensor) -> None:
    feed_forward = FeedForward(CONFIG.embed_dim)
    alone = torch.stack([feed_forward(x[:, i]) for i in range(x.shape[1])], dim=1)
    torch.testing.assert_close(feed_forward(x), alone)


def test_block_is_causal_and_uses_earlier_positions(x: torch.Tensor) -> None:
    block = Block(CONFIG)
    later, earlier = x.clone(), x.clone()
    later[:, 3:] = torch.randn_like(later[:, 3:])
    earlier[:, 0] = torch.randn_like(earlier[:, 0])
    torch.testing.assert_close(block(later)[:, :3], block(x)[:, :3])
    assert not torch.allclose(block(earlier)[:, -1], block(x)[:, -1])


def test_block_adds_to_its_input(x: torch.Tensor) -> None:
    block = Block(CONFIG)
    # With every linear layer silenced, only the residual paths are left.
    for module in block.modules():
        if isinstance(module, nn.Linear):
            for parameter in module.parameters():
                nn.init.zeros_(parameter)
    torch.testing.assert_close(block(x), x)


@pytest.mark.parametrize("num_layers", [1, 3])
def test_stacks_the_configured_number_of_blocks(num_layers: int) -> None:
    model = Transformer(replace(CONFIG, num_layers=num_layers))
    blocks = [module for module in model.modules() if isinstance(module, Block)]
    assert len(blocks) == num_layers
    # Each block has weights of its own.
    assert len({id(block.norm1.weight) for block in blocks}) == num_layers


def test_the_default_has_no_dropout(ids: torch.Tensor) -> None:
    torch.manual_seed(0)
    model = Transformer(CONFIG).train()
    assert torch.equal(model(ids), model(ids))


def test_dropout_adds_no_weights() -> None:
    plain = Transformer(CONFIG).state_dict().keys()
    assert Transformer(CONFIG, dropout=0.5).state_dict().keys() == plain


def test_dropout_acts_in_training_and_not_in_evaluation(ids: torch.Tensor) -> None:
    torch.manual_seed(0)
    model = Transformer(CONFIG, dropout=0.5)

    model.train()
    assert not torch.equal(model(ids), model(ids))

    model.eval()
    assert torch.equal(model(ids), model(ids))


def test_evaluation_outputs_do_not_depend_on_the_dropout(ids: torch.Tensor) -> None:
    # Same weights, different dropout: evaluation must be unaffected, which is
    # also what keeps the Rust forward pass valid.
    torch.manual_seed(0)
    plain = Transformer(CONFIG).eval()
    torch.manual_seed(0)
    dropped = Transformer(CONFIG, dropout=0.5).eval()
    assert torch.equal(plain(ids), dropped(ids))


@pytest.mark.parametrize("dropout", [-0.1, 1.0, 1.5])
def test_dropout_must_be_at_least_zero_and_below_one(dropout: float) -> None:
    with pytest.raises(ValueError, match="dropout"):
        Transformer(CONFIG, dropout=dropout)


def test_dropout_reaches_every_place_it_belongs() -> None:
    model = Transformer(CONFIG, dropout=0.3)
    rates = [m.p for m in model.modules() if isinstance(m, nn.Dropout)]
    # The embeddings, then per layer one per head, the attention output and the
    # feed-forward output.
    expected = 1 + CONFIG.num_layers * (CONFIG.num_heads + 2)
    assert rates == [0.3] * expected

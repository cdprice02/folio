"""Tests for `folio.attention`, on the CPU with tiny sizes."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from folio.attention import Head, MultiHeadAttention

EMBED_DIM = 8
CONTEXT_LENGTH = 6


def _head() -> nn.Module:
    return Head(EMBED_DIM, 4, CONTEXT_LENGTH)


def _multi_head() -> nn.Module:
    return MultiHeadAttention(EMBED_DIM, 2, CONTEXT_LENGTH)


@pytest.fixture
def x() -> torch.Tensor:
    """A seeded batch of two full-length sequences."""
    torch.manual_seed(0)
    return torch.randn(2, CONTEXT_LENGTH, EMBED_DIM)


@pytest.mark.parametrize("length", [1, CONTEXT_LENGTH])
def test_shapes(x: torch.Tensor, length: int) -> None:
    assert _head()(x[:, :length]).shape == (2, length, 4)
    assert _multi_head()(x[:, :length]).shape == (2, length, EMBED_DIM)


def test_head_matches_the_reference_attention(x: torch.Tensor) -> None:
    head = Head(EMBED_DIM, 4, CONTEXT_LENGTH)
    # PyTorch's own version serves only as the expected answer.
    expected = F.scaled_dot_product_attention(
        head.query(x), head.key(x), head.value(x), is_causal=True
    )
    torch.testing.assert_close(head(x), expected)


@pytest.mark.parametrize("make", [_head, _multi_head])
def test_later_positions_cannot_affect_earlier_ones(
    x: torch.Tensor, make: type[nn.Module]
) -> None:
    model = make().eval()
    changed = x.clone()
    changed[:, 3:] = torch.randn_like(changed[:, 3:])
    torch.testing.assert_close(model(changed)[:, :3], model(x)[:, :3])


@pytest.mark.parametrize("make", [_head, _multi_head])
def test_earlier_positions_affect_later_ones(
    x: torch.Tensor, make: type[nn.Module]
) -> None:
    model = make().eval()
    changed = x.clone()
    changed[:, 0] = torch.randn_like(changed[:, 0])
    assert not torch.allclose(model(changed)[:, -1], model(x)[:, -1])


def test_heads_must_divide_the_embedding() -> None:
    with pytest.raises(ValueError, match=f"got {EMBED_DIM} and 3"):
        MultiHeadAttention(EMBED_DIM, 3, CONTEXT_LENGTH)

"""Character-level transformer language model.

Shapes use B for batch size, T for sequence length, C for embedding size and V
for vocabulary size.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from folio.attention import MultiHeadAttention
from folio.model import LanguageModel


@dataclass(frozen=True)
class ModelConfig:
    """Sizes that determine the shape of every weight."""

    vocab_size: int
    # The longest context the model can attend over.
    context_length: int
    embed_dim: int
    num_heads: int
    num_layers: int


class FeedForward(nn.Module):
    """A small network applied to each position on its own."""

    layers: nn.Sequential

    def __init__(self, embed_dim: int) -> None:
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Return (B, T, C) for `x` (B, T, C)."""
        out: Tensor = self.layers(x)
        return out


class Block(nn.Module):
    """Attention then feed-forward, each with layer norm and a residual path."""

    attention: MultiHeadAttention
    feed_forward: FeedForward
    norm1: nn.LayerNorm
    norm2: nn.LayerNorm

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        self.attention = MultiHeadAttention(
            config.embed_dim, config.num_heads, config.context_length
        )
        self.feed_forward = FeedForward(config.embed_dim)
        self.norm1 = nn.LayerNorm(config.embed_dim)
        self.norm2 = nn.LayerNorm(config.embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        """Return (B, T, C) for `x` (B, T, C)."""
        # Normalising inside each residual branch leaves a direct path through.
        x = x + self.attention(self.norm1(x))
        x = x + self.feed_forward(self.norm2(x))
        return x


class Transformer(LanguageModel):
    """Token and position embeddings, a stack of blocks and a layer to V."""

    token_table: nn.Embedding
    position_table: nn.Embedding
    blocks: nn.Sequential
    norm: nn.LayerNorm
    output: nn.Linear

    def __init__(self, config: ModelConfig, dropout: float = 0.0) -> None:
        """Build the model; `dropout` is the share of activations zeroed in training.

        TODO(owner): apply it to the embeddings, the attention weights and the
        output of each attention and feed-forward branch, and raise `ValueError`
        unless 0 <= dropout < 1. Dropout has no weights, so it must not change
        the saved weights or the Rust forward pass (it is the identity in
        evaluation mode).
        """
        super().__init__(config.context_length)

        self.token_table = nn.Embedding(config.vocab_size, config.embed_dim)
        self.position_table = nn.Embedding(config.context_length, config.embed_dim)
        self.blocks = nn.Sequential(*(Block(config) for _ in range(config.num_layers)))
        self.norm = nn.LayerNorm(config.embed_dim)
        self.output = nn.Linear(config.embed_dim, config.vocab_size)

    def forward(self, ids: Tensor) -> Tensor:
        """Return next-token logits (B, T, V) for token IDs (B, T).

        T may be shorter than `context_length`, but not longer.
        """
        tokens = self.token_table(ids)
        positions = self.position_table(torch.arange(ids.shape[1], device=ids.device))
        x = tokens + positions
        x = self.blocks(x)
        x = self.norm(x)
        logits: Tensor = self.output(x)
        return logits

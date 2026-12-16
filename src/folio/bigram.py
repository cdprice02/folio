"""Bigram model: predict the next character from the current one.

The baseline that the transformer has to beat. Shapes use B for batch size,
T for sequence length and V for vocabulary size.
"""

from torch import Tensor, nn

from folio.model import LanguageModel


class Bigram(LanguageModel):
    """A V by V table of next-token scores, one row per current token."""

    table: nn.Embedding

    def __init__(self, vocab_size: int) -> None:
        super().__init__(context_length=1)

        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, ids: Tensor) -> Tensor:
        """Return next-token logits (B, T, V) for token IDs (B, T)."""
        logits: Tensor = self.table(ids)
        return logits

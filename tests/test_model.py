"""Tests for `folio.model`. Sampling is covered through `Bigram`."""

import pytest

from folio.model import LanguageModel


@pytest.mark.parametrize("context_length", [0, -1])
def test_context_length_must_be_positive(context_length: int) -> None:
    with pytest.raises(ValueError, match=f"at least 1, got {context_length}"):
        LanguageModel(context_length)


def test_context_length_is_kept() -> None:
    assert LanguageModel(1).context_length == 1

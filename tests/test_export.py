"""Tests for `folio.export`, on the CPU with a tiny model."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from folio.export import WEIGHTS_FILE, export, load
from folio.tokenizer import Vocabulary
from folio.transformer import ModelConfig, Transformer

CONFIG = ModelConfig(
    vocab_size=5, context_length=6, embed_dim=8, num_heads=2, num_layers=2
)
VOCABULARY = Vocabulary(["\n", " ", "a", "é", "\N{EM DASH}"])


@pytest.fixture
def model() -> Transformer:
    """A seeded, untrained model in evaluation mode."""
    torch.manual_seed(0)
    return Transformer(CONFIG).eval()


def test_loaded_export_gives_identical_logits(
    model: Transformer, tmp_path: Path
) -> None:
    export(model, CONFIG, VOCABULARY, tmp_path / "run")
    # A different seed, so matching outputs can only come from the files.
    torch.manual_seed(1)
    loaded, config, vocabulary = load(tmp_path / "run")

    ids = torch.tensor([[0, 1, 2, 3, 4, 0]])
    assert torch.equal(loaded(ids), model(ids))
    assert config == CONFIG
    assert vocabulary == VOCABULARY
    assert not loaded.training


def test_weights_file_holds_no_causal_masks(model: Transformer, tmp_path: Path) -> None:
    export(model, CONFIG, VOCABULARY, tmp_path)
    names = load_file(tmp_path / WEIGHTS_FILE).keys()
    assert set(names) == {name for name, _ in model.named_parameters()}


def test_export_rejects_a_vocabulary_of_another_size(
    model: Transformer, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="vocabulary has 2 tokens"):
        export(model, CONFIG, Vocabulary(["a", "b"]), tmp_path / "run")
    assert not (tmp_path / "run").exists()

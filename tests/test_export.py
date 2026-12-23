"""Tests for `folio.export`, on the CPU with a tiny model."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from folio.bpe import BytePairTokenizer
from folio.export import CONFIG_FILE, WEIGHTS_FILE, export, load
from folio.tokenizer import CharacterTokenizer, Vocabulary
from folio.transformer import ModelConfig, Transformer

CONFIG = ModelConfig(
    vocab_size=5, context_length=6, embed_dim=8, num_heads=2, num_layers=2
)
TOKENIZER = CharacterTokenizer(Vocabulary(["\n", " ", "a", "é", "\N{EM DASH}"]))


@pytest.fixture
def model() -> Transformer:
    """A seeded, untrained model in evaluation mode."""
    torch.manual_seed(0)
    return Transformer(CONFIG).eval()


def test_loaded_export_gives_identical_logits(
    model: Transformer, tmp_path: Path
) -> None:
    export(model, CONFIG, TOKENIZER, tmp_path / "run")
    # A different seed, so matching outputs can only come from the files.
    torch.manual_seed(1)
    loaded, config, vocabulary = load(tmp_path / "run")

    ids = torch.tensor([[0, 1, 2, 3, 4, 0]])
    assert torch.equal(loaded(ids), model(ids))
    assert config == CONFIG
    assert vocabulary == TOKENIZER
    assert not loaded.training


def test_weights_file_holds_no_causal_masks(model: Transformer, tmp_path: Path) -> None:
    export(model, CONFIG, TOKENIZER, tmp_path)
    names = load_file(tmp_path / WEIGHTS_FILE).keys()
    assert set(names) == {name for name, _ in model.named_parameters()}


def test_export_rejects_a_vocabulary_of_another_size(
    model: Transformer, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="vocabulary has 2 tokens"):
        export(
            model, CONFIG, CharacterTokenizer(Vocabulary(["a", "b"])), tmp_path / "run"
        )
    assert not (tmp_path / "run").exists()


def test_a_byte_pair_tokenizer_survives_an_export(
    model: Transformer, tmp_path: Path
) -> None:
    merges = [(97, 98), (256, 99)]
    config = ModelConfig(len(BytePairTokenizer(merges)), 6, 8, 2, 2)
    export(Transformer(config), config, BytePairTokenizer(merges), tmp_path / "run")

    _, loaded_config, tokenizer = load(tmp_path / "run")

    assert loaded_config == config
    assert tokenizer == BytePairTokenizer(merges)
    assert tokenizer.decode(tokenizer.encode("abc cab")) == "abc cab"


def test_the_config_names_the_tokenizer(model: Transformer, tmp_path: Path) -> None:
    export(model, CONFIG, TOKENIZER, tmp_path)
    fields = json.loads((tmp_path / CONFIG_FILE).read_text(encoding="utf-8"))
    assert fields["tokenizer"] == "char"


def test_an_export_without_a_tokenizer_name_uses_characters(
    model: Transformer, tmp_path: Path
) -> None:
    export(model, CONFIG, TOKENIZER, tmp_path)
    fields = json.loads((tmp_path / CONFIG_FILE).read_text(encoding="utf-8"))
    del fields["tokenizer"]
    (tmp_path / CONFIG_FILE).write_text(json.dumps(fields), encoding="utf-8")

    assert load(tmp_path)[2] == TOKENIZER


def test_load_rejects_an_unknown_tokenizer(model: Transformer, tmp_path: Path) -> None:
    export(model, CONFIG, TOKENIZER, tmp_path)
    fields = json.loads((tmp_path / CONFIG_FILE).read_text(encoding="utf-8"))
    fields["tokenizer"] = "wordpiece"
    (tmp_path / CONFIG_FILE).write_text(json.dumps(fields), encoding="utf-8")

    with pytest.raises(ValueError, match="wordpiece"):
        load(tmp_path)

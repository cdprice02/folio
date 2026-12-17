"""Save a trained model as the files inference needs, and load them back.

An export is a directory holding the weights (`model.safetensors`), the model's
sizes (`config.json`) and the vocabulary (`vocab.json`).
"""

import json
from dataclasses import asdict
from pathlib import Path

from safetensors.torch import load_file, save_file

from folio.tokenizer import Vocabulary
from folio.transformer import ModelConfig, Transformer

WEIGHTS_FILE = "model.safetensors"
CONFIG_FILE = "config.json"
VOCABULARY_FILE = "vocab.json"


def export(
    model: Transformer,
    config: ModelConfig,
    vocabulary: Vocabulary,
    directory: Path,
) -> None:
    """Write `model` to `directory`, creating it if needed.

    Raises `ValueError` if `vocabulary` is not the size the model was built for.
    """
    if len(vocabulary) != config.vocab_size:
        raise ValueError(
            f"vocabulary has {len(vocabulary)} tokens, "
            f"but the model has {config.vocab_size}"
        )

    directory.mkdir(parents=True, exist_ok=True)
    save_file(model.state_dict(), directory / WEIGHTS_FILE)
    config_json = json.dumps(asdict(config), indent=2) + "\n"
    (directory / CONFIG_FILE).write_text(config_json, encoding="utf-8")
    vocabulary.save(directory / VOCABULARY_FILE)


def load(directory: Path) -> tuple[Transformer, ModelConfig, Vocabulary]:
    """Read an export, returning the model on the CPU in evaluation mode."""
    config_json = (directory / CONFIG_FILE).read_text(encoding="utf-8")
    config = ModelConfig(**json.loads(config_json))
    model = Transformer(config)
    model.load_state_dict(load_file(directory / WEIGHTS_FILE))
    vocabulary = Vocabulary.load(directory / VOCABULARY_FILE)
    return model.eval(), config, vocabulary

"""Save a trained model as the files inference needs, and load them back.

An export is a directory holding the weights (`model.safetensors`), the model's
sizes and the kind of tokenizer (`config.json`), and the tokenizer itself:
`vocab.json` for characters or `merges.json` for byte-pair encoding.
"""

import json
from dataclasses import asdict
from pathlib import Path

from safetensors.torch import load_file, save_file

from folio.bpe import BytePairTokenizer, load_merges, save_merges
from folio.tokenizer import CharacterTokenizer, Tokenizer, Vocabulary
from folio.transformer import ModelConfig, Transformer

WEIGHTS_FILE = "model.safetensors"
CONFIG_FILE = "config.json"
VOCABULARY_FILE = "vocab.json"
MERGES_FILE = "merges.json"


def export(
    model: Transformer,
    config: ModelConfig,
    tokenizer: Tokenizer,
    directory: Path,
) -> None:
    """Write `model` to `directory`, creating it if needed.

    Raises `ValueError` if `tokenizer` is not the size the model was built for.
    """
    if len(tokenizer) != config.vocab_size:
        raise ValueError(
            f"vocabulary has {len(tokenizer)} tokens, "
            f"but the model has {config.vocab_size}"
        )

    directory.mkdir(parents=True, exist_ok=True)
    save_file(model.state_dict(), directory / WEIGHTS_FILE)
    if isinstance(tokenizer, BytePairTokenizer):
        kind = "bpe"
        save_merges(tokenizer.merges, directory / MERGES_FILE)
    elif isinstance(tokenizer, CharacterTokenizer):
        kind = "char"
        tokenizer.vocabulary.save(directory / VOCABULARY_FILE)
    else:
        raise TypeError(f"cannot export a {type(tokenizer).__name__}")
    config_json = json.dumps({**asdict(config), "tokenizer": kind}, indent=2) + "\n"
    (directory / CONFIG_FILE).write_text(config_json, encoding="utf-8")


def load(directory: Path) -> tuple[Transformer, ModelConfig, Tokenizer]:
    """Read an export, returning the model on the CPU in evaluation mode.

    An export with no `tokenizer` in its config predates byte-pair encoding and
    uses characters.
    """
    fields = json.loads((directory / CONFIG_FILE).read_text(encoding="utf-8"))
    kind = fields.pop("tokenizer", "char")
    config = ModelConfig(**fields)
    model = Transformer(config)
    model.load_state_dict(load_file(directory / WEIGHTS_FILE))
    tokenizer: Tokenizer
    if kind == "bpe":
        tokenizer = BytePairTokenizer(load_merges(directory / MERGES_FILE))
    elif kind == "char":
        tokenizer = CharacterTokenizer(Vocabulary.load(directory / VOCABULARY_FILE))
    else:
        raise ValueError(f"{directory}: unknown tokenizer {kind!r}")
    return model.eval(), config, tokenizer

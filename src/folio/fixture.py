"""Write the tiny model that Rust's parity test loads, with Python's outputs.

The model is untrained but has random layer-norm scales and biases, so a
forward pass that skips or mixes them up cannot match. Each reference case
records every stage of the forward pass, so a mismatch shows where it starts.
Run `uv run python -m folio.fixture` after any change to the model.
"""

import json
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from folio.export import export
from folio.tokenizer import Vocabulary
from folio.transformer import ModelConfig, Transformer

DIRECTORY = Path("crates/puck/tests/fixtures/tiny")
REFERENCE_FILE = "reference.json"
SEED = 0

CONFIG = ModelConfig(
    vocab_size=11, context_length=8, embed_dim=8, num_heads=2, num_layers=2
)
# A non-ASCII token checks that Rust decodes UTF-8, not bytes.
VOCABULARY = Vocabulary(["\n", " ", "a", "b", "c", "d", "e", "f", "g", "h", "é"])
# One full-length input, and one shorter than the context length.
INPUTS = [[2, 3, 4, 5, 6, 7, 8, 9], [10, 0, 1, 2, 3]]
GREEDY_TOKENS = 6


def build_model() -> Transformer:
    """Return the seeded fixture model in evaluation mode."""
    torch.manual_seed(SEED)
    model = Transformer(CONFIG)
    for module in model.modules():
        if isinstance(module, nn.LayerNorm):
            module.weight.data = 1 + 0.3 * torch.randn_like(module.weight)
            module.bias.data = 0.3 * torch.randn_like(module.bias)
    return model.eval()


@torch.no_grad()
def reference(model: Transformer, ids: list[int]) -> dict[str, Any]:
    """Return every stage of the forward pass for `ids`, and a greedy continuation."""
    batch = torch.tensor([ids])
    positions = model.position_table(torch.arange(batch.shape[1]))
    x = model.token_table(batch) + positions
    embeddings = x
    blocks: list[Tensor] = []
    for block in model.blocks:
        x = block(x)
        blocks.append(x)
    normed = model.norm(x)
    logits = model.output(normed)
    # Guards against this walk-through drifting from `Transformer.forward`.
    torch.testing.assert_close(logits, model(batch))

    greedy = batch
    for _ in range(GREEDY_TOKENS):
        window = greedy[:, -CONFIG.context_length :]
        next_id = model(window)[:, -1].argmax(dim=-1, keepdim=True)
        greedy = torch.cat((greedy, next_id), dim=1)

    return {
        "ids": ids,
        "embeddings": embeddings[0].tolist(),
        "blocks": [block[0].tolist() for block in blocks],
        "norm": normed[0].tolist(),
        "logits": logits[0].tolist(),
        "greedy": greedy[0].tolist(),
    }


def main() -> None:
    """Write the fixture model and its reference outputs."""
    model = build_model()
    export(model, CONFIG, VOCABULARY, DIRECTORY)
    cases = [reference(model, ids) for ids in INPUTS]
    text = json.dumps({"cases": cases}, indent=1) + "\n"
    (DIRECTORY / REFERENCE_FILE).write_text(text, encoding="utf-8")
    print(f"fixture written to {DIRECTORY}")


if __name__ == "__main__":
    main()

"""Write Python's outputs for a recorded run, for Rust to check against locally.

The tiny fixture runs in CI; a recorded run's weights live in Git LFS, which CI
does not fetch, so its check is run by hand. After training or exporting a model:

    uv run python -m folio.reference runs/<stamp>

then `cargo test -p puck -- --ignored recorded_run`.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from folio.export import load
from folio.tokenizer import decode, encode
from folio.transformer import Transformer

REFERENCE_FILE = "reference.json"
PROMPT = "ROMEO:"
TOKENS = 40


@torch.no_grad()
def greedy_continuation(
    model: Transformer, ids: list[int], count: int, context_length: int
) -> list[int]:
    """Extend `ids` by `count` most likely tokens, looking at the last window."""
    sequence: Tensor = torch.tensor([ids])
    for _ in range(count):
        window = sequence[:, -context_length:]
        next_id = model(window)[:, -1].argmax(dim=-1, keepdim=True)
        sequence = torch.cat((sequence, next_id), dim=1)
    return [int(i) for i in sequence[0]]


@torch.no_grad()
def reference(directory: Path, prompt: str, count: int) -> dict[str, Any]:
    """Return the prompt's logits and a greedy continuation for an export."""
    model, config, vocabulary = load(directory)
    ids = encode(prompt, vocabulary)
    logits = model(torch.tensor([ids]))[0]
    greedy = greedy_continuation(model, ids, count, config.context_length)
    return {
        "prompt": prompt,
        "ids": ids,
        "logits": logits.tolist(),
        "greedy": greedy,
        "text": decode(greedy, vocabulary),
    }


def main() -> None:
    """Write `reference.json` into an export directory."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("directory", type=Path, help="an export, such as runs/<stamp>")
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--tokens", type=int, default=TOKENS)
    args = parser.parse_args()

    case = reference(args.directory, args.prompt, args.tokens)
    text = json.dumps(case, indent=1, ensure_ascii=False) + "\n"
    (args.directory / REFERENCE_FILE).write_text(text, encoding="utf-8")
    print(f"reference written to {args.directory / REFERENCE_FILE}")


if __name__ == "__main__":
    main()

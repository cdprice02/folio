"""Write Python's outputs for a recorded run, for Rust to check against locally.

The tiny fixture runs in CI; a recorded run's weights live in Git LFS, which CI
does not fetch, so its check is run by hand. After training or exporting a model:

    uv run python -m folio.parity.reference runs/<stamp>

then `cargo test -p puck -- --ignored recorded_run`.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from folio.export import load
from folio.sample import greedy
from folio.tokenizer import decode, encode

REFERENCE_FILE = "reference.json"
PROMPT = "ROMEO:"
TOKENS = 40


@torch.no_grad()
def reference(directory: Path, prompt: str, count: int) -> dict[str, Any]:
    """Return the prompt's logits and a greedy continuation for an export."""
    model, config, vocabulary = load(directory)
    ids = encode(prompt, vocabulary)
    logits = model(torch.tensor([ids]))[0]
    continuation = greedy(model, ids, count, config.context_length)
    return {
        "prompt": prompt,
        "ids": ids,
        "logits": logits.tolist(),
        "greedy": continuation,
        "text": decode(continuation, vocabulary),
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

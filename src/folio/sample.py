"""Print a trained run's reply to a prompt.

Run with `python -m folio.sample runs/<stamp> "ROMEO:\n"`.
"""

import argparse
from pathlib import Path

import torch

from folio.export import load
from folio.tokenizer import decode, encode

PROMPT = "ROMEO:\n"
TOKENS = 300
TEMPERATURE = 0.8
# A blank line ends a speech in the training text.
STOP = "\n\n"


def main() -> None:
    """Print a model's reply to a prompt."""
    parser = argparse.ArgumentParser(
        description="Continue a prompt with a trained run."
    )
    parser.add_argument("directory", type=Path, help="an export, such as runs/<stamp>")
    parser.add_argument("prompt", nargs="?", default=PROMPT)
    parser.add_argument("--tokens", type=int, default=TOKENS)
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    model, _, vocabulary = load(args.directory)
    ids = encode(args.prompt, vocabulary)
    reply = model.generate(
        ids,
        args.tokens,
        temperature=args.temperature,
        stop=encode(STOP, vocabulary),
        generator=torch.Generator().manual_seed(args.seed),
    )
    print(decode(reply, vocabulary))


if __name__ == "__main__":
    main()

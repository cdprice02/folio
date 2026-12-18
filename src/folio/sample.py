"""Print a trained run's reply to a prompt.

Run with `python -m folio.sample runs/<stamp> "ROMEO:\n"`. The reply prints as it
is generated and ends at a blank line; `--no-stop` keeps going for a scene or a
whole play, and Ctrl-C ends it early.
"""

import argparse
from pathlib import Path

import torch

from folio.export import load
from folio.tokenizer import decode, encode

PROMPT = "ROMEO:\n"
# About a whole play at roughly 250 characters a second for the 10M model.
TOKENS = 100_000
TEMPERATURE = 0.8
# A blank line ends a speech in the training text.
STOP = "\n\n"


def main() -> None:
    """Print a model's reply to a prompt as it is generated."""
    parser = argparse.ArgumentParser(
        description="Continue a prompt with a trained run, printing as it goes."
    )
    parser.add_argument("directory", type=Path, help="an export, such as runs/<stamp>")
    parser.add_argument("prompt", nargs="?", default=PROMPT)
    parser.add_argument("--tokens", type=int, default=TOKENS)
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--seed", type=int, default=0)
    ending = parser.add_mutually_exclusive_group()
    ending.add_argument(
        "--stop",
        default=STOP,
        help="end the reply before this text (default: a blank line)",
    )
    ending.add_argument(
        "--no-stop",
        action="store_true",
        help="keep going until --tokens, for scenes and whole plays",
    )
    args = parser.parse_args()

    model, _, vocabulary = load(args.directory)
    ids = encode(args.prompt, vocabulary)
    stop = None if args.no_stop or not args.stop else encode(args.stop, vocabulary)

    print(args.prompt, end="", flush=True)
    for token in model.stream(
        ids,
        args.tokens,
        temperature=args.temperature,
        stop=stop,
        generator=torch.Generator().manual_seed(args.seed),
    ):
        print(decode([token], vocabulary), end="", flush=True)
    print()


if __name__ == "__main__":
    main()

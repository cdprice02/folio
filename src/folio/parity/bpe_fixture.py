"""Write the merges and cases that Rust's byte-pair encoding test must match.

The merges are learned from a slice of the complete works, so the fixture holds
long merge chains, not just the pairs of a toy text. The cases are the rule
table for `pretokenize`, awkward strings, passages of the validation text and
random strings over an alphabet that makes spaces, newlines, apostrophes,
digits and multi-byte characters collide. Each records its pieces and token ids.
Run `uv run python -m folio.parity.bpe_fixture` after any change to
`folio.bpe`; it needs the Git LFS data files.
"""

import json
import random
from pathlib import Path
from typing import Any

from folio import bpe

DIRECTORY = Path("crates/puck/tests/fixtures/bpe")
REFERENCE_FILE = "reference.json"
TRAIN = Path("data/shakespeare/train.txt")
VALIDATION = Path("data/shakespeare/val.txt")
TRAIN_CHARACTERS = 300_000
VOCAB_SIZE = 512
PASSAGES = 4
PASSAGE_CHARACTERS = 600
RANDOM_CASES = 300
RANDOM_LENGTH = 14
RANDOM_ALPHABET = (
    "ab 'th\n\t.,1\N{LATIN SMALL LETTER E WITH ACUTE}\N{EM DASH}\N{SNOWMAN}"
)
SEED = 0

# The rule table of `test_pretokenize_follows_its_rule`, and the edges around it.
FIXED_TEXTS = [
    "",
    " ",
    "\n",
    "the cat",
    "a  b",
    "a  \nb",
    "end \nthe cat",
    "\n\nx",
    "o'er 'tis",
    "sir'' now",
    "in 1599, sir",
    "x ",
    "tab\there",
    "carriage\r\nreturn",
    "a\N{EM DASH}b",
    "caf\N{LATIN SMALL LETTER E WITH ACUTE} au lait",
    "\N{SNOWMAN} \N{GRINNING FACE}",
    "ROMEO:\nO, she doth teach the torches!\n\nJULIET:\nAy me.",
]


def passages(text: str) -> list[str]:
    """Return evenly spaced passages of `text`, each starting at a line."""
    step = len(text) // PASSAGES
    found = []
    for start in range(0, PASSAGES * step, step):
        start = text.index("\n", start) + 1
        found.append(text[start : start + PASSAGE_CHARACTERS])
    return found


def random_texts() -> list[str]:
    """Return seeded random strings over `RANDOM_ALPHABET`."""
    rng = random.Random(SEED)
    return [
        "".join(rng.choices(RANDOM_ALPHABET, k=rng.randrange(RANDOM_LENGTH + 1)))
        for _ in range(RANDOM_CASES)
    ]


def case(text: str, merges: list[bpe.Merge]) -> dict[str, Any]:
    """Return a text with the pieces and token ids Python gives it."""
    return {
        "text": text,
        "pieces": bpe.pretokenize(text),
        "ids": bpe.BytePairTokenizer(merges).encode(text),
    }


def main() -> None:
    """Write the merges and the reference cases."""
    train = TRAIN.read_text(encoding="utf-8")[:TRAIN_CHARACTERS]
    merges = bpe.train_merges(train, VOCAB_SIZE - bpe.BYTE_TOKENS)
    texts = FIXED_TEXTS + passages(VALIDATION.read_text(encoding="utf-8"))
    cases = [case(text, merges) for text in texts + random_texts()]
    data = {"merges": [list(merge) for merge in merges], "cases": cases}
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=0) + "\n"
    (DIRECTORY / REFERENCE_FILE).write_text(text, encoding="utf-8")
    print(f"fixture written to {DIRECTORY}")


if __name__ == "__main__":
    main()

"""Character tokenizer: one token per character.

A token's ID is its position in the sorted vocabulary, so IDs are dense and
the same on every run.
"""

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Self

Token = str
Value = int
Encoded = list[Value]


@dataclass
class Vocabulary:
    """The known tokens; a token's ID is its position in the list."""

    tokens: list[Token]

    def __len__(self) -> int:
        """Return the number of tokens."""
        return len(self.tokens)

    @cached_property
    def by_token(self) -> dict[Token, Value]:
        """Map each token to its ID."""
        return {token: value for value, token in enumerate(self.tokens)}

    @cached_property
    def by_value(self) -> dict[Value, Token]:
        """Map each ID to its token."""
        return dict(enumerate(self.tokens))

    def save(self, path: Path | str) -> None:
        """Write the tokens to `path` as a JSON list, in ID order."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.tokens, f)

    @classmethod
    def load(cls, path: Path | str) -> Self:
        """Read a vocabulary written by `save`.

        Raises `TypeError` if the file does not hold a list of strings, and
        `ValueError` if the list repeats a token.
        """
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list) or not all(isinstance(t, Token) for t in data):
            raise TypeError(f"{path}: expected a JSON list of strings")
        if len(set(data)) != len(data):
            raise ValueError(f"{path}: vocabulary repeats a token")

        return cls(tokens=data)


def build_vocabulary(paths: list[Path] | list[str]) -> Vocabulary:
    """Build a vocabulary from every distinct character in the files at `paths`."""
    if len(paths) <= 0:
        raise ValueError("cannot build a vocabulary: `paths` is empty")

    tokens: set[Token] = set()
    for path in paths:
        tokens.update(Path(path).read_text(encoding="utf-8"))

    return Vocabulary(sorted(tokens))


def encode(text: str, vocabulary: Vocabulary) -> Encoded:
    """Return the ID of each character in `text`.

    Raises `ValueError` for a character outside the vocabulary.
    """
    vocab = vocabulary.by_token
    try:
        encoded = [vocab[c] for c in text]
    except KeyError as error:
        char = error.args[0]
        raise ValueError(
            f"character {char!r} (U+{ord(char):04X}) is not in the vocabulary"
        ) from None
    return encoded


def decode(text: Encoded, vocabulary: Vocabulary) -> str:
    """Return the text for a list of IDs.

    Raises `ValueError` for an ID outside the vocabulary.
    """
    vocab = vocabulary.by_value
    try:
        decoded = [vocab[d] for d in text]
    except KeyError as error:
        raise ValueError(f"ID {error.args[0]} is not in the vocabulary") from None
    return "".join(decoded)

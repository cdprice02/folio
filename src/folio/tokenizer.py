"""Tokenizers: the interface training and sampling use, and the character one.

`CharacterTokenizer` gives one token per character. A token's ID is its position
in the sorted vocabulary, so IDs are dense and the same on every run.
"""

import codecs
import json
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Self

Token = str
Value = int
Encoded = list[Value]


class Tokenizer(ABC):
    """What training and sampling need from a tokenizer.

    A subclass says how text becomes IDs and what bytes an ID stands for; the
    base class turns those bytes back into text.
    """

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of tokens."""

    @abstractmethod
    def encode(self, text: str) -> Encoded:
        """Return the IDs for `text`."""

    @abstractmethod
    def token_bytes(self, token: Value) -> bytes:
        """Return the UTF-8 bytes `token` stands for.

        Raises `ValueError` if `token` is not in the vocabulary.
        """

    def decode(self, ids: Encoded) -> str:
        """Return the text for `ids`.

        Raises `ValueError` for an ID outside the vocabulary, and for IDs that
        end inside a multi-byte character, which is not yet text.
        """
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8")

    def decode_stream(self, ids: Iterable[Value]) -> Iterator[str]:
        """Yield the text of `ids` as they arrive, for IDs from a model.

        Unlike `decode`, this never fails on bytes that are not text. A token
        can end inside a multi-byte character, so the UTF-8 decoder keeps the
        bytes of an unfinished one until the rest arrive. Bytes that can never
        be text, and a character cut off at the end, become U+FFFD. Raises
        `ValueError` for an ID outside the vocabulary.
        """
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        for token in ids:
            if text := decoder.decode(self.token_bytes(token)):
                yield text
        if text := decoder.decode(b"", final=True):
            yield text


@dataclass
class Vocabulary:
    """The known characters; a character's ID is its position in the list."""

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


@dataclass(frozen=True)
class CharacterTokenizer(Tokenizer):
    """One token per character of a `Vocabulary`."""

    vocabulary: Vocabulary

    def __len__(self) -> int:
        """Return the number of tokens."""
        return len(self.vocabulary)

    def encode(self, text: str) -> Encoded:
        """Return the ID of each character in `text`.

        Raises `ValueError` for a character outside the vocabulary.
        """
        by_token = self.vocabulary.by_token
        try:
            return [by_token[c] for c in text]
        except KeyError as error:
            char = error.args[0]
            raise ValueError(
                f"character {char!r} (U+{ord(char):04X}) is not in the vocabulary"
            ) from None

    def token_bytes(self, token: Value) -> bytes:
        """Return the UTF-8 bytes of the character with ID `token`."""
        try:
            return self.vocabulary.by_value[token].encode("utf-8")
        except KeyError:
            raise ValueError(f"ID {token} is not in the vocabulary") from None

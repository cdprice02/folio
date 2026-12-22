"""Byte-pair encoding: learn merges from text, then encode and decode with them.

Tokens 0 to 255 are the bytes of UTF-8 text, so any text encodes and no token
is ever unknown. Merge `i` joins two earlier tokens into token `256 + i`, so
`n` merges make a vocabulary of `256 + n` tokens. A merge never crosses a piece
of `pretokenize`. The merges file is the contract with the Rust tokenizer in
`puck`, as `vocab.json` is for the character tokenizer.
"""

import itertools
import json
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum, auto
from functools import cached_property
from pathlib import Path
from typing import NamedTuple

from folio.tokenizer import Tokenizer

BYTE_TOKENS = 256

Merge = tuple[int, int]


class CharacterKind(Enum):
    """What a character is, which decides where a piece starts and ends.

    `APOSTROPHE` is only a first guess: `_character_kinds` turns every one into
    `LETTER` or `PUNCTUATION` before the text is split.
    """

    LETTER = auto()
    DIGIT = auto()
    PUNCTUATION = auto()
    APOSTROPHE = auto()
    SPACE = auto()
    NEWLINE = auto()


class _Run(NamedTuple):
    """A maximal stretch of characters of one kind, `text[start:end]`."""

    kind: CharacterKind
    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start


def _ascii_kind(char: str) -> CharacterKind:
    """Return the kind of one ASCII character."""
    if "a" <= char <= "z" or "A" <= char <= "Z":
        return CharacterKind.LETTER
    if "0" <= char <= "9":
        return CharacterKind.DIGIT
    if char in " \t\r":
        return CharacterKind.SPACE
    if char == "\n":
        return CharacterKind.NEWLINE
    if char == "'":
        return CharacterKind.APOSTROPHE
    return CharacterKind.PUNCTUATION


# A table lookup per character is much cheaper than calling `_ascii_kind` on
# millions of characters.
_ASCII_KINDS = {chr(code): _ascii_kind(chr(code)) for code in range(128)}


def _character_kinds(text: str) -> list[CharacterKind]:
    """Return the kind of every character, with no `APOSTROPHE` left.

    An apostrophe next to a letter joins that word (`o'er`, `'tis`); any other
    apostrophe is punctuation. A neighbour counts as a letter by its kind
    before this pass, so the result does not depend on the scan direction.
    """
    # Everything outside ASCII is punctuation: every character gets a kind,
    # and a run of them stays together.
    kinds = [_ASCII_KINDS.get(char, CharacterKind.PUNCTUATION) for char in text]
    resolved = list(kinds)
    last = len(kinds) - 1
    for i, kind in enumerate(kinds):
        if kind is not CharacterKind.APOSTROPHE:
            continue
        beside_letter = (i > 0 and kinds[i - 1] is CharacterKind.LETTER) or (
            i < last and kinds[i + 1] is CharacterKind.LETTER
        )
        resolved[i] = (
            CharacterKind.LETTER if beside_letter else CharacterKind.PUNCTUATION
        )
    return resolved


def _runs(kinds: list[CharacterKind]) -> Iterator[_Run]:
    """Group equal neighbouring kinds into runs that tile the text."""
    start = 0
    for kind, group in itertools.groupby(kinds):
        end = start + sum(1 for _ in group)
        yield _Run(kind, start, end)
        start = end


def pretokenize(text: str) -> list[str]:
    """Split `text` into the pieces that merges may not cross.

    A character is a letter (ASCII `a-z`, `A-Z`), a digit (`0-9`), a space
    (space, tab or carriage return), a newline (`\\n`) or punctuation, which is
    every other character, including each one outside ASCII. An apostrophe
    beside a letter counts as a letter, so `o'er`, `I'll` and `'tis` are each
    one word.

    A piece is a maximal run of one kind, except for spaces:

    - Spaces directly before a newline run join it (`"  \\n"`), so a line's
      trailing spaces never reach the next line's first word.
    - Otherwise the last space of a run joins the run after it (` the`,
      ` 1599`, ` --`), and any earlier spaces are a piece of their own.
    - Spaces at the end of the text are a piece of their own.

    Pieces are never empty and join back into `text`. The Rust tokenizer must
    split identically, so it applies these rules to bytes, treating every byte
    of 128 or more as punctuation. Neither side may use a Unicode-aware test
    such as `str.isalpha`, which would disagree on non-ASCII text.
    """
    pieces: list[str] = []
    spaces: _Run | None = None  # a run of spaces waiting for what follows it
    for run in _runs(_character_kinds(text)):
        if run.kind is CharacterKind.SPACE:
            spaces = run
            continue
        start = run.start
        if spaces is not None:
            if run.kind is CharacterKind.NEWLINE:
                start = spaces.start
            else:
                start = spaces.end - 1
                if spaces.length > 1:
                    pieces.append(text[spaces.start : start])
            spaces = None
        pieces.append(text[start : run.end])
    if spaces is not None:
        pieces.append(text[spaces.start : spaces.end])
    return pieces


def piece_tokens(piece: str) -> list[int]:
    """Return a piece as tokens before any merge: its UTF-8 bytes."""
    return list(piece.encode("utf-8"))


def _pairs_in(tokens: list[int]) -> Counter[Merge]:
    """Count the adjacent pairs of `tokens`, one per occurrence.

    Overlapping pairs both count: `[7, 7, 7]` has `(7, 7)` twice, although
    `merge_pair` can merge only one of them.
    """
    return Counter(itertools.pairwise(tokens))


def merge_pair(tokens: list[int], pair: Merge, new_id: int) -> list[int]:
    """Replace each occurrence of `pair` in `tokens` with `new_id`.

    The scan runs left to right and occurrences never overlap, so `[7, 7, 7]`
    becomes `[new_id, 7]`. Training and `encode` share this function so that
    both agree on what a merge does.
    """
    merged: list[int] = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pair:
            merged.append(new_id)
            i += 2
        else:
            merged.append(tokens[i])
            i += 1
    return merged


def _add_pairs(pairs: Counter[Merge], counts: Counter[Merge], weight: int) -> None:
    """Add `weight` times `counts` to `pairs`; a negative weight subtracts.

    A pair whose total reaches zero is deleted, so choosing the most frequent
    pair only looks at pairs that still occur.
    """
    for pair, n in counts.items():
        pairs[pair] += n * weight
        if pairs[pair] == 0:
            del pairs[pair]


def train_merges(text: str, count: int) -> list[Merge]:
    """Return the first `count` merges learned from `text`, in order.

    Each round merges the most frequent adjacent pair into token `256 + i`.
    Pairs are counted inside the pieces of `pretokenize(text)`, never across
    them. Ties go to the smaller pair (compared as a tuple), so the result is
    deterministic. Training stops early, returning fewer merges, when no pair
    occurs twice.

    A distinct piece is held once with its number of occurrences, and `pairs`
    holds the count of every pair over the whole text. A merge rewrites only
    the pieces that contain the pair, moving their old pair counts out of
    `pairs` and their new ones in, so no round recounts the text.
    """
    state = [
        (piece_tokens(piece), occurrences)
        for piece, occurrences in Counter(pretokenize(text)).items()
    ]
    pairs: Counter[Merge] = Counter()
    # The pieces that have ever contained each pair, so a round visits only
    # those and not every piece. It is never pruned: it may still name a piece
    # that has since merged the pair away, which the loop below skips.
    holders: defaultdict[Merge, set[int]] = defaultdict(set)
    for i, (tokens, occurrences) in enumerate(state):
        counts = _pairs_in(tokens)
        _add_pairs(pairs, counts, occurrences)
        for pair in counts:
            holders[pair].add(i)

    merges: list[Merge] = []
    for _ in range(count):
        best = min(pairs, key=lambda pair: (-pairs[pair], pair), default=None)
        if best is None or pairs[best] < 2:
            break
        new_id = BYTE_TOKENS + len(merges)
        merges.append(best)

        for i in holders.pop(best, ()):
            tokens, occurrences = state[i]
            old = _pairs_in(tokens)
            if best not in old:
                continue
            merged = merge_pair(tokens, best, new_id)
            new = _pairs_in(merged)
            _add_pairs(pairs, old, -occurrences)
            _add_pairs(pairs, new, occurrences)
            state[i] = (merged, occurrences)
            for pair in new:
                holders[pair].add(i)
    return merges


@dataclass(frozen=True)
class BytePairTokenizer(Tokenizer):
    """The merges learned from a text: bytes, then one token per merge.

    `merges` must be valid (see `check_merges`); `load_merges` checks them.
    """

    merges: list[Merge]

    def __len__(self) -> int:
        """Return the number of tokens: the bytes plus one per merge."""
        return BYTE_TOKENS + len(self.merges)

    @cached_property
    def _ranks(self) -> dict[Merge, int]:
        """Map each merged pair to the position at which it was learned.

        A pair listed twice keeps its first position: the first merge has
        already removed every occurrence, so the second can never apply.
        """
        ranks: dict[Merge, int] = {}
        for rank, pair in enumerate(self.merges):
            ranks.setdefault(pair, rank)
        return ranks

    @cached_property
    def _byte_table(self) -> list[bytes]:
        """The bytes each token id stands for, indexed by id."""
        table = [bytes([i]) for i in range(BYTE_TOKENS)]
        for left, right in self.merges:
            table.append(table[left] + table[right])
        return table

    def _encode_piece(self, piece: str) -> list[int]:
        """Return the tokens of one piece, merging the earliest-learned pair first.

        This is the same as applying every merge in the order it was learned:
        merge `j` joins only tokens below `256 + j`, so a later merge never
        creates a pair that an earlier one needs.
        """
        ranks = self._ranks
        tokens = piece_tokens(piece)
        while True:
            best = min(
                (pair for pair in _pairs_in(tokens) if pair in ranks),
                key=lambda pair: ranks[pair],
                default=None,
            )
            if best is None:
                return tokens
            tokens = merge_pair(tokens, best, BYTE_TOKENS + ranks[best])

    def encode(self, text: str) -> list[int]:
        """Return the token ids for `text`.

        Each piece of `pretokenize(text)` is encoded alone, so no merge crosses
        a piece. Pieces repeat constantly, so each distinct piece is encoded
        once and its tokens are reused.
        """
        encoded: dict[str, list[int]] = {}
        ids: list[int] = []
        for piece in pretokenize(text):
            if piece not in encoded:
                encoded[piece] = self._encode_piece(piece)
            ids.extend(encoded[piece])
        return ids

    def token_bytes(self, token: int) -> bytes:
        """Return the bytes `token` stands for, raising `ValueError` if none."""
        if not 0 <= token < len(self._byte_table):
            raise ValueError(
                f"id {token} is outside the vocabulary of {len(self)} tokens"
            )
        return self._byte_table[token]


def save_merges(merges: list[Merge], path: Path | str) -> None:
    """Check `merges`, then write them to `path` as `{"merges": [[l, r], ...]}`."""
    check_merges(merges)
    pairs = [list(merge) for merge in merges]
    Path(path).write_text(json.dumps({"merges": pairs}) + "\n", encoding="utf-8")


def load_merges(path: Path | str) -> list[Merge]:
    """Read the merges that `save_merges` wrote.

    Raises `TypeError` if the file does not have that shape, and `ValueError`
    if a merge uses a token that is not defined before it.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("merges"), list):
        raise TypeError(f"{path}: expected an object with a list of merges")
    merges: list[Merge] = []
    for pair in data["merges"]:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(isinstance(i, int) and not isinstance(i, bool) for i in pair)
        ):
            raise TypeError(f"{path}: each merge must be a list of two integers")
        merges.append((pair[0], pair[1]))
    check_merges(merges)
    return merges


def check_merges(merges: list[Merge]) -> None:
    """Raise `ValueError` if a merge uses a token that is defined only after it."""
    for index, (left, right) in enumerate(merges):
        known = BYTE_TOKENS + index
        if not (0 <= left < known and 0 <= right < known):
            raise ValueError(
                f"merge {index} joins {left} and {right}, but only tokens below "
                f"{known} exist at that point"
            )

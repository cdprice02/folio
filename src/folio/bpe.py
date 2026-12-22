"""Byte-pair encoding: learn merges from text, then encode and decode with them.

Tokens 0 to 255 are the bytes of UTF-8 text, so any text encodes and nothing is
ever unknown. Merge `i` joins two earlier tokens into token `256 + i`, so a
vocabulary of `n` merges has `256 + n` tokens. The merges file is the contract
with the Rust tokenizer in `puck`, as `vocab.json` is for the character tokenizer.
"""

import json
from pathlib import Path

BYTE_TOKENS = 256

Merge = tuple[int, int]


def pretokenize(text: str) -> list[str]:
    """Split `text` into the pieces merges may not cross.

    TODO(owner): choose the splitting rule and state it exactly here, since the
    Rust tokenizer must split identically. Words with their leading space
    (` the`), runs of punctuation and runs of newlines are the usual pieces.
    Use ASCII tests only (not `str.isalnum`), so that Rust agrees on every
    character. The pieces must join back into `text`.
    """
    raise NotImplementedError


def train_merges(text: str, count: int) -> list[Merge]:
    """Return the first `count` merges learned from `text`, in order.

    TODO(owner): count the pairs of adjacent tokens inside each piece of
    `pretokenize(text)`, merge the most frequent pair into token `256 + i`,
    repeat. Break ties by the smaller pair (compared as a tuple) so the result
    is deterministic. Count each distinct piece once and weight it by how often
    it occurs, and update the pair counts after a merge instead of recounting;
    4M characters is too slow to recount `count` times. Stop early, returning
    fewer merges, when no pair occurs twice.
    """
    raise NotImplementedError


def encode(text: str, merges: list[Merge]) -> list[int]:
    """Return the token IDs for `text`.

    TODO(owner): split with `pretokenize`, turn each piece into its UTF-8
    bytes, then repeatedly apply the merge that was learned earliest among the
    pairs present, until none applies.
    """
    raise NotImplementedError


def decode(ids: list[int], merges: list[Merge]) -> str:
    """Return the text for `ids`.

    Raises `ValueError` for an ID outside the vocabulary.

    TODO(owner): expand each ID into its bytes and decode them as UTF-8. Decide
    what a sequence that ends inside a multi-byte character does (the sampler
    will meet this when it streams tokens): raising is the strict choice.
    """
    raise NotImplementedError


def save_merges(merges: list[Merge], path: Path | str) -> None:
    """Write `merges` to `path` as `{"merges": [[left, right], ...]}`."""
    check_merges(merges)
    pairs = [list(merge) for merge in merges]
    Path(path).write_text(json.dumps({"merges": pairs}) + "\n", encoding="utf-8")


def load_merges(path: Path | str) -> list[Merge]:
    """Read merges written by `save_merges`.

    Raises `TypeError` if the file does not hold that shape, and `ValueError`
    if a merge uses a token that does not exist yet.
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
    """Raise `ValueError` if a merge refers to a token that is not defined before it."""
    for index, (left, right) in enumerate(merges):
        known = BYTE_TOKENS + index
        if not (0 <= left < known and 0 <= right < known):
            raise ValueError(
                f"merge {index} joins {left} and {right}, but only tokens below "
                f"{known} exist at that point"
            )

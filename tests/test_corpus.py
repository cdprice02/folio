"""Checks on the full data, skipped where Git LFS has not fetched it."""

from pathlib import Path

import pytest

from folio import data
from folio.tokenizer import CharacterTokenizer, Vocabulary, build_vocabulary

CORPUS = Path(__file__).parents[1] / "data" / "shakespeare"
SOURCE = CORPUS / "pg100.txt"
SPLITS = [CORPUS / "train.txt", CORPUS / "val.txt"]
VOCABULARY = CORPUS / "vocab.json"


def _fetched(path: Path) -> bool:
    # Without `git lfs pull`, a tracked file holds only a short pointer.
    if not path.exists():
        return False
    with path.open("rb") as file:
        return not file.read(40).startswith(b"version https://git-lfs")


pytestmark = pytest.mark.skipif(
    not all(map(_fetched, [SOURCE, *SPLITS, VOCABULARY])),
    reason="full data not fetched: run `git lfs pull`",
)


def test_splits_match_the_cleaner() -> None:
    train, val = data.clean(SOURCE.read_text(encoding="utf-8-sig"))
    # Compared as booleans: a diff of megabytes of text is unreadable.
    matches = [
        path.read_text(encoding="utf-8") == text
        for path, text in zip(SPLITS, (train, val), strict=True)
    ]
    assert matches == [True, True], "run `python -m folio.data` and commit"


def test_saved_vocabulary_matches_the_splits() -> None:
    assert Vocabulary.load(VOCABULARY) == build_vocabulary([*SPLITS])


@pytest.mark.parametrize("path", SPLITS, ids=lambda path: path.name)
def test_split_round_trips(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    tokenizer = CharacterTokenizer(Vocabulary.load(VOCABULARY))
    matches = tokenizer.decode(tokenizer.encode(text)) == text
    assert matches


ELIZABETHAN = CORPUS.parent / "elizabethan"
ELIZABETHAN_SPLITS = [ELIZABETHAN / "train.txt", ELIZABETHAN / "val.txt"]
ELIZABETHAN_SOURCES = [source.path for source in data.ELIZABETHAN]


@pytest.mark.skipif(
    not all(map(_fetched, [*ELIZABETHAN_SOURCES, *ELIZABETHAN_SPLITS, *SPLITS])),
    reason="full data not fetched: run `git lfs pull`",
)
def test_elizabethan_splits_match_the_cleaner() -> None:
    editions = [
        (source, source.path.read_text(encoding="utf-8-sig").replace("\r\n", "\n"))
        for source in data.ELIZABETHAN
    ]
    shakespeare = SPLITS[0].read_text(encoding="utf-8")
    cleaned = data.clean_elizabethan(editions, shakespeare)
    matches = [
        path.read_text(encoding="utf-8") == text
        for path, text in zip(ELIZABETHAN_SPLITS, cleaned, strict=True)
    ]
    assert matches == [True, True], "run `python -m folio.data` and commit"


@pytest.mark.skipif(
    not all(map(_fetched, [*ELIZABETHAN_SPLITS, VOCABULARY])),
    reason="full data not fetched: run `git lfs pull`",
)
def test_elizabethan_splits_use_only_shakespeares_characters() -> None:
    vocabulary = Vocabulary.load(VOCABULARY)
    for path in ELIZABETHAN_SPLITS:
        extra = set(path.read_text(encoding="utf-8")) - set(vocabulary.tokens)
        assert not extra, f"{path.name}: {extra!r}"

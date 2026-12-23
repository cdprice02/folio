"""Tests for `folio.tokenizer`. Use small inline text: CI has no LFS files."""

import json
from pathlib import Path

import pytest

from folio import tokenizer
from folio.tokenizer import CharacterTokenizer, Vocabulary

TEXT = "ROMEO:\nO, she doth teach\N{EM DASH}the torches!"


@pytest.fixture
def vocabulary(tmp_path: Path) -> Vocabulary:
    path = tmp_path / "corpus.txt"
    path.write_text(TEXT, encoding="utf-8")
    return tokenizer.build_vocabulary([path])


@pytest.fixture
def characters(vocabulary: Vocabulary) -> CharacterTokenizer:
    return CharacterTokenizer(vocabulary)


def test_ids_are_positions_in_the_sorted_characters(
    vocabulary: Vocabulary, characters: CharacterTokenizer
) -> None:
    assert vocabulary.tokens == sorted(set(TEXT))
    assert characters.encode("".join(vocabulary.tokens)) == list(
        range(len(vocabulary.tokens))
    )
    assert len(characters) == len(vocabulary)


def test_vocabulary_covers_every_file(tmp_path: Path) -> None:
    first, second = tmp_path / "first.txt", tmp_path / "second.txt"
    first.write_text("ba", encoding="utf-8")
    second.write_text("cb", encoding="utf-8")
    assert tokenizer.build_vocabulary([str(first), str(second)]).tokens == [
        "a",
        "b",
        "c",
    ]


def test_no_paths_is_rejected() -> None:
    with pytest.raises(ValueError, match="`paths` is empty"):
        tokenizer.build_vocabulary([])


@pytest.mark.parametrize("text", ["", "the", TEXT])
def test_decode_reverses_encode(text: str, characters: CharacterTokenizer) -> None:
    assert characters.decode(characters.encode(text)) == text


def test_unknown_character_is_rejected(characters: CharacterTokenizer) -> None:
    with pytest.raises(ValueError, match=r"'Z' \(U\+005A\)"):
        characters.encode("teaZ")


@pytest.mark.parametrize("unknown", [-1, 1000])
def test_unknown_id_is_rejected(unknown: int, characters: CharacterTokenizer) -> None:
    with pytest.raises(ValueError, match=f"ID {unknown} is not"):
        characters.decode([0, unknown])


def test_saved_file_is_a_json_list_of_tokens(
    tmp_path: Path, vocabulary: Vocabulary
) -> None:
    path = tmp_path / "vocab.json"
    vocabulary.save(path)
    assert json.loads(path.read_text(encoding="utf-8")) == vocabulary.tokens


def test_loaded_vocabulary_matches_the_saved_one(
    tmp_path: Path, vocabulary: Vocabulary
) -> None:
    path = tmp_path / "vocab.json"
    vocabulary.save(path)
    assert Vocabulary.load(path) == vocabulary


@pytest.mark.parametrize("content", ['{"a": 0}', '"abc"', '["a", 1]'])
def test_load_rejects_other_json(tmp_path: Path, content: str) -> None:
    path = tmp_path / "vocab.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(TypeError, match="expected a JSON list of strings"):
        Vocabulary.load(path)


def test_load_rejects_a_repeated_token(tmp_path: Path) -> None:
    path = tmp_path / "vocab.json"
    path.write_text('["a", "b", "a"]', encoding="utf-8")
    with pytest.raises(ValueError, match="repeats a token"):
        Vocabulary.load(path)


def test_save_and_load_accept_string_paths(
    tmp_path: Path, vocabulary: Vocabulary
) -> None:
    path = str(tmp_path / "vocab.json")
    vocabulary.save(path)
    assert Vocabulary.load(path) == vocabulary


def test_a_stream_of_characters_yields_each_one() -> None:
    characters = CharacterTokenizer(Vocabulary(["a", "b"]))
    assert list(characters.decode_stream(iter([0, 1, 0]))) == ["a", "b", "a"]


def test_a_stream_rejects_an_unknown_id() -> None:
    characters = CharacterTokenizer(Vocabulary(["a", "b"]))
    with pytest.raises(ValueError, match="ID 5 is not"):
        list(characters.decode_stream([0, 5]))

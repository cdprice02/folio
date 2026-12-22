"""Tests for `folio.bpe`. Use small inline text: CI has no LFS files."""

from pathlib import Path

import pytest

from folio import bpe

TEXT = "ROMEO:\nO, she doth teach the torches!\n\nJULIET:\nAy me, caf\N{LATIN SMALL LETTER E WITH ACUTE}."
OWNER = "implement folio.bpe"


def test_merges_round_trip_through_a_file(tmp_path: Path) -> None:
    merges = [(97, 98), (256, 99), (256, 256)]
    bpe.save_merges(merges, tmp_path / "merges.json")
    assert bpe.load_merges(tmp_path / "merges.json") == merges


@pytest.mark.parametrize(
    "contents",
    ["[]", '{"merges": 3}', '{"merges": [[1]]}', '{"merges": [[1, true]]}', '{"merges": [["a", "b"]]}'],
)  # fmt: skip
def test_loading_rejects_a_file_of_the_wrong_shape(
    tmp_path: Path, contents: str
) -> None:
    path = tmp_path / "merges.json"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(TypeError):
        bpe.load_merges(path)


def test_a_merge_may_only_use_tokens_defined_before_it(tmp_path: Path) -> None:
    path = tmp_path / "merges.json"
    path.write_text('{"merges": [[0, 256]]}', encoding="utf-8")
    with pytest.raises(ValueError, match="merge 0"):
        bpe.load_merges(path)
    with pytest.raises(ValueError, match="merge 1"):
        bpe.save_merges([(0, 1), (0, 258)], path)


@pytest.mark.skip(reason=OWNER)
def test_the_pieces_join_back_into_the_text() -> None:
    assert "".join(bpe.pretokenize(TEXT)) == TEXT
    assert bpe.pretokenize("") == []


@pytest.mark.skip(reason=OWNER)
def test_a_piece_never_mixes_letters_with_newlines() -> None:
    for piece in bpe.pretokenize(TEXT):
        assert not (any(c.isalpha() for c in piece) and "\n" in piece)


@pytest.mark.skip(reason=OWNER)
def test_the_first_merge_is_the_most_frequent_pair() -> None:
    assert bpe.train_merges("abababab", 1) == [(97, 98)]


@pytest.mark.skip(reason=OWNER)
def test_a_tie_goes_to_the_smaller_pair() -> None:
    assert bpe.train_merges("abcabc", 1) == [(97, 98)]


@pytest.mark.skip(reason=OWNER)
def test_a_later_merge_can_use_an_earlier_merged_token() -> None:
    assert bpe.train_merges("abababab", 2) == [(97, 98), (256, 256)]


@pytest.mark.skip(reason=OWNER)
def test_training_stops_when_no_pair_repeats() -> None:
    assert bpe.train_merges("abcd", 5) == []
    assert bpe.train_merges("abababab", 0) == []


@pytest.mark.skip(reason=OWNER)
def test_training_is_deterministic() -> None:
    assert bpe.train_merges(TEXT * 3, 20) == bpe.train_merges(TEXT * 3, 20)


@pytest.mark.skip(reason=OWNER)
def test_without_merges_text_is_its_utf8_bytes() -> None:
    assert bpe.encode("h\N{LATIN SMALL LETTER E WITH ACUTE}", []) == [104, 195, 169]


@pytest.mark.skip(reason=OWNER)
def test_merges_apply_in_the_order_they_were_learned() -> None:
    assert bpe.encode("abc", [(97, 98), (256, 99)]) == [257]
    assert bpe.encode("abc", [(98, 99), (97, 98)]) == [97, 256]


@pytest.mark.skip(reason=OWNER)
def test_a_merge_does_not_cross_a_piece() -> None:
    assert 256 not in bpe.encode("ab ba", [(98, 32)])


@pytest.mark.skip(reason=OWNER)
@pytest.mark.parametrize(
    "text", ["", TEXT, "\N{SNOWMAN} \N{GRINNING FACE}", "\x00\t\r\n  x"]
)
def test_any_text_round_trips(text: str) -> None:
    merges = bpe.train_merges(TEXT * 5, 30)
    assert bpe.decode(bpe.encode(text, merges), merges) == text


@pytest.mark.skip(reason=OWNER)
def test_more_merges_mean_fewer_tokens() -> None:
    text = TEXT * 20
    sizes = [len(bpe.encode(text, bpe.train_merges(text, n))) for n in (0, 10, 40)]
    assert sizes[0] == len(text.encode()) > sizes[1] > sizes[2]


@pytest.mark.skip(reason=OWNER)
def test_decoding_rejects_an_id_outside_the_vocabulary() -> None:
    with pytest.raises(ValueError, match="300"):
        bpe.decode([300], [(97, 98)])
    with pytest.raises(ValueError, match="-1"):
        bpe.decode([-1], [])

"""Tests for `folio.bpe`, on small inline text because CI has no LFS files."""

import itertools
import random
from pathlib import Path

import pytest

from folio import bpe
from folio.bpe import BytePairTokenizer

BYTES_ONLY = BytePairTokenizer([])
E_ACUTE = "\N{LATIN SMALL LETTER E WITH ACUTE}"
TEXT = "ROMEO:\nO, she doth teach the torches!\n\nJULIET:\nAy me, caf\N{LATIN SMALL LETTER E WITH ACUTE}."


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


def test_the_pieces_join_back_into_the_text() -> None:
    assert "".join(bpe.pretokenize(TEXT)) == TEXT
    assert bpe.pretokenize("") == []


def test_a_piece_never_mixes_letters_with_newlines() -> None:
    for piece in bpe.pretokenize(TEXT):
        assert not (any(c.isalpha() for c in piece) and "\n" in piece)


@pytest.mark.parametrize(
    ("text", "pieces"),
    [
        ("the cat", ["the", " cat"]),
        ("a  b", ["a", " ", " b"]),
        ("a  \nb", ["a", "  \n", "b"]),
        ("end \nthe cat", ["end", " \n", "the", " cat"]),
        ("\n\nx", ["\n\n", "x"]),
        ("o'er 'tis", ["o'er", " 'tis"]),
        ("sir'' now", ["sir'", "'", " now"]),
        ("in 1599, sir", ["in", " 1599", ",", " sir"]),
        ("x ", ["x", " "]),
        (" ", [" "]),
        ("tab\there", ["tab", "\there"]),
        ("a\N{EM DASH}b", ["a", "\N{EM DASH}", "b"]),
    ],
)  # fmt: skip
def test_pretokenize_follows_its_rule(text: str, pieces: list[str]) -> None:
    assert bpe.pretokenize(text) == pieces


def test_no_piece_is_empty_and_all_join_back_for_every_short_string() -> None:
    alphabet = "ab '\n\t.1\N{LATIN SMALL LETTER E WITH ACUTE}-"
    for size in range(6):
        for combo in itertools.product(alphabet, repeat=size):
            text = "".join(combo)
            pieces = bpe.pretokenize(text)
            assert "".join(pieces) == text
            assert all(pieces)


def test_the_first_merge_is_the_most_frequent_pair() -> None:
    assert bpe.train_merges("abababab", 1) == [(97, 98)]


def test_a_tie_goes_to_the_smaller_pair() -> None:
    assert bpe.train_merges("abcabc", 1) == [(97, 98)]


def test_a_later_merge_can_use_an_earlier_merged_token() -> None:
    assert bpe.train_merges("abababab", 2) == [(97, 98), (256, 256)]


def test_training_stops_when_no_pair_repeats() -> None:
    assert bpe.train_merges("abcd", 5) == []
    assert bpe.train_merges("abababab", 0) == []


def test_training_is_deterministic() -> None:
    assert bpe.train_merges(TEXT * 3, 20) == bpe.train_merges(TEXT * 3, 20)


def test_merging_never_overlaps() -> None:
    assert bpe.merge_pair([7, 7, 7], (7, 7), 9) == [9, 7]
    assert bpe.merge_pair([1, 2, 1, 2], (1, 2), 9) == [9, 9]
    assert bpe.merge_pair([], (1, 2), 9) == []
    assert bpe.merge_pair([3, 4], (1, 2), 9) == [3, 4]


def test_a_repeated_piece_counts_once_per_occurrence() -> None:
    # "ab" occurs 3 times and "cd" twice, each as a distinct piece held once.
    assert bpe.train_merges("ab ab ab cd cd", 1) == [(97, 98)]


def _slow_merges(text: str, count: int) -> list[bpe.Merge]:
    """Train by recounting every pair of every piece in each round.

    Too slow for real text and too simple to get wrong, so it checks the
    incremental `train_merges`.
    """
    pieces = [list(piece.encode("utf-8")) for piece in bpe.pretokenize(text)]
    merges: list[bpe.Merge] = []
    for _ in range(count):
        counts: dict[bpe.Merge, int] = {}
        for tokens in pieces:
            for pair in itertools.pairwise(tokens):
                counts[pair] = counts.get(pair, 0) + 1
        if not counts:
            break
        best = min(counts, key=lambda pair: (-counts[pair], pair))
        if counts[best] < 2:
            break
        new_id = bpe.BYTE_TOKENS + len(merges)
        merges.append(best)
        for index, tokens in enumerate(pieces):
            merged: list[int] = []
            position = 0
            while position < len(tokens):
                if tuple(tokens[position : position + 2]) == best:
                    merged.append(new_id)
                    position += 2
                else:
                    merged.append(tokens[position])
                    position += 1
            pieces[index] = merged
    return merges


@pytest.mark.parametrize("seed", range(20))
def test_training_matches_a_recount_from_scratch(seed: int) -> None:
    # A tiny alphabet makes ties, overlaps (aaa) and long merge chains common.
    rng = random.Random(seed)
    text = "".join(rng.choice("aab ba\n'") for _ in range(400))
    for count in (1, 5, 40):
        assert bpe.train_merges(text, count) == _slow_merges(text, count)


def test_training_matches_a_recount_on_real_looking_text() -> None:
    assert bpe.train_merges(TEXT * 4, 30) == _slow_merges(TEXT * 4, 30)


def test_without_merges_text_is_its_utf8_bytes() -> None:
    assert BytePairTokenizer([]).encode("h\N{LATIN SMALL LETTER E WITH ACUTE}") == [
        104,
        195,
        169,
    ]


def test_merges_apply_in_the_order_they_were_learned() -> None:
    assert BytePairTokenizer([(97, 98), (256, 99)]).encode("abc") == [257]
    assert BytePairTokenizer([(98, 99), (97, 98)]).encode("abc") == [97, 256]


def test_a_merge_does_not_cross_a_piece() -> None:
    assert 256 not in BytePairTokenizer([(98, 32)]).encode("ab ba")


def _slow_encode(text: str, merges: list[bpe.Merge]) -> list[int]:
    """Encode by applying every merge, in learned order, to every piece.

    Too slow for real text and too simple to get wrong, so it checks `encode`.
    """
    pieces = [bpe.piece_tokens(piece) for piece in bpe.pretokenize(text)]
    for index, pair in enumerate(merges):
        pieces = [bpe.merge_pair(t, pair, bpe.BYTE_TOKENS + index) for t in pieces]
    return [token for tokens in pieces for token in tokens]


@pytest.mark.parametrize("seed", range(20))
def test_encoding_matches_applying_every_merge_in_order(seed: int) -> None:
    rng = random.Random(seed)
    alphabet = "aab ba\n'\N{LATIN SMALL LETTER E WITH ACUTE}"
    train = "".join(rng.choice(alphabet) for _ in range(300))
    other = "".join(rng.choice(alphabet) for _ in range(300))
    merges = bpe.train_merges(train, 25)
    for text in (train, other):
        assert BytePairTokenizer(merges).encode(text) == _slow_encode(text, merges)


def test_a_repeated_merge_is_ignored() -> None:
    assert BytePairTokenizer([(97, 98), (97, 98)]).encode("abab") == [256, 256]


@pytest.mark.parametrize(
    "text", ["", TEXT, "\N{SNOWMAN} \N{GRINNING FACE}", "\x00\t\r\n  x"]
)
def test_any_text_round_trips(text: str) -> None:
    merges = bpe.train_merges(TEXT * 5, 30)
    tokenizer = BytePairTokenizer(merges)
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_more_merges_mean_fewer_tokens() -> None:
    text = TEXT * 20
    sizes = [
        len(BytePairTokenizer(bpe.train_merges(text, n)).encode(text))
        for n in (0, 10, 40)
    ]
    assert sizes[0] == len(text.encode()) > sizes[1] > sizes[2]


def test_decoding_rejects_an_id_outside_the_vocabulary() -> None:
    with pytest.raises(ValueError, match="300"):
        BytePairTokenizer([(97, 98)]).decode([300])
    with pytest.raises(ValueError, match="-1"):
        BYTES_ONLY.decode([-1])


def test_decoding_rejects_ids_that_end_inside_a_character() -> None:
    assert BYTES_ONLY.decode([195, 169]) == "\N{LATIN SMALL LETTER E WITH ACUTE}"
    with pytest.raises(ValueError, match="utf-8"):
        BYTES_ONLY.decode([195])


def test_a_stream_holds_a_character_until_its_last_byte() -> None:
    # 195 alone is half of an e-acute, so nothing is yielded for it.
    assert list(BYTES_ONLY.decode_stream([97, 195, 169, 98])) == ["a", E_ACUTE, "b"]


def test_a_stream_replaces_bytes_that_cannot_be_text() -> None:
    # 169 is a continuation byte with nothing to continue.
    text = "".join(BYTES_ONLY.decode_stream([169, 169, 97]))
    assert text == "\N{REPLACEMENT CHARACTER}" * 2 + "a"


def test_a_stream_ending_inside_a_character_ends_with_a_replacement() -> None:
    assert "".join(BYTES_ONLY.decode_stream([97, 195])) == "a\N{REPLACEMENT CHARACTER}"


def test_a_token_that_ends_inside_a_character_streams_whole() -> None:
    # Token 256 is "a" plus the first byte of e-acute; 169 finishes the character.
    stream = BytePairTokenizer([(97, 195)]).decode_stream([256, 169])
    assert list(stream) == ["a", E_ACUTE]


def test_a_stream_agrees_with_decode_on_valid_text() -> None:
    merges = bpe.train_merges(TEXT, 20)
    tokenizer = BytePairTokenizer(merges)
    ids = tokenizer.encode(TEXT)
    assert "".join(tokenizer.decode_stream(ids)) == tokenizer.decode(ids) == TEXT


def test_a_stream_rejects_an_id_outside_the_vocabulary() -> None:
    with pytest.raises(ValueError, match="300"):
        list(BYTES_ONLY.decode_stream([97, 300]))

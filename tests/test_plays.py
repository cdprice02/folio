"""Tests for `folio.plays` and `folio.data.clean_elizabethan`, on tiny editions."""

from collections import Counter
from pathlib import Path

import pytest

from folio import data, plays


def _edition(body: str) -> str:
    return f"front matter\n*** START OF THE EBOOK ***\n\n{body}\n*** END OF THE EBOOK ***\nlicence"


def _speeches(body: str) -> list[str]:
    return plays.speeches(_edition(body))


def _three(speaker_line: str, text: str) -> str:
    """The same speech three times, as a speaker must recur to be kept."""
    return "\n\n".join(f"{speaker_line} {text}" for _ in range(3))


def test_plain_layout_gives_the_speaker_and_the_lines() -> None:
    body = "\n\n".join(["FAUSTUS. Now is he born,\n     of parents base."] * 3)

    assert _speeches(body)[0] == "FAUSTUS:\nNow is he born,\nof parents base."


def test_italic_layout_with_the_period_inside_or_outside() -> None:
    body = _three("_Arn._", "Pray take it.") + "\n\n" + _three("_Zen_.", "Dye.")

    assert {s.split(":")[0] for s in _speeches(body)} == {"ARN", "ZEN"}


def test_a_name_on_its_own_paragraph_opens_the_speech_that_follows() -> None:
    body = "\n\n".join(
        ["Michael Perez:\n\n      Preserve him,\n      he'll conclude."] * 3
    )

    assert _speeches(body)[0] == "MICHAEL PEREZ:\nPreserve him,\nhe'll conclude."


def test_stage_directions_are_not_speakers() -> None:
    body = "_Re-enter_ KING EDWARD, _mourning._\n\n" + _three("_Lan._", "Go.")

    assert {s.split(":")[0] for s in _speeches(body)} == {"LAN"}


def test_footnote_marks_and_bracketed_directions_are_removed() -> None:
    body = "\n\n".join(["BARABAS. Why[12] did you [Aside] yield? [Exit."] * 3)

    assert _speeches(body)[0] == "BARABAS:\nWhy did you yield?"


def test_a_cast_list_is_not_a_speech() -> None:
    cast = "LUCIFER.\nBELZEBUB.\nMEPHISTOPHILIS."

    assert (
        _speeches(_three("FAUSTUS.", "Go.") + "\n\n" + cast * 3)
        == ["FAUSTUS:\nGo."] * 3
    )


def test_a_speaker_seen_fewer_than_three_times_is_dropped() -> None:
    assert (
        _speeches("NOTES TO VOL. Some editorial words.\n\n" + _three("BOB.", "Hi"))
        == ["BOB:\nHi"] * 3
    )


def test_an_abbreviation_is_expanded_from_the_names_entering() -> None:
    body = "_Enter Theodoret, Memberge, Theodoret._\n\n" + _three("_Theo._", "Hail.")

    assert _speeches(body)[0].startswith("THEODORET:")


def test_an_abbreviation_with_no_known_name_is_kept() -> None:
    assert _speeches(_three("_Ven._", "Hail."))[0].startswith("VEN:")


def test_a_latin_ending_is_not_taken_for_a_name() -> None:
    body = "_Enter Edward, Edwardum, Edwardum._\n\n" + _three("_Edw._", "Hail.")

    assert _speeches(body)[0].startswith("EDWARD:")


ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz:.,' \n"
KNOWN = Counter({"live": 5, "love": 9, "joy": 3, "unto": 4, "the": 100})


@pytest.mark.parametrize(
    ("early", "modern"),
    [("liue", "live"), ("Loue", "Love"), ("ioy", "joy"), ("Vnto", "Unto")],
)
def test_respell_follows_the_known_spelling(early: str, modern: str) -> None:
    assert plays.respell(early, KNOWN) == modern


def test_respell_leaves_known_and_unknown_words_alone() -> None:
    assert plays.respell("live Hieronimo vow", KNOWN) == "live Hieronimo vow"


def _kept(body: str, holdout: bool = False) -> tuple[data.Source, str]:
    source = data.Source("url", Path("x"), "sha", holdout=holdout)
    return source, _edition(body)


def test_a_speech_in_two_editions_is_kept_once() -> None:
    body = _three(
        "FAUSTUS.", "Now is he born of parents base in Germany and more words."
    )
    train, _ = data.clean_elizabethan([_kept(body), _kept(body)], ALPHABET)

    assert train.count("FAUSTUS:") == 3


def test_short_speeches_repeat_across_editions() -> None:
    body = _three("FAUSTUS.", "Ay.")
    train, _ = data.clean_elizabethan([_kept(body), _kept(body)], ALPHABET)

    assert train.count("FAUSTUS:") == 6


def test_a_holdout_edition_goes_only_to_the_second_part() -> None:
    train, held = data.clean_elizabethan(
        [_kept(_three("BOB.", "Hi")), _kept(_three("ANN.", "Yo"), holdout=True)],
        ALPHABET,
    )

    assert ("BOB" in train, "ANN" in train, "ANN" in held) == (True, False, True)


def test_characters_outside_shakespeares_alphabet_are_removed() -> None:
    train, _ = data.clean_elizabethan([_kept(_three("BOB.", "a=b"))], ALPHABET)

    assert "=" not in train


def test_italic_speeches_printed_without_a_blank_line_between_are_separate() -> None:
    body = "\n\n".join(
        ["_Lan._ On that condition.\n_War._ And so will I.\n_Lan._ Go."] * 3
    )

    assert [s.split(":")[0] for s in _speeches(body)] == ["LAN", "WAR", "LAN"] * 3

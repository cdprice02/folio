import hashlib
from pathlib import Path

import pytest

from folio import data

PLAY = """THE TEST PLAY

Contents

SCENE I. A field.

Dramatis Personæ

ALPHA, a lord
BETA

ACT I

SCENE I. A field.

 Enter Alpha.

ALPHA.
First line, [_Aside._] with an aside.
Second line. [_Exeunt one
and all._]

 A trumpet sounds.

Still the same speech.

Flourish. Enter Beta.

BETA
Who’s there? O cæsar\N{EM DASH}stay!

        A song is indented,
        and it is sung.

Scene II. A hall.

A room in the palace.

ALPHA.
Shall we march?
"""


def test_speeches_keep_only_what_is_said() -> None:
    assert data.speeches(PLAY) == [
        "ALPHA:\nFirst line, with an aside.\nSecond line.\nStill the same speech.",
        "BETA:\nWho's there? O caesar\N{EM DASH}stay!\nA song is indented,\nand it is sung.",
        "ALPHA:\nShall we march?",
    ]


@pytest.mark.parametrize("part", [0, 4, 9])
def test_split_holds_out_the_requested_part(part: int) -> None:
    items = [str(i) * 10 for i in range(10)]
    train, val = data.split_speeches(items, part)
    assert val == [items[part]]
    assert train == items[:part] + items[part + 1 :]


def test_split_plays_skips_poems_and_matches_longer_headings() -> None:
    text = """*** START OF THE EBOOK ***
Contents

    THE SONNETS
    THE TEST PLAY

THE SONNETS

A poem.

THE TRAGEDY OF THE TEST PLAY

Dialogue.
*** END OF THE EBOOK ***
"""
    [play] = data.split_plays(text)
    assert play.startswith("THE TRAGEDY OF THE TEST PLAY")
    assert "A poem." not in play


def test_fetch_rejects_a_changed_file(tmp_path: Path) -> None:
    path = tmp_path / "source.txt"
    path.write_bytes(b"new\r\n")
    source = data.Source(url="", path=path, sha256=hashlib.sha256(b"old").hexdigest())
    with pytest.raises(ValueError, match="expected SHA-256"):
        data.fetch(source)

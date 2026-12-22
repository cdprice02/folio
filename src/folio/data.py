"""Fetch the Shakespeare corpora and reduce the complete works to play dialogue.

Run with `python -m folio.data` from the repository root.
"""

import hashlib
import re
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from folio import plays
from folio.characters import normalise
from folio.tokenizer import build_vocabulary

# Each play holds out one of this many equal parts for validation.
VAL_PARTS = 10


@dataclass(frozen=True)
class Source:
    url: str
    path: Path
    sha256: str
    # Printed with early u/v and i/j; `plays.respell` follows Shakespeare's.
    old_spelling: bool = False
    # Kept out of training: scores how far a model's voice has moved.
    holdout: bool = False


GUTENBERG = Source(
    url="https://www.gutenberg.org/cache/epub/100/pg100.txt",
    path=Path("data/shakespeare/pg100.txt"),
    sha256="eb61e33cab23dbe712ad57091ded6c7292ba91ac3bb2764f51a3223ec0068fe5",
)
TINY = Source(
    url="https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    path=Path("data/tinyshakespeare/input.txt"),
    sha256="86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
)

_ELIZABETHAN_HASHES = {
    811: "ed9c5ab98d0edb04961e6862d8e13c2da598744f9a3509430c9b15169c8716ca",
    901: "935e3bf2ad6b79f8495d653056a55ec61fde2597c7c9c7c1776c4748298b0d07",
    1094: "aadaccec272ccdd460a164f750080c39b58e9958f1764709867cdac7c129523c",
    1589: "b0d3258724101ac2a265c470c6cc74233343e058bc82032f1b47f4552d00f873",
    2232: "e5a48c248cb8f1d6ad9b7d076b64598cd740786a4065e2982f872b7612fe7664",
    6043: "25d171dcc67929507eaa9906de0e329b1330968b17f8c7372d24e0001a7732f9",
    12039: "4f7a830b3b678dd87201d7d2d344f909438d8801cef10a9b85c379aded28933d",
    12040: "e7e9cc9b1f3644cb2decd689ea87caff3a567aa04f076c0c3594ae0525f4db99",
    12098: "6a43a738959cc46e87965de132d5994ee91b3b03c87c99273d66ab44d4b0cf5f",
    12221: "be6307bde3ae588aceb09ba5a75ac828ed28f1c812edb8059b19372975ec1b36",
    12222: "196245cf1bd31d8dec83371e4b2844ee2d11a49fa01444463f32c803a3313df9",
    13425: "be6eb2a74c5eba66d6b0f93c9115038b9365d3483d56a31e174c96be4c21f7c9",
    14548: "aa5248a9992b557105e0ae0d113aa178da88a998b43e56cee5d4a6d4dfbe86aa",
    14549: "48e8369334700dd3b1bf4dbfcc0f7a3bfe1f984cdb631a6e1c9e9456c2480dba",
    20288: "bef77c51be298ed04175b6cd941d5fe52034ffd8e01dde4055b0c2a9fa0e2f1f",
    20890: "d282c0e5b00ddb07b0a402e5438d616684c011d5b45493e3a1aab0d88af69004",
    35000: "36ef9f195380cad3b7565082569d77c946db4adbe61b630e5b4a499e7c1879d0",
    35303: "7d7fbff8cec58c3f05ada7c400744209c4ff9041403f2d7c73a751c0aab23c07",
    39249: "567b24cd9428a605932d2418dbf1442ce2e08b91e969ba6e8f65fb75801a6c01",
    45780: "1437239f0a7d4306e543d23330286e9e3169899925bbf9761def815f8b228fb9",
    45781: "2942b8d35f0563b79efcbed09274fc5f76896768a3ad5bce8b22ae7b8a89d825",
    47156: "b808b99a0f5e90bf747a08bb34ca64daa92598048dcbb6fb1adcc8179e145c33",
    47240: "e88734474c8d4225b410157d50cc1cc5de603ec51976a49dabe736161c353d14",
    50031: "ae491320d33d62909ce42a3fec0f1fcb719440c2816de8494a1b341c87bce2c3",
    50096: "a342674383a55435e6e388cf6b94fa437de7fd0e1180ecc01c3099d86b612dac",
    55625: "aa81d5e049abc4c8b77620b25b823d0d33d246fb7ce49338edd7e2423a399326",
}
_ELIZABETHAN_OLD_SPELLING = {6043}
# One Webster and one Marlowe play, so each voice has text the model never saw.
_ELIZABETHAN_HOLDOUT = {901, 2232}
ELIZABETHAN = [
    Source(
        url=f"https://www.gutenberg.org/cache/epub/{number}/pg{number}.txt",
        path=Path(f"data/elizabethan/pg{number}.txt"),
        sha256=digest,
        old_spelling=number in _ELIZABETHAN_OLD_SPELLING,
        holdout=number in _ELIZABETHAN_HOLDOUT,
    )
    for number, digest in _ELIZABETHAN_HASHES.items()
]
# Speeches shorter than this recur legitimately ("Ay.") and are never duplicates.
_DUPLICATE_MIN = 60

_NOT_PLAYS = {
    "THE SONNETS",
    "A LOVER’S COMPLAINT",
    "THE PASSIONATE PILGRIM",
    "THE PHOENIX AND THE TURTLE",
    "THE RAPE OF LUCRECE",
    "VENUS AND ADONIS",
}

# A play opens with its contents and cast list; the text starts at the first of
# these headings after the cast list.
_CAST_LIST = re.compile(r"(?i)\s*(dramatis person|persons represented)")
_BODY_START = re.compile(r"\s?(SCENE I\.|INDUCTION$|(THE )?PROLOGUE\.?$)")
_HEADING = re.compile(
    r"(ACT [IVX]+|(SCENE|Scene) [IVXL]+|INDUCTION|(THE )?(PROLOGUE|EPILOGUE)|THE END)\b"
)
# Many stage directions are neither bracketed nor indented. A paragraph is one
# if it opens with a stage cue and is not a question or an exclamation.
_CUE = re.compile(
    r"((A|An) )?((short|loud|Dead|Danish|Still|parley) )?"
    r"(Enter|Re-enter|Exit|Exeunt|[Ff]lourish|[Aa]larums?|[Tt]rumpets?|[Ss]ennet|"
    r"Sound|[Mm]arch|[Mm]usic|Hautboys|Drums?|Cornets|Horns|Winds his|[Nn]oise|"
    r"Excursions|Retreat|Thunder|Fight\.|Here, after|Here alarum|crowd of|"
    r"The French leap|The King enters|The sign of)"
)
# Longer directions describe the setting before naming who comes on.
_ENTRANCE = re.compile(r"(A|An|The) [^!?]*?\. (Then )?Enter\b")
_QUOTED = re.compile(r"“[^”]*”")
_SPEAKER = re.compile(r"(?:[A-ZÀ-Þ0-9’'&,.\- ]|\band\b)+")
# Square brackets and italic parentheses both hold stage directions.
_ASIDE = re.compile(r"\[[^\]]*\]|\(_[^)]*\)")


def fetch(source: Source) -> str:
    """Return the text of `source`, downloading it only if it is not on disk."""
    if source.path.exists():
        content = source.path.read_bytes()
    else:
        with urllib.request.urlopen(source.url, timeout=60) as response:
            content = response.read()
    digest = hashlib.sha256(content).hexdigest()
    if digest != source.sha256:
        raise ValueError(
            f"{source.path}: expected SHA-256 {source.sha256}, got {digest}"
        )
    source.path.parent.mkdir(parents=True, exist_ok=True)
    source.path.write_bytes(content)
    return content.decode("utf-8-sig").replace("\r\n", "\n")


def split_plays(text: str) -> list[str]:
    """Cut the Gutenberg complete works into plays, using its table of contents."""
    lines = text.split("*** START OF")[1].split("*** END OF")[0].split("\n")
    contents = next(i for i, line in enumerate(lines) if line.strip() == "Contents")
    titles: list[str] = []
    for line in lines[contents + 1 :]:
        if line.startswith("    "):
            titles.append(line.strip())
        elif titles:
            break

    starts: list[int] = []
    position = contents + len(titles) + 1
    for title in titles:
        # A play's own heading may be longer than its entry in the contents.
        position = next(
            i
            for i in range(position, len(lines))
            if not lines[i].startswith(" ") and lines[i].rstrip().endswith(title)
        )
        starts.append(position)
    ends = [*starts[1:], len(lines)]
    return [
        "\n".join(lines[start:end])
        for title, start, end in zip(titles, starts, ends, strict=True)
        if title not in _NOT_PLAYS
    ]


def _is_speaker(line: str) -> bool:
    return (
        not line.startswith(" ")
        and _SPEAKER.fullmatch(line) is not None
        and sum(c.isupper() for c in line) >= 2
        and not _HEADING.match(line)
    )


def _is_direction(block: list[str]) -> bool:
    if _ENTRANCE.match(" ".join(block)):
        return True
    unquoted = _QUOTED.sub("", block[0])
    return _CUE.match(block[0]) is not None and not set("!?") & set(unquoted)


def speeches(play: str) -> list[str]:
    """Return the play's speeches, each as `SPEAKER:` followed by its lines."""
    lines = play.split("\n")
    cast = next((i for i, line in enumerate(lines) if _CAST_LIST.match(line)), 0)
    start = next(i for i in range(cast, len(lines)) if _BODY_START.match(lines[i]))
    body = _ASIDE.sub("", "\n".join(lines[start:])).replace("_", "")

    result: list[tuple[str, list[str]]] = []
    speaker_open = False
    for paragraph in re.split(r"\n\s*\n", body):
        block = [line.rstrip() for line in paragraph.split("\n") if line.strip()]
        if not block:
            continue
        first = block[0]
        if _HEADING.match(first.strip()):
            speaker_open = False
            continue
        if _is_direction(block):
            continue
        # "SONG" titles the lyrics that follow; it is not a character.
        if first.strip().rstrip(".") in ("SONG", "THE SONG"):
            block = block[1:]
        elif _is_speaker(first):
            result.append((first.rstrip("."), []))
            speaker_open = True
            block = block[1:]
        if speaker_open:
            # A single leading space marks a stage direction; songs and verse
            # quoted inside a speech are indented further.
            result[-1][1].extend(
                " ".join(line.split()) for line in block if not re.match(r" \S", line)
            )
    return [
        normalise("\n".join([f"{speaker}:", *said])) for speaker, said in result if said
    ]


def split_speeches(items: list[str], part: int) -> tuple[list[str], list[str]]:
    """Hold out one contiguous run of speeches: part `part` of `VAL_PARTS`."""
    total = sum(map(len, items))
    train: list[str] = []
    val: list[str] = []
    seen = 0
    for item in items:
        # A speech belongs to whichever part holds its midpoint.
        middle = seen + len(item) / 2
        (val if int(middle * VAL_PARTS / total) == part else train).append(item)
        seen += len(item)
    return train, val


def clean(text: str) -> tuple[str, str]:
    """Return the training and validation text for the complete works."""
    train: list[str] = []
    val: list[str] = []
    for number, play in enumerate(split_plays(text)):
        # The held-out part moves from play to play, so validation samples
        # openings, middles and endings.
        play_train, play_val = split_speeches(speeches(play), number % VAL_PARTS)
        train += play_train
        val += play_val
    return "\n\n".join(train) + "\n", "\n\n".join(val) + "\n"


def clean_elizabethan(
    editions: list[tuple[Source, str]], shakespeare: str
) -> tuple[str, str]:
    """Return the training and held-out text of the other playwrights.

    Some editions print the same play (a volume and the same play on its own),
    so a speech already taken from an earlier edition is skipped.
    """
    known = Counter(re.findall(r"[a-z']+", shakespeare.lower()))
    seen: set[str] = set()
    train: list[str] = []
    held: list[str] = []
    for source, text in editions:
        edition = plays.speeches(text)
        if source.old_spelling:
            edition = [plays.respell(speech, known) for speech in edition]
        # A play may repeat itself; only an earlier edition's speeches are duplicates.
        fresh = [s for s in edition if len(s) < _DUPLICATE_MIN or s not in seen]
        seen.update(fresh)
        (held if source.holdout else train).extend(fresh)
    # Stray editorial marks outside Shakespeare's alphabet would grow the
    # vocabulary for a handful of occurrences.
    allowed = set(shakespeare)
    kept = [
        ["".join(c for c in speech if c in allowed) for speech in part]
        for part in (train, held)
    ]
    return "\n\n".join(kept[0]) + "\n", "\n\n".join(kept[1]) + "\n"


def main() -> None:
    fetch(TINY)
    train, val = clean(fetch(GUTENBERG))
    splits = [GUTENBERG.path.with_name(name) for name in ("train.txt", "val.txt")]
    for path, text in zip(splits, (train, val), strict=True):
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"{path}: {len(text):,} characters")
    build_vocabulary(splits).save(GUTENBERG.path.with_name("vocab.json"))
    counts = Counter(train + val)
    print(f"{len(counts)} distinct characters")
    for char, count in counts.most_common():
        print(f"  {char!r}: {count:,}")

    editions = [(source, fetch(source)) for source in ELIZABETHAN]
    others = clean_elizabethan(editions, train)
    for name, text in zip(("train.txt", "val.txt"), others, strict=True):
        path = ELIZABETHAN[0].path.with_name(name)
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"{path}: {len(text):,} characters")
    new = sorted(set("".join(others)) - set(counts))
    print(f"characters not in Shakespeare: {new!r}")


if __name__ == "__main__":
    main()

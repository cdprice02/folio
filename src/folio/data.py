"""Fetch the Shakespeare corpora and reduce the complete works to play dialogue.

Run with `python -m folio.data` from the repository root.
"""

import hashlib
import re
import unicodedata
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from folio.tokenizer import build_vocabulary

# Each play holds out one of this many equal parts for validation.
VAL_PARTS = 10


@dataclass(frozen=True)
class Source:
    url: str
    path: Path
    sha256: str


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

_REPLACEMENTS = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "…": "...",
        "Æ": "AE",
        "æ": "ae",
        "œ": "oe",
    }
)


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


def _normalise(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.translate(_REPLACEMENTS))
    return "".join(c for c in decomposed if not unicodedata.combining(c))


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
        _normalise("\n".join([f"{speaker}:", *said]))
        for speaker, said in result
        if said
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


if __name__ == "__main__":
    main()

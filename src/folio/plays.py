"""Reduce Project Gutenberg editions of other playwrights to dialogue.

These editions are not laid out like the Shakespeare complete works, and not
like each other: a speech opens with `NAME. text` on one line or with an
italic `_Name._ text`, names are abbreviated, and the plays sit between
introductions, cast lists and footnotes. The output is the same as for
Shakespeare (`SPEAKER:` then the lines, speeches separated by a blank line), so
one tokenizer and one training setup serve every corpus.
"""

import itertools
import re
from collections import Counter

from folio.characters import normalise

# `NAME. text`, `NAME.` alone on a line, and `_Name._ text` or `_Name_. text`.
# The italic form needs its period: `_Re-enter_ KING` is a stage direction.
_PLAIN = re.compile(r"\s{0,8}([A-Z][A-Z0-9 .'&-]{1,28}?)\.(?:\s+(\S.*))?")
_ITALIC = re.compile(r"\s{0,8}_([A-Za-z][A-Za-z0-9 .'&-]{0,28}?)(?:\._|_\.)\s*(.*)")
# `Name:` alone on a line, as in the Shakespeare edition.
_COLON = re.compile(r"([A-Z][A-Za-z' .]{1,30}):\s*")
_NOT_SPEAKERS = {"ENTER", "RE-ENTER", "EXIT", "EXEUNT", "MANET", "SCENE", "ACT"}
_FOOTNOTE = re.compile(r"\[\d+\]")
# A stage direction in square brackets, possibly across lines. Some are never
# closed (a direction never spans a blank line), and some editions put side directions after a brace.
_BRACKETED = re.compile(
    r"\[(?:[^\]\n]|\n(?!\s*\n)){0,300}\]|\[[^\]\n]*$|\{.*$|\]", re.MULTILINE
)
# A cast list: lines that are only a short name and a full stop.
_NAME_ONLY = re.compile(r"\s*[A-Z][A-Za-z.'&-]*(?: [A-Za-z.'&-]+){0,3}\.\s*")
_ENTRANCE = re.compile(r"_?\[?\s*(?:Re-)?[Ee]nter\b([^\]_]*)")
_FIRST_ACT = re.compile(r"(?im)^\s*_?(?:act|actus|actvs)[ _.]*(?:i|1|primus|primvs)\b")
_NAME = re.compile(r"[A-Z][a-z']{2,}")
# Capitalised words that are not names, or are Latin inflections of one.
_NOT_NAMES = {"The", "And", "But", "For", "Enter", "Exit", "Exeunt", "Within", "With"}
# Editions that italicise a character's name where speeches mention it. A
# closing `_.` marks a speaker tag instead.
_ITALIC_NAME = re.compile(r"_([^_\n.]{2,40})_(?!\.)")
# A speaker tag seen fewer times than this in an edition is more likely a
# heading or a note than a character.
_MIN_SPEECHES = 3
# Some editions number every fifth line at the right margin.
_LINE_NUMBER = re.compile(r"\s{3,}\d+\s*$")


def _play_segments(text: str) -> list[str]:
    """Cut a volume at each opening of a first act; one play stays whole."""
    starts = [m.start() for m in _FIRST_ACT.finditer(text)]
    if len(starts) < 2:
        return [text]
    # What precedes the first act is kept: an edition may print its plays
    # without a heading that matches.
    return [text[a:b] for a, b in zip([0, *starts], [*starts, len(text)], strict=True)]


def _entering_names(text: str) -> Counter[str]:
    """Count the capitalised names that stage directions bring on stage."""
    names: Counter[str] = Counter()
    for match in _ENTRANCE.finditer(text):
        names.update(_NAME.findall(match.group(1)))
    for match in _ITALIC_NAME.finditer(text):
        names.update(_NAME.findall(match.group(1)))
    for word in [*names]:
        if word in _NOT_NAMES or word.endswith("um"):
            del names[word]
    return names


def _expand(speaker: str, names: Counter[str]) -> str:
    """Replace each abbreviated word of `speaker` by the name it shortens."""
    words = []
    for word in speaker.split():
        stem = word.rstrip(".")
        options = [n for n in names if len(stem) >= 3 and n.upper().startswith(stem)]
        if stem.isalpha() and options and stem not in {n.upper() for n in options}:
            words.append(max(options, key=lambda n: (names[n], -len(n))).upper())
        else:
            words.append(word)
    return " ".join(words)


def _split_italic(lines: list[str]) -> list[list[str]]:
    """Start a new speech at each italic tag: some editions print them unspaced."""
    chunks = [[lines[0]]]
    for line in lines[1:]:
        if _ITALIC.match(line):
            chunks.append([line])
        else:
            chunks[-1].append(line)
    return chunks


def _speeches_in(text: str) -> list[tuple[str, list[str]]]:
    names = _entering_names(text)
    found: list[tuple[str, list[str]]] = []
    # The `Name:` layout puts a blank line between the name and the speech.
    pending: str | None = None
    for paragraph in re.split(r"\n\s*\n", _BRACKETED.sub("", _FOOTNOTE.sub("", text))):
        lines = [line for line in paragraph.split("\n") if line.strip()]
        if not lines:
            continue
        if len(lines) == 1 and _COLON.fullmatch(lines[0]):
            pending = " ".join(lines[0].rstrip(": ").upper().split())
            continue
        if len(lines) > 1 and all(map(_NAME_ONLY.fullmatch, lines[:2])):
            continue
        for chunk in _split_italic(lines):
            match = _ITALIC.match(chunk[0]) or _PLAIN.match(chunk[0])
            if match:
                speaker = " ".join(match.group(1).upper().split()).rstrip(".")
                spoken = [match.group(2) or "", *chunk[1:]]
            elif pending:
                speaker, spoken = pending, chunk
            else:
                continue
            pending = None
            if speaker.split()[0] in _NOT_SPEAKERS:
                continue
            said = [_LINE_NUMBER.sub("", line) for line in spoken]
            said = [" ".join(line.replace("_", "").split()) for line in said]
            said = [line for line in said if line]
            if said:
                found.append((_expand(speaker, names), said))
    return found


def speeches(edition: str) -> list[str]:
    """Return the edition's speeches, each as `SPEAKER:` followed by its lines."""
    body = edition.split("*** START OF")[-1].split("*** END OF")[0]
    found = [
        speech for segment in _play_segments(body) for speech in _speeches_in(segment)
    ]
    counts = Counter(speaker for speaker, _ in found)
    return [
        normalise("\n".join([f"{speaker}:", *said]))
        for speaker, said in found
        if counts[speaker] >= _MIN_SPEECHES
    ]


_FLIPS = {"u": "v", "v": "u", "i": "j", "j": "i"}
_WORD = re.compile(r"[A-Za-z']+")
# Words with more letters that can flip than this are left as printed.
_MAX_FLIPPABLE = 6


def _flip(word: str, positions: tuple[int, ...]) -> str:
    chars = list(word)
    for k in positions:
        flipped = _FLIPS[chars[k].lower()]
        chars[k] = flipped.upper() if chars[k].isupper() else flipped
    return "".join(chars)


def respell(text: str, known: Counter[str]) -> str:
    """Undo the interchangeable u/v and i/j of early printing (`liue`, `ioy`).

    A word is changed only when it is not a known word itself and some flip of
    its letters is; the most common such flip wins. `known` counts the lowercase
    words of the corpus whose spelling we follow, so "modern" is whatever
    Shakespeare's text uses.
    """

    def fix(match: re.Match[str]) -> str:
        word = match.group()
        if word.lower() in known:
            return word
        flippable = [k for k, c in enumerate(word) if c.lower() in _FLIPS]
        if not flippable or len(flippable) > _MAX_FLIPPABLE:
            return word
        candidates = (
            _flip(word, subset)
            for size in range(1, len(flippable) + 1)
            for subset in itertools.combinations(flippable, size)
        )
        options = [w for w in candidates if known[w.lower()]]
        return max(options, key=lambda w: known[w.lower()]) if options else word

    return _WORD.sub(fix, text)

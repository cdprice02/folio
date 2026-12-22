"""Reduce typographic characters to the plain ones the corpora share."""

import unicodedata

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
        "Œ": "OE",
    }
)


def normalise(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.translate(_REPLACEMENTS))
    return "".join(c for c in decomposed if not unicodedata.combining(c))

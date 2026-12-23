"""Check that the byte-pair fixture still says what `folio.bpe` computes.

Rust's test reads the same file, so if this passes, Rust matching the file
means Rust matches Python. Regenerate it with `folio.parity.bpe_fixture`.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from folio import bpe
from folio.parity.bpe_fixture import DIRECTORY, REFERENCE_FILE, VOCAB_SIZE

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def reference() -> dict[str, Any]:
    text = (ROOT / DIRECTORY / REFERENCE_FILE).read_text(encoding="utf-8")
    reference: dict[str, Any] = json.loads(text)
    return reference


def test_the_merges_are_a_valid_vocabulary_of_the_stated_size(
    reference: dict[str, Any],
) -> None:
    merges = [(left, right) for left, right in reference["merges"]]
    bpe.check_merges(merges)
    assert bpe.BYTE_TOKENS + len(merges) == VOCAB_SIZE


def test_every_case_matches_python(reference: dict[str, Any]) -> None:
    merges = [(left, right) for left, right in reference["merges"]]
    tokenizer = bpe.BytePairTokenizer(merges)
    for case in reference["cases"]:
        assert bpe.pretokenize(case["text"]) == case["pieces"]
        assert tokenizer.encode(case["text"]) == case["ids"]
        assert tokenizer.decode(case["ids"]) == case["text"]


def test_the_cases_cover_the_awkward_inputs(reference: dict[str, Any]) -> None:
    texts = [case["text"] for case in reference["cases"]]
    assert "" in texts
    assert any("\n" in text and " \n" in text for text in texts)
    assert any(any(ord(char) > 127 for char in text) for text in texts)
    assert any(len(text) >= 500 for text in texts)

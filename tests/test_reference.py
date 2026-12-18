"""Tests for the reference that Rust checks a recorded run against."""

from pathlib import Path

import torch

from folio.export import load
from folio.parity.fixture import DIRECTORY
from folio.parity.reference import reference
from folio.tokenizer import decode

ROOT = Path(__file__).parents[1]


def test_the_reference_describes_what_the_model_does() -> None:
    directory = ROOT / DIRECTORY
    model, _, vocabulary = load(directory)

    case = reference(directory, "ab\n", 12)

    assert case["ids"] == [2, 3, 0]
    assert len(case["greedy"]) == 3 + 12
    assert case["greedy"][:3] == case["ids"]
    assert case["text"] == decode(case["greedy"], vocabulary)
    expected = model(torch.tensor([case["ids"]]))[0]
    torch.testing.assert_close(torch.tensor(case["logits"]), expected)

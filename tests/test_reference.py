"""Tests for the reference that Rust checks a recorded run against."""

from pathlib import Path

import torch

from folio.export import load
from folio.fixture import DIRECTORY, INPUTS
from folio.reference import greedy_continuation, reference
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


def test_greedy_continuation_crops_to_the_context_length() -> None:
    model, config, _ = load(ROOT / DIRECTORY)
    ids = INPUTS[0]

    full = greedy_continuation(model, ids, 5, config.context_length)
    # A second call starting from the first call's output must agree: each
    # token depends only on the window before it.
    again = greedy_continuation(model, full[:-2], 2, config.context_length)

    assert len(full) == len(ids) + 5
    assert again == full

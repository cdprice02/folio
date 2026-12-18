"""Tests that the committed Rust fixture still matches the Python model."""

import json
from pathlib import Path

import pytest
import torch

from folio.export import load
from folio.parity.fixture import DIRECTORY, INPUTS, REFERENCE_FILE, reference

ROOT = Path(__file__).parents[1]


def test_fixture_reproduces_the_reference_outputs() -> None:
    model, _, _ = load(ROOT / DIRECTORY)
    stored = json.loads((ROOT / DIRECTORY / REFERENCE_FILE).read_text("utf-8"))

    assert len(stored["cases"]) == len(INPUTS)
    for case, ids in zip(stored["cases"], INPUTS, strict=True):
        fresh = reference(model, ids)
        assert case["ids"] == fresh["ids"]
        assert case["greedy"] == fresh["greedy"]
        for stage in ("embeddings", "norm", "logits"):
            torch.testing.assert_close(
                torch.tensor(case[stage]), torch.tensor(fresh[stage])
            )
        for old, new in zip(case["blocks"], fresh["blocks"], strict=True):
            torch.testing.assert_close(torch.tensor(old), torch.tensor(new))


@pytest.mark.parametrize("name", ["config.json", "vocab.json", "model.safetensors"])
def test_fixture_files_exist(name: str) -> None:
    assert (ROOT / DIRECTORY / name).is_file()

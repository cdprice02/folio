"""Tests for `folio.train`. Run on the CPU with small inline text: CI has no GPU."""

import json
import math
from pathlib import Path

import pytest
import torch

from folio import train
from folio.bigram import Bigram
from folio.transformer import ModelConfig

VOCAB_SIZE = 5


@pytest.fixture
def data() -> torch.Tensor:
    """IDs that always count upwards and wrap, so a bigram can learn them exactly."""
    return torch.arange(200) % VOCAB_SIZE


@pytest.fixture
def config() -> train.Config:
    """A short CPU run."""
    return train.Config(
        data_path=Path("unused"),
        seed=0,
        device="cpu",
        batch_size=16,
        context_length=4,
        learning_rate=0.1,
        steps=200,
        eval_interval=50,
        eval_batches=5,
    )


def _generator() -> torch.Generator:
    return torch.Generator().manual_seed(0)


def _uniform_model() -> Bigram:
    model = Bigram(VOCAB_SIZE)
    torch.nn.init.zeros_(model.table.weight)
    return model


def test_batch_targets_are_the_inputs_shifted_by_one() -> None:
    data = torch.arange(100)
    x, y = train.get_batch(data, 8, 4, _generator())
    assert x.shape == y.shape == (8, 4)
    assert torch.equal(x, x[:, :1] + torch.arange(4))
    assert torch.equal(y, x + 1)


def test_batch_can_use_the_last_possible_start() -> None:
    # Five tokens hold exactly one input of four plus its target.
    x, y = train.get_batch(torch.arange(5), 3, 4, _generator())
    assert x.tolist() == [[0, 1, 2, 3]] * 3
    assert y.tolist() == [[1, 2, 3, 4]] * 3


def test_batches_repeat_with_the_same_seed(data: torch.Tensor) -> None:
    first = train.get_batch(data, 8, 4, _generator())
    second = train.get_batch(data, 8, 4, _generator())
    assert torch.equal(first[0], second[0])


def test_uniform_predictions_cost_log_of_the_vocabulary_size() -> None:
    x = torch.tensor([[0, 1, 2], [3, 4, 0]])
    loss = train.batch_loss(_uniform_model(), x, x)
    assert loss.shape == ()
    assert loss.item() == pytest.approx(math.log(VOCAB_SIZE))


def test_estimate_averages_without_training(
    data: torch.Tensor, config: train.Config
) -> None:
    model = _uniform_model()
    loss = train.estimate_loss(model, data, config, _generator())
    assert isinstance(loss, float)
    assert loss == pytest.approx(math.log(VOCAB_SIZE))
    assert model.training
    assert model.table.weight.grad is None


def test_training_learns_a_predictable_sequence(
    data: torch.Tensor, config: train.Config
) -> None:
    torch.manual_seed(config.seed)
    loss = train.train(Bigram(VOCAB_SIZE), data, data, config)
    assert loss < 0.1


def test_run_record_holds_what_the_readme_lists(
    tmp_path: Path, config: train.Config
) -> None:
    model_config = ModelConfig(VOCAB_SIZE, 4, 8, 2, 2)
    path = train.write_run(config, model_config, 2.5, 1.5, "sample\n", tmp_path)
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["config"]["steps"] == config.steps
    assert record["model_config"]["embed_dim"] == 8
    assert len(record["git_commit"]) == 40
    assert record["seed"] == config.seed
    assert record["val_loss"] == 2.5
    assert record["seconds"] == 1.5
    assert record["sample"] == "sample\n"

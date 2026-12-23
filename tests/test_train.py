"""Tests for `folio.train`. Run on the CPU with small inline text: CI has no GPU."""

import dataclasses
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from folio import train
from folio.bigram import Bigram
from folio.bpe import BytePairTokenizer
from folio.transformer import ModelConfig, Transformer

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


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_one_file_is_split_at_the_train_fraction(tmp_path: Path) -> None:
    text = "abcab" * 40
    path = _write(tmp_path / "all.txt", text)

    tokenizer, train_data, val_data = train.load_data(path)

    cut = int(len(text) * train.TRAIN_FRACTION)
    assert len(train_data) == cut
    assert len(val_data) == len(text) - cut
    assert tokenizer.decode(torch.cat((train_data, val_data)).tolist()) == text


def test_two_files_are_the_two_splits(tmp_path: Path) -> None:
    train_path = _write(tmp_path / "train.txt", "abab" * 10)
    val_path = _write(tmp_path / "val.txt", "baba" * 3)

    tokenizer, train_data, val_data = train.load_data(train_path, val_path)

    assert tokenizer.decode(train_data.tolist()) == "abab" * 10
    assert tokenizer.decode(val_data.tolist()) == "baba" * 3


def test_a_vocab_size_selects_byte_pair_encoding(tmp_path: Path) -> None:
    train_path = _write(tmp_path / "train.txt", "abab " * 20)
    val_path = _write(tmp_path / "val.txt", "abab cdcd")

    tokenizer, train_data, val_data = train.load_data(train_path, val_path, 258)

    assert len(tokenizer) == 258
    assert tokenizer.decode(train_data.tolist()) == "abab " * 20
    assert tokenizer.decode(val_data.tolist()) == "abab cdcd"
    assert len(train_data) < len("abab " * 20)


def test_merges_are_learned_from_the_training_text_only(tmp_path: Path) -> None:
    # "cd" is the most common pair in the validation text and absent from training.
    train_path = _write(tmp_path / "train.txt", "ab " * 10)
    val_path = _write(tmp_path / "val.txt", "cd " * 30)

    tokenizer, _, _ = train.load_data(train_path, val_path, 257)

    assert isinstance(tokenizer, BytePairTokenizer)
    assert tokenizer.merges == [(97, 98)]


def test_a_vocab_size_below_the_bytes_is_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path / "all.txt", "abab" * 10)
    with pytest.raises(ValueError, match="256"):
        train.load_data(path, vocab_size=255)


def test_characters_per_token_counts_the_text_a_token_stands_for(
    tmp_path: Path,
) -> None:
    path = _write(tmp_path / "all.txt", "abab " * 40)
    characters, _, val = train.load_data(path)
    merged, _, merged_val = train.load_data(path, vocab_size=260)

    assert train.measure_characters_per_token(characters, val) == 1.0
    assert train.measure_characters_per_token(merged, merged_val) > 1.0


def test_a_character_only_the_validation_file_uses_is_in_the_vocabulary(
    tmp_path: Path,
) -> None:
    train_path = _write(tmp_path / "train.txt", "abab")
    val_path = _write(tmp_path / "val.txt", "abz")

    tokenizer, _, val_data = train.load_data(train_path, val_path)

    assert tokenizer.decode(val_data.tolist()) == "abz"
    assert len(tokenizer) == 3


def test_both_files_share_one_set_of_ids(tmp_path: Path) -> None:
    train_path = _write(tmp_path / "train.txt", "zab")
    val_path = _write(tmp_path / "val.txt", "abz")

    _, train_data, val_data = train.load_data(train_path, val_path)

    assert train_data.tolist() == [2, 0, 1]
    assert val_data.tolist() == [0, 1, 2]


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
    loss = train.estimate_loss(model, data, config)
    assert isinstance(loss, float)
    assert loss == pytest.approx(math.log(VOCAB_SIZE))
    assert model.training
    assert model.table.weight.grad is None


def _starts_seen(config: train.Config, tokens: int) -> list[int]:
    """The first token of every input window `estimate_loss` scores."""
    # Every token is its own ID, so a window's first token is its start.
    model = Bigram(tokens)
    seen: list[int] = []
    model.register_forward_pre_hook(lambda _, args: seen.extend(args[0][:, 0].tolist()))

    train.estimate_loss(model, torch.arange(tokens), config)

    return seen


def test_estimate_scores_every_window_once_without_overlap(
    config: train.Config,
) -> None:
    # Four-token inputs from 100 tokens: starts 0, 4, ... 92, then 96 would
    # have no target left.
    seen = _starts_seen(dataclasses.replace(config, eval_batches=100), 100)

    assert seen == list(range(0, 96, 4))


def test_estimate_spaces_windows_evenly_when_there_are_too_many(
    config: train.Config,
) -> None:
    # One batch of 16 windows from 24 candidates: every second one.
    seen = _starts_seen(dataclasses.replace(config, eval_batches=1), 100)

    assert seen == list(range(0, 96, 8))


def test_estimate_does_not_depend_on_the_seed(
    data: torch.Tensor, config: train.Config
) -> None:
    torch.manual_seed(1)
    model = Bigram(VOCAB_SIZE)
    first = train.estimate_loss(model, data, dataclasses.replace(config, seed=1))
    second = train.estimate_loss(model, data, dataclasses.replace(config, seed=2))

    assert first == second


def test_estimate_needs_room_for_one_window_and_its_target(
    config: train.Config,
) -> None:
    with pytest.raises(ValueError, match="more than 4 tokens"):
        train.estimate_loss(_uniform_model(), torch.arange(4), config)


def test_training_learns_a_predictable_sequence(
    data: torch.Tensor, config: train.Config
) -> None:
    torch.manual_seed(config.seed)
    history = train.train(Bigram(VOCAB_SIZE), data, data, config)
    assert history[-1].val_loss < 0.1


def test_training_returns_the_evaluation_history(
    data: torch.Tensor, config: train.Config
) -> None:
    history = train.train(Bigram(VOCAB_SIZE), data, data, config)

    # One entry every `eval_interval` steps, and one after the last step.
    assert [e.step for e in history] == [0, 50, 100, 150, 200]
    assert history[0].train_loss > history[-1].train_loss
    assert history[-1].val_loss == pytest.approx(history[-1].train_loss, rel=0.2)


def test_the_default_schedule_is_a_constant_rate(config: train.Config) -> None:
    rates = {train.learning_rate_at(step, config) for step in range(config.steps)}
    assert rates == {config.learning_rate}


def test_warmup_rises_linearly_to_the_peak(config: train.Config) -> None:
    warm = dataclasses.replace(config, warmup_steps=10)
    rates = [train.learning_rate_at(step, warm) for step in range(11)]
    assert rates[0] == pytest.approx(0.0)
    assert rates[5] == pytest.approx(config.learning_rate / 2)
    assert rates[10] == pytest.approx(config.learning_rate)


def test_cosine_decay_follows_half_a_cosine_to_the_floor(
    config: train.Config,
) -> None:
    decay = dataclasses.replace(config, warmup_steps=20, min_lr_ratio=0.1)
    mid = (20 + config.steps) // 2
    assert train.learning_rate_at(20, decay) == pytest.approx(config.learning_rate)
    assert train.learning_rate_at(mid, decay) == pytest.approx(
        config.learning_rate * 0.55
    )
    assert train.learning_rate_at(config.steps, decay) == pytest.approx(
        config.learning_rate * 0.1
    )


def test_the_rate_never_rises_after_warmup(config: train.Config) -> None:
    decay = dataclasses.replace(config, warmup_steps=20, min_lr_ratio=0.1)
    rates = [train.learning_rate_at(step, decay) for step in range(20, config.steps)]
    assert rates == sorted(rates, reverse=True)


def test_training_applies_the_schedule_to_the_optimizer(
    data: torch.Tensor, config: train.Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    rates: list[float] = []
    step = torch.optim.AdamW.step

    def spy(self: torch.optim.AdamW, *args: Any, **kwargs: Any) -> Any:
        rates.append(self.param_groups[0]["lr"])
        return step(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", spy)
    warm = dataclasses.replace(config, steps=8, warmup_steps=4)
    train.train(Bigram(VOCAB_SIZE), data, data, warm)

    peak = config.learning_rate
    warmup = [peak * i / 4 for i in range(4)]
    assert rates == pytest.approx(warmup + [peak] * 4)


def test_estimate_leaves_the_model_in_the_mode_it_found(
    data: torch.Tensor, config: train.Config
) -> None:
    for training in (True, False):
        model = Bigram(VOCAB_SIZE).train(training)
        train.estimate_loss(model, data, config)
        assert model.training == training


def test_estimate_scores_without_dropout(
    data: torch.Tensor, config: train.Config
) -> None:
    torch.manual_seed(0)
    model_config = ModelConfig(VOCAB_SIZE, 4, 8, 2, 2)
    model = Transformer(model_config, dropout=0.5)

    expected = train.estimate_loss(model.eval(), data, config)
    model.train()
    assert train.estimate_loss(model, data, config) == expected


def test_dropout_defaults_to_none_and_can_be_chosen() -> None:
    assert train.parse_args([]).dropout == 0.0
    assert train.parse_args(["--dropout", "0.2"]).dropout == 0.2


LIMIT = 0.2


def _gradient_norms(
    monkeypatch: pytest.MonkeyPatch, run: Callable[[], object]
) -> list[float]:
    """Run `run` and return the global gradient norm each optimizer step saw."""
    norms: list[float] = []
    step = torch.optim.AdamW.step

    def spy(self: torch.optim.AdamW, *args: Any, **kwargs: Any) -> Any:
        grads = [p.grad for group in self.param_groups for p in group["params"]]
        total = sum(float(g.pow(2).sum()) for g in grads if g is not None)
        norms.append(math.sqrt(total))
        return step(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", spy)
    run()
    return norms


def test_clipping_bounds_the_gradient_norm_at_every_step(
    data: torch.Tensor, config: train.Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    unclipped = _gradient_norms(
        monkeypatch, lambda: train.train(Bigram(VOCAB_SIZE), data, data, config)
    )
    # The limit only means something if the plain run goes above it.
    assert max(unclipped) > LIMIT

    clipped_config = dataclasses.replace(config, max_grad_norm=LIMIT)
    clipped = _gradient_norms(
        monkeypatch,
        lambda: train.train(Bigram(VOCAB_SIZE), data, data, clipped_config),
    )
    assert max(clipped) <= LIMIT * (1 + 1e-4)


def test_a_limit_above_every_norm_changes_nothing(
    data: torch.Tensor, config: train.Config
) -> None:
    plain, loose = Bigram(VOCAB_SIZE), Bigram(VOCAB_SIZE)
    loose.load_state_dict(plain.state_dict())
    train.train(plain, data, data, config)
    train.train(loose, data, data, dataclasses.replace(config, max_grad_norm=1e9))
    assert all(
        torch.equal(a, b)
        for a, b in zip(plain.parameters(), loose.parameters(), strict=True)
    )


@pytest.mark.parametrize("limit", [None, LIMIT])
def test_history_records_the_norm_before_clipping(
    data: torch.Tensor,
    config: train.Config,
    monkeypatch: pytest.MonkeyPatch,
    limit: float | None,
) -> None:
    def fresh_model() -> Bigram:
        torch.manual_seed(0)
        return Bigram(VOCAB_SIZE)

    one_step = dataclasses.replace(config, steps=1)
    first = _gradient_norms(
        monkeypatch, lambda: train.train(fresh_model(), data, data, one_step)
    )[0]

    every_step = dataclasses.replace(config, eval_interval=1, max_grad_norm=limit)
    history = train.train(fresh_model(), data, data, every_step)

    assert history[0].peak_grad_norm == 0.0
    # The entry at step 1 covers step 0 alone, which clipping has not touched yet.
    assert history[1].peak_grad_norm == pytest.approx(first, rel=1e-4)
    assert all(e.peak_grad_norm > 0 for e in history[1:])


@pytest.mark.parametrize("limit", [0.0, -1.0])
def test_the_limit_must_be_positive(
    data: torch.Tensor, config: train.Config, limit: float
) -> None:
    bad = dataclasses.replace(config, max_grad_norm=limit)
    with pytest.raises(ValueError, match="max_grad_norm"):
        train.train(Bigram(VOCAB_SIZE), data, data, bad)


def test_clipping_can_be_chosen_or_turned_off() -> None:
    assert train.parse_args(["--max-grad-norm", "0.5"]).max_grad_norm == 0.5
    assert train.parse_args(["--max-grad-norm", "none"]).max_grad_norm is None


DECAY_CONFIG = ModelConfig(VOCAB_SIZE, 4, 8, 2, 1)


def _decay_config(config: train.Config, **changes: object) -> train.Config:
    return dataclasses.replace(config, weight_decay=0.1, **changes)  # type: ignore[arg-type]


def test_by_default_one_group_holds_every_parameter(config: train.Config) -> None:
    model = Transformer(DECAY_CONFIG)
    (group,) = train.parameter_groups(model, _decay_config(config))
    assert group["weight_decay"] == 0.1
    assert {id(p) for p in group["params"]} == {id(p) for p in model.parameters()}


def test_every_parameter_is_in_exactly_one_group(config: train.Config) -> None:
    model = Transformer(DECAY_CONFIG)
    groups = train.parameter_groups(
        model, _decay_config(config, decay_matrices_only=True)
    )
    listed = [id(p) for group in groups for p in group["params"]]
    assert sorted(listed) == sorted(id(p) for p in model.parameters())


def test_matrices_decay_and_biases_and_norms_do_not(config: train.Config) -> None:
    model = Transformer(DECAY_CONFIG)
    groups = train.parameter_groups(
        model, _decay_config(config, decay_matrices_only=True)
    )
    decay = {
        name
        for name, p in model.named_parameters()
        if any(p is q for g in groups if g["weight_decay"] > 0 for q in g["params"])
    }
    assert "output.weight" in decay
    assert "token_table.weight" in decay
    assert "position_table.weight" in decay
    assert "blocks.0.attention.project.weight" in decay
    assert "output.bias" not in decay
    assert "norm.weight" not in decay
    assert "norm.bias" not in decay
    assert all(model.get_parameter(name).ndim >= 2 for name in decay)


def test_training_gives_the_optimizer_the_groups_and_beta2(
    data: torch.Tensor, config: train.Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[float, float]] = []
    step = torch.optim.AdamW.step

    def spy(self: torch.optim.AdamW, *args: Any, **kwargs: Any) -> Any:
        seen.extend((g["weight_decay"], g["betas"][1]) for g in self.param_groups)
        return step(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", spy)
    short = dataclasses.replace(
        config, steps=1, weight_decay=0.1, beta2=0.95, decay_matrices_only=True
    )
    train.train(Transformer(DECAY_CONFIG), data, data, short)

    assert {decay for decay, _ in seen} == {0.1, 0.0}
    assert {beta2 for _, beta2 in seen} == {0.95}


def test_options_default_to_the_recipe_in_the_runs_readme() -> None:
    args = train.parse_args([])
    assert args.warmup_steps == 150
    assert args.min_lr_ratio == 0.1
    assert args.max_grad_norm == 1.0
    assert args.weight_decay == 0.1
    assert args.beta2 == 0.99
    assert args.decay_matrices_only is True
    assert args.dropout == 0.0


def test_every_recipe_option_can_be_turned_off() -> None:
    args = train.parse_args(
        [
            "--warmup-steps", "0",
            "--min-lr-ratio", "1.0",
            "--max-grad-norm", "none",
            "--weight-decay", "0.01",
            "--beta2", "0.999",
            "--no-decay-matrices-only",
        ]
    )  # fmt: skip
    assert (args.warmup_steps, args.min_lr_ratio, args.max_grad_norm) == (0, 1.0, None)
    assert (args.weight_decay, args.beta2, args.decay_matrices_only) == (
        0.01,
        0.999,
        False,
    )


def test_config_defaults_stay_what_records_from_before_each_field_ran_with() -> None:
    config = {field.name: field.default for field in dataclasses.fields(train.Config)}
    assert config["warmup_steps"] == 0
    assert config["min_lr_ratio"] == 1.0
    assert config["max_grad_norm"] is None
    assert config["weight_decay"] == 0.01
    assert config["beta2"] == 0.999
    assert config["decay_matrices_only"] is False


def test_run_record_holds_what_the_readme_lists(
    tmp_path: Path, config: train.Config
) -> None:
    model_config = ModelConfig(VOCAB_SIZE, 4, 8, 2, 2)
    history = [train.Evaluation(0, 4.0, 4.1), train.Evaluation(200, 2.4, 2.5)]
    path = train.write_run(
        config, model_config, history, 1.5, "sample\n", 1234, 1.0, tmp_path
    )
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["config"]["steps"] == config.steps
    assert record["model_config"]["embed_dim"] == 8
    assert len(record["git_commit"]) == 40
    assert record["seed"] == config.seed
    assert record["val_loss"] == 2.5
    assert record["history"] == [
        {"step": 0, "train_loss": 4.0, "val_loss": 4.1, "peak_grad_norm": 0.0},
        {"step": 200, "train_loss": 2.4, "val_loss": 2.5, "peak_grad_norm": 0.0},
    ]
    assert record["seconds"] == 1.5
    assert record["parameters"] == 1234
    assert record["evaluation"] == "fixed windows"
    assert record["characters_per_token"] == 1.0
    tokens = config.steps * config.batch_size * config.context_length
    assert record["tokens_seen"] == tokens
    assert record["tokens_per_second"] == tokens / 1.5
    assert record["sample"] == "sample\n"


def test_the_defaults_are_the_baseline_in_the_runs_readme() -> None:
    args = train.parse_args([])

    assert (args.embed_dim, args.num_heads, args.num_layers) == (384, 6, 6)
    assert (args.context_length, args.batch_size) == (91, 32)
    assert args.vocab_size == 2048


def test_the_character_tokenizer_can_still_be_chosen() -> None:
    assert train.parse_args(["--vocab-size", "characters"]).vocab_size is None
    assert train.parse_args(["--vocab-size", "512"]).vocab_size == 512


def test_sizes_can_be_chosen_on_the_command_line() -> None:
    args = train.parse_args(
        ["--embed-dim", "384", "--num-heads", "6", "--num-layers", "6"]
    )

    assert (args.embed_dim, args.num_heads, args.num_layers) == (384, 6, 6)


def test_seed_steps_and_export_can_be_chosen_on_the_command_line() -> None:
    defaults = train.parse_args([])
    chosen = train.parse_args(["--seed", "7", "--steps", "50", "--no-export"])

    assert (defaults.seed, defaults.steps, defaults.no_export) == (42, 3000, False)
    assert (chosen.seed, chosen.steps, chosen.no_export) == (7, 50, True)


def test_the_rate_stays_at_the_floor_after_the_last_step(config: train.Config) -> None:
    decay = dataclasses.replace(config, warmup_steps=20, min_lr_ratio=0.1)
    assert train.learning_rate_at(config.steps + 50, decay) == pytest.approx(
        config.learning_rate * 0.1
    )


def test_warmup_must_be_shorter_than_the_run(config: train.Config) -> None:
    long_warmup = dataclasses.replace(config, warmup_steps=config.steps)
    with pytest.raises(ValueError, match="warmup"):
        train.learning_rate_at(0, long_warmup)


def test_the_defaults_train_on_the_complete_works() -> None:
    args = train.parse_args([])
    assert train.data_paths(args) == (train.DEFAULT_DATA, train.DEFAULT_VAL_DATA)
    assert (args.batch_size, args.learning_rate, args.eval_interval) == (32, 1e-3, 300)


def test_one_data_file_is_split_and_not_paired_with_the_default_validation() -> None:
    args = train.parse_args(["--data", "data/tinyshakespeare/input.txt"])
    assert train.data_paths(args) == (Path("data/tinyshakespeare/input.txt"), None)


def test_two_data_files_are_used_as_given() -> None:
    args = train.parse_args(["--data", "a.txt", "--val-data", "b.txt"])
    assert train.data_paths(args) == (Path("a.txt"), Path("b.txt"))


def test_a_validation_file_needs_a_training_file(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        train.parse_args(["--val-data", "b.txt"])
    assert "--val-data needs --data" in capsys.readouterr().err


def test_batch_size_rate_and_evaluation_interval_can_be_chosen() -> None:
    args = train.parse_args(
        ["--batch-size", "64", "--learning-rate", "0.0003", "--eval-interval", "250"]
    )
    assert (args.batch_size, args.learning_rate, args.eval_interval) == (64, 3e-4, 250)


def test_several_training_files_are_joined_in_order(tmp_path: Path) -> None:
    first = _write(tmp_path / "a.txt", "ab\nab")
    second = _write(tmp_path / "b.txt", "ba\n")
    val_path = _write(tmp_path / "val.txt", "ab\n")

    tokenizer, train_data, _ = train.load_data(first, val_path, None, (second,))

    assert tokenizer.decode(train_data.tolist()) == "ab\nab\nba\n"


def test_more_training_files_need_a_validation_file(tmp_path: Path) -> None:
    first = _write(tmp_path / "a.txt", "abab")
    second = _write(tmp_path / "b.txt", "baba")

    with pytest.raises(ValueError, match="validation"):
        train.load_data(first, None, None, (second,))


def test_merges_can_be_learned_from_other_files_than_the_training_text(
    tmp_path: Path,
) -> None:
    train_path = _write(tmp_path / "train.txt", "ab " * 40)
    val_path = _write(tmp_path / "val.txt", "ab ab")
    other = _write(tmp_path / "other.txt", "cd " * 40)

    own, _, _ = train.load_data(train_path, val_path, 257)
    shared, _, _ = train.load_data(train_path, val_path, 257, (), (other,))

    assert own.encode("ab") == [256]
    assert shared.encode("ab") == [ord("a"), ord("b")]
    assert shared.encode("cd") == [256]


def test_several_data_files_are_one_training_set_and_need_a_validation_file(
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = train.parse_args(["--data", "a.txt", "b.txt", "--val-data", "v.txt"])
    assert args.data == [Path("a.txt"), Path("b.txt")]
    assert train.data_paths(args) == (Path("a.txt"), Path("v.txt"))

    with pytest.raises(SystemExit):
        train.parse_args(["--data", "a.txt", "b.txt"])
    assert "need --val-data" in capsys.readouterr().err


def test_the_tokenizer_data_defaults_to_the_training_text() -> None:
    assert train.parse_args([]).tokenizer_data == ()
    chosen = train.parse_args(["--tokenizer-data", "a.txt", "b.txt"])
    assert chosen.tokenizer_data == [Path("a.txt"), Path("b.txt")]


def _model_config(**changes: int) -> ModelConfig:
    fields = {
        "vocab_size": 5,
        "context_length": 6,
        "embed_dim": 8,
        "num_heads": 2,
        "num_layers": 2,
    } | changes
    return ModelConfig(**fields)


def test_a_fine_tune_starts_with_the_pretrained_weights(tmp_path: Path) -> None:
    torch.manual_seed(0)
    pretrained = Transformer(_model_config()).eval()

    model = train.fine_tune_model(
        pretrained, _model_config(), _model_config(), tmp_path, 0.2
    )

    ids = torch.tensor([[0, 1, 2, 3, 4, 0]])
    assert model.training
    assert model.dropout.p == 0.2
    assert model.eval()(ids).equal(pretrained(ids))


def test_a_fine_tune_is_a_copy_the_pretrained_model_does_not_follow(
    tmp_path: Path,
) -> None:
    pretrained = Transformer(_model_config()).eval()
    before = pretrained.token_table.weight.clone()

    model = train.fine_tune_model(
        pretrained, _model_config(), _model_config(), tmp_path, 0.0
    )
    with torch.no_grad():
        model.token_table.weight.add_(1.0)

    assert pretrained.token_table.weight.equal(before)


def test_a_fine_tune_names_every_size_that_differs(tmp_path: Path) -> None:
    pretrained = Transformer(_model_config())

    with pytest.raises(ValueError, match=r"context_length is 6, not 7.*embed_dim"):
        train.fine_tune_model(
            pretrained,
            _model_config(),
            _model_config(embed_dim=16, context_length=7),
            tmp_path,
            0.0,
        )


def test_a_given_tokenizer_is_used_and_nothing_is_learned(tmp_path: Path) -> None:
    train_path = _write(tmp_path / "train.txt", "ab " * 40)
    val_path = _write(tmp_path / "val.txt", "ab ab")
    given = BytePairTokenizer([(ord("c"), ord("d"))])

    tokenizer, train_data, _ = train.load_data(
        train_path, val_path, 300, tokenizer=given
    )

    assert tokenizer is given
    assert tokenizer.decode(train_data.tolist()) == "ab " * 40


def test_init_from_is_off_by_default() -> None:
    assert train.parse_args([]).init_from is None
    assert train.parse_args(["--init-from", "runs/x"]).init_from == Path("runs/x")

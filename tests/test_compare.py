"""Tests for `folio.compare`, on made-up run records."""

import json
from pathlib import Path
from typing import Any

import pytest

from folio import compare


def _record(
    seed: int,
    val_loss: float,
    embed_dim: int = 8,
    parameters: int | None = 100,
    characters_per_token: float | None = None,
    history: list[tuple[int, float]] | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "config": {"data_path": "data/x.txt", "seed": seed, "steps": 10},
        "model_config": {"embed_dim": embed_dim, "num_layers": 2},
        "seed": seed,
        "val_loss": val_loss,
        "seconds": 10.0,
    }
    if parameters is not None:
        record["parameters"] = parameters
    if characters_per_token is not None:
        record["characters_per_token"] = characters_per_token
    if history is not None:
        record["history"] = [{"step": step, "val_loss": loss} for step, loss in history]
    return record


def test_runs_that_differ_only_by_seed_form_one_group() -> None:
    groups = compare.group_runs([_record(1, 1.5), _record(2, 1.7), _record(3, 1.6)])

    assert len(groups) == 1
    assert groups[0].seeds == [1, 2, 3]
    assert groups[0].mean == pytest.approx(1.6)
    assert groups[0].spread == pytest.approx(0.1)


def test_a_single_run_has_no_spread() -> None:
    assert compare.group_runs([_record(1, 1.5)])[0].spread is None


def test_runs_with_a_different_setting_are_different_groups_best_first() -> None:
    groups = compare.group_runs(
        [_record(1, 1.5, embed_dim=8), _record(1, 1.2, embed_dim=16)]
    )

    assert [group.settings["model_config.embed_dim"] for group in groups] == [16, 8]


def test_the_table_names_only_the_settings_that_differ() -> None:
    groups = compare.group_runs(
        [_record(1, 1.5, embed_dim=8), _record(1, 1.2, embed_dim=16)]
    )

    header, *rows = compare.table(groups).splitlines()

    assert header.split() == [
        "embed_dim",
        "params",
        "seeds",
        "val",
        "loss",
        "loss/char",
        "best/char",
        "best",
        "step",
        "spread",
        "seconds",
    ]
    assert "num_layers" not in header
    assert len(rows) == 2


def test_a_record_without_a_parameter_count_shows_a_dash() -> None:
    row = compare.table(compare.group_runs([_record(1, 1.5, parameters=None)]))

    assert "-" in row.splitlines()[1].split()


def test_records_without_a_model_config_still_group() -> None:
    record = _record(1, 1.5)
    del record["model_config"]

    assert len(compare.group_runs([record])) == 1


def test_load_runs_reads_each_json_file_in_order(tmp_path: Path) -> None:
    (tmp_path / "20260102.json").write_text(json.dumps(_record(2, 1.0)))
    (tmp_path / "20260101.json").write_text(json.dumps(_record(1, 2.0)))
    (tmp_path / "20260101").mkdir()

    assert [r["seed"] for r in compare.load_runs(tmp_path)] == [1, 2]


def test_runs_scored_differently_are_not_grouped() -> None:
    old = _record(1, 1.5)
    new = {**_record(1, 1.5), "evaluation": "fixed windows"}

    assert len(compare.group_runs([old, new])) == 2


def test_a_record_from_before_a_setting_existed_groups_with_its_default() -> None:
    old = _record(1, 1.5)
    new = _record(2, 1.6)
    new["config"] |= {"dropout": 0.0, "warmup_steps": 0, "min_lr_ratio": 1.0}

    assert len(compare.group_runs([old, new])) == 1


def test_a_record_with_a_changed_setting_is_still_its_own_group() -> None:
    old = _record(1, 1.5)
    dropped = _record(1, 1.6)
    dropped["config"]["dropout"] = 0.1

    assert len(compare.group_runs([old, dropped])) == 2


def test_loss_per_character_divides_the_token_loss_by_characters_per_token() -> None:
    group = compare.group_runs([_record(1, 3.0, characters_per_token=4.0)])[0]

    assert group.mean == pytest.approx(3.0)
    assert group.mean_per_character == pytest.approx(0.75)


def test_a_record_without_the_ratio_has_one_character_per_token() -> None:
    group = compare.group_runs([_record(1, 1.5)])[0]

    assert group.mean_per_character == pytest.approx(1.5)
    assert compare.table([group]).splitlines()[1].split()[2:4] == ["1.5000", "1.5000"]


def test_the_best_evaluation_is_the_lowest_validation_loss_in_the_history() -> None:
    record = _record(1, 1.5, history=[(0, 4.0), (5, 1.4), (10, 1.5)])

    assert compare.best_evaluation(record) == (5, 1.4)


def test_a_record_without_a_history_has_no_best_evaluation() -> None:
    assert compare.best_evaluation(_record(1, 1.5)) is None


def test_the_best_loss_and_step_are_averaged_over_seeds() -> None:
    group = compare.group_runs(
        [
            _record(1, 1.5, characters_per_token=2.0, history=[(0, 4.0), (5, 1.0)]),
            _record(2, 1.7, characters_per_token=2.0, history=[(0, 4.0), (10, 1.2)]),
        ]
    )[0]

    assert group.mean_best_per_character == pytest.approx(0.55)
    assert group.mean_best_step == pytest.approx(7.5)


def test_the_table_shows_the_best_step_and_a_dash_without_a_history() -> None:
    with_history = compare.group_runs(
        [_record(1, 1.5, history=[(0, 4.0), (300, 1.4), (600, 1.5)])]
    )
    without = compare.group_runs([_record(1, 1.5)])

    header, row = compare.table(with_history).splitlines()
    assert "best/char" in header and "best step" in header
    assert row.split()[-4:-2] == ["1.4000", "300"]
    assert compare.table(without).splitlines()[1].split()[-4:-2] == ["-", "-"]


def test_the_data_filter_looks_at_every_training_file() -> None:
    record = _record(1, 1.5)
    record["config"]["more_data_paths"] = ["data/elizabethan/train.txt"]

    assert "elizabethan" in compare._data_files(record)
    assert "shakespeare" not in compare._data_files(record)
    assert "x.txt" in compare._data_files(record)

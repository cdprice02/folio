"""Tests for `folio.sweep`, with a stand-in for the training process."""

import subprocess
import sys

import pytest

from folio import sweep


def test_each_seed_trains_with_the_other_arguments_and_no_saved_weights() -> None:
    cmd = sweep.command(7, ["--embed-dim", "192"], keep_weights=False)

    assert cmd == [
        sys.executable,
        "-m",
        "folio.train",
        "--seed",
        "7",
        "--no-export",
        "--embed-dim",
        "192",
    ]


def test_keeping_the_weights_drops_the_no_export_flag() -> None:
    assert "--no-export" not in sweep.command(7, [], keep_weights=True)


def test_every_seed_runs_in_order() -> None:
    seen: list[list[str]] = []

    sweep.sweep([1, 2, 3], ["--steps", "5"], run=lambda cmd, **_: seen.append(cmd))

    assert [cmd[cmd.index("--seed") + 1] for cmd in seen] == ["1", "2", "3"]


def test_the_sweep_stops_at_the_first_failed_run() -> None:
    seen: list[int] = []

    def fail(cmd: list[str], **_: object) -> None:
        seen.append(len(seen))
        raise subprocess.CalledProcessError(1, cmd)

    with pytest.raises(subprocess.CalledProcessError):
        sweep.sweep([1, 2, 3], [], run=fail)

    assert seen == [0]

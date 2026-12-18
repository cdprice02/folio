"""Tests for the `folio.sample` command, on the tiny fixture model."""

from pathlib import Path

import pytest

from folio import sample
from folio.parity.fixture import DIRECTORY

ROOT = Path(__file__).parents[1]


def _run(monkeypatch: pytest.MonkeyPatch, *args: str) -> None:
    monkeypatch.setattr("sys.argv", ["sample", str(ROOT / DIRECTORY), *args])
    sample.main()


def test_the_reply_starts_with_the_prompt_and_streams_the_rest(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(monkeypatch, "ab\n", "--tokens", "12", "--no-stop", "--temperature", "0")

    printed = capsys.readouterr().out
    assert printed.startswith("ab\n")
    assert len(printed.removesuffix("\n")) == 3 + 12


def test_the_same_seed_prints_the_same_reply(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(monkeypatch, "ab\n", "--tokens", "30", "--no-stop", "--seed", "5")
    first = capsys.readouterr().out
    _run(monkeypatch, "ab\n", "--tokens", "30", "--no-stop", "--seed", "5")

    assert capsys.readouterr().out == first


def test_a_stop_text_ends_the_reply_before_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(monkeypatch, "ab\n", "--tokens", "40", "--no-stop", "--temperature", "0")
    unstopped = capsys.readouterr().out.removesuffix("\n")
    stop = unstopped[5:7]

    _run(monkeypatch, "ab\n", "--tokens", "40", "--stop", stop, "--temperature", "0")
    stopped = capsys.readouterr().out.removesuffix("\n")

    assert stop not in stopped[3:]
    assert unstopped.startswith(stopped)
    assert len(stopped) < len(unstopped)

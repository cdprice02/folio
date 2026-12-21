"""Tests for `folio.model`, with models whose next token is easy to predict."""

from collections.abc import Generator
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from folio.export import load
from folio.model import LanguageModel
from folio.parity.fixture import DIRECTORY, INPUTS
from folio.transformer import ModelConfig, Transformer

ROOT = Path(__file__).parents[1]
VOCAB_SIZE = 5
CONTEXT_LENGTH = 4


class Counting(LanguageModel):
    """Predicts that each token is followed by the next ID, wrapping around.

    The logits are sharp, so even a temperature of 1 follows the count. Inputs
    longer than the context are an error, like the real models.
    """

    def __init__(self) -> None:
        super().__init__(CONTEXT_LENGTH)

    def forward(self, ids: Tensor) -> Tensor:
        if ids.shape[1] > CONTEXT_LENGTH:
            raise ValueError("input longer than the context")
        return 100 * F.one_hot((ids + 1) % VOCAB_SIZE, VOCAB_SIZE).float()


class Flat(LanguageModel):
    """Gives every token the same odds, whatever came before."""

    def __init__(self) -> None:
        super().__init__(CONTEXT_LENGTH)

    def forward(self, ids: Tensor) -> Tensor:
        return torch.zeros(*ids.shape, VOCAB_SIZE)


class Leaning(LanguageModel):
    """Prefers token 0, then 1, then 2, whatever came before."""

    def __init__(self) -> None:
        super().__init__(CONTEXT_LENGTH)

    def forward(self, ids: Tensor) -> Tensor:
        logits = torch.tensor([2.0, 1.0, 0.0, -50.0, -50.0])
        return logits.expand(*ids.shape, VOCAB_SIZE)


def _generator(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


@pytest.mark.parametrize("context_length", [0, -1])
def test_context_length_must_be_positive(context_length: int) -> None:
    with pytest.raises(ValueError, match=f"at least 1, got {context_length}"):
        LanguageModel(context_length)


def test_context_length_is_kept() -> None:
    assert LanguageModel(1).context_length == 1


def test_temperature_zero_follows_the_most_likely_token() -> None:
    assert Counting().generate([0], 6, temperature=0.0) == [0, 1, 2, 3, 4, 0, 1]


def test_each_token_depends_only_on_the_window_before_it() -> None:
    model, _, _ = load(ROOT / DIRECTORY)
    ids = INPUTS[0]

    full = model.generate(ids, 5, temperature=0.0)
    # A second call starting from the first call's output must agree: each
    # token depends only on the window before it.
    again = model.generate(full[:-2], 2, temperature=0.0)

    assert len(full) == len(ids) + 5
    assert again == full


def test_the_result_starts_with_the_prompt_and_adds_count_tokens() -> None:
    result = Flat().generate([1, 2], 7, generator=_generator())

    assert result[:2] == [1, 2]
    assert len(result) == 2 + 7
    assert all(0 <= token < VOCAB_SIZE for token in result)


def test_sharp_odds_follow_the_model_even_at_temperature_one() -> None:
    result = Counting().generate([0], 6, generator=_generator())

    assert result == [0, 1, 2, 3, 4, 0, 1]


def test_the_same_seed_gives_the_same_tokens_and_another_seed_does_not() -> None:
    first = Flat().generate([0], 30, generator=_generator(1))
    again = Flat().generate([0], 30, generator=_generator(1))
    other = Flat().generate([0], 30, generator=_generator(2))

    assert first == again
    assert first != other


def test_a_low_temperature_picks_the_likeliest_token_and_a_high_one_spreads() -> None:
    cold = Leaning().generate([0], 40, temperature=0.01, generator=_generator())
    hot = Leaning().generate([0], 40, temperature=100.0, generator=_generator())

    assert set(cold[1:]) == {0}
    assert {0, 1, 2} <= set(hot[1:])


def test_a_prompt_longer_than_the_context_is_cropped() -> None:
    ids = [0, 1, 2, 3, 4, 0, 1]

    result = Counting().generate(ids, 2, generator=_generator())

    assert result == [*ids, 2, 3]


def test_generation_ends_before_the_stop_tokens() -> None:
    result = Counting().generate([0], 20, stop=[3, 4], generator=_generator())

    assert result == [0, 1, 2]


def test_a_stop_that_never_appears_leaves_the_count_in_charge() -> None:
    result = Counting().generate([0], 6, stop=[4, 3], generator=_generator())

    assert result == [0, 1, 2, 3, 4, 0, 1]


def test_a_stop_cannot_start_inside_the_prompt() -> None:
    # The prompt ends in 3 and the model adds 4, which would complete [3, 4] if
    # the prompt counted. The first match made of new tokens comes a lap later.
    result = Counting().generate([2, 3], 20, stop=[3, 4], generator=_generator())

    assert result == [2, 3, 4, 0, 1, 2]


def test_a_stop_ends_generation_on_the_first_token_it_can() -> None:
    result = Counting().generate([2], 20, stop=[3], generator=_generator())

    assert result == [2]


@pytest.mark.parametrize("temperature", [-1.0, -0.001])
def test_a_negative_temperature_is_an_error(temperature: float) -> None:
    with pytest.raises(ValueError, match="temperature"):
        Counting().generate([0], 1, temperature=temperature)


def test_an_empty_prompt_is_an_error() -> None:
    with pytest.raises(ValueError, match="empty"):
        Counting().generate([], 1)


def test_temperature_zero_always_takes_the_likeliest_token() -> None:
    result = Leaning().generate([4], 10, temperature=0.0)

    assert result == [4, *[0] * 10]


def test_temperature_zero_breaks_a_tie_towards_the_lowest_id() -> None:
    # Rust's `argmax` also keeps the first of equal values.
    assert Flat().generate([3], 3, temperature=0.0) == [3, 0, 0, 0]


def test_temperature_zero_stops_before_the_stop_tokens() -> None:
    assert Counting().generate([0], 20, temperature=0.0, stop=[3, 4]) == [0, 1, 2]


def test_temperature_zero_rejects_an_empty_prompt() -> None:
    with pytest.raises(ValueError, match="empty"):
        Counting().generate([], 1, temperature=0.0)


def test_stream_yields_only_the_new_tokens() -> None:
    assert list(Counting().stream([2, 3], 4, temperature=0.0)) == [4, 0, 1, 2]


def test_generate_is_the_prompt_followed_by_the_stream() -> None:
    ids = [1, 2]

    streamed = list(Flat().stream(ids, 12, generator=_generator(3)))
    generated = Flat().generate(ids, 12, generator=_generator(3))

    assert generated == [*ids, *streamed]


def test_stream_never_yields_any_of_the_stop_tokens() -> None:
    # The 3 could be the start of the stop [3, 4], so it waits and is dropped
    # with the 4 rather than being yielded first.
    new = list(Counting().stream([0], 20, temperature=0.0, stop=[3, 4]))

    assert new == [1, 2]


def test_stream_yields_a_held_back_token_once_it_cannot_be_a_stop() -> None:
    # [1, 2, 3] never completes the stop [3, 3]; the 3 is released at the end.
    new = list(Counting().stream([0], 3, temperature=0.0, stop=[3, 3]))

    assert new == [1, 2, 3]


def test_stream_draws_a_token_only_when_asked_for_it() -> None:
    model = Counting()
    calls: list[int] = []
    model.register_forward_pre_hook(lambda _, args: calls.append(args[0].shape[1]))

    stream = model.stream([0], 10, temperature=0.0)
    assert calls == []

    assert next(stream) == 1
    assert len(calls) == 1
    assert next(stream) == 2
    assert len(calls) == 2


def test_stream_checks_its_arguments_when_the_first_token_is_requested() -> None:
    stream = Counting().stream([], 3)

    with pytest.raises(ValueError, match="empty"):
        next(stream)


def _dropout_model() -> Transformer:
    torch.manual_seed(0)
    config = ModelConfig(
        vocab_size=5, context_length=6, embed_dim=8, num_heads=2, num_layers=2
    )
    return Transformer(config, dropout=0.5)


def test_generate_does_not_sample_with_dropout_on() -> None:
    model = _dropout_model()
    expected = model.eval().generate([0, 1], 20, temperature=0)

    model.train()
    assert model.generate([0, 1], 20, temperature=0) == expected


@pytest.mark.parametrize("training", [True, False])
def test_generate_leaves_the_model_in_the_mode_it_found(training: bool) -> None:
    model = _dropout_model().train(training)
    model.generate([0, 1], 3, temperature=0)
    assert model.training == training


def test_stream_does_not_sample_with_dropout_on() -> None:
    model = _dropout_model()
    expected = list(model.eval().stream([0, 1], 20, temperature=0))

    model.train()
    assert list(model.stream([0, 1], 20, temperature=0)) == expected


@pytest.mark.parametrize("training", [True, False])
def test_a_stream_closed_early_restores_the_mode(training: bool) -> None:
    model = _dropout_model().train(training)
    tokens = model.stream([0, 1], 20, temperature=0)
    assert isinstance(tokens, Generator)
    next(tokens)
    assert not model.training
    tokens.close()
    assert model.training == training


def test_a_stream_that_hits_its_stop_restores_the_mode() -> None:
    model = _dropout_model().train()
    first = model.eval().generate([0, 1], 1, temperature=0)[-1]
    model.train()
    model.generate([0, 1], 20, temperature=0, stop=[first])
    assert model.training

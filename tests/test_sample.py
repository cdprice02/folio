"""Tests for `folio.sample`, with models whose next token is easy to predict."""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from folio.export import load
from folio.parity.fixture import DIRECTORY, INPUTS
from folio.sample import greedy, sample

ROOT = Path(__file__).parents[1]
VOCAB_SIZE = 5
CONTEXT_LENGTH = 4


class Counting(nn.Module):
    """Predicts that each token is followed by the next ID, wrapping around.

    The logits are sharp, so even a temperature of 1 follows the count. Inputs
    longer than `CONTEXT_LENGTH` are an error, like the real models.
    """

    def forward(self, ids: Tensor) -> Tensor:
        if ids.shape[1] > CONTEXT_LENGTH:
            raise ValueError("input longer than the context")
        return 100 * F.one_hot((ids + 1) % VOCAB_SIZE, VOCAB_SIZE).float()


class Flat(nn.Module):
    """Gives every token the same odds, whatever came before."""

    def forward(self, ids: Tensor) -> Tensor:
        return torch.zeros(*ids.shape, VOCAB_SIZE)


class Leaning(nn.Module):
    """Prefers token 0, then 1, then 2, whatever came before."""

    def forward(self, ids: Tensor) -> Tensor:
        logits = torch.tensor([2.0, 1.0, 0.0, -50.0, -50.0])
        return logits.expand(*ids.shape, VOCAB_SIZE)


def _generator(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def test_greedy_follows_the_most_likely_token() -> None:
    assert greedy(Counting(), [0], 6, CONTEXT_LENGTH) == [0, 1, 2, 3, 4, 0, 1]


def test_greedy_crops_to_the_context_length() -> None:
    # `Counting` rejects anything longer than the context, so a long prompt
    # only works if the window is cropped.
    ids = [0, 1, 2, 3, 4, 0, 1, 2]

    assert greedy(Counting(), ids, 2, CONTEXT_LENGTH) == [*ids, 3, 4]


def test_greedy_continues_from_its_own_output() -> None:
    model, config, _ = load(ROOT / DIRECTORY)
    ids = INPUTS[0]

    full = greedy(model, ids, 5, config.context_length)
    # A second call starting from the first call's output must agree: each
    # token depends only on the window before it.
    again = greedy(model, full[:-2], 2, config.context_length)

    assert len(full) == len(ids) + 5
    assert again == full


def test_the_result_starts_with_the_prompt_and_adds_count_tokens() -> None:
    result = sample(Flat(), [1, 2], 7, CONTEXT_LENGTH, generator=_generator())

    assert result[:2] == [1, 2]
    assert len(result) == 2 + 7
    assert all(0 <= token < VOCAB_SIZE for token in result)


def test_sharp_odds_follow_the_model_even_at_temperature_one() -> None:
    result = sample(Counting(), [0], 6, CONTEXT_LENGTH, generator=_generator())

    assert result == [0, 1, 2, 3, 4, 0, 1]


def test_the_same_seed_gives_the_same_tokens_and_another_seed_does_not() -> None:
    first = sample(Flat(), [0], 30, CONTEXT_LENGTH, generator=_generator(1))
    again = sample(Flat(), [0], 30, CONTEXT_LENGTH, generator=_generator(1))
    other = sample(Flat(), [0], 30, CONTEXT_LENGTH, generator=_generator(2))

    assert first == again
    assert first != other


def test_a_low_temperature_picks_the_likeliest_token_and_a_high_one_spreads() -> None:
    cold = sample(
        Leaning(), [0], 40, CONTEXT_LENGTH, temperature=0.01, generator=_generator()
    )
    hot = sample(
        Leaning(), [0], 40, CONTEXT_LENGTH, temperature=100.0, generator=_generator()
    )

    assert set(cold[1:]) == {0}
    assert {0, 1, 2} <= set(hot[1:])


def test_a_prompt_longer_than_the_context_is_cropped() -> None:
    ids = [0, 1, 2, 3, 4, 0, 1]

    result = sample(Counting(), ids, 2, CONTEXT_LENGTH, generator=_generator())

    assert result == [*ids, 2, 3]


def test_generation_ends_before_the_stop_tokens() -> None:
    result = sample(
        Counting(), [0], 20, CONTEXT_LENGTH, stop=[3, 4], generator=_generator()
    )

    assert result == [0, 1, 2]


def test_a_stop_that_never_appears_leaves_the_count_in_charge() -> None:
    result = sample(
        Counting(), [0], 6, CONTEXT_LENGTH, stop=[4, 3], generator=_generator()
    )

    assert result == [0, 1, 2, 3, 4, 0, 1]


def test_a_stop_cannot_start_inside_the_prompt() -> None:
    # The prompt ends in 3 and the model adds 4, which would complete [3, 4] if
    # the prompt counted. The first match made of new tokens comes a lap later.
    result = sample(
        Counting(), [2, 3], 20, CONTEXT_LENGTH, stop=[3, 4], generator=_generator()
    )

    assert result == [2, 3, 4, 0, 1, 2]


def test_a_stop_ends_generation_on_the_first_token_it_can() -> None:
    result = sample(
        Counting(), [2], 20, CONTEXT_LENGTH, stop=[3], generator=_generator()
    )

    assert result == [2]


@pytest.mark.parametrize("temperature", [-1.0, -0.001])
def test_a_negative_temperature_is_an_error(temperature: float) -> None:
    with pytest.raises(ValueError, match="temperature"):
        sample(Counting(), [0], 1, CONTEXT_LENGTH, temperature=temperature)


def test_an_empty_prompt_is_an_error() -> None:
    with pytest.raises(ValueError, match="empty"):
        sample(Counting(), [], 1, CONTEXT_LENGTH)


def test_temperature_zero_always_takes_the_likeliest_token() -> None:
    result = sample(Leaning(), [4], 10, CONTEXT_LENGTH, temperature=0.0)

    assert result == [4, *[0] * 10]


def test_greedy_breaks_a_tie_towards_the_lowest_id() -> None:
    # Rust's `argmax` also keeps the first of equal values.
    assert greedy(Flat(), [3], 3, CONTEXT_LENGTH) == [3, 0, 0, 0]


def test_greedy_stops_before_the_stop_tokens() -> None:
    assert greedy(Counting(), [0], 20, CONTEXT_LENGTH, stop=[3, 4]) == [0, 1, 2]


def test_greedy_rejects_an_empty_prompt() -> None:
    with pytest.raises(ValueError, match="empty"):
        greedy(Counting(), [], 1, CONTEXT_LENGTH)

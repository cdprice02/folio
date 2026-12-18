"""Extend a prompt with a trained model, greedily or by sampling.

Run with `python -m folio.sample runs/<stamp> "ROMEO:\n"` to print a reply.
Both generators look at only the last `context_length` tokens at each step.
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from folio.export import load
from folio.tokenizer import decode, encode

PROMPT = "ROMEO:\n"
TOKENS = 300
TEMPERATURE = 0.8
# A blank line ends a speech in the training text.
STOP = "\n\n"


def greedy(
    model: nn.Module,
    ids: list[int],
    count: int,
    context_length: int,
    *,
    stop: list[int] | None = None,
) -> list[int]:
    """Extend `ids` by up to `count` most likely tokens.

    This is `sample` at temperature 0: ties go to the lowest token ID, which is
    what the Rust implementation does, so the parity checks can compare them.
    """
    return sample(model, ids, count, context_length, temperature=0.0, stop=stop)


@torch.no_grad()
def sample(
    model: nn.Module,
    ids: list[int],
    count: int,
    context_length: int,
    *,
    temperature: float = 1.0,
    stop: list[int] | None = None,
    generator: torch.Generator | None = None,
) -> list[int]:
    """Extend `ids` by up to `count` tokens, each drawn from the model's odds.

    The logits are divided by `temperature` before the softmax, so values below
    1 favour the likeliest tokens and values above 1 flatten the odds. At 0 the
    likeliest token always wins, as the limit of ever lower temperatures. Draws
    use `generator`, so the same seed gives the same tokens. If `stop` is given,
    generation ends once the newly generated tokens end with it, and the result
    stops before it. A match that reaches back into `ids` does not count.

    Raises `ValueError` if `ids` is empty or `temperature` is negative.
    """
    if len(ids) == 0:
        raise ValueError("ids must not be empty")
    if temperature < 0:
        raise ValueError(f"temperature must not be negative, got {temperature}")

    sequence = torch.tensor([ids])
    for _ in range(count):
        window = sequence[:, -context_length:]
        logits = model(window)[:, -1]
        if temperature == 0:
            next_id = logits.argmax(dim=-1, keepdim=True)
        else:
            probs = F.softmax(logits / temperature, dim=-1)
            next_id = torch.multinomial(probs, 1, generator=generator)
        sequence = torch.cat((sequence, next_id), dim=1)

        generated = sequence.shape[1] - len(ids)
        if (
            stop
            and generated >= len(stop)
            and sequence[0, -len(stop) :].tolist() == stop
        ):
            return sequence[0, : -len(stop)].tolist()

    return sequence[0].tolist()


def main() -> None:
    """Print a model's reply to a prompt."""
    parser = argparse.ArgumentParser(
        description="Continue a prompt with a trained run."
    )
    parser.add_argument("directory", type=Path, help="an export, such as runs/<stamp>")
    parser.add_argument("prompt", nargs="?", default=PROMPT)
    parser.add_argument("--tokens", type=int, default=TOKENS)
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    model, config, vocabulary = load(args.directory)
    ids = encode(args.prompt, vocabulary)
    reply = sample(
        model,
        ids,
        args.tokens,
        config.context_length,
        temperature=args.temperature,
        stop=encode(STOP, vocabulary),
        generator=torch.Generator().manual_seed(args.seed),
    )
    print(decode(reply, vocabulary))


if __name__ == "__main__":
    main()

"""Train the same configuration over several seeds, one run after another.

Run with `python -m folio.sweep --seeds 1 2 3 -- --embed-dim 192`; everything
after `--` goes to `folio.train`. Each run is its own process, so a crash or a
full GPU cannot leak into the next one. Weights are not saved unless you pass
`--keep-weights`, since a spread needs only the records. Then
`python -m folio.compare` groups the runs by seed.
"""

import argparse
import subprocess
import sys
from collections.abc import Callable, Sequence


def command(seed: int, train_args: Sequence[str], *, keep_weights: bool) -> list[str]:
    """Return the command that trains one seed."""
    extra = [] if keep_weights else ["--no-export"]
    return [
        sys.executable,
        "-m",
        "folio.train",
        "--seed",
        str(seed),
        *extra,
        *train_args,
    ]


def sweep(
    seeds: Sequence[int],
    train_args: Sequence[str],
    *,
    keep_weights: bool = False,
    run: Callable[..., object] = subprocess.run,
) -> None:
    """Train each seed in turn, stopping at the first failure."""
    for seed in seeds:
        print(f"seed {seed}", flush=True)
        run(command(seed, train_args, keep_weights=keep_weights), check=True)


def main() -> None:
    """Run the sweep described on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--keep-weights", action="store_true")
    parser.add_argument("train_args", nargs="*", help="after --, passed to folio.train")
    args = parser.parse_args()
    sweep(args.seeds, args.train_args, keep_weights=args.keep_weights)


if __name__ == "__main__":
    main()

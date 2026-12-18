# folio

A GPT built from scratch, and a place to experiment with the techniques around
it. The first model, **Puck**, trains on Shakespeare and replies in play
dialogue.

Status: a character-level transformer of about 800,000 parameters trains on tiny
Shakespeare, next to a bigram baseline, and a hand-written Rust forward pass
matches its outputs. Training on the complete works is still to come.

## Layout

| Path | Contents |
| --- | --- |
| `src/folio/` | Python and PyTorch: data, model, training, weight export |
| `crates/puck/` | Rust: tokenizer and inference |
| `runs/` | One committed record per training run |
| `docs/adr/` | Design decisions |
| `data/` | Source and cleaned text, in Git LFS |

## Development

Requires [uv](https://docs.astral.sh/uv/) and [rustup](https://rustup.rs/).

Data and weights are stored with [Git LFS](https://git-lfs.com/). Install it,
then run `git lfs install` and `git lfs pull`. To rebuild the cleaned text from
the sources, run `uv run python -m folio.data`.

Tests that need the full data are skipped until `git lfs pull` has fetched it,
so CI skips them. Run `uv run pytest` locally after changing the cleaner or
tokenizer.

To train the transformer on MPS and write a run record:

```sh
uv run python -m folio.train
```

To continue a prompt with a recorded run's model in Rust:

```sh
cargo run --release -p puck --example generate -- runs/<stamp> "ROMEO:" 200
```

To check the Rust forward pass against Python on a recorded run, whose weights
CI does not fetch, write its reference and run the ignored tests:

```sh
uv run python -m folio.parity.reference runs/<stamp>
cargo test -p puck -- --ignored recorded_run
```

To run the checks that CI runs:

```sh
uv sync
uv run ruff format --check
uv run ruff check
uv run mypy
uv run pytest

cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

## Roadmap

Progress is tracked in [GitHub issues](https://github.com/cdprice02/folio/issues).

1. Character-level GPT in PyTorch, with Rust inference
2. Byte-pair encoding tokenizer in Rust
3. Other Early Modern English
4. Modern English
5. Chat tuning
6. Retrieval and tooling

## License

MIT, see [LICENSE](LICENSE).

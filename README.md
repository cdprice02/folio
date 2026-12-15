# folio

A GPT built from scratch, and a place to experiment with the techniques around
it. The first model, **Puck**, trains on Shakespeare and replies in play
dialogue.

Status: scaffolding. No model has been trained yet.

## Layout

| Path | Contents |
| --- | --- |
| `src/folio/` | Python and PyTorch: data, model, training, weight export |
| `crates/puck/` | Rust: tokenizer and inference |
| `runs/` | One committed record per training run |
| `docs/adr/` | Design decisions |
| `data/` | Downloaded text, not committed |

## Development

Requires [uv](https://docs.astral.sh/uv/) and [rustup](https://rustup.rs/).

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

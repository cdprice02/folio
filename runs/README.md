# Runs

One file per training run, recording: config (including the data files, since
losses on different data are not comparable), git commit, seed, validation loss
(per character), training time, and a text sample. Transformer runs also record
the model's sizes, parameter count, tokens seen and tokens per second.

Final weights of a recorded run go in `runs/<run>/`, written by `folio.export`:
`model.safetensors` (which Git LFS tracks), `config.json` and `vocab.json`. Intermediate checkpoints are not committed.

## Comparing runs

`uv run python -m folio.compare --data shakespeare/train` prints one row per
configuration, grouping runs that differ only by seed, with the mean validation
loss and the spread (sample standard deviation) over seeds. Runs on different
data are not comparable, so always filter by data.

`uv run python -m folio.sweep --seeds 1 2 3 -- --embed-dim 192` trains the same
configuration over several seeds without saving weights (`--keep-weights` keeps
them). A record's `uncommitted_changes` ignores other records in `runs/`, so a
sweep needs no commits between its runs.

Conventions for a comparison: change one setting at a time, keep the steps (or
tokens) and the validation file fixed, and read a difference against the spread
over seeds, not against a single run.

Validation loss is scored on the same evenly spaced, non-overlapping windows of
the validation file for every run and seed. Records written before this used
random windows seeded by the run's seed; re-scoring two of those models this way
moved their loss by 0.001 to 0.002 (1.4086 to 1.4097 and 1.3241 to 1.3259).

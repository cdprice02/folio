# Runs

One file per training run, recording: config (including the data files, since
losses on different data are not comparable), git commit, seed, validation loss
(per character), training time, and a text sample. Transformer runs also record
the model's sizes.

Final weights of a recorded run go in `runs/<run>/`, written by `folio.export`:
`model.safetensors` (which Git LFS tracks), `config.json` and `vocab.json`. Intermediate checkpoints are not committed.

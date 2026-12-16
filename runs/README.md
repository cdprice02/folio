# Runs

One file per training run, recording: config, git commit, seed, validation
loss (per character), training time, and a text sample. Transformer runs also
record the model's sizes.

Final weights of a recorded run go in `runs/<run>/` as `.safetensors`, which
Git LFS tracks. Intermediate checkpoints are not committed.

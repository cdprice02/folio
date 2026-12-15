# Python trains, Rust infers

PyTorch (on MPS locally) trains the model and exports weights to safetensors.
Rust owns the tokenizer and inference, with a hand-written forward pass; Candle
is the comparison for speed and correctness. A parity test checks that both
produce the same outputs within a tolerance.

Training time is dominated by GPU kernels, so a Rust training loop would gain
little, while Rust inference keeps browser and server deployment both open.

## Consequences

- The architecture is implemented twice, and the parity test catches drift.
- The Rust core avoids OS-specific dependencies so it can compile to Wasm.
- MLX is a possible later experiment. Hosting is undecided.

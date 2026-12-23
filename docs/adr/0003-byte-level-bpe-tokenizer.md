# Byte-level BPE, written by hand in Python and Rust

Puck's tokenizer is byte-pair encoding over UTF-8 bytes. Tokens 0 to 255 are the
bytes, so any text encodes and there is no unknown token; merge `i` joins two
earlier tokens into token `256 + i`. Text is first cut into pieces (letters,
digits, spaces, newlines and punctuation, with ASCII-only classes), and merges
never cross a piece. The merges are learned in Python from the training text
only and shipped as `merges.json`; Rust encodes and decodes with them, and a
fixture of 322 cases pins its pieces and token IDs to Python's. The character
tokenizer stays, behind the same `Tokenizer` interface in both languages, as the
baseline and for old exports.

We write it ourselves rather than adopt `tokenizers`, `tiktoken` or SentencePiece:
the tokenizer is one of the pieces this project exists to learn, the Rust side
must match Python exactly and stay free of file and thread dependencies so it
can compile to Wasm, and the whole thing is a few hundred lines. The cost is that
we maintain the piece rules ourselves, and they are part of the format (below).

## Evidence

Loss per character, since loss per token is not comparable across tokenizers.
The same model (384 wide, 6 layers, 10.8M to 11.5M parameters), recipe and data,
3000 steps, 32 sequences of 256 characters per step (details in `runs/README.md`):

| Tokenizer | Seeds | Loss per character | Seconds per run |
|---|---|---|---|
| characters | 3 | 1.2493 | 1523 |
| BPE 512 | 2 | 1.2250 | 681 |
| BPE 1024 | 2 | 1.2189 | 594 |

Both beat characters by far more than the seed spread (0.001 to 0.002) and train
in under half the time, because the same text is about half as many positions.
The character context sweep at equal characters per step found 256 best (1.2493)
over 64, 128, 512 and 1024 (1.2896, 1.2609, 1.2598, 1.3120); 1024 is probably
undertrained at 3000 steps rather than a worse context.

## Consequences

- The vocabulary size is a hyperparameter that changes the parameter count
  (embedding and output layers) and the context in characters (a position is a
  token, about 1.9 characters at 512 and 2.4 at 1024). Compare runs by loss per
  character and by context in characters, not tokens.
- 512 and 1024 are the only sizes measured, and 1024 won by about 0.006 on two
  seeds. Larger vocabularies, longer contexts with more steps, and overfitting
  on the 4.2M character training set are open; this record is revised when they
  are measured.
- The piece rules are part of the file format: changing them changes every token
  ID, so merges must be relearned and the parity fixture regenerated. Classes are
  ASCII-only, so every byte of 128 and above (accents, curly quotes) is punctuation.
- A sampled sequence can end inside a multi-byte character. Strict decoding
  fails on it, so display paths decode lossily (U+FFFD) and training and tests
  decode strictly.
- Merges are learned from the training split only, so validation text is
  tokenized by merges it did not shape.
- A run directory holds `merges.json` instead of `vocab.json`, named by the
  `"tokenizer"` key of its `config.json`; exports without the key are characters.

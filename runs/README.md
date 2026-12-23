# Runs

One file per training run, recording: config (including the data files, since
losses on different data are not comparable), git commit, seed, validation loss
(per token, with the characters per token that turn it into loss per
character), training time, and a text sample. Transformer runs also record
the model's sizes, parameter count, tokens seen and tokens per second.

Final weights of a recorded run go in `runs/<run>/`, written by `folio.export`:
`model.safetensors` (which Git LFS tracks), `config.json` and the tokenizer's
file: `vocab.json` for characters or `merges.json` for byte-pair encoding.
Intermediate checkpoints are not committed.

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

## Noise floor

The same configuration over different seeds (same data, steps and validation
windows; only the initial weights and training batches change), 3000 steps on
the complete works:

| Model | Seeds | Mean val loss | Spread (std) | Range |
|---|---|---|---|---|
| 0.82M (4 layers, width 128) | 8 | 1.4080 | 0.0024 | 1.4053 to 1.4122 |
| 10.72M (6 layers, width 384) | 5 | 1.3246 | 0.0014 | 1.3231 to 1.3260 |

The difference between two single runs is itself noisy, with a standard
deviation of about 1.4 times the spread: read a single-run difference under
about 0.007 (0.82M) or 0.004 (10.72M) as noise. With 3 seeds on each side the
means differ by noise of about 0.004 (0.82M) or 0.002 (10.72M) at two standard
errors, so use at least 3 seeds before believing a difference of that size.
The seed 42 records from before the fixed windows are scored differently and
are kept apart by `folio.compare`.

## Training recipe

Each piece of the recipe against the constant-rate baseline above, on the
10.72M model (complete works, 3000 steps, fixed windows). The difference is the
mean over seeds minus the baseline mean of 1.3246; its noise is about 0.001.

| Change | Seeds | Mean val loss | Spread | Difference |
|---|---|---|---|---|
| none (constant rate 1e-3) | 5 | 1.3246 | 0.0014 | |
| warmup 150 steps, cosine decay to 10% of the peak | 5 | 1.3001 | 0.0010 | -0.0245 |
| dropout 0.1 | 2 | 1.3297 | 0.0013 | +0.0051 |
| schedule and dropout 0.1 | 5 | 1.3197 | 0.0014 | +0.0196 against the schedule alone |
| schedule and clipping at 1.0 | 2 | 1.2966 | 0.0000 | -0.0035 against the schedule alone |
| schedule and weight decay 0.1 on matrices | 2 | 1.2980 | 0.0020 | -0.0021 against the schedule alone |
| schedule and AdamW beta2 0.99 | 2 | 1.2914 | 0.0018 | -0.0087 against the schedule alone |
| schedule, clipping 1.0, decay 0.1 on matrices, beta2 0.99 | 5 | 1.2896 | 0.0005 | -0.0105 against the schedule alone |

With the schedule the train loss ends lower and the gap to validation is wider
(about 0.074, against about 0.053 for the seed 42 run before it), which is what
a rate that settles at the end looks like and is the case for dropout next.

Dropout 0.1 costs loss at 3000 steps on the complete works, with or without the
schedule: the run sees the 4.2M training characters about 5.8 times, which is
not enough to overfit, so regularising only slows it. The train/val gap does
shrink (about 0.04, against 0.074 for the schedule alone). Dropout is for runs
that overfit, such as tiny Shakespeare in the nanoGPT comparison, so its default
stays 0.

Gradient clipping at 1.0 on top of the schedule helps a little. The largest
norm per 300 steps of an unclipped schedule run (seed 1) was 1.98 for the first
300 steps, then 0.50 falling to 0.34, so a limit of 1.0 only acts early, in
the first few hundred steps. Seed for seed it gives 1.2966 against 1.3008 and 1.2966
against 1.2994. That is about 0.0035 over two runs with a seed noise of about
0.001, so it is a real but small gain at no cost in time. The unclipped run matches the schedule-only seed 1
loss (1.3008), and a test pins that the option off changes no weight. Clipping stays off by default until the combined recipe.

Weight decay 0.1 on the matrices and embedding tables (biases and LayerNorm
excluded, as in nanoGPT) gives 1.2994 and 1.2966 against 1.3008 and 1.2994 for
the schedule alone, seed for seed. The mean gain of 0.0021 is about the noise
on a two-seed difference (0.0012), so it is not a clear effect at 3000 steps,
where the model does not overfit. It is kept as an option, off by default.

Beta2 0.99 is the largest single gain after the schedule. The default 0.999
averages the squared gradient over about 1000 steps, which is slow to follow the
large early gradients; 0.99 follows them within about 100. Together with
clipping and decay it reaches 1.2896 (5 seeds, -0.0350 against the constant
rate baseline). That is only 0.0018 below beta2 alone, less than the separate
gains of clipping (-0.0035) and decay (-0.0021) would suggest, so the three
mostly address the same early instability.

## Context length

The same model and recipe (complete works, 3000 steps, 384 wide, 6 layers, 6
heads, characters) at several context lengths, with the batch scaled so every
step sees 8192 characters; only the context changes.

| Context | Batch | Seeds | Val loss | Spread | Seconds per run |
|---|---|---|---|---|---|
| 64 | 128 | 5 | 1.2896 | 0.0005 | 1336 |
| 128 | 64 | 2 | 1.2609 | 0.0028 | 1385 |
| 256 | 32 | 3 | 1.2493 | 0.0020 | 1523 |
| 512 | 16 | 2 | 1.2598 | 0.0069 | 2182 |
| 1024 | 8 | 2 | 1.3120 | 0.0029 | 2327 |

256 is the best: it beats 128 by 0.012, well over the spreads, and costs about
14% more time than 64. 512 is within noise of 256 but takes 43% longer. 1024 is
worse, most likely undertrained rather than a worse context, since it takes only
8 sequences per step for the same 3000 steps; a longer context needs more steps
and probably more data to show a gain.

## Byte-pair encoding against characters

Byte-level BPE vocabularies of 512 and 1024 tokens (merges learned on the
training text only) against the character tokenizer, on the same model, recipe,
data, 3000 steps and 32 sequences per step. The context is set in tokens so
that a window covers the same 256 characters: 131 tokens at 1.948 characters
per token (512) and 106 at 2.414 (1024). Loss is per character, since loss per
token is not comparable across tokenizers.

| Tokenizer | Context (tokens) | Seeds | Parameters | Val loss per character | Spread | Seconds per run |
|---|---|---|---|---|---|---|
| characters (77) | 256 | 3 | 10.80M | 1.2493 | 0.0020 | 1523 |
| BPE 512 | 131 | 3 | 11.08M | 1.2242 | 0.0031 | 695 |
| BPE 1024 | 106 | 3 | 11.47M | 1.2191 | 0.0029 | 593 |

Both vocabularies beat characters by 0.025 and 0.030 per character, far outside
the spreads, and train in under half the time, since a window of the same text
has about half as many tokens to attend over. The larger vocabulary adds 0.28M
and 0.67M parameters in the embedding and output layers. A BPE run of this model
loads and continues a prompt in Rust like its Python self (logits, ids and the
greedy continuation match).

### Vocabulary size

The same setup at larger vocabularies, with the context again set to cover about
256 characters. 512 and 1024 have three seeds, the rest two. The generalization
gap is the final validation loss minus the final training loss, per character.

| Vocabulary | Context (tokens) | Characters per token | Parameters | Val loss per character | Spread | Gap per character | Seconds per run |
|---|---|---|---|---|---|---|---|
| 512 | 131 | 1.947 | 11.08M | 1.2242 | 0.0031 | 0.150 | 695 |
| 1024 | 106 | 2.413 | 11.47M | 1.2191 | 0.0029 | 0.195 | 593 |
| 2048 | 91 | 2.814 | 12.25M | 1.2116 | 0.0009 | 0.214 | 513 |
| 4096 | 80 | 3.179 | 13.82M | 1.2106 | 0.0052 | 0.240 | 476 |
| 8192 | 73 | 3.496 | 16.97M | 1.2144 | 0.0004 | 0.267 | 486 |

Loss falls with vocabulary up to 2048, then flattens: 2048 and 4096 are within
one spread of each other, and 8192 is no better than either. The gains shrink
(0.005, 0.007, 0.001) and are themselves near the spreads (the 4096 seeds differ
by 0.005, so its mean is uncertain), while the gap between training
and validation loss grows at every step, so bigger vocabularies fit the training
text faster than they generalize. Every run is still at 3000 steps, about 5.8
epochs of 4.2M characters, so a larger vocabulary with more data or steps may
move this; a vocabulary of 2048 to 4096 is the current best at this budget.
Larger vocabularies also train slightly faster, since the context is shorter.

## More data: Elizabethan plays

The 6.04M characters of other Elizabethan and Jacobean plays in
`data/elizabethan/`, against Shakespeare's 4.26M, on the baseline (BPE 2048,
context 91, batch 32, 384 wide, 6 layers). Every arm learns its merges from both
corpora's training text, so one tokenizer serves them all, and is scored on
Shakespeare's validation file per character. Three seeds each; the gap is final
validation loss minus final training loss, per character.

| Arm | Steps | Val loss per character | Spread | Gap | Best step | Seconds per run |
|---|---|---|---|---|---|---|
| A: Shakespeare only | 3000 | 1.2146 | 0.0003 | 0.22 | 2700 to 3000 | 523 |
| A+: Shakespeare only, as many steps as C | 4000 | 1.2446 | 0.0007 | 0.36 | 2700 to 3000 | 745 |
| B: Shakespeare and Elizabethan mixed | 3000 | 1.2059 | 0.0016 | 0.07 | 3000 | 557 |
| C: pretrain on Elizabethan, then fine-tune on Shakespeare | 3000 + 1000 | 1.1930 | 0.0019 | 0.08 | 1000 | 592 + 179 |

C pretrains with `--data data/elizabethan/train.txt` (val loss on Shakespeare
1.4626 before fine-tuning) and fine-tunes with `--init-from`, 1000 steps at a peak
rate of 3e-4 with 50 warmup steps, each seed from its own pretrain. A seed 2
pretrain was interrupted by the machine sleeping, so its seconds are not a
measure.

A's merges come from both corpora, which costs 0.003 against the 1.2116 of the
vocabulary table, whose merges came from Shakespeare alone.

More steps on Shakespeare alone hurt (A+ is 0.030 worse than A, with a gap of
0.36): 3000 steps with a decay to 10% is already at the edge of overfitting the
4.26M characters. Extra data fixes this. Mixing it in beats A by 0.009 and
closes the gap to 0.07, and pretraining then fine-tuning is 0.013 better again,
0.022 under A, both several times the spreads. The fine-tune was still
improving at its last step in every seed, so its length and rate are not tuned.
The Elizabethan validation score is not reported.

## Tiny Shakespeare against nanoGPT

nanoGPT's character configuration (6 layers, 6 heads, width 384, context 256,
batch 64, 5000 steps, rate 1e-3 decaying to 1e-4 after 100 warmup steps,
dropout 0.2, clipping 1.0, decay 0.1, beta2 0.99) on its tiny Shakespeare file,
split 90/10 by `--data`. Its README reports a best validation loss of 1.4697.

| Seed | Final val loss (step 5000) | Best val loss (step) |
|---|---|---|
| 1 | 1.5786 | 1.4822 (2500) |
| 2 | 1.5646 | 1.4609 (2250) |
| mean | 1.5716 | 1.4716 |

The two measures differ because the model overfits this 1M character file:
validation loss bottoms out near step 2500 and then rises while the train loss
falls to 0.81. nanoGPT keeps the checkpoint with the best validation loss, so
its figure is the best one; ours is 1.4716 against 1.4697. The comparison is
close but not exact: folio scores fixed evenly spaced windows where nanoGPT
samples random ones, picking the best evaluation also selects on the validation
text, folio's output layer is untied and its vocabulary has 77 symbols against
65 (a handful of unused outputs), and folio keeps PyTorch's default initial
weights where nanoGPT uses small (0.02) ones. A run that
stops at the best step, or a larger dropout, is the next thing to try.

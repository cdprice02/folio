"""Train the transformer on the complete works and record the run.

Run with `python -m folio.train` from the repository root; `--help` lists the
model sizes you can choose. Losses are mean cross-entropy per token, in nats;
`folio.compare` also shows them per character. Data stays on the CPU and each
batch is moved to the model's device.
"""

import argparse
import dataclasses
import json
import math
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from folio.bpe import BYTE_TOKENS, BytePairTokenizer, train_merges
from folio.export import export, load
from folio.tokenizer import CharacterTokenizer, Tokenizer, build_vocabulary
from folio.transformer import ModelConfig, Transformer

# The leading share of the text used for training; the rest is held out.
TRAIN_FRACTION = 0.9

# The complete works, already split into training and validation files.
DEFAULT_DATA = Path("data/shakespeare/train.txt")
DEFAULT_VAL_DATA = Path("data/shakespeare/val.txt")


@dataclass(frozen=True)
class Config:
    """Settings that, with the code and data, determine a run."""

    data_path: Path
    seed: int
    device: str
    batch_size: int
    # Tokens per training example, and the transformer's context length.
    context_length: int
    learning_rate: float
    steps: int
    eval_interval: int
    eval_batches: int
    # Held-out text in its own file, or `None` to hold out the end of `data_path`.
    val_path: Path | None = None
    # Further training files, read after `data_path` and joined to it. They need
    # a `val_path`, since there is no single file to hold out the end of.
    more_data_paths: tuple[Path, ...] = ()
    # The files byte-pair merges are learned from, or empty to learn them from
    # the training text. Fixing them lets runs on different data share a
    # tokenizer, so their losses per token are comparable.
    tokenizer_paths: tuple[Path, ...] = ()
    # An exported run whose weights and tokenizer this run starts from, to
    # fine-tune it, or `None` to start from random weights.
    init_from: Path | None = None
    # The tokens of a byte-pair vocabulary (256 bytes plus merges), or `None`
    # for one token per character.
    vocab_size: int | None = None
    # The rate rises linearly from 0 to `learning_rate` over this many steps.
    warmup_steps: int = 0
    # After warmup the rate follows half a cosine down to this share of the
    # peak at the last step. 1.0 keeps the rate constant.
    min_lr_ratio: float = 1.0
    # The share of activations the model zeroes while training, never while scoring.
    dropout: float = 0.0
    # Gradients are scaled down to this global norm before each update, or left
    # alone when `None`. Their size is recorded either way.
    max_grad_norm: float | None = None
    # AdamW's decay and second-moment beta; the defaults are the library's.
    weight_decay: float = 0.01
    beta2: float = 0.999
    # Decay only the parameters with two or more dimensions (weight matrices and
    # embedding tables), not biases or LayerNorm parameters. Off decays every
    # parameter.
    decay_matrices_only: bool = False


def read_text(paths: list[Path] | tuple[Path, ...]) -> str:
    """Read the files and join them in order, breaking a line between any two."""
    text = ""
    for path in paths:
        if text and not text.endswith("\n"):
            text += "\n"
        text += path.read_text(encoding="utf-8")
    return text


def load_data(
    data_path: Path,
    val_path: Path | None = None,
    vocab_size: int | None = None,
    more_data_paths: tuple[Path, ...] = (),
    tokenizer_paths: tuple[Path, ...] = (),
    tokenizer: Tokenizer | None = None,
) -> tuple[Tokenizer, Tensor, Tensor]:
    """Return the tokenizer and the training and validation token IDs.

    With a `val_path`, the two files are the splits. Without one, the first
    `TRAIN_FRACTION` of `data_path` trains and the rest is held out. With
    `more_data_paths` the training text is the files joined in order, and a
    `val_path` is required.

    Without a `vocab_size` the tokenizer is characters, and its vocabulary
    covers every file read, so a character that only the validation text uses
    still encodes. With one, it is byte-pair encoding with that many tokens
    (256 bytes plus merges), learned from the text of `tokenizer_paths` if
    given, else from the training text alone, so that nothing is learned from
    the validation text. A given `tokenizer` is used as it is and nothing is
    learned, so a fine-tune keeps the tokenizer its weights were trained with.
    """
    if more_data_paths and val_path is None:
        raise ValueError("more training files need a validation file")
    text = read_text([data_path, *more_data_paths])
    if val_path is None:
        cut = int(len(text) * TRAIN_FRACTION)
        train_text, val_text = text[:cut], text[cut:]
    else:
        train_text, val_text = text, val_path.read_text(encoding="utf-8")

    if tokenizer is None:
        if vocab_size is None:
            paths = [
                p for p in [data_path, *more_data_paths, val_path] if p is not None
            ]
            tokenizer = CharacterTokenizer(build_vocabulary(paths))
        elif vocab_size < BYTE_TOKENS:
            raise ValueError(f"vocab_size must be at least {BYTE_TOKENS}, the bytes")
        else:
            merge_text = read_text(tokenizer_paths) if tokenizer_paths else train_text
            tokenizer = BytePairTokenizer(
                train_merges(merge_text, vocab_size - BYTE_TOKENS)
            )
    return (
        tokenizer,
        torch.tensor(tokenizer.encode(train_text)),
        torch.tensor(tokenizer.encode(val_text)),
    )


def require_same_model(found: ModelConfig, wanted: ModelConfig, source: Path) -> None:
    """Raise unless `found`, read from `source`, has the shape of `wanted`.

    Weights only fit a model of the same sizes, and a different context length
    would silently change what the learned positions mean.
    """
    differences = [
        f"{field.name} is {getattr(found, field.name)}, not "
        f"{getattr(wanted, field.name)}"
        for field in dataclasses.fields(ModelConfig)
        if getattr(found, field.name) != getattr(wanted, field.name)
    ]
    if differences:
        raise ValueError(
            f"{source} was trained with a different model: " + "; ".join(differences)
        )


def fine_tune_model(
    pretrained: Transformer,
    found: ModelConfig,
    wanted: ModelConfig,
    source: Path,
    dropout: float,
) -> Transformer:
    """Return a trainable model with the weights of `pretrained`, read from `source`.

    The copy has this run's `dropout`, not the one the weights were trained
    with, and is in training mode.
    """
    require_same_model(found, wanted, source)
    model = Transformer(wanted, dropout)
    model.load_state_dict(pretrained.state_dict())
    return model


def measure_characters_per_token(tokenizer: Tokenizer, ids: Tensor) -> float:
    """Return how many characters of text each token in `ids` stands for."""
    return len(tokenizer.decode(ids.tolist())) / len(ids)


def _windows(
    data: Tensor, starts: Tensor, context_length: int
) -> tuple[Tensor, Tensor]:
    """Cut an input and its shifted target (each `context_length` long) at each start."""
    x = torch.stack([data[start : start + context_length] for start in starts])
    y = torch.stack([data[start + 1 : start + context_length + 1] for start in starts])
    return x, y


def get_batch(
    data: Tensor, batch_size: int, context_length: int, generator: torch.Generator
) -> tuple[Tensor, Tensor]:
    """Sample random chunks of `data` as inputs (B, T) and targets (B, T).

    Each target is the token that follows the corresponding input.
    """
    starts = torch.randint(
        len(data) - context_length, (batch_size,), generator=generator
    )
    return _windows(data, starts, context_length)


def batch_loss(model: nn.Module, x: Tensor, y: Tensor) -> Tensor:
    """Return the model's mean cross-entropy over every position in the batch."""
    logits: Tensor = model(x)
    return F.cross_entropy(logits.flatten(0, 1), y.flatten())


@torch.no_grad()
def estimate_loss(model: nn.Module, data: Tensor, config: Config) -> float:
    """Return the loss on `data`, over the same windows every time.

    The windows do not overlap and are evenly spaced, at most `eval_batches`
    batches of them. Nothing here is random, so every seed and every run is
    scored on the same text and a difference in loss is a difference in models.
    """
    length = config.context_length
    if len(data) <= length:
        raise ValueError(f"need more than {length} tokens to score, got {len(data)}")

    was_training = model.training
    model.eval()

    starts = torch.arange(0, len(data) - length, length)
    limit = config.eval_batches * config.batch_size
    starts = starts[:: -(-len(starts) // limit)]

    total = 0.0
    for first in range(0, len(starts), config.batch_size):
        chunk = starts[first : first + config.batch_size]
        x, y = _windows(data, chunk, length)
        loss = batch_loss(model, x.to(config.device), y.to(config.device))
        total += loss.item() * len(chunk)

    model.train(was_training)

    return total / len(starts)


def learning_rate_at(step: int, config: Config) -> float:
    """Return the learning rate to use at `step` (counting from 0).

    The rate rises linearly from 0 to the peak over the warmup, so Adam's
    first, noisy steps stay small. It then follows half a cosine down to
    `min_lr_ratio * learning_rate` at step `steps`, and stays there after.
    With the defaults (no warmup, ratio 1.0) it is constant.
    """
    peak, warmup, steps = config.learning_rate, config.warmup_steps, config.steps
    if warmup >= steps:
        raise ValueError(f"warmup ({warmup}) must be shorter than the run ({steps})")
    if step < warmup:
        return peak * step / warmup

    progress = min((step - warmup) / (steps - warmup), 1.0)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    floor = config.min_lr_ratio * peak
    return floor + (peak - floor) * cosine


def parameter_groups(model: nn.Module, config: Config) -> list[dict[str, Any]]:
    """Split `model`'s parameters into the groups the optimizer is given.

    With `decay_matrices_only` off, every parameter is in one group that decays
    at `config.weight_decay`. With it on, the parameters with two or more
    dimensions decay and the rest (biases and LayerNorm parameters) do not.
    The embedding tables have two dimensions, so they decay too, as in nanoGPT.
    """
    parameters = list(model.parameters())
    if not config.decay_matrices_only:
        return [{"params": parameters, "weight_decay": config.weight_decay}]

    matrices = [p for p in parameters if p.ndim >= 2]
    others = [p for p in parameters if p.ndim < 2]
    groups = [
        {"params": matrices, "weight_decay": config.weight_decay},
        {"params": others, "weight_decay": 0.0},
    ]
    return [group for group in groups if group["params"]]


def _seeded(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


@dataclass(frozen=True)
class Evaluation:
    """The training and validation loss measured at one step."""

    step: int
    train_loss: float
    val_loss: float
    # The largest gradient norm, before any clipping, over the steps since the
    # previous evaluation; 0.0 at step 0, when there are none.
    peak_grad_norm: float = 0.0


def _evaluate(
    model: nn.Module,
    train_data: Tensor,
    val_data: Tensor,
    config: Config,
    step: int,
    peak_grad_norm: float,
) -> Evaluation:
    """Score `model` on both splits and print the losses."""
    train_loss, val_loss = (
        estimate_loss(model, split, config) for split in (train_data, val_data)
    )
    print(f"step {step:>5}: train {train_loss:.4f}, val {val_loss:.4f}")
    return Evaluation(step, train_loss, val_loss, peak_grad_norm)


def train(
    model: nn.Module, train_data: Tensor, val_data: Tensor, config: Config
) -> list[Evaluation]:
    """Train `model` in place and return its losses over the run.

    The model is scored every `eval_interval` steps and once more after the
    last step, so the final entry holds its final validation loss.
    """
    if config.max_grad_norm is not None and config.max_grad_norm <= 0:
        raise ValueError(f"max_grad_norm must be positive, got {config.max_grad_norm}")

    optimizer = torch.optim.AdamW(
        parameter_groups(model, config), config.learning_rate, betas=(0.9, config.beta2)
    )
    clip_norm = float("inf") if config.max_grad_norm is None else config.max_grad_norm

    train_gen = _seeded(config.seed)
    history = []
    peak_grad_norm = 0.0

    for step in range(config.steps):
        rate = learning_rate_at(step, config)
        for group in optimizer.param_groups:
            group["lr"] = rate
        if step % config.eval_interval == 0:
            history.append(
                _evaluate(model, train_data, val_data, config, step, peak_grad_norm)
            )
            peak_grad_norm = 0.0

        x, y = get_batch(
            train_data, config.batch_size, config.context_length, train_gen
        )
        x = x.to(config.device)
        y = y.to(config.device)
        loss = batch_loss(model, x, y)
        optimizer.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        # Returns the norm from before the gradients were scaled down.
        step_grad_norm = nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        peak_grad_norm = max(peak_grad_norm, float(step_grad_norm))
        optimizer.step()

    history.append(
        _evaluate(model, train_data, val_data, config, config.steps, peak_grad_norm)
    )
    return history


def _git(*args: str) -> str:
    result = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
    return result.stdout.strip()


def write_run(
    config: Config,
    model_config: ModelConfig,
    history: list[Evaluation],
    seconds: float,
    sample: str,
    parameters: int,
    characters_per_token: float,
    directory: Path = Path("runs"),
) -> Path:
    """Write the record described in `runs/README.md` and return its path."""
    now = datetime.now(UTC)
    tokens_seen = config.steps * config.batch_size * config.context_length
    record = {
        "config": asdict(config),
        "model_config": asdict(model_config),
        "git_commit": _git("rev-parse", "HEAD"),
        # Uncommitted changes mean the commit alone cannot reproduce the run.
        # Other runs' records do not count, so a sweep needs no commits between
        # its runs.
        "uncommitted_changes": bool(
            _git("status", "--porcelain", "--", ".", ":(exclude)runs")
        ),
        "seed": config.seed,
        # Losses scored differently are not comparable; older records have no
        # such field and were scored on random windows.
        "evaluation": "fixed windows",
        # Losses are per token; dividing by this gives loss per character,
        # which stays comparable between tokenizers.
        "characters_per_token": characters_per_token,
        "val_loss": history[-1].val_loss,
        "history": [asdict(evaluation) for evaluation in history],
        "seconds": seconds,
        "parameters": parameters,
        "tokens_seen": tokens_seen,
        "tokens_per_second": tokens_seen / seconds,
        "sample": sample,
    }
    path = directory / f"{now:%Y%m%dT%H%M%SZ}.json"
    path.write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def _clip_limit(text: str) -> float | None:
    """Read `--max-grad-norm`: a positive number, or "none" to leave gradients alone."""
    return None if text.lower() == "none" else float(text)


def _vocabulary(text: str) -> int | None:
    """Read `--vocab-size`: a byte-pair size, or "characters" for one token each."""
    return None if text.lower() == "characters" else int(text)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the options to train with.

    The defaults are the baseline measured in `runs/README.md`: the 10M model
    on a byte-pair vocabulary of 2048, with the training recipe. `Config`'s own
    defaults stay the old neutral values, because `folio.compare` reads them for
    records written before those fields existed.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embed-dim", type=int, default=384)
    parser.add_argument("--num-heads", type=int, default=6)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument(
        "--context-length",
        type=int,
        default=91,
        help="tokens per window; 91 covers about 256 characters at a vocabulary "
        "of 2048, so rescale it with the vocabulary",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--eval-interval", type=int, default=300)
    parser.add_argument(
        "--data",
        type=Path,
        nargs="+",
        help="training text, or several files joined in order (which need "
        "--val-data); with one file and no --val-data its last tenth is held out",
    )
    parser.add_argument(
        "--tokenizer-data",
        type=Path,
        nargs="+",
        default=(),
        help="files to learn byte-pair merges from, to share a tokenizer "
        "between runs on different data; default is the training text",
    )
    parser.add_argument(
        "--val-data", type=Path, help="validation text, used with --data"
    )
    parser.add_argument(
        "--vocab-size",
        type=_vocabulary,
        default=2048,
        help='byte-pair vocabulary size, at least 256; "characters" gives one '
        "token per character",
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        help="an exported run to fine-tune: its weights and tokenizer are used, "
        "--vocab-size and --tokenizer-data are ignored, and the model options "
        "must match it",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--max-grad-norm",
        type=_clip_limit,
        default=1.0,
        help='clip gradients to this global norm; "none" leaves them alone',
    )
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--beta2", type=float, default=0.99)
    parser.add_argument(
        "--decay-matrices-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="decay weight matrices and embeddings, not biases or LayerNorm",
    )
    parser.add_argument("--warmup-steps", type=int, default=150)
    parser.add_argument(
        "--min-lr-ratio",
        type=float,
        default=0.1,
        help="share of the peak rate left at the last step; 1.0 is constant",
    )
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="record the run without saving its weights, for seed sweeps",
    )
    args = parser.parse_args(argv)
    if args.val_data is not None and args.data is None:
        parser.error("--val-data needs --data")
    if args.data is not None and len(args.data) > 1 and args.val_data is None:
        parser.error("several --data files need --val-data")
    return args


def data_paths(args: argparse.Namespace) -> tuple[Path, Path | None]:
    """Return the first training file and the validation file, or `None` to hold out.

    With no options this is the complete works. A `--data` of its own is
    one file to split, so it is never paired with the complete works' validation
    text, which would score a different corpus.
    """
    if args.data is None:
        return DEFAULT_DATA, DEFAULT_VAL_DATA
    return args.data[0], args.val_data


def main() -> None:
    """Train the transformer on the complete works and record the run."""
    args = parse_args()
    data_path, val_path = data_paths(args)
    config = Config(
        data_path=data_path,
        val_path=val_path,
        more_data_paths=tuple(args.data[1:]) if args.data else (),
        tokenizer_paths=tuple(args.tokenizer_data),
        init_from=args.init_from,
        vocab_size=args.vocab_size,
        seed=args.seed,
        device="mps",
        batch_size=args.batch_size,
        context_length=args.context_length,
        learning_rate=args.learning_rate,
        steps=args.steps,
        eval_interval=args.eval_interval,
        eval_batches=100,
        warmup_steps=args.warmup_steps,
        min_lr_ratio=args.min_lr_ratio,
        dropout=args.dropout,
        max_grad_norm=args.max_grad_norm,
        weight_decay=args.weight_decay,
        beta2=args.beta2,
        decay_matrices_only=args.decay_matrices_only,
    )
    # Seeds the model's initial weights and the sampling.
    torch.manual_seed(config.seed)

    start: Transformer | None = None
    start_config: ModelConfig | None = None
    start_tokenizer: Tokenizer | None = None
    if config.init_from is not None:
        start, start_config, start_tokenizer = load(config.init_from)

    tokenizer, train_data, val_data = load_data(
        config.data_path,
        config.val_path,
        config.vocab_size,
        config.more_data_paths,
        config.tokenizer_paths,
        start_tokenizer,
    )
    if start_tokenizer is not None:
        # The recorded vocabulary is the one the run used, not the option's.
        config = dataclasses.replace(
            config,
            vocab_size=None
            if isinstance(tokenizer, CharacterTokenizer)
            else len(tokenizer),
        )

    model_config = ModelConfig(
        vocab_size=len(tokenizer),
        context_length=config.context_length,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
    )
    if start is not None and start_config is not None and config.init_from is not None:
        model = fine_tune_model(
            start, start_config, model_config, config.init_from, config.dropout
        )
    else:
        model = Transformer(model_config, config.dropout)
    model.to(config.device)

    started = time.perf_counter()
    history = train(model, train_data, val_data, config)
    seconds = time.perf_counter() - started

    ids = model.generate(tokenizer.encode("\n"), 500)
    sample = "".join(tokenizer.decode_stream(ids))
    print(sample)
    parameters = sum(p.numel() for p in model.parameters())
    record_path = write_run(
        config,
        model_config,
        history,
        seconds,
        sample,
        parameters,
        measure_characters_per_token(tokenizer, val_data),
    )
    if not args.no_export:
        export(model, model_config, tokenizer, record_path.with_suffix(""))
    print(f"run record: {record_path}")


if __name__ == "__main__":
    main()

"""Train the bigram model on tiny Shakespeare and record the run.

Run with `python -m folio.train` from the repository root. Losses are mean
cross-entropy per character, in nats. Data stays on the CPU and each batch is
moved to the model's device.
"""

import json
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn, tensor

from folio.bigram import Bigram
from folio.tokenizer import Vocabulary, build_vocabulary, decode, encode


@dataclass(frozen=True)
class Config:
    """Settings that, with the code and data, determine a run."""

    data_path: Path
    seed: int
    device: str
    batch_size: int
    # Tokens per training example; the model's own context length may be shorter.
    block_size: int
    learning_rate: float
    steps: int
    eval_interval: int
    eval_batches: int


def load_data(path: Path) -> tuple[Vocabulary, Tensor]:
    """Return the vocabulary of the file at `path` and the file as token IDs."""
    vocabulary = build_vocabulary([path])
    encoded = encode(path.read_text(encoding="utf-8"), vocabulary)
    return (vocabulary, tensor(encoded))


def get_batch(
    data: Tensor, batch_size: int, block_size: int, generator: torch.Generator
) -> tuple[Tensor, Tensor]:
    """Sample random chunks of `data` as inputs (B, T) and targets (B, T).

    Each target is the token that follows the corresponding input.
    """
    starts = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    x = torch.stack([data[start : start + block_size] for start in starts])
    y = torch.stack([data[start + 1 : start + block_size + 1] for start in starts])
    return x, y


def batch_loss(model: nn.Module, x: Tensor, y: Tensor) -> Tensor:
    """Return the model's mean cross-entropy over every position in the batch."""
    logits: Tensor = model(x)
    y_pred = logits.flatten(0, 1)
    y = y.flatten()
    return F.cross_entropy(y_pred, y)


@torch.no_grad()
def estimate_loss(
    model: nn.Module, data: Tensor, config: Config, generator: torch.Generator
) -> float:
    """Return the loss on `data`, averaged over `eval_batches` random batches."""
    model.eval()

    losses = torch.zeros(config.eval_batches)
    for batch in range(config.eval_batches):
        x, y = get_batch(
            data, config.batch_size, config.block_size, generator=generator
        )
        x = x.to(config.device)
        y = y.to(config.device)
        losses[batch] = batch_loss(model, x, y).item()

    model.train()

    return losses.mean().item()


def train(
    model: nn.Module, train_data: Tensor, val_data: Tensor, config: Config
) -> float:
    """Train `model` in place and return its final validation loss."""
    optimizer = torch.optim.AdamW(model.parameters(), config.learning_rate)

    train_gen = torch.Generator()
    train_gen.manual_seed(config.seed)

    for step in range(config.steps):
        if step % config.eval_interval == 0:
            # A fresh, equally seeded generator scores the same batches each
            # time and leaves the training batches undisturbed.
            train_loss, val_loss = (
                estimate_loss(
                    model, split, config, torch.Generator().manual_seed(config.seed)
                )
                for split in (train_data, val_data)
            )
            print(f"step {step:>5}: train {train_loss:.4f}, val {val_loss:.4f}")

        x, y = get_batch(train_data, config.batch_size, config.block_size, train_gen)
        x = x.to(config.device)
        y = y.to(config.device)
        loss = batch_loss(model, x, y)
        optimizer.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()

    val_gen = torch.Generator()
    val_gen.manual_seed(config.seed)
    val_loss = estimate_loss(model, val_data, config, val_gen)
    print(f"step {config.steps:>5}: val {val_loss:.4f}")
    return val_loss


def _git(*args: str) -> str:
    result = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
    return result.stdout.strip()


def write_run(
    config: Config,
    val_loss: float,
    seconds: float,
    sample: str,
    directory: Path = Path("runs"),
) -> Path:
    """Write the record described in `runs/README.md` and return its path."""
    now = datetime.now(UTC)
    record = {
        "config": asdict(config),
        "git_commit": _git("rev-parse", "HEAD"),
        # Uncommitted changes mean the commit alone cannot reproduce the run.
        "uncommitted_changes": bool(_git("status", "--porcelain")),
        "seed": config.seed,
        "val_loss": val_loss,
        "seconds": seconds,
        "sample": sample,
    }
    path = directory / f"{now:%Y%m%dT%H%M%SZ}.json"
    path.write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def main() -> None:
    """Train the bigram model on tiny Shakespeare and record the run."""
    config = Config(
        data_path=Path("data/tinyshakespeare/input.txt"),
        seed=42,
        device="mps",
        batch_size=128,
        block_size=1,
        learning_rate=1e-2,
        steps=3000,
        eval_interval=300,
        eval_batches=100,
    )
    # Seeds the model's initial weights and the sampling.
    torch.manual_seed(config.seed)

    vocabulary, data = load_data(config.data_path)

    TRAIN_VAL_SPLIT = 0.9
    split_idx = int(len(data) * TRAIN_VAL_SPLIT)
    train_data, val_data = data[:split_idx], data[split_idx:]

    model = Bigram(len(vocabulary))
    model.to(config.device)

    started = time.perf_counter()
    val_loss = train(model, train_data, val_data, config)
    seconds = time.perf_counter() - started

    newline = torch.tensor([encode("\n", vocabulary)], device=config.device)
    sample = decode(model.generate(newline, 500)[0].tolist(), vocabulary)
    print(sample)
    print(f"run record: {write_run(config, val_loss, seconds, sample)}")


if __name__ == "__main__":
    main()

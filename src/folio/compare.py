"""Print a table of recorded runs, grouping the ones that differ only by seed.

Run with `python -m folio.compare` to read `runs/*.json`. Runs on different
data are not comparable, so filter with `--data` (a part of the data path).
Losses are mean cross-entropy in nats, per token (`val loss`) and per character
(`loss/char`, the loss per token divided by the characters per token, which is 1
for the character tokenizer). Compare tokenizers by the per-character loss. The
spread is the sample standard deviation over seeds, in tokens, the number to
compare a difference against.
"""

import argparse
import dataclasses
import json
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from folio.train import Config

RUNS = Path("runs")
# Settings that change from run to run without changing what was run.
SEED_FIELDS = {"seed"}


@dataclass(frozen=True)
class Group:
    """Runs that share every setting except the seed."""

    settings: dict[str, Any]
    seeds: list[int]
    val_losses: list[float]
    parameters: int | None
    seconds: float
    characters_per_token: float = 1.0

    @property
    def mean(self) -> float:
        """The average validation loss over the seeds."""
        return statistics.mean(self.val_losses)

    @property
    def mean_per_character(self) -> float:
        """The average validation loss per character of text."""
        return self.mean / self.characters_per_token

    @property
    def spread(self) -> float | None:
        """The standard deviation over the seeds, or `None` for a single run."""
        if len(self.val_losses) < 2:
            return None
        return statistics.stdev(self.val_losses)


def load_runs(directory: Path = RUNS) -> list[dict[str, Any]]:
    """Read every run record (`<stamp>.json`) in `directory`, oldest first."""
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(directory.glob("*.json"))
    ]


def flatten(settings: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Turn nested settings into dotted names, such as `model_config.embed_dim`."""
    flat: dict[str, Any] = {}
    for name, value in settings.items():
        if isinstance(value, dict):
            flat.update(flatten(value, f"{prefix}{name}."))
        else:
            flat[f"{prefix}{name}"] = value
    return flat


def _config_defaults() -> dict[str, Any]:
    """The default of every `Config` field that has one."""
    return {
        field.name: field.default
        for field in dataclasses.fields(Config)
        if field.default is not dataclasses.MISSING
    }


def _settings(record: dict[str, Any]) -> dict[str, Any]:
    # A record from before a setting existed ran with that setting's default.
    config = _config_defaults() | record["config"]
    config = {k: v for k, v in config.items() if k not in SEED_FIELDS}
    return flatten(
        {
            "config": config,
            "model_config": record.get("model_config", {}),
            "evaluation": record.get("evaluation", "random windows"),
        }
    )


def group_runs(records: list[dict[str, Any]]) -> list[Group]:
    """Group runs that differ only by seed, best average validation loss first."""
    by_settings: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_settings[json.dumps(_settings(record), sort_keys=True)].append(record)

    groups = [
        Group(
            settings=_settings(runs[0]),
            seeds=[run["seed"] for run in runs],
            val_losses=[run["val_loss"] for run in runs],
            parameters=runs[0].get("parameters"),
            seconds=statistics.mean(run["seconds"] for run in runs),
            characters_per_token=runs[0].get("characters_per_token", 1.0),
        )
        for runs in by_settings.values()
    ]
    return sorted(groups, key=lambda group: group.mean)


def differences(groups: list[Group]) -> list[str]:
    """Name the settings that are not the same in every group."""
    if not groups:
        return []
    names = groups[0].settings.keys()
    return [
        name
        for name in names
        if len({json.dumps(group.settings.get(name)) for group in groups}) > 1
    ]


def table(groups: list[Group]) -> str:
    """Format the groups as aligned text, one row per group."""
    varying = differences(groups)
    header = [
        *(
            name.removeprefix("model_config.").removeprefix("config.")
            for name in varying
        ),
        "params",
        "seeds",
        "val loss",
        "loss/char",
        "spread",
        "seconds",
    ]
    rows = [
        [
            *(str(group.settings.get(name)) for name in varying),
            "-" if group.parameters is None else f"{group.parameters / 1e6:.2f}M",
            str(len(group.seeds)),
            f"{group.mean:.4f}",
            f"{group.mean_per_character:.4f}",
            "-" if group.spread is None else f"{group.spread:.4f}",
            f"{group.seconds:.0f}",
        ]
        for group in groups
    ]
    widths = [max(len(line[i]) for line in [header, *rows]) for i in range(len(header))]
    return "\n".join(
        "  ".join(cell.rjust(width) for cell, width in zip(line, widths, strict=True))
        for line in [header, *rows]
    )


def main() -> None:
    """Print the comparison table for the recorded runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--data", help="only runs whose data path contains this")
    args = parser.parse_args()

    records = load_runs(args.runs)
    if args.data:
        records = [r for r in records if args.data in str(r["config"]["data_path"])]
    print(table(group_runs(records)))


if __name__ == "__main__":
    main()

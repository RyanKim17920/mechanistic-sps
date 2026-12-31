"""The run registry, runs.yaml, for the analysis scripts (light: no torch import)."""
from __future__ import annotations

from pathlib import Path

import yaml

RUNS = yaml.safe_load((Path(__file__).resolve().parent / "runs.yaml").read_text())


def mean_runs(arm: str) -> list[str]:
    """The runs a mean over the arm's seeds uses (the seed rule in runs.yaml)."""
    a = RUNS["arms"][arm]
    return a.get("mean_seeds", a["seeds"])[:RUNS["n_mean_seeds"]]

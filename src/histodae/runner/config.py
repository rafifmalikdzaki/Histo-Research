"""Load and validate a runner YAML config."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

RUN_STAGES: tuple[str, ...] = ("train", "extract", "cluster", "evaluate")

_DEFAULTS: dict[str, Any] = {
    "name": "run",
    "seed": 42,
    "dataset": "hepar",
    "model": "dae_kan_attention",
    "data_root": "data/processed",
    "output_root": "outputs/runs",
    "stages": list(RUN_STAGES),
    "train": {
        "max_epochs": 30,
        "batch_size": 8,
        "fast_mode": False,
        "cluster_weight": 0.0,
        "latent_dim": 128,
        "n_clusters": 5,
        "cluster_warmup_epochs": 5,
        "analysis_freq": 200,
        "epoch_viz": "dump",
        "no_cuda": False,
    },
    "extract": {
        "phase": "test",
        "batch_size": 32,
    },
    "cluster": {
        "k": 6,
        "methods": ["kmeans"],
        "normalize": "standardize_l2",
        "base_dir": "auto_analysis",
    },
    "evaluate": {
        "baseline": "baseline",
        "run_tests": False,
        "base_dir": "outputs",
    },
}


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


@dataclass
class RunConfig:
    """Resolved runner configuration."""

    name: str
    seed: int
    dataset: str
    model: str
    data_root: str
    output_root: str
    stages: list[str]
    train: dict[str, Any] = field(default_factory=dict)
    extract: dict[str, Any] = field(default_factory=dict)
    cluster: dict[str, Any] = field(default_factory=dict)
    evaluate: dict[str, Any] = field(default_factory=dict)
    source_path: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "seed": self.seed,
            "dataset": self.dataset,
            "model": self.model,
            "data_root": self.data_root,
            "output_root": self.output_root,
            "stages": list(self.stages),
            "train": dict(self.train),
            "extract": dict(self.extract),
            "cluster": dict(self.cluster),
            "evaluate": dict(self.evaluate),
        }


def load_run_config(path: str | Path) -> RunConfig:
    """Load a runner YAML file and fill documented defaults."""
    config_path = Path(path)
    raw = yaml.safe_load(config_path.read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Runner config {config_path} must be a mapping")
    merged = _merge(_DEFAULTS, raw)
    stages = [str(stage) for stage in merged["stages"]]
    unknown = [stage for stage in stages if stage not in RUN_STAGES]
    if unknown:
        raise ValueError(f"Unknown runner stages {unknown}; expected {list(RUN_STAGES)}")
    return RunConfig(
        name=str(merged["name"]),
        seed=int(merged["seed"]),
        dataset=str(merged["dataset"]),
        model=str(merged["model"]),
        data_root=str(merged["data_root"]),
        output_root=str(merged["output_root"]),
        stages=stages,
        train=dict(merged["train"]),
        extract=dict(merged["extract"]),
        cluster=dict(merged["cluster"]),
        evaluate=dict(merged["evaluate"]),
        source_path=str(config_path),
    )


__all__ = ["RUN_STAGES", "RunConfig", "load_run_config"]

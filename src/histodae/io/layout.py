"""Documented on-disk layout for datasets, runs, and paper evidence.

Training writes a config snapshot under ``outputs/``. The live run that
extraction and clustering consume is created by the in-training analyzer
under ``auto_analysis/``. Aggregated paper artifacts land in ``results/``,
``figures/``, and ``tables/``.
"""

from __future__ import annotations

from pathlib import Path

DATA_ROOT = Path("data/processed")
CONFIG_ROOT = Path("outputs")
RUN_ROOT = Path("auto_analysis")
RESULTS_ROOT = Path("results")
FIGURES_ROOT = Path("figures")
TABLES_ROOT = Path("tables")
LOGS_ROOT = Path("logs")

RUN_SUBDIRS: tuple[str, ...] = (
    "checkpoints",
    "embeddings",
    "metrics",
    "visualizations",
    "configs",
    "logs",
)


def run_dir(name: str, root: Path | str = RUN_ROOT) -> Path:
    """Return ``<run-root>/<name>``."""
    return Path(root) / name


def run_artifact(name: str, kind: str, root: Path | str = RUN_ROOT) -> Path:
    """Return a documented subdirectory inside a run."""
    if kind not in RUN_SUBDIRS:
        raise ValueError(f"Unknown run artifact {kind!r}; expected one of {RUN_SUBDIRS}")
    return run_dir(name, root) / kind


__all__ = [
    "CONFIG_ROOT",
    "DATA_ROOT",
    "FIGURES_ROOT",
    "LOGS_ROOT",
    "RESULTS_ROOT",
    "RUN_ROOT",
    "RUN_SUBDIRS",
    "TABLES_ROOT",
    "run_artifact",
    "run_dir",
]

"""Write the provenance record that lets a runner invocation be recreated."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from histodae.runner.config import RunConfig
from histodae.utils.provenance import data_fingerprint, git_commit, write_run_manifest
from histodae.utils.seeding import set_seed


def run_directory(config: RunConfig) -> Path:
    """Return ``<output_root>/<name>``."""
    return Path(config.output_root) / config.name


def write_resolved_config(run_dir: Path, config: RunConfig) -> Path:
    path = run_dir / "config.resolved.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config.as_dict(), sort_keys=False))
    return path


def write_outputs_index(run_dir: Path, outputs: dict[str, Any]) -> Path:
    path = run_dir / "outputs.json"
    path.write_text(json.dumps(outputs, indent=2, default=str) + "\n")
    return path


def record_run_start(config: RunConfig, split_csvs: list[Path] | None = None) -> Path:
    """Create the run directory and write seed, config, and provenance."""
    set_seed(config.seed)
    run_dir = run_directory(config)
    run_dir.mkdir(parents=True, exist_ok=True)
    write_resolved_config(run_dir, config)
    write_run_manifest(
        run_dir,
        seed=config.seed,
        model_name=config.model,
        dataset=config.dataset,
        hyperparameters=config.as_dict(),
        split_csvs=split_csvs,
    )
    provenance = {
        "started_at": datetime.now().isoformat(),
        "seed": config.seed,
        "git_commit": git_commit(),
        "config_source": config.source_path,
        "stages": list(config.stages),
        "data": data_fingerprint(split_csvs),
        "status": "started",
    }
    (run_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return run_dir


def record_run_finish(run_dir: Path, outputs: dict[str, Any], status: str) -> None:
    provenance_path = run_dir / "provenance.json"
    provenance: dict[str, Any] = {}
    if provenance_path.is_file():
        provenance = json.loads(provenance_path.read_text())
    provenance["finished_at"] = datetime.now().isoformat()
    provenance["status"] = status
    provenance["outputs"] = outputs
    provenance_path.write_text(json.dumps(provenance, indent=2, default=str) + "\n")
    write_outputs_index(run_dir, outputs)


__all__ = [
    "record_run_finish",
    "record_run_start",
    "run_directory",
    "write_outputs_index",
    "write_resolved_config",
]

"""Dispatch training, extraction, clustering, and evaluation from a config."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from histodae.data.datasets import canonical_dataset_name, split_csv_path
from histodae.runner.config import RunConfig, load_run_config
from histodae.runner.record import record_run_finish, record_run_start, run_directory


def _split_csvs(config: RunConfig) -> list[Path]:
    root = Path(config.data_root)
    dataset = canonical_dataset_name(config.dataset)
    paths = [
        split_csv_path("train", dataset, root),
        split_csv_path("test", dataset, root),
    ]
    return [path for path in paths if path.exists()]


def _train_argv(config: RunConfig) -> list[str]:
    train = config.train
    argv = [
        "--model-name",
        config.model,
        "--dataset",
        config.dataset
        if config.dataset in {"hepar", "pannuke"}
        else _short_dataset(config.dataset),
        "--seed",
        str(config.seed),
        "--max-epochs",
        str(train["max_epochs"]),
        "--batch-size",
        str(train["batch_size"]),
        "--analysis-freq",
        str(train["analysis_freq"]),
        "--epoch-viz",
        str(train["epoch_viz"]),
        "--cluster-weight",
        str(train["cluster_weight"]),
        "--latent-dim",
        str(train["latent_dim"]),
        "--n-clusters",
        str(train["n_clusters"]),
        "--cluster-warmup-epochs",
        str(train["cluster_warmup_epochs"]),
    ]
    if train.get("fast_mode"):
        argv.append("--fast-mode")
    if train.get("no_cuda"):
        argv.append("--no-cuda")
    return argv


def _short_dataset(name: str) -> str:
    canonical = canonical_dataset_name(name)
    if canonical == "HeparUnifiedPNG":
        return "hepar"
    if canonical == "PANnuke":
        return "pannuke"
    raise ValueError(f"Runner dataset {name!r} is not a public train alias")


def _newest_run(base: Path, before: set[str]) -> Path | None:
    if not base.exists():
        return None
    new = [path for path in base.iterdir() if path.is_dir() and path.name not in before]
    if not new:
        return None
    return max(new, key=lambda path: path.stat().st_mtime)


def _find_checkpoint(run_dir: Path) -> Path | None:
    ckpt_dir = run_dir / "checkpoints"
    if not ckpt_dir.exists():
        return None
    ckpts = list(ckpt_dir.glob("*.ckpt"))
    if not ckpts:
        return None
    for key in ("last", "best"):
        for ckpt in ckpts:
            if key in ckpt.name.lower():
                return ckpt
    return max(ckpts, key=lambda path: path.stat().st_mtime)


def _call_stage(module_name: str, argv: list[str]) -> int:
    from importlib import import_module

    module = import_module(f"histodae.cli.{module_name}")
    code = module.main(argv)
    return int(code or 0)


def run_from_config(
    config: RunConfig,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute ``config.stages`` and record seeds, configs, and outputs.

    Training, extraction, clustering, and evaluation call the same stage
    entry points as ``histodae <stage>``, so DualAutoencoder behaviour stays
    on the existing path.
    """
    os.environ.setdefault("WANDB_MODE", "offline")
    run_dir = record_run_start(config, split_csvs=_split_csvs(config))
    outputs: dict[str, Any] = {
        "run_dir": str(run_dir),
        "seed": config.seed,
        "stages": {},
    }
    if dry_run:
        outputs["dry_run"] = True
        record_run_finish(run_dir, outputs, status="dry_run")
        return outputs

    live_run: Path | None = None
    auto_root = Path(str(config.cluster.get("base_dir", "auto_analysis")))

    try:
        if "train" in config.stages:
            before = {path.name for path in auto_root.iterdir()} if auto_root.exists() else set()
            code = _call_stage("train", _train_argv(config))
            live_run = _newest_run(auto_root, before)
            outputs["stages"]["train"] = {
                "exit_code": code,
                "run_dir": None if live_run is None else str(live_run),
            }
            if code != 0:
                raise RuntimeError(f"train stage failed with exit code {code}")

        if "extract" in config.stages:
            if live_run is None:
                recorded = config.extract.get("run_dir")
                live_run = Path(recorded) if recorded else None
            if live_run is None:
                raise RuntimeError("extract stage needs a training run directory")
            checkpoint = config.extract.get("checkpoint")
            ckpt = Path(checkpoint) if checkpoint else _find_checkpoint(live_run)
            if ckpt is None:
                raise RuntimeError(f"no checkpoint found in {live_run}")
            argv = [
                "--model-name",
                config.model,
                "--dataset",
                canonical_dataset_name(config.dataset),
                "--phase",
                str(config.extract.get("phase", "test")),
                "--checkpoint",
                str(ckpt),
                "--output-dir",
                str(live_run),
                "--image-root",
                config.data_root,
                "--batch-size",
                str(config.extract.get("batch_size", 32)),
            ]
            code = _call_stage("extract", argv)
            outputs["stages"]["extract"] = {
                "exit_code": code,
                "checkpoint": str(ckpt),
                "run_dir": str(live_run),
            }
            if code != 0:
                raise RuntimeError(f"extract stage failed with exit code {code}")

        if "cluster" in config.stages:
            cluster_out = run_dir / "clustering_metrics.csv"
            methods = config.cluster.get("methods", ["kmeans"])
            argv = [
                "--base-dir",
                str(config.cluster.get("base_dir", "auto_analysis")),
                "--k",
                str(config.cluster.get("k", 6)),
                "--normalize",
                str(config.cluster.get("normalize", "standardize_l2")),
                "--output",
                str(cluster_out),
                "--methods",
                *[str(method) for method in methods],
            ]
            if live_run is not None:
                argv.extend(["--model-filter", config.model])
            code = _call_stage("cluster", argv)
            outputs["stages"]["cluster"] = {
                "exit_code": code,
                "metrics": str(cluster_out),
            }
            if code != 0:
                raise RuntimeError(f"cluster stage failed with exit code {code}")

        if "evaluate" in config.stages:
            summary = run_dir / "summary_stats.csv"
            argv = [
                "--model",
                config.model,
                "--dataset",
                canonical_dataset_name(config.dataset),
                "--output",
                str(summary),
                "--base-dir",
                str(config.evaluate.get("base_dir", "outputs")),
                "--baseline",
                str(config.evaluate.get("baseline", "baseline")),
            ]
            if config.evaluate.get("run_tests"):
                argv.append("--run-tests")
            code = _call_stage("evaluate", argv)
            outputs["stages"]["evaluate"] = {
                "exit_code": code,
                "summary": str(summary),
            }
            if code != 0:
                raise RuntimeError(f"evaluate stage failed with exit code {code}")
    except Exception:
        record_run_finish(run_dir, outputs, status="failed")
        raise

    record_run_finish(run_dir, outputs, status="completed")
    return outputs


def recreate_run(run_dir: str | Path, *, dry_run: bool = False) -> dict[str, Any]:
    """Reload a recorded config and seed, then run again into a sibling directory."""
    recorded = Path(run_dir)
    config_path = recorded / "config.resolved.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"No recorded config at {config_path}")
    config = load_run_config(config_path)
    config.name = f"{config.name}-recreate"
    return run_from_config(config, dry_run=dry_run)


def planned_run_dir(config: RunConfig) -> Path:
    return run_directory(config)


__all__ = ["planned_run_dir", "recreate_run", "run_from_config"]

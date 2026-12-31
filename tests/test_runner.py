"""Config runner records seed, config, and outputs so a dry run can be recreated."""

from pathlib import Path

import yaml

from histodae.cli.run import main
from histodae.runner.config import load_run_config
from histodae.runner.dispatch import recreate_run, run_from_config


def _write_config(path: Path, output_root: Path) -> Path:
    payload = {
        "name": "unit-run",
        "seed": 123,
        "dataset": "hepar",
        "model": "baseline",
        "output_root": str(output_root),
        "stages": ["train", "extract", "cluster", "evaluate"],
    }
    path.write_text(yaml.safe_dump(payload))
    return path


def test_load_run_config_fills_defaults(tmp_path: Path):
    config_path = _write_config(tmp_path / "run.yaml", tmp_path / "runs")
    config = load_run_config(config_path)
    assert config.seed == 123
    assert config.train["max_epochs"] == 30
    assert config.cluster["normalize"] == "standardize_l2"


def test_dry_run_records_seed_config_and_provenance(tmp_path: Path):
    config_path = _write_config(tmp_path / "run.yaml", tmp_path / "runs")
    outputs = run_from_config(load_run_config(config_path), dry_run=True)
    run_dir = Path(outputs["run_dir"])
    assert (run_dir / "config.resolved.yaml").is_file()
    assert (run_dir / "manifest.json").is_file()
    assert (run_dir / "provenance.json").is_file()
    recorded = yaml.safe_load((run_dir / "config.resolved.yaml").read_text())
    assert recorded["seed"] == 123
    assert recorded["model"] == "baseline"
    provenance = (run_dir / "provenance.json").read_text()
    assert '"seed": 123' in provenance
    assert '"status": "dry_run"' in provenance


def test_recreate_reads_recorded_config(tmp_path: Path):
    config_path = _write_config(tmp_path / "run.yaml", tmp_path / "runs")
    first = run_from_config(load_run_config(config_path), dry_run=True)
    second = recreate_run(first["run_dir"], dry_run=True)
    recreate_dir = Path(second["run_dir"])
    assert recreate_dir.name == "unit-run-recreate"
    recorded = yaml.safe_load((recreate_dir / "config.resolved.yaml").read_text())
    assert recorded["seed"] == 123


def test_cli_dry_run(tmp_path: Path):
    config_path = _write_config(tmp_path / "run.yaml", tmp_path / "runs")
    assert main(["--config", str(config_path), "--dry-run"]) == 0
    assert (tmp_path / "runs" / "unit-run" / "config.resolved.yaml").is_file()

"""PANnuke configuration checks (pytest port of test_pannuke_config.py).

Needs the real data checkout under data/processed/; skips cleanly without it.
"""

from pathlib import Path

import pandas as pd
import pytest


def _require(path: str) -> Path:
    p = Path(path)
    if not p.exists():
        pytest.skip(f"needs data checkout: {path} not found")
    return p


def _pannuke_csv(subset: str) -> Path:
    canonical = Path(f"data/processed/{subset}_pannuke.csv")
    legacy = Path(f"data/processed/{subset}.csv")
    if canonical.exists():
        return canonical
    return _require(str(legacy))


def test_pannuke_csvs_and_images_present():
    train_df = pd.read_csv(_pannuke_csv("train"))
    test_df = pd.read_csv(_pannuke_csv("test"))
    assert len(train_df) > 0
    assert len(test_df) > 0

    pannuke_path = _require("data/processed/PANnuke")
    assert list(pannuke_path.glob("*.png")), "no PANnuke PNGs found"

    # Spot-check that CSV-listed files exist on disk.
    sample_files = train_df["Image"].head(5).tolist()
    missing = [f for f in sample_files if not (pannuke_path / f).exists()]
    assert not missing, f"{len(missing)} CSV-listed files missing: {missing[:3]}"


def test_training_script_configured_for_pannuke():
    script = _require("src/histodae/cli/train.py").read_text()
    assert "canonical_dataset_name" in script
    assert "--dataset" in script


def test_datasets_support_dataset_selection():
    content = _require("src/histodae/data/datasets.py").read_text()
    assert 'dataset_name: str = "HeparUnifiedPNG"' in content

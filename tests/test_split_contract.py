"""Public training uses the train/test CSVs that the data commands write."""

from pathlib import Path

from histodae.data.datasets import SPLIT_NAMES, canonical_dataset_name, split_csv_path


def test_split_contract_is_train_test():
    assert SPLIT_NAMES == ("train", "test")


def test_canonical_dataset_aliases():
    assert canonical_dataset_name("hepar") == "HeparUnifiedPNG"
    assert canonical_dataset_name("pannuke") == "PANnuke"
    assert canonical_dataset_name("HeparUnifiedPNG") == "HeparUnifiedPNG"


def test_split_csv_path_prefers_canonical_pannuke_name(tmp_path: Path):
    canonical = tmp_path / "train_pannuke.csv"
    legacy = tmp_path / "train.csv"
    canonical.write_text("Image,label\n")
    legacy.write_text("Image,label\n")
    assert split_csv_path("train", "pannuke", tmp_path) == canonical


def test_split_csv_path_falls_back_to_legacy_pannuke_name(tmp_path: Path):
    legacy = tmp_path / "test.csv"
    legacy.write_text("Image,label\n")
    assert split_csv_path("test", "PANnuke", tmp_path) == legacy


def test_training_script_uses_train_and_test_splits():
    script = Path("src/histodae/cli/train.py").read_text()
    assert "SPLIT_NAMES" in script
    assert "image_dataset(train_split" in script
    assert "image_dataset(eval_split" in script

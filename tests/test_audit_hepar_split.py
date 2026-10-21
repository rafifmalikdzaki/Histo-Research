"""Focused synthetic tests for the read-only `audit-hepar-split` command."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from histodae.cli import cli
from histodae.cli.audit_hepar_split import (
    audit_hepar_split,
    main,
    strip_magnification,
)

COLUMNS = ["Image", "specimen_id", "magnification", "label"]


def _write_csv(path: Path, rows: list[tuple]) -> Path:
    df = pd.DataFrame(rows, columns=COLUMNS)
    df.to_csv(path, index=False)
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _spec(sid: str, mag: int) -> tuple:
    image = f"{sid}_T00.png" if "_T" not in sid else sid
    return (image, sid, mag, 0)


def test_strip_magnification_removes_only_recognized_tokens():
    assert strip_magnification("Hepar-HFDA254X40-2") == "Hepar-HFDA254-2"
    assert strip_magnification("Hepar-HFDA25420X-2") == "Hepar-HFDA254-2"
    assert strip_magnification("Hepar-HFDA254100x-2") == "Hepar-HFDA254-2"
    # Non-magnification digits are untouched.
    assert strip_magnification("Hepar-HFDA254-2") == "Hepar-HFDA254-2"


def test_no_overlap(tmp_path):
    train = _write_csv(
        tmp_path / "train.csv",
        [_spec("Hepar-HFDA254X40-1", 40), _spec("Hepar-NDA5X20-1", 20)],
    )
    test = _write_csv(
        tmp_path / "test.csv",
        [_spec("Hepar-HFDA300X40-2", 40), _spec("Hepar-NDA8X20-2", 20)],
    )
    result = audit_hepar_split(train, test)
    assert result["exact_overlap"]["count"] == 0
    assert result["possible_cross_magnification_overlap"]["count"] == 0


def test_exact_overlap(tmp_path):
    train = _write_csv(tmp_path / "train.csv", [_spec("Hepar-HFDA254X40-1", 40)])
    test = _write_csv(tmp_path / "test.csv", [_spec("Hepar-HFDA254X40-1", 40)])
    result = audit_hepar_split(train, test)
    assert result["exact_overlap"]["count"] == 1
    row = result["exact_overlap"]["specimens"][0]
    assert row["specimen_id"] == "Hepar-HFDA254X40-1"
    assert row["train_magnifications"] == ["40"]
    assert row["test_magnifications"] == ["40"]
    # The identical id must not double-count as a candidate pair.
    assert result["possible_cross_magnification_overlap"]["count"] == 0


def test_cross_magnification_candidate(tmp_path):
    train = _write_csv(tmp_path / "train.csv", [_spec("Hepar-HFDA254X40-1", 40)])
    test = _write_csv(tmp_path / "test.csv", [_spec("Hepar-HFDA254X20-1", 20)])
    result = audit_hepar_split(train, test)
    assert result["exact_overlap"]["count"] == 0
    poss = result["possible_cross_magnification_overlap"]
    assert poss["count"] == 1
    candidate = poss["candidates"][0]
    assert candidate["candidate_parent_key"] == "Hepar-HFDA254-1"
    assert candidate["train_specimens"] == [
        {"specimen_id": "Hepar-HFDA254X40-1", "magnification": "40"}
    ]
    assert candidate["test_specimens"] == [
        {"specimen_id": "Hepar-HFDA254X20-1", "magnification": "20"}
    ]


def test_candidate_count_is_unique_parent_keys_not_pair_combinations(tmp_path):
    train = _write_csv(
        tmp_path / "train.csv",
        [
            _spec("Hepar-HFDA254X10-1", 10),
            _spec("Hepar-HFDA254X40-1", 40),
        ],
    )
    test = _write_csv(
        tmp_path / "test.csv",
        [_spec("Hepar-HFDA254X20-1", 20)],
    )
    result = audit_hepar_split(train, test)
    possible = result["possible_cross_magnification_overlap"]
    assert possible["count"] == 1
    candidate = possible["candidates"][0]
    assert candidate["candidate_parent_key"] == "Hepar-HFDA254-1"
    assert candidate["train_magnifications"] == ["10", "40"]
    assert candidate["test_magnifications"] == ["20"]
    assert len(candidate["train_specimens"]) == 2


def test_same_magnification_no_false_positive(tmp_path):
    # Same magnification but genuinely different parents -> must NOT be flagged.
    train = _write_csv(tmp_path / "train.csv", [_spec("Hepar-HFDA254X40-1", 40)])
    test = _write_csv(tmp_path / "test.csv", [_spec("Hepar-HFDA255X40-1", 40)])
    result = audit_hepar_split(train, test)
    assert result["exact_overlap"]["count"] == 0
    assert result["possible_cross_magnification_overlap"]["count"] == 0


@pytest.mark.parametrize("drop", ["specimen_id", "magnification"])
def test_missing_column_raises(tmp_path, drop):
    train = _write_csv(
        tmp_path / "train.csv", [_spec("Hepar-HFDA254X40-1", 40)]
    )
    test = _write_csv(
        tmp_path / "test.csv", [_spec("Hepar-HFDA254X20-1", 20)]
    )
    # Build a malformed CSV missing the requested column.
    bad = pd.read_csv(test).drop(columns=[drop])
    bad_path = tmp_path / "bad.csv"
    bad.to_csv(bad_path, index=False)
    with pytest.raises(ValueError, match="missing required column"):
        audit_hepar_split(train, bad_path)


def test_input_checksums_unchanged(tmp_path):
    train = _write_csv(
        tmp_path / "train.csv",
        [_spec("Hepar-HFDA254X40-1", 40), _spec("Hepar-NDA5X20-1", 20)],
    )
    test = _write_csv(
        tmp_path / "test.csv",
        [_spec("Hepar-HFDA254X20-1", 20), _spec("Hepar-NDA8X20-2", 20)],
    )
    before_train = _sha256(train)
    before_test = _sha256(test)

    main(["--train-csv", str(train), "--test-csv", str(test)])

    assert _sha256(train) == before_train
    assert _sha256(test) == before_test


def test_json_report_written(tmp_path):
    train = _write_csv(tmp_path / "train.csv", [_spec("Hepar-HFDA254X40-1", 40)])
    test = _write_csv(tmp_path / "test.csv", [_spec("Hepar-HFDA254X20-1", 20)])
    out = tmp_path / "report.json"
    main(["--train-csv", str(train), "--test-csv", str(test), "--output", str(out)])
    assert out.exists()
    payload = json.loads(out.read_text())
    assert payload["possible_cross_magnification_overlap"]["count"] == 1
    assert "does NOT establish biological specimen identity" in payload[
        "possible_cross_magnification_overlap"
    ]["note"]


def test_registered_under_data_group():
    data = cli.commands["data"]
    assert "audit-hepar-split" in data.commands

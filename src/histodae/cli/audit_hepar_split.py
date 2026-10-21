#!/usr/bin/env python3
"""
Read-only diagnostic: audit the Hepar train/test split for specimen leakage.

This command reconciles the train and test Hepar CSVs and reports two SEPARATE
overlap signals:

1. Exact parsed-ID overlap - identical ``specimen_id`` values present in
   BOTH train and test. This is an exact CSV-key collision. It is a split
   leakage signal if the parsed key is the correct biological grouping unit;
   this command does not establish that biological fact.
2. Possible cross-magnification candidate-parent overlap - a train specimen
   value and a test specimen value that become IDENTICAL after removing ONLY
   recognized magnification token(s). This flags specimen ids that *might* be
   the same biological specimen imaged at different magnifications.

Candidate-parent overlap does NOT establish biological specimen identity.
Filenames alone cannot prove two magnifications came from the same animal. It
is reported as a candidate/signal only - never as a confirmed duplicate, and
never as grounds to move a specimen or choose a new split.

The command is READ-ONLY: it never rewrites either input CSV, never assigns or
changes a split, and never uses labels to alter training. It prints to stdout,
or writes a separate JSON report when ``--output <path>`` is given.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from histodae.data.metadata import _MAG_RE

REQUIRED_COLUMNS = ("specimen_id", "magnification")

DEFAULT_TRAIN_CSV = "data/processed/train_hepar.csv"
DEFAULT_TEST_CSV = "data/processed/test_hepar.csv"

_CANDIDATE_NOTE = (
    "Candidate-parent overlap does NOT establish biological specimen identity: "
    "filenames alone cannot prove two magnifications came from the same animal."
)


def strip_magnification(specimen_id: str) -> str:
    """Remove ONLY the recognized magnification token(s) from a specimen id."""
    return _MAG_RE.sub("", specimen_id)


def load_hepar_csv(path: Path, role: str) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{role} Hepar CSV not found: {path}")
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"{role} Hepar CSV {path} missing required column(s): "
            f"{', '.join(missing)}"
        )
    return df


def _specimen_magnification_map(df: pd.DataFrame) -> dict[str, str]:
    mag_map: dict[str, str] = {}
    for sid, mag in zip(df["specimen_id"].astype(str), df["magnification"]):
        if sid not in mag_map:
            mag_map[sid] = "" if pd.isna(mag) else str(mag)
    return mag_map


def audit_hepar_split(train_csv, test_csv) -> dict:
    """Reconcile the Hepar train/test CSVs and return the audit result."""
    train = load_hepar_csv(train_csv, "train")
    test = load_hepar_csv(test_csv, "test")

    # Missing IDs are not an ID shared by every missing row.
    train = train.dropna(subset=["specimen_id"])
    test = test.dropna(subset=["specimen_id"])
    train_ids = set(train["specimen_id"].astype(str))
    test_ids = set(test["specimen_id"].astype(str))

    # 1. Exact overlap: the same parsed key appears in both CSVs. Whether
    #    that is biological leakage depends on the validity of the key.
    exact_overlap = []
    for sid in sorted(train_ids & test_ids):
        train_rows = train[train["specimen_id"].astype(str) == sid]
        test_rows = test[test["specimen_id"].astype(str) == sid]
        exact_overlap.append(
            {
                "specimen_id": sid,
                "train_magnifications": sorted(
                    {str(v) for v in train_rows["magnification"].dropna()}
                ),
                "test_magnifications": sorted(
                    {str(v) for v in test_rows["magnification"].dropna()}
                ),
                "train_tiles": int(len(train_rows)),
                "test_tiles": int(len(test_rows)),
            }
        )

    train_mag = _specimen_magnification_map(train)
    test_mag = _specimen_magnification_map(test)

    # 2. Possible cross-magnification candidate-parent overlap: two specimen ids
    #    that become identical after removing ONLY recognized magnification tokens.
    train_parents: dict[str, set[str]] = {}
    for sid in train_ids:
        train_parents.setdefault(strip_magnification(sid), set()).add(sid)
    test_parents: dict[str, set[str]] = {}
    for sid in test_ids:
        test_parents.setdefault(strip_magnification(sid), set()).add(sid)

    candidates = []
    for parent in sorted(set(train_parents) & set(test_parents)):
        train_specimens = sorted(
            (
                {"specimen_id": sid, "magnification": train_mag.get(sid, "")}
                for sid in train_parents[parent]
            ),
            key=lambda row: row["specimen_id"],
        )
        test_specimens = sorted(
            (
                {"specimen_id": sid, "magnification": test_mag.get(sid, "")}
                for sid in test_parents[parent]
            ),
            key=lambda row: row["specimen_id"],
        )
        train_mags = {row["magnification"] for row in train_specimens if row["magnification"]}
        test_mags = {row["magnification"] for row in test_specimens if row["magnification"]}
        cross_magnification = any(t != s for t in train_mags for s in test_mags)
        if cross_magnification:
            candidates.append(
                {
                    "candidate_parent_key": parent,
                    "train_specimens": train_specimens,
                    "test_specimens": test_specimens,
                    "train_magnifications": sorted(train_mags),
                    "test_magnifications": sorted(test_mags),
                }
            )

    return {
        "train_csv": str(train_csv),
        "test_csv": str(test_csv),
        "train_specimens": len(train_ids),
        "test_specimens": len(test_ids),
        "exact_overlap": {
            "count": len(exact_overlap),
            "specimens": exact_overlap,
        },
        "possible_cross_magnification_overlap": {
            "count": len(candidates),
            "candidates": candidates,
            "note": _CANDIDATE_NOTE,
        },
    }


def render_text(result: dict) -> str:
    lines = [
        "Hepar train/test split audit (READ-ONLY)",
        f"  train CSV: {result['train_csv']} "
        f"({result['train_specimens']} specimens)",
        f"  test  CSV: {result['test_csv']} "
        f"({result['test_specimens']} specimens)",
    ]

    exact = result["exact_overlap"]
    lines.append(f"\nExact parsed specimen-id overlap: {exact['count']}")
    for s in exact["specimens"]:
        lines.append(
            f"  - {s['specimen_id']} (train mag={s['train_magnifications']}, "
            f"test mag={s['test_magnifications']}; train tiles={s['train_tiles']}, "
            f"test tiles={s['test_tiles']})"
        )

    poss = result["possible_cross_magnification_overlap"]
    lines.append(
        f"\nPossible cross-magnification candidate-parent overlap: {poss['count']}"
    )
    for candidate in poss["candidates"]:
        lines.append(f"  - candidate_parent_key {candidate['candidate_parent_key']!r}")
        for row in candidate["train_specimens"]:
            lines.append(
                f"      train {row['specimen_id']!r} (mag={row['magnification']})"
            )
        for row in candidate["test_specimens"]:
            lines.append(
                f"      test  {row['specimen_id']!r} (mag={row['magnification']})"
            )
    lines.append(f"\nNOTE: {poss['note']}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit the Hepar train/test split for specimen leakage "
        "(read-only)."
    )
    parser.add_argument(
        "--train-csv",
        default=DEFAULT_TRAIN_CSV,
        help=f"Train Hepar CSV (default: {DEFAULT_TRAIN_CSV})",
    )
    parser.add_argument(
        "--test-csv",
        default=DEFAULT_TEST_CSV,
        help=f"Test Hepar CSV (default: {DEFAULT_TEST_CSV})",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to write a separate JSON report.",
    )
    args = parser.parse_args(argv)

    result = audit_hepar_split(args.train_csv, args.test_csv)

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n")
        print(f"Wrote JSON audit report to {out}")
    else:
        print(render_text(result), end="")

    return 0


if __name__ == "__main__":
    main()

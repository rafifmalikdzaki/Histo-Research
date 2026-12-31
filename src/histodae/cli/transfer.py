"""Inspect the public PanNuke <-> Hepar transfer directions."""

from __future__ import annotations

import argparse

from histodae.data.datasets import canonical_dataset_name, list_datasets

DIRECTIONS = (
    ("pannuke", "hepar"),
    ("hepar", "pannuke"),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="List public cross-dataset transfer directions (PanNuke and Hepar)."
    )
    parser.add_argument(
        "--source",
        choices=["pannuke", "hepar", "PANnuke", "HeparUnifiedPNG"],
        default=None,
        help="Optional source dataset.",
    )
    parser.add_argument(
        "--target",
        choices=["pannuke", "hepar", "PANnuke", "HeparUnifiedPNG"],
        default=None,
        help="Optional target dataset.",
    )
    args = parser.parse_args(argv)

    catalog = {entry["alias"]: entry for entry in list_datasets()}
    if args.source is None and args.target is None:
        print("Public datasets:")
        for entry in list_datasets():
            print(f"  {entry['alias']}\t{entry['directory']}\t{entry['role']}")
        print("Transfer directions:")
        for source, target in DIRECTIONS:
            print(f"  {source} -> {target}")
        print("Train on the source with histodae train --dataset <alias>.")
        print("Extract the target with histodae extract --dataset <directory>.")
        return 0

    if args.source is None or args.target is None:
        raise SystemExit("Pass both --source and --target, or neither.")

    source = canonical_dataset_name(args.source)
    target = canonical_dataset_name(args.target)
    source_alias = "pannuke" if source == "PANnuke" else "hepar"
    target_alias = "pannuke" if target == "PANnuke" else "hepar"
    if source_alias == target_alias:
        raise SystemExit("Source and target must be different public datasets.")

    print(f"source {source_alias} ({catalog[source_alias]['directory']})")
    print(f"target {target_alias} ({catalog[target_alias]['directory']})")
    print(f"histodae train --model-name dae_kan_attention --dataset {source_alias}")
    print(f"histodae extract --model-name dae_kan_attention --dataset {target} --phase test")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

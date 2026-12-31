"""List and load public external datasets and frozen encoders."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from histodae.data.datasets import list_datasets
from histodae.data.tggates import load_tggates_cache
from histodae.models.external import list_external_models, load_external_model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect public external datasets and local frozen encoders."
    )
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("list", help="Print datasets and external encoders.")

    tiles = sub.add_parser("tiles", help="Load a local Open TG-GATEs tile cache.")
    tiles.add_argument("--cache", type=Path, required=True)

    load = sub.add_parser("load", help="Load one available encoder from local weights.")
    load.add_argument("--model", required=True)
    load.add_argument("--weights", type=Path, required=True)
    load.add_argument(
        "--deps",
        type=Path,
        default=None,
        help="Optional directory that provides transformers or timm.",
    )

    args = parser.parse_args(argv)

    if args.action == "list":
        print("datasets")
        for entry in list_datasets():
            print(f"  {entry['alias']}\t{entry['directory']}\t{entry['role']}")
        print("  tggates\tlocal-cache\tOpen TG-GATEs tile cache")
        print("external models")
        for entry in list_external_models():
            print(f"  {entry['name']}\t{entry['status']}\t{entry['summary']}")
        return 0

    if args.action == "tiles":
        cache = load_tggates_cache(args.cache)
        tensor = cache.tensor()
        print(
            f"tggates slides={len(cache.panel)} tiles={len(cache)} "
            f"shape={tuple(cache.tiles.shape)} tensor={tuple(tensor.shape)}"
        )
        return 0

    try:
        model = load_external_model(args.model, args.weights, deps=args.deps)
    except (FileNotFoundError, ModuleNotFoundError, ValueError) as exc:
        print(exc)
        return 1
    tile = torch.rand(1, 3, 128, 128)
    with torch.no_grad():
        features = model(tile)
    print(f"loaded {args.model} features={tuple(features.shape)} device=cpu")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

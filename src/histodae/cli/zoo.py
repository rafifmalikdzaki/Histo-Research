"""List, describe, and load DualAutoencoder zoo variants."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from histodae.models.zoo import describe_model, list_models, load_model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect and load the histodae model zoo.")
    sub = parser.add_subparsers(dest="action", required=True)

    sub.add_parser("list", help="Print registered variant names.")

    show = sub.add_parser("show", help="Print one variant's axes and parameter count.")
    show.add_argument("name")

    load = sub.add_parser("load", help="Build a variant and optionally restore a checkpoint.")
    load.add_argument("--model-name", required=True)
    load.add_argument("--checkpoint", type=Path, default=None)
    load.add_argument("--device", default="cpu")

    args = parser.parse_args(argv)

    if args.action == "list":
        for name in list_models():
            print(name)
        return 0

    if args.action == "show":
        entry = describe_model(args.name)
        print(
            json.dumps(
                {
                    "name": entry.name,
                    "class": entry.cls.__name__,
                    "kan": entry.kan,
                    "bottleneck_attn": entry.bottleneck_attn,
                    "trailing_bam": entry.trailing_bam,
                    "parameters": entry.parameters,
                },
                indent=2,
            )
        )
        return 0

    model = load_model(args.model_name, checkpoint=args.checkpoint, device=args.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"loaded {args.model_name} params={n_params} device={args.device}")
    if args.checkpoint is not None:
        print(f"checkpoint {args.checkpoint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

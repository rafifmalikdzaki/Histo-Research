"""List and smoke-test public comparison models."""

from __future__ import annotations

import argparse

import torch

from histodae.models.baselines import BASELINE_MODELS, get_baseline, list_baselines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect public comparison models.")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("list", help="Print comparison-model names.")

    show = sub.add_parser("show", help="Print one comparison model's summary.")
    show.add_argument("name")

    smoke = sub.add_parser("smoke", help="Run one CPU forward pass on a dummy tile.")
    smoke.add_argument("--model", default="simclr", choices=list_baselines())
    smoke.add_argument(
        "--pretrained",
        action="store_true",
        help="Load ImageNet weights for frozen_resnet50. Off by default so smoke stays local.",
    )

    args = parser.parse_args(argv)

    if args.action == "list":
        for name in list_baselines():
            print(f"{name}\t{BASELINE_MODELS[name]}")
        return 0

    if args.action == "show":
        key = args.name.lower()
        if key not in BASELINE_MODELS:
            raise SystemExit(f"Unknown baseline: {args.name}. Available: {list_baselines()}")
        model = get_baseline(key, **({"pretrained": False} if key == "frozen_resnet50" else {}))
        n_params = sum(p.numel() for p in model.parameters())
        print(f"{key}\t{BASELINE_MODELS[key]}\tparams={n_params}")
        return 0

    kwargs = {}
    if args.model == "frozen_resnet50":
        kwargs["pretrained"] = bool(args.pretrained)
    model = get_baseline(args.model, **kwargs)
    model.eval()
    tile = torch.rand(2, 3, 128, 128)
    with torch.no_grad():
        output = model(tile)
    if isinstance(output, tuple):
        shapes = [tuple(item.shape) for item in output]
    else:
        shapes = [tuple(output.shape)]
    print(f"smoke {args.model} ok shapes={shapes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

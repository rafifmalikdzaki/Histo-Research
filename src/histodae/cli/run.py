"""Config-driven runner CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from histodae.runner.config import load_run_config
from histodae.runner.dispatch import recreate_run, run_from_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Dispatch train, extract, cluster, and evaluate from a YAML config."
    )
    parser.add_argument("--config", type=Path, help="Runner YAML config.")
    parser.add_argument(
        "--from-run",
        type=Path,
        help="Recreate a previous runner directory from its recorded config and seed.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write provenance and the resolved config without executing stages.",
    )
    args = parser.parse_args(argv)

    if args.from_run is not None:
        outputs = recreate_run(args.from_run, dry_run=args.dry_run)
    elif args.config is not None:
        outputs = run_from_config(load_run_config(args.config), dry_run=args.dry_run)
    else:
        parser.error("provide --config or --from-run")
        return 2

    print(json.dumps(outputs, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

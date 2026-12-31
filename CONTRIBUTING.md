# Contributing

## Setup

Python 3.11 or later and [`uv`](https://docs.astral.sh/uv/).

```bash
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

## Checks

```bash
make check    # ruff, mypy, pytest
make format   # ruff format
make build    # sdist and wheel
```

CI runs `make check` and `make build`. Data-dependent tests skip when there is no data checkout.

## Layout and conventions

- `histodae` is the only installed package. Import `histodae.<layer>.<module>`, never `src.*`.
- All seven model variants share `src/histodae/models/dae.py`. To add one, add an entry to
  `VARIANT_CONFIGS`, a thin subclass, and a registration in `models/factory.py`.
- Normalize embeddings with `histodae.clustering.metrics.normalize_embeddings` before clustering.
- Seeds and recorded run configs are part of the behaviour. Keep them when changing training.
- mypy covers the modules listed under `[tool.mypy]` in `pyproject.toml`. Add modules as they
  pass.
- Do not commit data, checkpoints, embeddings, or run outputs.

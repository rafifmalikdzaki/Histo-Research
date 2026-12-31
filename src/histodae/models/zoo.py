"""Model zoo for the DualAutoencoder ablation family.

The zoo is the public catalog and load path:

* :func:`list_models` — registered variant names
* :func:`describe_model` — axes, class, and audited parameter count
* :func:`build_model` — construct a randomly initialised variant
* :func:`load_model` — construct a variant and load a checkpoint

Training and extraction keep using :func:`histodae.models.factory.get_model`.
The zoo wraps that registry so callers have one place to inspect and restore
a published variant.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from histodae.models.dae import VARIANT_CONFIGS, DualAutoencoder
from histodae.models.factory import MODELS, get_model

# Audited 2026-10-18 against the pre-unification per-variant files.
PARAMETER_COUNTS: dict[str, int] = {
    "dae_kan_attention": 5230015,
    "baseline": 4897403,
    "bam_only": 4978846,
    "kan_only": 5190502,
    "no_bam": 5227980,
    "no_kan": 4788004,
    "no_eka": 4796598,
}


@dataclass(frozen=True)
class ZooEntry:
    """One published DualAutoencoder variant."""

    name: str
    cls: type[DualAutoencoder]
    kan: str
    bottleneck_attn: str
    trailing_bam: bool
    parameters: int


def _entry(name: str) -> ZooEntry:
    key = name.lower()
    if key not in MODELS:
        raise ValueError(f"Unknown model name: {name}. Available models are: {list(MODELS)}")
    cfg = VARIANT_CONFIGS[key]
    return ZooEntry(
        name=key,
        cls=MODELS[key],
        kan=str(cfg["kan"]),
        bottleneck_attn=str(cfg["bottleneck_attn"]),
        trailing_bam=bool(cfg["trailing_bam"]),
        parameters=PARAMETER_COUNTS[key],
    )


ZOO: dict[str, ZooEntry] = {name: _entry(name) for name in MODELS}


def list_models() -> list[str]:
    """Return registered zoo names in registry order."""
    return list(ZOO)


def describe_model(name: str) -> ZooEntry:
    """Return the zoo entry for ``name``."""
    return _entry(name)


def build_model(name: str, device: str | None = None) -> DualAutoencoder:
    """Construct a zoo variant. ``device=None`` keeps the class default."""
    cls = get_model(name)
    if device is None:
        return cls()
    return cls(device=device)


def load_state_dict(checkpoint_path: str | Path) -> dict[str, Any]:
    """Load a Lightning or plain checkpoint and strip a leading ``model.`` prefix."""
    path = Path(checkpoint_path)
    ckpt = torch.load(path, map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
    else:
        state = ckpt
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint {path} does not contain a state dict")
    if state and all(str(key).startswith("model.") for key in state):
        state = {str(key)[len("model.") :]: value for key, value in state.items()}
    return state


def load_model(
    name: str,
    checkpoint: str | Path | None = None,
    device: str | None = None,
    strict: bool = True,
) -> DualAutoencoder:
    """Build a zoo variant and optionally restore weights from ``checkpoint``."""
    model = build_model(name, device=device or "cpu")
    if checkpoint is not None:
        model.load_state_dict(load_state_dict(checkpoint), strict=strict)
    model.eval()
    return model


__all__ = [
    "PARAMETER_COUNTS",
    "ZOO",
    "ZooEntry",
    "build_model",
    "describe_model",
    "list_models",
    "load_model",
    "load_state_dict",
]

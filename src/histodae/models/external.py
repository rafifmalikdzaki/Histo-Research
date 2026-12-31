"""Local loaders for external frozen encoders.

These loaders read weights that are already on disk. They never download
checkpoints. DINOv2, Phikon, and Prov-GigaPath are supported. UNI, CONCH,
Virchow, and Virchow2 are listed as unavailable: no loader exists for them yet.

``transformers`` and ``timm`` are optional. Pass a directory of those
packages with ``deps`` or ``HISTODAE_EXTERNAL_DEPS`` when they are not
installed in the active environment.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision import transforms as T

EXTERNAL_MODELS: dict[str, dict[str, str]] = {
    "dinov2": {
        "name": "dinov2",
        "status": "available",
        "summary": "Frozen DINOv2-small encoder",
        "weights": "model.safetensors",
        "dim": "384",
    },
    "phikon": {
        "name": "phikon",
        "status": "available",
        "summary": "Frozen Phikon ViT encoder",
        "weights": "model.safetensors",
        "dim": "768",
    },
    "gigapath": {
        "name": "gigapath",
        "status": "available",
        "summary": "Frozen Prov-GigaPath tile encoder",
        "weights": "pytorch_model.bin",
        "dim": "1536",
    },
    "uni": {
        "name": "uni",
        "status": "unavailable",
        "summary": "UNI loader is not implemented",
        "weights": "pytorch_model.bin",
        "dim": "1024",
    },
    "conch": {
        "name": "conch",
        "status": "unavailable",
        "summary": "CONCH loader is not implemented",
        "weights": "pytorch_model.bin",
        "dim": "512",
    },
    "virchow": {
        "name": "virchow",
        "status": "unavailable",
        "summary": "Virchow loader is not implemented",
        "weights": "model.safetensors",
        "dim": "2560",
    },
    "virchow2": {
        "name": "virchow2",
        "status": "unavailable",
        "summary": "Virchow2 loader is not implemented",
        "weights": "model.safetensors",
        "dim": "2560",
    },
}


def list_external_models() -> list[dict[str, str]]:
    """Return external encoder records, available models first."""
    order = ("dinov2", "phikon", "gigapath", "uni", "conch", "virchow", "virchow2")
    return [EXTERNAL_MODELS[name] for name in order]


def _add_deps(deps: str | Path | None) -> None:
    paths: list[Path] = []
    if deps is not None:
        paths.append(Path(deps))
    env = os.environ.get("HISTODAE_EXTERNAL_DEPS")
    if env:
        paths.extend(Path(part) for part in env.split(os.pathsep) if part)
    for path in paths:
        resolved = str(path.resolve())
        if resolved not in sys.path:
            sys.path.insert(0, resolved)


def _require_weights(weights: Path, filename: str) -> Path:
    path = weights / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Local weights not found at {path}. This loader does not download checkpoints."
        )
    return path


class FrozenDINOv2(nn.Module):
    """DINOv2-small CLS encoder. Loads a local snapshot only."""

    def __init__(self, weights: str | Path, deps: str | Path | None = None):
        super().__init__()
        _add_deps(deps)
        from transformers import Dinov2Model

        weights = Path(weights)
        _require_weights(weights, "model.safetensors")
        self.backbone = Dinov2Model.from_pretrained(weights, local_files_only=True)
        self.transform = T.Compose(
            [
                T.Resize(256, interpolation=T.InterpolationMode.BICUBIC, antialias=True),
                T.CenterCrop(224),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        self.out_dim = 384
        self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(self.transform(x)).last_hidden_state[:, 0]


class FrozenPhikon(nn.Module):
    """Phikon CLS encoder. Loads a local snapshot only."""

    def __init__(self, weights: str | Path, deps: str | Path | None = None):
        super().__init__()
        _add_deps(deps)
        from transformers import ViTModel

        weights = Path(weights)
        _require_weights(weights, "model.safetensors")
        self.body = ViTModel.from_pretrained(
            weights,
            add_pooling_layer=True,
            local_files_only=True,
            use_safetensors=True,
        )
        self.standard = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        self.out_dim = 768
        self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nn.functional.interpolate(
            x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True
        )
        return self.body(self.standard(x)).last_hidden_state[:, 0]


class FrozenGigaPath(nn.Module):
    """Prov-GigaPath tile encoder. Loads a local snapshot only."""

    def __init__(self, weights: str | Path, deps: str | Path | None = None):
        super().__init__()
        _add_deps(deps)
        import timm

        weights = Path(weights)
        config_path = weights / "config.json"
        weight_path = _require_weights(weights, "pytorch_model.bin")
        if not config_path.is_file():
            raise FileNotFoundError(f"GigaPath config.json not found at {config_path}")
        cfg = json.loads(config_path.read_text())
        with torch.device("meta"):
            self.backbone = timm.create_model(cfg["architecture"], **cfg["model_args"])
        state = torch.load(weight_path, map_location="cpu", weights_only=True, mmap=True)
        self.backbone.load_state_dict(state, strict=True, assign=True)
        self.transform = T.Compose(
            [
                T.Resize(256, interpolation=T.InterpolationMode.BICUBIC, antialias=True),
                T.CenterCrop(224),
                T.Normalize(cfg["pretrained_cfg"]["mean"], cfg["pretrained_cfg"]["std"]),
            ]
        )
        self.out_dim = 1536
        self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = torch.cat([self.backbone(self.transform(tile)) for tile in x.split(4)])
        if features.shape != (len(x), 1536):
            raise ValueError(f"Unexpected GigaPath embedding shape {tuple(features.shape)}")
        return features


_BUILDERS: dict[str, Any] = {
    "dinov2": FrozenDINOv2,
    "phikon": FrozenPhikon,
    "gigapath": FrozenGigaPath,
}


def load_external_model(
    name: str, weights: str | Path, deps: str | Path | None = None
) -> nn.Module:
    """Load one available external encoder from a local weights directory."""
    key = name.lower()
    record = EXTERNAL_MODELS.get(key)
    if record is None:
        raise ValueError(f"Unknown external model: {name}. Available: {list(EXTERNAL_MODELS)}")
    if record["status"] != "available":
        raise FileNotFoundError(
            f"{key} is not available: {record['summary']}. "
            "This loader does not download gated weights."
        )
    return _BUILDERS[key](weights, deps=deps)

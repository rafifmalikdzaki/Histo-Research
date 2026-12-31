"""Load a local Open TG-GATEs tile cache.

The public loader reads an already extracted cache. It does not download
slides or rebuild tiles. A cache directory contains ``panel.json`` and one
subdirectory per slide with ``tiles.npy``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

__all__ = ["TGGatesTileCache", "load_tggates_cache"]


class TGGatesTileCache:
    """In-memory view of a local Open TG-GATEs tile cache."""

    def __init__(self, cache_dir: str | Path):
        self.cache_dir = Path(cache_dir)
        panel_path = self.cache_dir / "panel.json"
        if not panel_path.is_file():
            raise FileNotFoundError(f"TG-GATEs panel.json not found at {panel_path}")
        panel = json.loads(panel_path.read_text())
        if not isinstance(panel, list) or not panel:
            raise ValueError(f"{panel_path} must be a non-empty list of slides")
        tiles: list[np.ndarray] = []
        names: list[str] = []
        for slide in panel:
            name = str(slide["name"])
            tile_path = self.cache_dir / name / "tiles.npy"
            if not tile_path.is_file():
                raise FileNotFoundError(f"Missing tiles for {name} at {tile_path}")
            array = np.load(tile_path)
            if array.ndim != 4 or array.shape[-1] != 3:
                raise ValueError(f"{tile_path} must have shape (N, H, W, 3), got {array.shape}")
            tiles.append(array)
            names.extend([name] * len(array))
        self.panel = panel
        self.slide_names = names
        self.tiles = np.concatenate(tiles, axis=0)

    def __len__(self) -> int:
        return int(self.tiles.shape[0])

    def tensor(self) -> torch.Tensor:
        """Return tiles as float RGB tensors in NCHW layout, scaled to [0, 1]."""
        array = self.tiles.astype(np.float32) / 255.0
        return torch.from_numpy(array).permute(0, 3, 1, 2).contiguous()


def load_tggates_cache(cache_dir: str | Path) -> TGGatesTileCache:
    """Load a local Open TG-GATEs tile cache from ``cache_dir``."""
    return TGGatesTileCache(cache_dir)

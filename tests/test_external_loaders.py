"""Public external dataset and comparison-model loaders."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from histodae.data.datasets import (
    FolderTileDataset,
    canonical_dataset_name,
    list_datasets,
    load_folder_dataset,
)
from histodae.data.tggates import load_tggates_cache
from histodae.models.baselines import get_baseline, list_baselines
from histodae.models.external import list_external_models, load_external_model


def test_public_dataset_catalog_includes_pannuke():
    names = [entry["alias"] for entry in list_datasets()]
    assert names == ["hepar", "pannuke"]
    assert canonical_dataset_name("pannuke") == "PANnuke"
    assert canonical_dataset_name("PANnuke") == "PANnuke"


def test_folder_tile_dataset_loads_png(tmp_path: Path):
    image_dir = tmp_path / "tiles"
    image_dir.mkdir()
    Image.new("RGB", (16, 16), color=(12, 34, 56)).save(image_dir / "tile_a.png")
    dataset = load_folder_dataset(image_dir)
    image, label = dataset[0]
    assert len(dataset) == 1
    assert tuple(image.shape) == (3, 16, 16)
    assert int(label) == 0


def test_folder_tile_dataset_reads_csv(tmp_path: Path):
    image_dir = tmp_path / "tiles"
    image_dir.mkdir()
    Image.new("RGB", (8, 8), color=(1, 2, 3)).save(image_dir / "one.png")
    csv_path = tmp_path / "tiles.csv"
    pd.DataFrame({"Image": ["one.png"], "label": [4]}).to_csv(csv_path, index=False)
    dataset = FolderTileDataset(image_dir, csv_path=csv_path)
    _, label = dataset[0]
    assert int(label) == 4


def test_comparison_models_run_on_cpu():
    tile = torch.rand(2, 3, 128, 128)
    for name in list_baselines():
        kwargs = {"pretrained": False} if name == "frozen_resnet50" else {}
        model = get_baseline(name, **kwargs)
        model.eval()
        with torch.no_grad():
            output = model(tile)
        assert output is not None


def test_tggates_cache_loads_tiles(tmp_path: Path):
    cache = tmp_path / "tg-rgb"
    slide = cache / "66141.svs"
    slide.mkdir(parents=True)
    tiles = np.zeros((2, 8, 8, 3), dtype=np.uint8)
    tiles[0] = 255
    np.save(slide / "tiles.npy", tiles)
    (cache / "panel.json").write_text(json.dumps([{"name": "66141.svs"}]))
    loaded = load_tggates_cache(cache)
    assert len(loaded) == 2
    assert loaded.tiles.shape == (2, 8, 8, 3)
    tensor = loaded.tensor()
    assert tuple(tensor.shape) == (2, 3, 8, 8)
    assert float(tensor[0].max()) == 1.0


def test_unavailable_external_models_are_listed_and_rejected(tmp_path: Path):
    status = {entry["name"]: entry["status"] for entry in list_external_models()}
    assert status["dinov2"] == "available"
    assert status["phikon"] == "available"
    assert status["gigapath"] == "available"
    assert status["uni"] == "unavailable"
    assert status["conch"] == "unavailable"
    assert status["virchow"] == "unavailable"
    assert status["virchow2"] == "unavailable"
    try:
        load_external_model("uni", tmp_path)
    except FileNotFoundError as exc:
        assert "does not download gated weights" in str(exc)
    else:
        raise AssertionError("UNI should be rejected: it has no loader")

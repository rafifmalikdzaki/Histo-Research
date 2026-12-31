"""Data layer: dataset resolution, splits, and tile metadata parsing."""

from .datasets import (
    DATASET_ALIASES,
    DATASET_CATALOG,
    SPLIT_NAMES,
    FolderTileDataset,
    ImageDataset,
    canonical_dataset_name,
    create_dataset,
    list_datasets,
    load_folder_dataset,
    load_metadata,
    split_csv_path,
)
from .factory import HistodaeDatasetFactory, get_dataset_factory
from .metadata import CANONICAL_GROUPS, parse_hepar_filename
from .tggates import TGGatesTileCache, load_tggates_cache

__all__ = [
    "CANONICAL_GROUPS",
    "DATASET_ALIASES",
    "DATASET_CATALOG",
    "SPLIT_NAMES",
    "FolderTileDataset",
    "HistodaeDatasetFactory",
    "ImageDataset",
    "TGGatesTileCache",
    "canonical_dataset_name",
    "create_dataset",
    "get_dataset_factory",
    "list_datasets",
    "load_folder_dataset",
    "load_metadata",
    "load_tggates_cache",
    "parse_hepar_filename",
    "split_csv_path",
]

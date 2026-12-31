"""Dataset factory: one entry point for split loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from histodae.data.datasets import (
    ImageDataset,
    canonical_dataset_name,
    create_dataset,
    load_metadata,
)


class HistodaeDatasetFactory:
    """Default :class:`~histodae.interfaces.DatasetFactory` implementation."""

    def load_metadata(
        self,
        split: str,
        dataset: str,
        data_root: str | Path | None = None,
    ) -> pd.DataFrame:
        root = None if data_root is None else str(data_root)
        return load_metadata(split, root, canonical_dataset_name(dataset))

    def create_split(
        self,
        split: str,
        dataset: str,
        data_root: str | Path | None = None,
    ) -> tuple[Any, Any]:
        root = None if data_root is None else str(data_root)
        return create_dataset(split, root, canonical_dataset_name(dataset))

    def image_dataset(
        self,
        split: str,
        dataset: str,
        data_root: str | Path | None = None,
    ) -> ImageDataset:
        paths, labels = self.create_split(split, dataset, data_root)
        return ImageDataset(paths, labels)


def get_dataset_factory() -> HistodaeDatasetFactory:
    """Return the default dataset factory."""
    return HistodaeDatasetFactory()


__all__ = ["HistodaeDatasetFactory", "get_dataset_factory"]

"""Public protocols for the histodae research library.

Callers depend on these interfaces. Concrete factories in
``histodae.data``, ``histodae.models``, ``histodae.training``,
``histodae.clustering``, and ``histodae.evaluation`` implement them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd


@runtime_checkable
class DatasetFactory(Protocol):
    """Load a named split as metadata, path/label pairs, or a torch dataset."""

    def load_metadata(
        self,
        split: str,
        dataset: str,
        data_root: str | Path | None = None,
    ) -> pd.DataFrame: ...

    def create_split(
        self,
        split: str,
        dataset: str,
        data_root: str | Path | None = None,
    ) -> tuple[Any, Any]: ...

    def image_dataset(
        self,
        split: str,
        dataset: str,
        data_root: str | Path | None = None,
    ) -> Any: ...


@runtime_checkable
class ModelFactory(Protocol):
    """Construct or restore a registered DualAutoencoder variant."""

    def get_class(self, name: str) -> type: ...

    def build(self, name: str, device: str | None = None) -> Any: ...

    def load(
        self,
        name: str,
        checkpoint: str | Path | None = None,
        device: str | None = None,
        strict: bool = True,
    ) -> Any: ...


@runtime_checkable
class TrainingFactory(Protocol):
    """Build the Lightning training module for a registered variant."""

    def build_module(self, model_name: str, **kwargs: Any) -> Any: ...


@runtime_checkable
class Clusterer(Protocol):
    """Assign cluster labels to a 2-D embedding matrix."""

    def fit_predict(self, embeddings: np.ndarray, k: int = 6) -> np.ndarray: ...


@runtime_checkable
class ClusteringFactory(Protocol):
    """Return a clusterer for a registered method name."""

    def get_clusterer(self, method: str) -> Clusterer: ...

    def cluster(self, embeddings: np.ndarray, method: str, k: int = 6) -> np.ndarray: ...


@runtime_checkable
class Evaluator(Protocol):
    """Score a clustering with internal indices and optional metadata agreement."""

    def evaluate(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        metadata: pd.DataFrame | None = None,
        normalize: str = "standardize_l2",
    ) -> dict[str, Any]: ...


__all__ = [
    "Clusterer",
    "ClusteringFactory",
    "DatasetFactory",
    "Evaluator",
    "ModelFactory",
    "TrainingFactory",
]

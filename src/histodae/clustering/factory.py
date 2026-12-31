"""Clustering factory: one clusterer per registered method name."""

from __future__ import annotations

import numpy as np

from histodae.clustering.algorithms import CLUSTERING_METHODS, run_clustering


class MethodClusterer:
    """Clusterer bound to one registered method name."""

    def __init__(self, method: str) -> None:
        if method not in CLUSTERING_METHODS:
            raise ValueError(
                f"Unknown clustering method: {method}. Available: {list(CLUSTERING_METHODS)}"
            )
        self.method = method

    def fit_predict(self, embeddings: np.ndarray, k: int = 6) -> np.ndarray:
        return run_clustering(embeddings, self.method, k=k)


class HistodaeClusteringFactory:
    """Default :class:`~histodae.interfaces.ClusteringFactory` implementation."""

    def get_clusterer(self, method: str) -> MethodClusterer:
        return MethodClusterer(method)

    def cluster(self, embeddings: np.ndarray, method: str, k: int = 6) -> np.ndarray:
        return self.get_clusterer(method).fit_predict(embeddings, k=k)


def get_clustering_factory() -> HistodaeClusteringFactory:
    """Return the default clustering factory."""
    return HistodaeClusteringFactory()


__all__ = [
    "HistodaeClusteringFactory",
    "MethodClusterer",
    "get_clustering_factory",
]

"""Clustering layer: robust metrics, embedding normalization, DEC/IDEC objective."""

from .algorithms import CLUSTERING_METHODS, run_clustering
from .dec import DECClusteringLoss, LatentProjectionHead
from .factory import HistodaeClusteringFactory, get_clustering_factory
from .metrics import (
    NORMALIZERS,
    external_metrics,
    internal_metrics,
    normalize_embeddings,
    xie_beni,
)

__all__ = [
    "CLUSTERING_METHODS",
    "DECClusteringLoss",
    "HistodaeClusteringFactory",
    "LatentProjectionHead",
    "NORMALIZERS",
    "external_metrics",
    "get_clustering_factory",
    "internal_metrics",
    "normalize_embeddings",
    "run_clustering",
    "xie_beni",
]

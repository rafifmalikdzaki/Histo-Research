"""Evaluation factory: normalize embeddings, cluster, and score."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from histodae.clustering.factory import get_clustering_factory
from histodae.clustering.metrics import (
    external_metrics,
    internal_metrics,
    normalize_embeddings,
)

EXTERNAL_LABEL_COLUMNS: dict[str, str] = {
    "treatment_group": "treatment_",
    "diet": "diet_",
    "magnification": "mag_",
}


class HistodaeEvaluator:
    """Default :class:`~histodae.interfaces.Evaluator` implementation."""

    def evaluate(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        metadata: pd.DataFrame | None = None,
        normalize: str = "standardize_l2",
    ) -> dict[str, Any]:
        features = normalize_embeddings(np.asarray(embeddings), method=normalize)
        assigned = np.asarray(labels)
        scores: dict[str, Any] = dict(internal_metrics(features, assigned))
        if metadata is None:
            return scores
        for column, prefix in EXTERNAL_LABEL_COLUMNS.items():
            if column not in metadata.columns:
                continue
            scores.update(external_metrics(metadata[column].to_numpy(), assigned, prefix=prefix))
        return scores

    def cluster_and_evaluate(
        self,
        embeddings: np.ndarray,
        method: str = "kmeans",
        k: int = 6,
        metadata: pd.DataFrame | None = None,
        normalize: str = "standardize_l2",
    ) -> dict[str, Any]:
        features = normalize_embeddings(np.asarray(embeddings), method=normalize)
        labels = get_clustering_factory().cluster(features, method, k=k)
        scores = self.evaluate(features, labels, metadata=metadata, normalize="none")
        scores["method"] = method
        scores["k"] = k
        scores["normalize"] = normalize
        return scores


def get_evaluator() -> HistodaeEvaluator:
    """Return the default clustering evaluator."""
    return HistodaeEvaluator()


def evaluate_clustering(
    embeddings: np.ndarray,
    labels: np.ndarray,
    metadata: pd.DataFrame | None = None,
    normalize: str = "standardize_l2",
) -> dict[str, Any]:
    """Score an existing assignment."""
    return get_evaluator().evaluate(embeddings, labels, metadata=metadata, normalize=normalize)


__all__ = [
    "EXTERNAL_LABEL_COLUMNS",
    "HistodaeEvaluator",
    "evaluate_clustering",
    "get_evaluator",
]

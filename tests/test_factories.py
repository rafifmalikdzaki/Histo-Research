"""Factories implement the public interfaces and keep DualAutoencoder construction."""

import numpy as np
import pytest

from histodae.clustering.factory import get_clustering_factory
from histodae.data.factory import get_dataset_factory
from histodae.evaluation.factory import get_evaluator
from histodae.interfaces import (
    ClusteringFactory,
    DatasetFactory,
    Evaluator,
    ModelFactory,
    TrainingFactory,
)
from histodae.models.dae import DualAutoencoder
from histodae.models.factory import get_model, get_model_factory
from histodae.training.factory import get_training_factory


def test_factories_satisfy_protocols():
    assert isinstance(get_dataset_factory(), DatasetFactory)
    assert isinstance(get_model_factory(), ModelFactory)
    assert isinstance(get_training_factory(), TrainingFactory)
    assert isinstance(get_clustering_factory(), ClusteringFactory)
    assert isinstance(get_evaluator(), Evaluator)


def test_model_factory_builds_registered_dual_autoencoder():
    model = get_model_factory().build("baseline", device="cpu")
    assert isinstance(model, DualAutoencoder)
    assert isinstance(model, get_model("baseline"))


def test_training_factory_rejects_unknown_model():
    with pytest.raises(ValueError, match="Unknown model name"):
        get_training_factory().build_module("not_a_model")


def test_clustering_factory_matches_kmeans_contract():
    rng = np.random.default_rng(0)
    embeddings = rng.normal(size=(30, 4))
    labels = get_clustering_factory().cluster(embeddings, "kmeans", k=3)
    assert labels.shape == (30,)
    assert set(labels.tolist()) <= {0, 1, 2}


def test_evaluator_reports_internal_metrics():
    rng = np.random.default_rng(1)
    embeddings = rng.normal(size=(40, 5))
    labels = get_clustering_factory().cluster(embeddings, "kmeans", k=4)
    scores = get_evaluator().evaluate(embeddings, labels, normalize="standardize_l2")
    assert "silhouette" in scores
    assert "davies_bouldin" in scores

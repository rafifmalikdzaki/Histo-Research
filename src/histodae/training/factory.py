"""Training factory: construct the Lightning module for a registered variant."""

from __future__ import annotations

from typing import Any

from histodae.models.factory import get_model


class LightningTrainingFactory:
    """Default :class:`~histodae.interfaces.TrainingFactory` implementation.

    Construction is a thin wrapper around
    :class:`~histodae.training.module.OptimizedMainModelWithAnalysis`. The
    DualAutoencoder forward path is unchanged: the module still builds the
    variant with ``get_model(model_name)()``.
    """

    def build_module(self, model_name: str, **kwargs: Any) -> Any:
        get_model(model_name)
        from histodae.training.module import OptimizedMainModelWithAnalysis

        return OptimizedMainModelWithAnalysis(model_name=model_name, **kwargs)


def get_training_factory() -> LightningTrainingFactory:
    """Return the default training factory."""
    return LightningTrainingFactory()


def build_training_module(model_name: str = "dae_kan_attention", **kwargs: Any) -> Any:
    """Build the Lightning training module for ``model_name``."""
    return get_training_factory().build_module(model_name, **kwargs)


__all__ = [
    "LightningTrainingFactory",
    "build_training_module",
    "get_training_factory",
]

"""Model registry and factory for DualAutoencoder variants.

New ablation variants register by subclassing :class:`DualAutoencoder` and
adding one entry here. Training and extraction go through this factory so
callers never branch on model names.
"""

from __future__ import annotations

from pathlib import Path

from .dae import (
    BAMOnly_DAE_KAN_Attention,
    BaselineDAE_KAN_Attention,
    DAE_KAN_Attention,
    DualAutoencoder,
    KANOnly_DAE_KAN_Attention,
    NoBAM_DAE_KAN_Attention,
    NoEKA_DAE_KAN_Attention,
    NoKAN_DAE_KAN_Attention,
)

MODELS: dict[str, type[DualAutoencoder]] = {
    "dae_kan_attention": DAE_KAN_Attention,
    "baseline": BaselineDAE_KAN_Attention,
    "bam_only": BAMOnly_DAE_KAN_Attention,
    "kan_only": KANOnly_DAE_KAN_Attention,
    "no_bam": NoBAM_DAE_KAN_Attention,
    "no_kan": NoKAN_DAE_KAN_Attention,
    "no_eka": NoEKA_DAE_KAN_Attention,
}


def get_model(model_name: str) -> type[DualAutoencoder]:
    """Return the variant class registered under ``model_name`` (case-insensitive).

    Args:
        model_name: Registry key from :data:`MODELS`.

    Returns:
        The :class:`DualAutoencoder` subclass (uninstantiated).

    Raises:
        ValueError: If the name is not registered.
    """
    key = model_name.lower()
    if key not in MODELS:
        raise ValueError(
            f"Unknown model name: {model_name}. Available models are: {list(MODELS.keys())}"
        )
    return MODELS[key]


class DualAutoencoderFactory:
    """Default :class:`~histodae.interfaces.ModelFactory` implementation."""

    def get_class(self, name: str) -> type[DualAutoencoder]:
        return get_model(name)

    def build(self, name: str, device: str | None = None) -> DualAutoencoder:
        from histodae.models.zoo import build_model

        return build_model(name, device=device)

    def load(
        self,
        name: str,
        checkpoint: str | Path | None = None,
        device: str | None = None,
        strict: bool = True,
    ) -> DualAutoencoder:
        from histodae.models.zoo import load_model

        return load_model(name, checkpoint=checkpoint, device=device, strict=strict)


def get_model_factory() -> DualAutoencoderFactory:
    """Return the default DualAutoencoder factory."""
    return DualAutoencoderFactory()


def build_model(name: str, device: str | None = None) -> DualAutoencoder:
    """Construct a registered variant. ``device=None`` keeps the class default."""
    return get_model_factory().build(name, device=device)


__all__ = [
    "MODELS",
    "DualAutoencoderFactory",
    "build_model",
    "get_model",
    "get_model_factory",
]

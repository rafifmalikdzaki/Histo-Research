"""The model zoo lists, describes, builds, and restores DualAutoencoder variants."""

from pathlib import Path

import torch

from histodae.models.factory import MODELS
from histodae.models.zoo import (
    PARAMETER_COUNTS,
    build_model,
    describe_model,
    list_models,
    load_model,
    load_state_dict,
)


def test_zoo_covers_factory_registry():
    assert list_models() == list(MODELS)
    assert set(PARAMETER_COUNTS) == set(MODELS)


def test_describe_model_matches_variant_axes():
    entry = describe_model("DAE_KAN_ATTENTION")
    assert entry.name == "dae_kan_attention"
    assert entry.kan == "kan"
    assert entry.bottleneck_attn == "bam"
    assert entry.parameters == PARAMETER_COUNTS["dae_kan_attention"]


def test_load_model_restores_checkpoint(tmp_path: Path):
    torch.manual_seed(0)
    source = build_model("baseline", device="cpu").eval()
    ckpt = tmp_path / "baseline.pt"
    torch.save({"state_dict": {f"model.{k}": v for k, v in source.state_dict().items()}}, ckpt)

    restored = load_model("baseline", checkpoint=ckpt, device="cpu")
    x = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        _, decoded_src, z_src = source(x)
        _, decoded_dst, z_dst = restored(x)
    assert torch.allclose(decoded_src, decoded_dst, atol=1e-6)
    assert torch.allclose(z_src, z_dst, atol=1e-6)
    assert set(load_state_dict(ckpt)) == set(source.state_dict())

"""Unit tests for the optional masked-patch reconstruction objective.

This is a convolutional masked-image-modeling adaptation, not a claim that
the current DAE is a canonical transformer MAE. The legacy reconstruction
path must remain unchanged unless the opt-in method is selected.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from histodae.training.losses import compute_training_loss
from histodae.training.masking import make_patch_masked_input, masked_reconstruction_mse


def test_patch_mask_has_exact_per_image_patch_count_and_shape():
    x = torch.rand(2, 3, 8, 8)
    masked, pixel_mask = make_patch_masked_input(
        x, mask_ratio=0.5, patch_size=4, generator=torch.Generator().manual_seed(7)
    )

    assert masked.shape == x.shape
    assert pixel_mask.shape == (2, 1, 8, 8)
    assert pixel_mask.dtype == torch.bool
    # Four 4x4 patches per image; exactly two are masked per image.
    assert torch.equal(pixel_mask.sum(dim=(1, 2, 3)), torch.tensor([32, 32]))


def test_visible_pixels_are_unchanged_and_masked_pixels_use_the_mask_value():
    x = torch.rand(1, 3, 8, 8)
    masked, pixel_mask = make_patch_masked_input(
        x, mask_ratio=0.5, patch_size=4, mask_value=0.5,
        generator=torch.Generator().manual_seed(3),
    )

    assert torch.equal(masked.masked_select((~pixel_mask).expand_as(x)),
                       x.masked_select((~pixel_mask).expand_as(x)))
    assert torch.all(masked.masked_select(pixel_mask.expand_as(x)) == 0.5)


def test_patch_mask_is_reproducible_with_a_seeded_generator():
    x = torch.rand(1, 3, 16, 16)
    first = make_patch_masked_input(
        x, 0.5, 4, generator=torch.Generator().manual_seed(123)
    )
    second = make_patch_masked_input(
        x, 0.5, 4, generator=torch.Generator().manual_seed(123)
    )
    assert torch.equal(first[0], second[0])
    assert torch.equal(first[1], second[1])


@pytest.mark.parametrize("ratio", [0.0, 1.0, -0.1, 1.1])
def test_patch_mask_rejects_ratios_that_leave_no_visible_or_no_masked_patches(ratio):
    with pytest.raises(ValueError, match="mask_ratio"):
        make_patch_masked_input(torch.rand(1, 3, 8, 8), ratio, 4)


def test_patch_mask_rejects_nondividing_patch_size():
    with pytest.raises(ValueError, match="divisible"):
        make_patch_masked_input(torch.rand(1, 3, 10, 10), 0.5, 4)


def test_masked_reconstruction_loss_only_scores_hidden_pixels():
    target = torch.zeros(1, 3, 4, 4)
    reconstruction = torch.zeros_like(target)
    mask = torch.zeros(1, 1, 4, 4, dtype=torch.bool)
    mask[:, :, :, :2] = True
    reconstruction[:, :, :, :2] = 2.0  # masked error
    reconstruction[:, :, :, 2:] = 100.0  # visible-area error is excluded

    loss = masked_reconstruction_mse(target, reconstruction, mask)
    assert loss.item() == pytest.approx(4.0)


def test_masked_reconstruction_loss_requires_at_least_one_masked_pixel():
    x = torch.zeros(1, 3, 4, 4)
    with pytest.raises(ValueError, match="masked"):
        masked_reconstruction_mse(x, x, torch.zeros(1, 1, 4, 4, dtype=torch.bool))


def test_legacy_training_loss_remains_plain_mse_without_mask():
    module = SimpleNamespace(cluster_weight=0.0, recon_weight=1.0)
    x = torch.zeros(2, 3, 8, 8)
    decoded = torch.ones_like(x)
    z = torch.zeros(2, 1)

    total, mse, cluster = compute_training_loss(module, x, decoded, z)

    assert torch.equal(mse, F.mse_loss(x, decoded))
    assert torch.equal(total, mse)
    assert cluster == 0.0


def test_training_loss_uses_only_masked_pixels_when_given_a_mask():
    module = SimpleNamespace(cluster_weight=0.0, recon_weight=1.0)
    x = torch.zeros(1, 3, 4, 4)
    decoded = torch.zeros_like(x)
    mask = torch.zeros(1, 1, 4, 4, dtype=torch.bool)
    mask[:, :, :, :2] = True
    decoded[:, :, :, :2] = 2.0
    decoded[:, :, :, 2:] = 100.0

    total, mse, _ = compute_training_loss(
        module, x, decoded, torch.zeros(1, 1), reconstruction_mask=mask
    )

    assert mse.item() == pytest.approx(4.0)
    assert torch.equal(total, mse)


def test_masked_validation_loss_uses_same_masked_target():
    x = torch.zeros(1, 3, 4, 4)
    decoded = torch.zeros_like(x)
    mask = torch.zeros(1, 1, 4, 4, dtype=torch.bool)
    mask[:, :, :, :2] = True
    decoded[:, :, :, :2] = 2.0
    decoded[:, :, :, 2:] = 100.0

    # Imports/signature may be implemented with the training module helper;
    # this asserts the lower-level contract used by validation as well.
    assert masked_reconstruction_mse(x, decoded, mask).item() == pytest.approx(4.0)

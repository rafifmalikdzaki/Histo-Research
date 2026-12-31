"""Comparison models. They are not DualAutoencoder zoo variants.

* ``simclr`` — contrastive encoder
* ``byol`` — bootstrap encoder
* ``vae`` — variational autoencoder
* ``single_ae`` — single-stage autoencoder ablation
* ``frozen_resnet50`` — frozen ImageNet ResNet-50 encoder
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50

BASELINE_MODELS: dict[str, str] = {
    "simclr": "Contrastive SimCLR encoder",
    "byol": "Bootstrap BYOL encoder",
    "vae": "Variational autoencoder",
    "single_ae": "Single-stage convolutional autoencoder",
    "frozen_resnet50": "Frozen ImageNet ResNet-50 encoder",
}


class ResNetEncoder(nn.Module):
    """Small residual-style CNN used by the SimCLR and BYOL baselines."""

    def __init__(self, input_dim: int = 3, hidden_dims: list[int] | None = None):
        super().__init__()
        hidden_dims = hidden_dims or [64, 128, 256, 512]
        layers: list[nn.Module] = []
        in_channels = input_dim
        for out_channels in hidden_dims:
            layers.extend(
                [
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                ]
            )
            in_channels = out_channels
        self.features = nn.Sequential(*layers)
        self.out_dim = hidden_dims[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        return torch.flatten(x, 1)


class SimCLRModel(nn.Module):
    """SimCLR encoder plus projection head."""

    def __init__(self, input_dim: int = 3, hidden_dim: int = 512, proj_dim: int = 128):
        super().__init__()
        self.encoder = ResNetEncoder(input_dim=input_dim, hidden_dims=[64, 128, 256, hidden_dim])
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, proj_dim),
        )
        self.out_dim = proj_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.projector(self.encoder(x)), dim=1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class BYOLModel(nn.Module):
    """BYOL online and target networks."""

    def __init__(
        self,
        input_dim: int = 3,
        hidden_dim: int = 512,
        proj_dim: int = 256,
        pred_dim: int = 128,
    ):
        super().__init__()
        self.encoder = ResNetEncoder(input_dim=input_dim, hidden_dims=[64, 128, 256, hidden_dim])
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, proj_dim),
        )
        self.predictor = nn.Sequential(
            nn.Linear(proj_dim, pred_dim),
            nn.BatchNorm1d(pred_dim),
            nn.ReLU(inplace=True),
            nn.Linear(pred_dim, proj_dim),
        )
        self.target_encoder = ResNetEncoder(
            input_dim=input_dim, hidden_dims=[64, 128, 256, hidden_dim]
        )
        self.target_projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, proj_dim),
        )
        self._initialize_target()

    def _initialize_target(self) -> None:
        for target_param, online_param in zip(
            self.target_encoder.parameters(), self.encoder.parameters(), strict=True
        ):
            target_param.data.copy_(online_param.data)
        for target_param, online_param in zip(
            self.target_projector.parameters(), self.projector.parameters(), strict=True
        ):
            target_param.data.copy_(online_param.data)

    def forward_online(self, x: torch.Tensor) -> torch.Tensor:
        projected = self.projector(self.encoder(x))
        return F.normalize(self.predictor(projected), dim=1)

    def forward_target(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            projected = self.target_projector(self.target_encoder(x))
        return F.normalize(projected, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_online(x)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class VAE(nn.Module):
    """Convolutional variational autoencoder for 128 x 128 tiles."""

    def __init__(self, input_dim: int = 3, latent_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(input_dim, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        self.fc_mu = nn.Linear(256 * 16 * 16, latent_dim)
        self.fc_log_var = nn.Linear(256 * 16 * 16, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256 * 16 * 16),
            nn.ReLU(inplace=True),
            nn.Unflatten(1, (256, 16, 16)),
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, input_dim, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )
        self.latent_dim = latent_dim

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(x)
        return self.fc_mu(hidden), self.fc_log_var(hidden)

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * log_var)
        return mu + torch.randn_like(std) * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_var = self.encode(x)
        reconstruction = self.decode(self.reparameterize(mu, log_var))
        return reconstruction, mu, log_var


class SingleAutoencoder(nn.Module):
    """Single-stage autoencoder ablation."""

    def __init__(self, input_dim: int = 3, latent_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(input_dim, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(256 * 16 * 16, latent_dim),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256 * 16 * 16),
            nn.ReLU(inplace=True),
            nn.Unflatten(1, (256, 16, 16)),
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, input_dim, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )
        self.latent_dim = latent_dim

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encoder(x)
        return self.decoder(encoded), encoded


class FrozenResNet50(nn.Module):
    """Frozen ImageNet ResNet-50 encoder.

    ``pretrained=True`` loads ``ResNet50_Weights.IMAGENET1K_V2``. The first
    pretrained load may download those weights. Use ``pretrained=False`` for a
    local smoke test that does not need the network.
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = resnet50(weights=weights)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.pretrained = pretrained
        self.out_dim = 2048
        if weights is not None:
            self.transforms = weights.transforms()
        else:
            self.transforms = None
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        self.backbone.eval()

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if self.transforms is not None:
            x = self.transforms(x)
        with torch.no_grad():
            return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode(x)


_BUILDERS: dict[str, Any] = {
    "simclr": SimCLRModel,
    "byol": BYOLModel,
    "vae": VAE,
    "single_ae": SingleAutoencoder,
    "frozen_resnet50": FrozenResNet50,
}


def list_baselines() -> list[str]:
    """Return public comparison-model names."""
    return list(BASELINE_MODELS)


def get_baseline(model_name: str, **kwargs: Any) -> nn.Module:
    """Construct a public comparison model."""
    key = model_name.lower()
    if key not in _BUILDERS:
        raise ValueError(f"Unknown baseline: {model_name}. Available: {list(BASELINE_MODELS)}")
    return _BUILDERS[key](**kwargs)

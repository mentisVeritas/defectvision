"""
Autoencoder architectures for DefectVision anomaly detection.

- ``conv_ae``: classic encoder → FC bottleneck → decoder (legacy).
- ``unet``: U-Net autoencoder with skip connections for fine local detail.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two 3×3 conv blocks with batch norm and LeakyReLU."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DownBlock(nn.Module):
    """Encoder step: conv → save skip → pool."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        skip = self.conv(x)
        return self.pool(skip), skip


class UpBlock(nn.Module):
    """Decoder step: upsample → concat skip → conv."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = DoubleConv(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UnetAutoencoder(nn.Module):
    """
    U-Net autoencoder with skip connections.

    Skip paths preserve wire/insulation detail that a plain AE loses in the
    FC bottleneck — better for small defects (poke, missing wire).
    """

    ARCHITECTURE = "unet"

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        model_cfg = config.get("model", {})
        img_size = config["data"]["img_size"]
        if img_size % 16 != 0:
            raise ValueError(f"img_size ({img_size}) must be divisible by 16.")

        base = int(model_cfg.get("base_channels", 32))
        self.img_size = img_size
        self.base_channels = base

        self.inc = DoubleConv(3, base)
        self.down1 = DownBlock(base, base * 2)
        self.down2 = DownBlock(base * 2, base * 4)
        self.down3 = DownBlock(base * 4, base * 8)
        self.down4 = DownBlock(base * 8, base * 8)
        self.bottleneck = DoubleConv(base * 8, base * 8)

        self.up1 = UpBlock(base * 8, base * 8, base * 4)
        self.up2 = UpBlock(base * 4, base * 8, base * 2)
        self.up3 = UpBlock(base * 2, base * 4, base)
        self.up4 = UpBlock(base, base * 2, base)
        self.outc = nn.Sequential(
            nn.Conv2d(base, 3, kernel_size=1),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Bottleneck tensor (for API compatibility with conv AE)."""
        x1 = self.inc(x)
        x2, _ = self.down1(x1)
        x3, _ = self.down2(x2)
        x4, _ = self.down3(x3)
        x5, _ = self.down4(x4)
        return self.bottleneck(x5)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode from bottleneck only — skips are unavailable; use ``forward`` for full recon."""
        raise NotImplementedError(
            "U-Net decode requires skip tensors; call forward(x) instead."
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2, s1 = self.down1(x1)
        x3, s2 = self.down2(x2)
        x4, s3 = self.down3(x3)
        x5, s4 = self.down4(x4)
        x = self.bottleneck(x5)
        x = self.up1(x, s4)
        x = self.up2(x, s3)
        x = self.up3(x, s2)
        x = self.up4(x, s1)
        return self.outc(x)


class ConvolutionalAutoencoder(nn.Module):
    """
    Convolutional Autoencoder built from scratch (no pretrained weights).

    Input/output spatial size is determined by ``img_size`` in config (default 256).
    Four MaxPool stages downsample by 2^4 = 16, yielding a 16×16 spatial bottleneck
    when img_size=256.
    """

    ARCHITECTURE = "conv_ae"

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        latent_dim = config["model"]["latent_dim"]
        img_size = config["data"]["img_size"]

        if img_size % 16 != 0:
            raise ValueError(
                f"img_size ({img_size}) must be divisible by 16 for 4 pooling stages."
            )

        self.img_size = img_size
        self.latent_dim = latent_dim
        self.bottleneck_spatial = img_size // 16
        self.bottleneck_channels = 256
        self.flatten_dim = self.bottleneck_channels * self.bottleneck_spatial ** 2

        self.enc1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.MaxPool2d(2),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.MaxPool2d(2),
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.MaxPool2d(2),
        )
        self.enc4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.MaxPool2d(2),
        )

        self.fc_encode = nn.Linear(self.flatten_dim, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, self.flatten_dim)

        self.dec1 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.dec2 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.dec3 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.dec4 = nn.Sequential(
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self.enc1(x)
        x = self.enc2(x)
        x = self.enc3(x)
        x = self.enc4(x)
        x = torch.flatten(x, start_dim=1)
        return self.fc_encode(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc_decode(z)
        x = x.view(-1, self.bottleneck_channels, self.bottleneck_spatial, self.bottleneck_spatial)
        x = self.dec1(x)
        x = self.dec2(x)
        x = self.dec3(x)
        x = self.dec4(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode(x)
        return self.decode(z)


def get_model_architecture(config: dict[str, Any]) -> str:
    """Return normalized architecture id from config."""
    return str(config.get("model", {}).get("architecture", "conv_ae")).lower()


def get_model_checkpoint_path(config: dict[str, Any], *, for_training_best: bool = False) -> str:
    """
    Default checkpoint path per architecture.

    ``conv_ae`` → ``models/conv_ae_best.pth`` (production until U-Net is validated).
    ``unet`` → ``models/unet_best.pth``.
  """
    arch = get_model_architecture(config)
    if for_training_best:
        return f"models/{arch}_best.pth"
    for section in ("evaluation", "app"):
        path = config.get(section, {}).get("model_path")
        if path:
            return str(path)
    return f"models/{arch}_best.pth"


def build_model(config: dict[str, Any]) -> nn.Module:
    """Instantiate autoencoder from config (``model.architecture``)."""
    arch = get_model_architecture(config)
    if arch in ("unet", "unet_ae"):
        return UnetAutoencoder(config)
    if arch in ("conv_ae", "conv", "ae"):
        return ConvolutionalAutoencoder(config)
    raise ValueError(f"Unknown model.architecture: {arch!r}")


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

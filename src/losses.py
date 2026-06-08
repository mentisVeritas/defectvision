"""Reconstruction losses for DefectVision autoencoder training."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gaussian_window(window_size: int, sigma: float, channel: int, device: torch.device) -> torch.Tensor:
    """Create a 2D Gaussian kernel for SSIM."""
    coords = torch.arange(window_size, device=device, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_2d = g.outer(g).unsqueeze(0).unsqueeze(0)
    return window_2d.expand(channel, 1, window_size, window_size).contiguous()


def _ssim_map(
    x: torch.Tensor,
    y: torch.Tensor,
    window: torch.Tensor,
    channel: int,
) -> torch.Tensor:
    """Per-image SSIM map averaged over spatial dims (higher = more similar)."""
    padding = window.size(-1) // 2
    mu_x = F.conv2d(x, window, padding=padding, groups=channel)
    mu_y = F.conv2d(y, window, padding=padding, groups=channel)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = F.conv2d(x * x, window, padding=padding, groups=channel) - mu_x2
    sigma_y2 = F.conv2d(y * y, window, padding=padding, groups=channel) - mu_y2
    sigma_xy = F.conv2d(x * y, window, padding=padding, groups=channel) - mu_xy

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    )
    return ssim.mean(dim=(1, 2, 3))


class CombinedReconstructionLoss(nn.Module):
    """MSE + (1 - SSIM) for sharper reconstructions and better anomaly separation."""

    def __init__(
        self,
        mse_weight: float = 1.0,
        ssim_weight: float = 0.5,
        window_size: int = 11,
    ):
        super().__init__()
        self.mse_weight = mse_weight
        self.ssim_weight = ssim_weight
        self.window_size = window_size
        self._window: torch.Tensor | None = None
        self._window_device: torch.device | None = None

    def _get_window(self, channel: int, device: torch.device) -> torch.Tensor:
        if self._window is None or self._window_device != device:
            self._window = _gaussian_window(self.window_size, 1.5, channel, device)
            self._window_device = device
        return self._window

    def forward(self, reconstructed: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mse = F.mse_loss(reconstructed, target)
        if self.ssim_weight <= 0:
            return self.mse_weight * mse

        channel = target.size(1)
        window = self._get_window(channel, target.device)
        ssim_vals = _ssim_map(target, reconstructed, window, channel)
        ssim_loss = (1.0 - ssim_vals).mean()
        return self.mse_weight * mse + self.ssim_weight * ssim_loss


def build_loss(config: dict[str, Any]) -> nn.Module:
    """Build training criterion from config."""
    loss_cfg = config.get("training", {}).get("loss", {})
    return CombinedReconstructionLoss(
        mse_weight=float(loss_cfg.get("mse_weight", 1.0)),
        ssim_weight=float(loss_cfg.get("ssim_weight", 0.5)),
    )

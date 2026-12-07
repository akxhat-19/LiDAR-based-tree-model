"""Inference model definition matching the saved Objective 3 checkpoint."""

from __future__ import annotations

import math

import numpy as np
import torch
from PIL import Image
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
        self.skip = (
            nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, stride, bias=False), nn.BatchNorm2d(out_channels))
            if stride != 1 or in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = self.act(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.act(x + residual)


class HeightRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 5, 2, 2, bias=False), nn.BatchNorm2d(32), nn.SiLU(inplace=True),
            ResidualBlock(32, 32),
            ResidualBlock(32, 64, 2), ResidualBlock(64, 64),
            ResidualBlock(64, 128, 2), ResidualBlock(128, 128),
            ResidualBlock(128, 192, 2), ResidualBlock(192, 192),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Linear(192, 64), nn.SiLU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x)).squeeze(1)


def prepare_crop(rgb: np.ndarray, bbox: tuple[float, float, float, float], image_size: int) -> torch.Tensor:
    """Apply the same crop, resize and normalization used during model training."""
    height, width = rgb.shape[:2]
    x, y, box_w, box_h = bbox
    if not all(math.isfinite(v) for v in bbox) or box_w <= 0 or box_h <= 0:
        raise ValueError("Bounding box must contain finite x, y, width, height values with positive width and height.")
    cx, cy = x + box_w / 2.0, y + box_h / 2.0
    side = max(box_w, box_h) * 1.35
    left = max(0, int(math.floor(cx - side / 2.0)))
    top = max(0, int(math.floor(cy - side / 2.0)))
    right = min(width, int(math.ceil(cx + side / 2.0)))
    bottom = min(height, int(math.ceil(cy + side / 2.0)))
    if right <= left or bottom <= top:
        raise ValueError("Bounding box does not overlap the uploaded image.")
    crop = np.asarray(rgb[top:bottom, left:right, :3], dtype=np.uint8)
    image = Image.fromarray(crop, mode="RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - 0.5) / 0.5
    tensor = torch.from_numpy(np.ascontiguousarray(np.moveaxis(array, -1, 0))).unsqueeze(0)
    return tensor

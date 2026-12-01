"""Architecture de l'encodeur contrastif (notebook 04)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import EMBEDDING_DIM, NB_BANDES, PROJECTION_DIM


class SpectralCNNBackbone(nn.Module):
    """CNN léger à 4 blocs Conv-BN-ReLU (+ MaxPool) → embedding h de dimension 128."""

    def __init__(self, in_channels: int = NB_BANDES, embedding_dim: int = EMBEDDING_DIM):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, embedding_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(embedding_dim), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, x):
        return self.features(x).view(x.size(0), -1)


class ProjectionHead(nn.Module):
    """MLP de projection SimCLR → z normalisé (dimension 64)."""

    def __init__(self, embedding_dim: int = EMBEDDING_DIM, projection_dim: int = PROJECTION_DIM):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embedding_dim, projection_dim),
        )

    def forward(self, h):
        return F.normalize(self.mlp(h), dim=1)


class ContrastiveEncoder(nn.Module):
    """Backbone + tête de projection (NT-Xent) + classifieur linéaire faible (weak labels)."""

    def __init__(self, in_channels: int = NB_BANDES, embedding_dim: int = EMBEDDING_DIM,
                 projection_dim: int = PROJECTION_DIM):
        super().__init__()
        self.backbone = SpectralCNNBackbone(in_channels, embedding_dim)
        self.projection = ProjectionHead(embedding_dim, projection_dim)
        self.weak_classifier = nn.Linear(embedding_dim, 2)

    def forward(self, x):
        h = self.backbone(x)
        z = self.projection(h)
        logits = self.weak_classifier(h)
        return h, z, logits

    @torch.no_grad()
    def get_embeddings(self, x):
        return self.backbone(x)


def load_model(path, device: str | torch.device = "cpu") -> ContrastiveEncoder:
    """Charge un checkpoint (`{'model_state': ...}` ou state_dict brut) en mode évaluation."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt.get("model_state", ckpt) if isinstance(ckpt, dict) else ckpt
    model = ContrastiveEncoder().to(device)
    model.load_state_dict(state)
    model.eval()
    return model

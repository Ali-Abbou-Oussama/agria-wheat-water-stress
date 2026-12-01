"""Pertes : NT-Xent (SimCLR) et perte combinée avec supervision faible (notebook 04)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import LAMBDA_CONTRASTIVE, LAMBDA_WEAK, TEMPERATURE


class NTXentLoss(nn.Module):
    """Normalized Temperature-scaled Cross Entropy (Chen et al., 2020)."""

    def __init__(self, temperature: float = TEMPERATURE):
        super().__init__()
        self.temperature = temperature

    def forward(self, z1, z2):
        b = z1.shape[0]
        z = torch.cat([z1.float(), z2.float()], dim=0)          # float32 (stabilité AMP)
        sim = torch.mm(z, z.t()) / self.temperature
        mask = torch.eye(2 * b, dtype=torch.bool, device=z.device)
        sim.masked_fill_(mask, float("-inf"))
        targets = torch.cat([torch.arange(b, 2 * b, device=z.device),
                             torch.arange(0, b, device=z.device)])
        return F.cross_entropy(sim, targets)


class CombinedLoss(nn.Module):
    """L = λ_c · NT-Xent + λ_w · CE(weak labels), avec λ_c = 0,7 et λ_w = 0,3."""

    def __init__(self, temperature: float = TEMPERATURE,
                 lambda_c: float = LAMBDA_CONTRASTIVE, lambda_w: float = LAMBDA_WEAK):
        super().__init__()
        self.ntxent = NTXentLoss(temperature)
        self.ce_weak = nn.CrossEntropyLoss()
        self.lambda_c = lambda_c
        self.lambda_w = lambda_w

    def forward(self, z1, z2, logits, labels):
        loss_c = self.ntxent(z1, z2)
        loss_w = self.ce_weak(logits.float(), labels)
        return self.lambda_c * loss_c + self.lambda_w * loss_w, loss_c, loss_w

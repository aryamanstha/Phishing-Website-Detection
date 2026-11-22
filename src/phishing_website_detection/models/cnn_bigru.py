"""Char-CNN + BiGRU + attention (URL text only).

URL -> encoder (128) -> dropout 0.5 -> dense(64) -> ReLU -> dropout 0.5 -> logit
"""

import torch
from torch import nn

from .encoder import URLEncoder


class CNNBiGRU(nn.Module):
    uses_features = False

    def __init__(self, n_features: int | None = None):  # n_features accepted for a uniform interface
        super().__init__()
        self.encoder = URLEncoder()
        self.head = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(self.encoder.out_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor, feats: torch.Tensor | None = None) -> torch.Tensor:
        z, _ = self.encoder(x, lengths)
        return self.head(z).squeeze(-1)

"""Char-CNN + BiGRU + attention with an RBF-KAN head.

URL → encoder (128) → dense(32) → LayerNorm ──┐
                                              ├→ concat → dropout 0.3 → RBF-KAN (→ 16) → LayerNorm → dropout 0.3 → RBF-KAN (16 → 1) → logit
features (already scaled to [-3, 3]) ─────────┘

The text vector is projected to 32 dimensions first: a KAN layer straight on 128
inputs would have far more parameters (each input-output pair has its own function).
"""

import torch
from torch import nn

from .encoder import URLEncoder
from .rbf_kan import RBFKANLayer


class CNNBiGRUKAN(nn.Module):
    uses_features = True

    def __init__(self, n_features: int):
        super().__init__()
        self.encoder = URLEncoder()
        self.text_proj = nn.Sequential(nn.Linear(self.encoder.out_dim, 32), nn.LayerNorm(32))
        self.dropout = nn.Dropout(0.3)
        self.kan1 = RBFKANLayer(32 + n_features, 16)
        self.norm = nn.LayerNorm(16)
        self.kan2 = RBFKANLayer(16, 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        z, _ = self.encoder(x, lengths)
        fused = self.dropout(torch.cat([self.text_proj(z), feats], dim=1))
        return self.kan2(self.dropout(self.norm(self.kan1(fused)))).squeeze(-1)

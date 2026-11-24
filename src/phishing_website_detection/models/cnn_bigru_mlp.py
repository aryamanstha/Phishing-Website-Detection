"""Char-CNN + BiGRU + attention + MLP feature branch (late fusion).

Used as the neural part of the TF-IDF + CNN-BiGRU-attention + MLP model (cnn_bigru_mlp_tfidf.py).

URL ───────→ encoder (128) → LayerNorm ──────────────────┐
                                                         ├→ concat (160) → dropout 0.5 → dense(64) → ReLU → dropout 0.5 → logit
features → dense(32) → BatchNorm → ReLU → dropout 0.3 ───┘

LayerNorm and BatchNorm keep the text vector from drowning out the feature vector.
"""

import torch
from torch import nn

from .encoder import URLEncoder


class CNNBiGRUMLP(nn.Module):
    uses_features = True

    def __init__(self, n_features: int):
        super().__init__()
        self.encoder = URLEncoder()
        self.text_norm = nn.LayerNorm(self.encoder.out_dim)
        self.feat_branch = nn.Sequential(
            nn.Linear(n_features, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(0.3)
        )
        self.head = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(self.encoder.out_dim + 32, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        z, _ = self.encoder(x, lengths)
        fused = torch.cat([self.text_norm(z), self.feat_branch(feats)], dim=1)
        return self.head(fused).squeeze(-1)

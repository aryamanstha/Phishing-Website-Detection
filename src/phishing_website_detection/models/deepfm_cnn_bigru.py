"""DeepFM (Guo et al., 2017) with the Char-CNN + BiGRU + attention URL encoder in the deep part.

TF-IDF n-grams ──→ 1st order: one weight per n-gram (like the TF-IDF linear part of cnn_bigru_mlp_tfidf.py) ┐
                                                                                                  │
50 numeric      ┌→ 1st order: Σ wᵢxᵢ                                                              │
features ───────┤→ 2nd order (FM): Σ_{i<j} ⟨vᵢ,vⱼ⟩ xᵢxⱼ over the shared k-dim feature embeddings ──┼→ sum → sigmoid
(shared vᵢ)     └→ feature embeddings (50·k) ─┐                                                   │
                                              ├→ MLP → y_DNN ──────────────────────────────────────┘
URL chars → URLEncoder (encoder.py) → 128-d ──┘

By default the pairwise (FM) interactions and the deep part's shared embeddings cover the 50
numeric features only; n-grams get a single 1st-order weight each. On the domain-grouped split,
giving every n-gram an embedding and pairwise interactions (fm_ngrams=True) made the model
memorize training domains: it peaked after 1 epoch (test PR-AUC 0.788 vs 0.812 for the default).
"""

import torch
import torch.nn.functional as F
from torch import nn

from .encoder import URLEncoder


class DeepFMCNNBiGRU(nn.Module):
    uses_features = True
    uses_tfidf = True

    def __init__(
        self,
        n_features: int,
        n_tfidf: int,
        k: int = 8,
        fm_ngrams: bool = False,
        hidden: tuple[int, ...] = (256, 128),
        dropout: float = 0.5,
    ):
        super().__init__()
        self.fm_ngrams = fm_ngrams
        # 1st order
        self.ngram_w = nn.EmbeddingBag(n_tfidf, 1, mode="sum")
        nn.init.zeros_(self.ngram_w.weight)
        self.feat_w = nn.Linear(n_features, 1)
        # shared 2nd-order embeddings
        if fm_ngrams:
            self.ngram_v = nn.EmbeddingBag(n_tfidf, k, mode="sum")
            nn.init.normal_(self.ngram_v.weight, std=0.01)
        self.feat_v = nn.Parameter(torch.randn(n_features, k) * 0.01)
        # deep part
        self.encoder = URLEncoder()
        self.text_norm = nn.LayerNorm(self.encoder.out_dim)
        layers, d = [], (k if fm_ngrams else 0) + n_features * k + self.encoder.out_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
        feats: torch.Tensor,
        tfidf: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        ids, offsets, values = tfidf
        first = self.ngram_w(ids, offsets, per_sample_weights=values).squeeze(-1) + self.feat_w(feats).squeeze(-1)

        # FM: ½ Σ_f [(Σ vᵢxᵢ)² − Σ vᵢ²xᵢ²]
        feat_vx = feats.unsqueeze(-1) * self.feat_v                      # (B, n_features, k)
        total, squares = feat_vx.sum(1), (feat_vx ** 2).sum(1)
        deep_parts = [feat_vx.flatten(1)]
        if self.fm_ngrams:
            ngram_sum = self.ngram_v(ids, offsets, per_sample_weights=values)
            ngram_sq = F.embedding_bag(ids, self.ngram_v.weight ** 2, offsets, mode="sum",
                                       per_sample_weights=values ** 2)
            total, squares = total + ngram_sum, squares + ngram_sq
            deep_parts.insert(0, ngram_sum)
        second = 0.5 * (total ** 2 - squares).sum(-1)

        z, _ = self.encoder(x, lengths)
        deep = self.mlp(torch.cat(deep_parts + [self.text_norm(z)], dim=1)).squeeze(-1)
        return first + second + deep

"""Wide & Deep: TF-IDF linear model + Char-CNN + BiGRU + attention + MLP, trained together.

TF-IDF char 3-5-grams (sparse) → linear layer ("wide") ──────────────────┐
                                                                         ├→ wide logit + deep logit → sigmoid
URL + numeric features → CNNBiGRUMLP (see cnn_bigru_mlp.py) ("deep") ────┘

The wide part is a logistic regression over TF-IDF n-grams (one weight per n-gram), so
it can memorize specific patterns such as ".tk/" or "-login". The deep part is the
unchanged CNN-BiGRU-attention + MLP model. Because both are trained jointly on one loss,
the deep part learns what the TF-IDF n-grams miss (Cheng et al., 2016).

The wide layer is an nn.EmbeddingBag with 1 output: for each URL it sums
weight[n-gram] * tfidf_value over the URL's non-zero n-grams, which is exactly a
linear layer on the sparse TF-IDF vector, without building a dense 200k-column matrix.
"""

import torch
from torch import nn

from .cnn_bigru_mlp import CNNBiGRUMLP


class CNNBiGRUMLPTFIDF(nn.Module):
    uses_features = True
    uses_tfidf = True

    def __init__(self, n_features: int, n_tfidf: int):
        super().__init__()
        self.deep = CNNBiGRUMLP(n_features)
        self.wide = nn.EmbeddingBag(n_tfidf, 1, mode="sum")
        nn.init.zeros_(self.wide.weight)  # start from the deep model's predictions
        self.wide_bias = nn.Parameter(torch.zeros(1))

    def wide_logit(self, tfidf: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        ids, offsets, values = tfidf
        return self.wide(ids, offsets, per_sample_weights=values).squeeze(-1) + self.wide_bias

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
        feats: torch.Tensor,
        tfidf: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        return self.deep(x, lengths, feats) + self.wide_logit(tfidf)

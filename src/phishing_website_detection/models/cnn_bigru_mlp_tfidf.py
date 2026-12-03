"""TF-IDF + Char-CNN + BiGRU + attention + MLP: a TF-IDF linear part and a neural part, trained together.

TF-IDF char 3-5-grams (sparse) → linear layer (TF-IDF linear part) ─────────┐
                                                                            ├→ linear logit + neural logit → sigmoid
URL + numeric features → CNNBiGRUMLP (see cnn_bigru_mlp.py) (neural part) ──┘

The TF-IDF linear part is a linear layer over TF-IDF n-grams (one weight per n-gram),
so it can memorize specific patterns such as ".tk/" or "-login". The neural part is the
CNN-BiGRU-attention encoder with the MLP head (cnn_bigru_mlp.py). Because both are trained jointly on one loss,
the neural part learns what the TF-IDF n-grams miss (joint linear + neural training as in
Cheng et al., 2016).

The linear layer is an nn.EmbeddingBag with 1 output: for each URL it sums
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
        self.neural = CNNBiGRUMLP(n_features)
        self.tfidf_linear = nn.EmbeddingBag(n_tfidf, 1, mode="sum")
        nn.init.zeros_(self.tfidf_linear.weight)  # start from the neural part's predictions
        self.tfidf_bias = nn.Parameter(torch.zeros(1))

    def tfidf_logit(self, tfidf: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        ids, offsets, values = tfidf
        return self.tfidf_linear(ids, offsets, per_sample_weights=values).squeeze(-1) + self.tfidf_bias

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
        feats: torch.Tensor,
        tfidf: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        return self.neural(x, lengths, feats) + self.tfidf_logit(tfidf)

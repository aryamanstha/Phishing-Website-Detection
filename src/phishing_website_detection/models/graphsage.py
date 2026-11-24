"""GraphSAGE (Hamilton et al., 2017) on the URL / n-gram graph (see graph.py).

        URL nodes                              n-gram nodes
 numeric features (50) → dense → h_u⁰        hashed embedding (8) → dense → h_n⁰
              │                                        │
              │      ┌─────── layer 1 (URL → n-gram) ──┘
              ├─────►│ h_n¹ = ReLU(W₁ [ h_n⁰ ‖ mean of h_u⁰ over the URLs containing the n-gram ])
              │      └──────────────┬─────────────────
              │                     │
              │      ┌───── layer 2 (n-gram → URL) ────┘
              └─────►│ h_u¹ = ReLU(W₂ [ h_u⁰ ‖ mean of h_n¹ over the URL's n-grams ])
                     └──────────────┬─────────────────
                                    ▼
                         MLP → logit for every URL node

Two hops (URL → n-gram → URL): each URL combines its own features with information from
the other URLs that share its n-grams. The "mean" uses TF-IDF edge weights, normalized so
that each node's neighbor weights sum to 1. Concatenating the node's own vector ([own ‖
neighbors]) is what makes it GraphSAGE rather than a plain GCN: a URL's own features are
never averaged away.

The learned n-gram embeddings let n-gram nodes carry information that the URL features
alone don't (e.g. that ".tk/" is suspicious), similar to TF-IDF weights in a linear model.

Overfitting: with one trainable vector per n-gram (~200k vectors) the model memorized the
training URLs (train accuracy 0.98 while validation loss rose steadily). Three defaults
counter this:
- hashed n-gram embeddings: n-grams share `n_buckets` (4,096) embedding vectors, chosen by a
  fixed random hash, so there are ~50x fewer n-gram parameters and rare n-grams can't each
  get their own memorized vector
- node dropout 0.3 (DropNode / DropEdge-style, Rong et al. 2020): each training step ignores a
  random 30% of the source nodes in every aggregation
- feature dropout 0.5, plus weight decay 0.05 and a lower learning rate (2e-3), set in the notebook
"""

import torch
import torch.nn.functional as F
from torch import nn


class SAGELayer(nn.Module):
    """h_target ← ReLU(W [h_target ‖ mean of neighbors]), then LayerNorm."""

    def __init__(self, d: int):
        super().__init__()
        self.linear = nn.Linear(2 * d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, h_target: torch.Tensor, h_source: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        neighbors = adjacency @ h_source  # sparse (targets × sources) @ dense (sources × d): weighted mean
        return self.norm(F.relu(self.linear(torch.cat([h_target, neighbors], dim=1))))


class GraphSAGE(nn.Module):
    uses_graph = True

    def __init__(
        self, n_features: int, n_ngrams: int, d: int = 64, ngram_dim: int = 8, dropout: float = 0.5,
        node_drop: float = 0.3, n_buckets: int | None = 4096, seed: int = 0,
    ):
        super().__init__()
        # node dropout (DropNode / DropEdge-style, Rong et al. 2020): during training, each
        # message-passing step ignores a random share of the source nodes, so a URL can't rely
        # on any single n-gram (or an n-gram on any single URL)
        self.node_drop = node_drop
        self.url_in = nn.Sequential(nn.Linear(n_features, d), nn.LayerNorm(d), nn.ReLU())
        # hashed embeddings: each n-gram maps to one of n_buckets shared vectors
        # (n_buckets=None gives every n-gram its own vector, the original design)
        n_rows = n_ngrams if n_buckets is None else n_buckets
        if n_buckets is None:
            bucket = torch.arange(n_ngrams)
        else:
            bucket = torch.randint(0, n_buckets, (n_ngrams,), generator=torch.Generator().manual_seed(seed))
        self.register_buffer("ngram_bucket", bucket)
        self.ngram_emb = nn.Embedding(n_rows, ngram_dim)
        nn.init.normal_(self.ngram_emb.weight, std=0.1)
        self.ngram_in = nn.Linear(ngram_dim, d)
        self.to_ngram = SAGELayer(d)  # layer 1: URLs → n-grams
        self.to_url = SAGELayer(d)    # layer 2: n-grams → URLs
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, 1))

    def drop_nodes(self, h: torch.Tensor) -> torch.Tensor:
        """Zero whole rows (nodes) at random during training, rescaling the rest."""
        if not self.training or self.node_drop == 0:
            return h
        keep = torch.rand(h.shape[0], 1, device=h.device) >= self.node_drop
        return h * keep / (1 - self.node_drop)

    def forward(self, graph) -> torch.Tensor:
        """Returns a logit for every URL node (train, validation and test)."""
        h_url = self.url_in(graph.features)                                      # (n_urls, d)
        h_ngram = self.ngram_in(self.dropout(self.ngram_emb(self.ngram_bucket)))  # (n_ngrams, d)
        h_ngram = self.to_ngram(h_ngram, self.drop_nodes(self.dropout(h_url)), graph.ngram_url)   # layer 1
        h_url = self.to_url(h_url, self.drop_nodes(self.dropout(h_ngram)), graph.url_ngram)       # layer 2
        return self.head(self.dropout(h_url)).squeeze(-1)

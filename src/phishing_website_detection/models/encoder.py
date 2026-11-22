"""Shared URL encoder: Char-CNN + BiGRU + attention.

chars -> embedding (64) -> dropout 0.2 -> Conv1D k=3,5,7 (64 each, "same" padding) -> concat (192)
      -> spatial dropout 0.2 -> MaxPool(2) -> BiGRU (64 per direction) -> dropout 0.3
      -> masked attention pooling -> 128-d

Padding is masked everywhere: padded positions are zeroed after the convolutions and
excluded from attention. For the backward GRU, each URL is reversed within its own
length, run through a forward GRU and flipped back. This gives a correct bidirectional
pass without reading padding, and avoids packed sequences, which are about 5x slower
on Apple GPUs (MPS).
"""

import torch
import torch.nn.functional as F
from torch import nn

PAD, UNK = 0, 1
# Printable ASCII (space to "~") -> 2..96, anything else -> UNK, 0 is padding.
CHAR2ID = {chr(c): c - 30 for c in range(32, 127)}
VOCAB_SIZE = 97


def reverse_within_length(h: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Reverse the first `length` steps of each sequence; padding positions stay in place."""
    B, T, D = h.shape
    pos = torch.arange(T, device=h.device).unsqueeze(0)
    idx = torch.where(pos < lengths.unsqueeze(1), lengths.unsqueeze(1) - 1 - pos, pos)
    return h.gather(1, idx.unsqueeze(-1).expand(B, T, D))


class URLEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        emb_dim: int = 64,
        n_filters: int = 64,
        kernels: tuple[int, ...] = (3, 5, 7),
        gru_hidden: int = 64,
        emb_dropout: float = 0.2,
        conv_dropout: float = 0.2,
        rnn_dropout: float = 0.3,
    ):
        # Sizes and dropout were reduced/increased from the first version (128 filters,
        # 128 GRU units, embedding dropout 0.1 only) to curb overfitting: validation loss
        # rose after a few epochs while training loss kept falling.
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.emb_dropout = nn.Dropout(emb_dropout)
        self.convs = nn.ModuleList(nn.Conv1d(emb_dim, n_filters, k, padding="same") for k in kernels)
        # Spatial dropout: drops whole feature maps, so the model can't rely on a single n-gram detector
        self.conv_dropout = nn.Dropout1d(conv_dropout)
        self.pool = nn.MaxPool1d(2, ceil_mode=True)
        conv_out = n_filters * len(kernels)
        self.gru_fwd = nn.GRU(conv_out, gru_hidden, batch_first=True)
        self.gru_bwd = nn.GRU(conv_out, gru_hidden, batch_first=True)
        self.rnn_dropout = nn.Dropout(rnn_dropout)
        self.attn = nn.Sequential(
            nn.Linear(2 * gru_hidden, 64), nn.Tanh(), nn.Linear(64, 1, bias=False)
        )
        self.out_dim = 2 * gru_hidden

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, T) char ids, lengths: (B,) true lengths. Returns (B, out_dim) vector and (B, T/2) attention weights."""
        T = x.size(1)
        mask = torch.arange(T, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)  # (B, T)

        h = self.emb_dropout(self.embedding(x)).transpose(1, 2)  # (B, E, T)
        h = torch.cat([F.relu(conv(h)) for conv in self.convs], dim=1)  # (B, 192, T)
        h = self.conv_dropout(h) * mask.unsqueeze(1)  # zero padding
        h = self.pool(h).transpose(1, 2)  # (B, T/2, 192)

        lengths2 = (lengths + 1) // 2
        mask2 = torch.arange(h.size(1), device=x.device).unsqueeze(0) < lengths2.unsqueeze(1)

        out_f, _ = self.gru_fwd(h)
        out_b, _ = self.gru_bwd(reverse_within_length(h, lengths2))
        out_b = reverse_within_length(out_b, lengths2)
        out = self.rnn_dropout(torch.cat([out_f, out_b], dim=-1))  # (B, T/2, 128)

        scores = self.attn(out).squeeze(-1).masked_fill(~mask2, float("-inf"))
        weights = torch.softmax(scores, dim=1)  # (B, T/2)
        return (weights.unsqueeze(-1) * out).sum(1), weights

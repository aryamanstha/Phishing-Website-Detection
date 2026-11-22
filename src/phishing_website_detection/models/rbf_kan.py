"""RBF-KAN layer (FastKAN-style).

Each input-output connection has its own learnable 1-D function, built from Gaussian
bumps centred on a fixed grid:

    phi(x) = sum_i w_i * exp(-((x - c_i) / h)^2)

plus a SiLU "base" path, as in the original KAN, which helps training.
Inputs should lie roughly inside [grid_min, grid_max]; values far outside the grid
get almost no response from the basis functions.
"""

import torch
import torch.nn.functional as F
from torch import nn


class RBFKANLayer(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_centers: int = 10,
        grid_min: float = -3.0,
        grid_max: float = 3.0,
    ):
        super().__init__()
        self.register_buffer("centers", torch.linspace(grid_min, grid_max, num_centers))
        self.width = (grid_max - grid_min) / (num_centers - 1)
        self.spline = nn.Linear(in_features * num_centers, out_features, bias=False)
        nn.init.trunc_normal_(self.spline.weight, std=0.1)
        self.base = nn.Linear(in_features, out_features)

    def basis(self, x: torch.Tensor) -> torch.Tensor:
        """(B, in) -> (B, in, num_centers) Gaussian basis activations."""
        return torch.exp(-(((x.unsqueeze(-1) - self.centers) / self.width) ** 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(F.silu(x)) + self.spline(self.basis(x).flatten(1))

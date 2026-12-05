"""Independent Gaussian perturbations centered on observed inputs."""

import torch
from torch import Tensor, nn

from models.meta_data import (
    MetaData, observation_metadata, positive_integer, validate_observations,
)


class GaussianSampler(nn.Module):
    """Draw N(y, diag(noise_variances)) using reported variances in metadata.

    These perturbations are not generally a posterior. Variances can be
    zero, and samples retain gradients through y and positive variances.
    Uses PyTorch's device RNG (seed with torch.manual_seed).
    """

    def mean(self, y: Tensor, meta_data: MetaData | None = None) -> Tensor:
        return y

    def forward(self, y: Tensor, n_samples: int, meta_data: MetaData | None = None) -> Tensor:
        validate_observations(y)
        positive_integer(n_samples, "n_samples")
        variances = observation_metadata(meta_data, "noise_variances", y)
        if not torch.isfinite(variances).all() or (variances < 0).any():
            raise ValueError("noise_variances must be finite and nonnegative.")
        # Avoid sqrt's singular derivative at zero; the deterministic branch
        # has zero derivative with respect to a zero variance.
        positive = variances > 0
        std = torch.where(positive, variances, torch.ones_like(variances)).sqrt()
        std = torch.where(positive, std, torch.zeros_like(std))
        noise = torch.randn((y.shape[0], n_samples, *y.shape[1:]),
                            device=y.device, dtype=y.dtype)
        return y.unsqueeze(1) + std.unsqueeze(1) * noise

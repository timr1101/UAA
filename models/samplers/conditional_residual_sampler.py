"""Deterministic conditional trajectories with learned residual bases and weights."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn

from models.meta_data import MetaData, key_padding_mask, positive_integer, validate_observations


_ACTIVATIONS = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU, "tanh": nn.Tanh}


@dataclass(frozen=True)
class ConditionalResidualConfig:
    n_candidates: int = 4
    n_basis: int = 3
    conv_channels: tuple[int, ...] = (64, 64)
    conv_kernel_sizes: tuple[int, ...] = (3,)
    pattern_kernel_size: int = 1
    activation: str = "gelu"
    pooling: str = "mean"
    mlp_hidden_dims: tuple[int, ...] = (64,)
    init_scale: float = 0.02

    def __post_init__(self):
        for name in ("n_candidates", "n_basis", "pattern_kernel_size"):
            positive_integer(getattr(self, name), name)
        for name in ("conv_channels", "conv_kernel_sizes", "mlp_hidden_dims"):
            values = tuple(getattr(self, name))
            for value in values:
                positive_integer(value, name)
            object.__setattr__(self, name, values)
        if not self.conv_channels:
            raise ValueError("conv_channels must specify at least one convolution.")
        if len(self.conv_kernel_sizes) == 1:
            object.__setattr__(self, "conv_kernel_sizes", self.conv_kernel_sizes * len(self.conv_channels))
        if len(self.conv_kernel_sizes) != len(self.conv_channels):
            raise ValueError("Supply one shared convolution kernel size or one per layer.")
        if self.activation not in _ACTIVATIONS:
            raise ValueError(f"activation must be one of {tuple(_ACTIVATIONS)}.")
        if self.pooling not in ("mean", "flatten"):
            raise ValueError("pooling must be mean or flatten.")
        if not math.isfinite(self.init_scale) or self.init_scale <= 0:
            raise ValueError("init_scale must be finite and positive.")


class ConditionalResidualTrajectorySampler(nn.Module):
    """Return (histories [B,K,T,1], weights [B,K]) using the forecaster's embeddings.

    The wrapper supplies ``embeddings=E(y)`` including positional encoding, so no
    separate embedding parameters are registered here. K is fixed by the config.
    """

    requires_embeddings = True
    deterministic = True

    def __init__(self, context_length: int, d_model: int, config: ConditionalResidualConfig | None = None):
        super().__init__()
        positive_integer(context_length, "context_length")
        positive_integer(d_model, "d_model")
        self.context_length, self.d_model = context_length, d_model
        self.config = config or ConditionalResidualConfig()
        cfg = self.config
        channels = (d_model, *cfg.conv_channels)
        self.backbone = nn.ModuleList(
            nn.Sequential(nn.Conv1d(in_channels, out_channels, kernel, padding="same"),
                          _ACTIVATIONS[cfg.activation]())
            for in_channels, out_channels, kernel in zip(channels, channels[1:], cfg.conv_kernel_sizes)
        )
        self.pattern_head = nn.Conv1d(channels[-1], cfg.n_basis, cfg.pattern_kernel_size, padding="same")
        pooled_width = channels[-1] * (context_length if cfg.pooling == "flatten" else 1)
        widths = (pooled_width, *cfg.mlp_hidden_dims)
        layers = []
        for first, second in zip(widths, widths[1:]):
            layers.extend((nn.Linear(first, second), _ACTIVATIONS[cfg.activation]()))
        self.mlp = nn.Sequential(*layers)
        self.coefficient_head = nn.Linear(widths[-1], cfg.n_candidates * cfg.n_basis)
        self.logit_head = nn.Linear(widths[-1], cfg.n_candidates)
        # Nonzero, distinct coefficients break candidate symmetry immediately.
        nn.init.normal_(self.coefficient_head.weight, std=cfg.init_scale / math.sqrt(widths[-1]))
        nn.init.normal_(self.coefficient_head.bias, std=cfg.init_scale)
        nn.init.normal_(self.logit_head.weight, std=cfg.init_scale / math.sqrt(widths[-1]))
        nn.init.zeros_(self.logit_head.bias)

    def forward(self, y: Tensor, n_samples: int, meta_data: MetaData | None = None, *, embeddings: Tensor):
        validate_observations(y)
        positive_integer(n_samples, "n_samples")
        if n_samples != self.config.n_candidates:
            raise ValueError("n_samples must equal the configured deterministic candidate count.")
        if y.shape[1:] != (self.context_length, 1):
            raise ValueError(f"Expected y with shape [B,{self.context_length},1].")
        if (embeddings.shape != (y.shape[0], self.context_length, self.d_model)
                or embeddings.device != y.device or embeddings.dtype != y.dtype):
            raise ValueError("Embeddings must have shape [B,T,d_model] and match y's device and dtype.")
        padding = key_padding_mask(meta_data, y)
        features = embeddings.transpose(1, 2)
        if padding is not None:
            y = y.masked_fill(padding[..., None], 0)
            features = features.masked_fill(padding[:, None], 0)
        if not torch.isfinite(y).all() or not torch.isfinite(features).all():
            raise ValueError("Unmasked observations and embeddings must be finite.")
        for layer in self.backbone:
            features = layer(features)
            if padding is not None:
                features = features.masked_fill(padding[:, None], 0)
        patterns = self.pattern_head(features)
        if padding is not None:
            patterns = patterns.masked_fill(padding[:, None], 0)
        if self.config.pooling == "flatten":
            pooled = features.transpose(1, 2).flatten(1)  # Time-major order.
        elif padding is None:
            pooled = features.mean(dim=-1)
        else:
            pooled = features.sum(dim=-1) / (~padding).sum(dim=-1, keepdim=True)
        hidden = self.mlp(pooled)
        coefficients = self.coefficient_head(hidden).reshape(y.shape[0], n_samples, self.config.n_basis)
        weights = self.logit_head(hidden).softmax(dim=-1)
        histories = y[:, None] + torch.bmm(coefficients, patterns).unsqueeze(-1)
        return histories, weights

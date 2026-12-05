"""Small Transformer components with an explicit boundary before the first FFN."""

import math

import torch
from torch import Tensor, nn

from models.meta_data import (
    MetaData, key_padding_mask, split_meta_data, validate_observations,
)
from models.toy_models.config import TransformerConfig


def make_norm(config: TransformerConfig) -> nn.Module:
    norm = nn.RMSNorm if config.norm_type == "rmsnorm" else nn.LayerNorm
    return norm(config.d_model, eps=config.norm_eps)


def make_activation(config: TransformerConfig) -> nn.Module:
    return nn.GELU() if config.activation == "gelu" else nn.ReLU()


def _clear_padding(x: Tensor, mask: Tensor | None) -> Tensor:
    return x if mask is None else x.masked_fill(mask.unsqueeze(-1), 0)


def _attention_mask(meta_data: MetaData | None, x: Tensor, n_heads: int):
    batch_size, length = x.shape[:2]
    batched, shared = split_meta_data(meta_data, batch_size)
    if "attn_mask" in batched:
        mask = batched["attn_mask"].to(device=x.device)
        if mask.shape != (batch_size, length, length):
            raise ValueError("Batched attn_mask must have shape [B,T,T].")
        mask = mask.repeat_interleave(n_heads, dim=0)
    elif "attn_mask" in shared:
        mask = torch.as_tensor(shared["attn_mask"], device=x.device)
        if mask.shape != (length, length):
            raise ValueError("Shared attn_mask must have shape [T,T].")
    else:
        return None
    if mask.dtype == torch.bool:
        return mask  # True means blocked, following nn.MultiheadAttention.
    if not mask.is_floating_point() or torch.isnan(mask).any() or torch.isposinf(mask).any():
        raise ValueError("attn_mask must be boolean or floating point without NaN/+inf.")
    return mask.to(dtype=x.dtype)


class SinusoidalPositionalEncoding(nn.Module):
    """Original sin/cos encoding with configurable base (not a literal period).

    PE(pos, 2i) = sin(pos / base**(2i/d_model)); odd coordinates use cos.
    Odd d_model is supported. Positions are context indices, not timestamps.
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        positions = torch.arange(config.context_length, dtype=torch.float64)[:, None]
        frequencies = torch.exp(
            -math.log(config.positional_encoding_base)
            * torch.arange(0, config.d_model, 2, dtype=torch.float64) / config.d_model
        )
        angles = positions * frequencies
        encoding = torch.empty(config.context_length, config.d_model, dtype=torch.float64)
        encoding[:, 0::2] = angles.sin()
        encoding[:, 1::2] = angles[:, :config.d_model // 2].cos()
        self.register_buffer("encoding", encoding.to(torch.get_default_dtype()).unsqueeze(0))

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[1] > self.encoding.shape[1]:
            raise ValueError("Sequence length exceeds positional encoding capacity.")
        return x + self.encoding[:, :x.shape[1]].to(dtype=x.dtype)


class AttentionSublayer(nn.Module):
    """Self-attention including output projection, residual, and normalization.

    Pre-norm: H = Z + MHA(Norm(Z)).
    Post-norm: H = Norm(Z + MHA(Z)). Thus post-normalization is inside H
    and inside the expectation when this is the first attention sublayer.
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.norm_first = config.norm_first
        self.norm = make_norm(config)
        self.attention = nn.MultiheadAttention(
            config.d_model, config.n_heads, dropout=config.dropout, batch_first=True,
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor, meta_data: MetaData | None = None) -> Tensor:
        padding = key_padding_mask(meta_data, x)
        x = _clear_padding(x, padding)
        attention_input = self.norm(x) if self.norm_first else x
        mask = _attention_mask(meta_data, x, self.attention.num_heads)
        if mask is not None:
            blocked = mask if mask.dtype == torch.bool else torch.isneginf(mask)
            if blocked.ndim == 2:
                blocked = blocked[None, None].expand(x.shape[0], self.attention.num_heads, -1, -1)
            else:
                blocked = blocked.reshape(x.shape[0], self.attention.num_heads, x.shape[1], x.shape[1])
            if padding is not None:
                blocked = blocked | padding[:, None, None, :]
            if blocked.all(dim=-1).any():
                raise ValueError("Each attention query must have at least one unmasked key.")
        attention_padding = padding
        if mask is not None and mask.dtype != torch.bool and padding is not None:
            attention_padding = torch.zeros_like(padding, dtype=x.dtype).masked_fill(padding, -torch.inf)
        message, _ = self.attention(
            attention_input, attention_input, attention_input,
            key_padding_mask=attention_padding, attn_mask=mask, need_weights=False,
        )
        result = x + self.dropout(message)
        if not self.norm_first:
            result = self.norm(result)
        return _clear_padding(result, padding)


class FeedForwardSublayer(nn.Module):
    """Two affine maps with an intermediate activation, norm and residual."""

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.norm_first = config.norm_first
        self.norm = make_norm(config)
        self.network = nn.Sequential(
            nn.Linear(config.d_model, config.ffn_dim), make_activation(config),
            nn.Dropout(config.dropout), nn.Linear(config.ffn_dim, config.d_model),
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor, meta_data: MetaData | None = None) -> Tensor:
        padding = key_padding_mask(meta_data, x)
        x = _clear_padding(x, padding)
        result = x + self.dropout(self.network(self.norm(x) if self.norm_first else x))
        if not self.norm_first:
            result = self.norm(result)
        return _clear_padding(result, padding)


class TransformerBlock(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.attention = AttentionSublayer(config)
        self.ffn = FeedForwardSublayer(config)

    def forward(self, x: Tensor, meta_data: MetaData | None = None) -> Tensor:
        return self.ffn(self.attention(x, meta_data), meta_data)


class InputToH(nn.Module):
    """Univariate observations -> embedding/positions -> first attention residual."""

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.context_length = config.context_length
        self.embedding = nn.Linear(1, config.d_model)
        self.positional_encoding = SinusoidalPositionalEncoding(config)
        self.attention = AttentionSublayer(config)

    def embed(self, y: Tensor, meta_data: MetaData | None = None) -> Tensor:
        """Shared input embedding and positional encoding, also used to condition samplers."""
        validate_observations(y)
        if y.shape[1:] != (self.context_length, 1):
            raise ValueError(f"Expected y with shape [B,{self.context_length},1].")
        padding = key_padding_mask(meta_data, y)
        y = _clear_padding(y, padding)
        if not torch.isfinite(y).all():
            raise ValueError("Unmasked observations must be finite.")
        z = self.positional_encoding(self.embedding(y))
        return _clear_padding(z, padding)

    def forward(self, y: Tensor, meta_data: MetaData | None = None) -> Tensor:
        return self.attention(self.embed(y, meta_data), meta_data)


class HToForecast(nn.Module):
    """First FFN, remaining blocks, optional final pre-norm, readout and head."""

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        self.first_ffn = FeedForwardSublayer(config)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_layers - 1))
        self.final_norm = make_norm(config) if config.norm_first and config.final_norm else nn.Identity()
        readout_dim = config.d_model * (config.context_length if config.readout == "flatten" else 1)
        widths = (readout_dim, *config.head_hidden_dims, config.output_dim)
        layers = []
        for index, (in_features, out_features) in enumerate(zip(widths, widths[1:])):
            layers.append(nn.Linear(in_features, out_features))
            if index < len(widths) - 2:
                layers.extend((make_activation(config), nn.Dropout(config.dropout)))
        self.head = nn.Sequential(*layers)

    def forward(self, h: Tensor, meta_data: MetaData | None = None) -> Tensor:
        if h.ndim != 3 or h.shape[1:] != (self.config.context_length, self.config.d_model):
            raise ValueError("H must have shape [B,context_length,d_model].")
        x = self.first_ffn(h, meta_data)
        for block in self.blocks:
            x = block(x, meta_data)
        padding = key_padding_mask(meta_data, x)
        x = _clear_padding(self.final_norm(x), padding)
        if self.config.readout == "flatten":
            pooled = x.flatten(start_dim=1)
        elif self.config.readout == "mean":
            pooled = x.mean(dim=1) if padding is None else x.sum(dim=1) / (~padding).sum(dim=1, keepdim=True)
        elif padding is None:
            pooled = x[:, -1]
        else:
            indices = torch.arange(x.shape[1], device=x.device).expand(x.shape[0], -1)
            last = indices.masked_fill(padding, -1).max(dim=1).values
            pooled = x[torch.arange(x.shape[0], device=x.device), last]
        return self.head(pooled)

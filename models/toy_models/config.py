"""Configuration shared by the toy Transformer and its components."""

from dataclasses import dataclass
import math

from models.meta_data import positive_integer


@dataclass(frozen=True)
class TransformerConfig:
    context_length: int
    d_model: int = 64
    n_heads: int = 1
    n_layers: int = 2
    norm_type: str = "rmsnorm"
    norm_first: bool = True
    norm_eps: float = 1e-5
    ffn_dim: int | None = None  # None means 4 * d_model.
    activation: str = "gelu"
    positional_encoding_base: float = 10000.0
    readout: str = "flatten"
    head_hidden_dims: tuple[int, ...] = ()  # Empty means a single linear head.
    output_dim: int = 1
    dropout: float = 0.0
    final_norm: bool = True  # A final normalization for the pre-norm variant.

    def __post_init__(self):
        for name in ("context_length", "d_model", "n_heads", "n_layers", "output_dim"):
            positive_integer(getattr(self, name), name)
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads.")
        if self.ffn_dim is None:
            object.__setattr__(self, "ffn_dim", 4 * self.d_model)
        positive_integer(self.ffn_dim, "ffn_dim")
        object.__setattr__(self, "head_hidden_dims", tuple(self.head_hidden_dims))
        for width in self.head_hidden_dims:
            positive_integer(width, "head_hidden_dims entry")
        for name, choices in (
            ("norm_type", {"rmsnorm", "layernorm"}),
            ("activation", {"gelu", "relu"}),
            ("readout", {"flatten", "mean", "last"}),
        ):
            if getattr(self, name) not in choices:
                raise ValueError(f"{name} must be one of {sorted(choices)}.")
        if not isinstance(self.norm_first, bool) or not isinstance(self.final_norm, bool):
            raise TypeError("norm_first and final_norm must be booleans.")
        if not math.isfinite(self.norm_eps) or self.norm_eps <= 0:
            raise ValueError("norm_eps must be finite and positive.")
        if not math.isfinite(self.positional_encoding_base) or self.positional_encoding_base <= 1:
            raise ValueError("positional_encoding_base must be finite and greater than one.")
        if not math.isfinite(self.dropout) or not 0 <= self.dropout < 1:
            raise ValueError("dropout must lie in [0, 1).")

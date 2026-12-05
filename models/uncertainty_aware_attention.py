"""Marginalise candidate histories at a selected point in a forecaster."""

import torch
from torch import Tensor, nn

from models import MARGINALISATIONS
from models.meta_data import MetaData, positive_integer, repeat_meta_data


class UncertaintyAwareAttentionLayer(nn.Module):
    """Apply uncertainty-aware attention or a comparison baseline.

    The default ``uaa`` averages first-attention representations over candidate
    histories. The ``input`` and ``full`` comparison baselines average candidate
    histories before the forecaster and candidate forecasts at its output,
    respectively.

    ``sampler(y, n_samples, meta_data)`` returns [B,S,*y.shape[1:]] or
    (samples, weights [B,S]). Nonnegative weights are normalized per example.
    Samplers with ``requires_embeddings=True`` also receive ``embeddings`` from
    ``input_to_h.embed(y, meta_data)``, sharing the forecaster's parameters.
    ``input_to_h(y, meta_data)`` returns a tensor starting with B. This
    wrapper uses an available sampler mean at the input position. At the full
    position, forward also applies the supplied h_to_forecast to each candidate.
    The wrapper does not detach samples, so reparameterized samplers can train
    jointly with the wrapped module. The map must process examples
    independently (training-mode BatchNorm, for example, breaks equivalence
    with evaluating each realization separately).
    """

    def __init__(self, input_to_h: nn.Module, sampler: nn.Module, n_samples: int = 8,
                 *, marginalisation: str = "uaa"):
        super().__init__()
        if not isinstance(input_to_h, nn.Module) or not isinstance(sampler, nn.Module):
            raise TypeError("input_to_h and sampler must be nn.Module instances.")
        positive_integer(n_samples, "n_samples")
        self.input_to_h = input_to_h
        self.sampler = sampler
        self.n_samples = n_samples
        if marginalisation not in MARGINALISATIONS:
            raise ValueError(f"marginalisation must be one of {MARGINALISATIONS}.")
        self.marginalisation = marginalisation

    @property
    def stochastic(self):
        exact_input = self.marginalisation == "input" and callable(getattr(self.sampler, "mean", None))
        return not exact_input and not getattr(self.sampler, "deterministic", False)

    @staticmethod
    def _average(values, weights):
        if weights is None:
            return values.mean(dim=1)
        return (values * weights.reshape(*weights.shape, *([1] * (values.ndim - 2)))).sum(dim=1)

    def _candidates(self, y, meta_data):
        batch_size, n_samples = y.shape[0], self.n_samples
        if getattr(self.sampler, "requires_embeddings", False):
            samples = self.sampler(y, n_samples, meta_data, embeddings=self.input_to_h.embed(y, meta_data))
        else:
            samples = self.sampler(y, n_samples, meta_data)
        weights = None
        if isinstance(samples, tuple):
            samples, weights = samples
        expected = (batch_size, n_samples, *y.shape[1:])
        if not isinstance(samples, Tensor) or tuple(samples.shape) != expected:
            raise ValueError(f"sampler must return a tensor with shape {expected}.")
        if samples.device != y.device or samples.dtype != y.dtype:
            raise ValueError("sampler must preserve y's device and dtype.")
        if weights is not None:
            if (not isinstance(weights, Tensor) or weights.shape != (batch_size, n_samples)
                    or weights.device != y.device or weights.dtype != y.dtype):
                raise ValueError("Candidate weights must have shape [B,S] and match y's device and dtype.")
            totals = weights.sum(dim=1, keepdim=True)
            if (not torch.isfinite(weights).all() or (weights < 0).any()
                    or not torch.isfinite(totals).all() or (totals <= 0).any()):
                raise ValueError("Candidate weights must be finite and nonnegative with positive row sums.")
            weights = weights / totals
        return samples, weights

    def forward(self, y: Tensor, meta_data: MetaData | None = None, *, h_to_forecast=None) -> Tensor:
        positive_integer(self.n_samples, "n_samples")
        if not isinstance(y, Tensor) or y.ndim < 2 or y.shape[0] < 1:
            raise ValueError("y must be a tensor with a nonempty leading batch dimension.")
        batch_size, n_samples = y.shape[0], self.n_samples
        if self.marginalisation == "input":
            mean = getattr(self.sampler, "mean", None)
            if callable(mean):
                x = mean(y, meta_data)
                if not isinstance(x, Tensor) or x.shape != y.shape or x.dtype != y.dtype or x.device != y.device:
                    raise ValueError("The sampler mean must match the input shape, dtype, and device.")
            else:
                x = self._average(*self._candidates(y, meta_data))
            h = self.input_to_h(x, meta_data)
        else:
            samples, weights = self._candidates(y, meta_data)
            expanded = repeat_meta_data(meta_data, batch_size, n_samples)
            h = self.input_to_h(samples.flatten(0, 1), expanded)
            if self.marginalisation == "full":
                if h_to_forecast is None:
                    raise ValueError("Full marginalisation requires h_to_forecast.")
                h = h_to_forecast(h, expanded)
            if not isinstance(h, Tensor) or h.ndim < 1 or h.shape[0] != batch_size * n_samples:
                raise ValueError("Each candidate must produce one output.")
            h = self._average(h.reshape(batch_size, n_samples, *h.shape[1:]), weights)
        if not isinstance(h, Tensor) or h.ndim < 1 or h.shape[0] != batch_size:
            raise ValueError("input_to_h must preserve the leading batch dimension.")
        if h_to_forecast is not None and self.marginalisation != "full":
            h = h_to_forecast(h, meta_data)
        return h

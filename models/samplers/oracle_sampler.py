"""NumPy posterior adapter producing clean signal realizations for PyTorch."""

import numpy as np
import torch
from torch import Tensor, nn

from data.signal_posteriors import GaussianNoisePosterior
from models.meta_data import (
    MetaData, key_padding_mask, observation_metadata, positive_integer,
    validate_observations,
)


class OracleSampler(nn.Module):
    """Sample signal parameters, then evaluate each at the context timestamps.

    ``signal(t, theta)``, ``prior(theta)``, and ``bounds`` follow the existing
    GaussianNoisePosterior API. Keyword arguments in ``posterior_kwargs``
    configure its quadrature, log_prior, etc. Metadata supplies timestamps
    and noise_variances; key_padding_mask optionally excludes observations
    from conditioning. Timestamps must still exist for padded positions.

    This is a CPU, non-differentiable adapter, restricted to univariate
    signals. Outputs match y's dtype/device and can train the downstream
    network. The posterior is a numerical quadrature approximation, not an
    exact continuous sampler. Pass a NumPy Generator for reproducibility;
    its state advances across batches and calls (including in eval mode).
    """

    def __init__(self, signal, prior, bounds, *, rng=None, **posterior_kwargs):
        super().__init__()
        if not callable(signal) or not callable(prior):
            raise TypeError("signal and prior must be callable.")
        if rng is not None and not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a NumPy Generator or None.")
        reserved = {"signal", "prior", "bounds", "timestamps", "observations", "noise_variances"}
        if reserved & posterior_kwargs.keys():
            raise ValueError("Context data must be supplied through y and meta_data.")
        self.signal, self.prior = signal, prior
        self.bounds = np.array(bounds, dtype=float, copy=True)
        self.posterior_kwargs = dict(posterior_kwargs)
        self.rng = np.random.default_rng() if rng is None else rng

    def forward(self, y: Tensor, n_samples: int, meta_data: MetaData | None = None) -> Tensor:
        positive_integer(n_samples, "n_samples")
        return self._histories(y, n_samples, meta_data)

    def mean(self, y: Tensor, meta_data: MetaData | None = None) -> Tensor:
        return self._histories(y, None, meta_data)[:, 0]

    def _histories(self, y, n_samples, meta_data):
        validate_observations(y)
        if y.shape[-1] != 1:
            raise ValueError("OracleSampler currently supports one signal channel.")
        timestamps = observation_metadata(meta_data, "timestamps", y)
        variances = observation_metadata(meta_data, "noise_variances", y)
        padding = key_padding_mask(meta_data, y)

        def numpy_values(tensor):
            return tensor.detach().to(device="cpu", dtype=torch.float64).numpy()

        times, observations, noise_variances = map(numpy_values, (timestamps, y, variances))
        if not np.isfinite(times).all():
            raise ValueError("timestamps must be finite, including padded positions.")
        valid = np.ones(y.shape[:2], dtype=bool) if padding is None else ~padding.cpu().numpy()
        samples = np.empty((y.shape[0], n_samples or 1, y.shape[1], 1))
        for batch_index in range(y.shape[0]):
            keep = valid[batch_index]
            posterior = GaussianNoisePosterior(
                signal=self.signal, prior=self.prior, bounds=self.bounds,
                timestamps=times[batch_index, keep, 0],
                observations=observations[batch_index, keep, 0],
                noise_variances=noise_variances[batch_index, keep, 0],
                **self.posterior_kwargs,
            )
            if n_samples is None:
                samples[batch_index, 0, :, 0] = [
                    posterior.expectation(lambda theta: self.signal(t, theta)) for t in times[batch_index, :, 0]
                ]
                continue
            parameters = posterior.sample(n_samples, rng=self.rng)
            for sample_index, theta in enumerate(parameters):
                samples[batch_index, sample_index, :, 0] = [
                    self.signal(t, theta) for t in times[batch_index, :, 0]
                ]
        if not np.isfinite(samples).all():
            raise ValueError("signal must return finite values at all context timestamps.")
        return torch.as_tensor(samples, device=y.device, dtype=y.dtype)

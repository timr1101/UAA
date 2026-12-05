"""Persistent quadrature caches, fresh oracle samples, and forecast risks."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
import tempfile

import numpy as np
import torch

from data.optimal_forecasts import GaussianNoiseForecast
from data.signal_posteriors import GaussianNoisePosterior
from models.meta_data import positive_integer, validate_observations
from models.samplers.oracle_sampler import OracleSampler

from .dataset import file_digest


@dataclass
class PosteriorCache:
    nodes: np.ndarray
    weights: np.ndarray
    offsets: np.ndarray
    mean: np.ndarray
    variance: np.ndarray
    metadata: dict
    context_means: np.ndarray | None = None

    def __len__(self):
        return len(self.offsets) - 1

    def distribution(self, index):
        start, stop = self.offsets[index:index + 2]
        return self.nodes[start:stop], self.weights[start:stop]

    def mean_contexts(self, dataset, ids):
        if self.context_means is None:
            self.context_means = posterior_context_means(dataset, self)
        return self.context_means[ids]


def posterior_context_means(dataset, cache, ids=None):
    """Integrate the clean history for each requested context using its quadrature rule."""
    if ids is None:
        ids = np.arange(len(cache))
    if dataset.metadata['sigma'] == 0:
        return dataset.contexts[ids].copy()
    means = np.empty((len(ids), dataset.spec.context_length, 1))
    times = dataset.spec.context_timestamps
    for row, index in enumerate(ids):
        nodes, weights = cache.distribution(index)
        means[row, :, 0] = weights @ dataset.spec.evaluate(times, nodes)
    return means


def context_posterior(spec, observations, times, variances, settings):
    return GaussianNoisePosterior(spec.signal, spec.log_prior, times, observations, variances,
                                  spec.frequency_bounds, log_prior=True, **settings)


def build_cache(dataset, directory, settings, limit=None):
    """Cache a context posterior per example and clean forecast moments per future step."""
    count = len(dataset.observations) if limit is None else min(limit, len(dataset.observations))
    spec, sigma = dataset.spec, dataset.metadata['sigma']
    forecast_shape = (count, spec.forecast_horizon)
    legacy = dataset.metadata['format_version'] == 1
    identity = {'version': 1 if legacy else 2, 'dataset_sha256': file_digest(dataset.path),
                'settings': settings, 'count': count}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{key}.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive['metadata']))
            if metadata['identity'] != identity:
                raise ValueError('Posterior cache identity mismatch.')
            # Original one-step caches stored one-dimensional moments.
            return PosteriorCache(archive['nodes'], archive['weights'], archive['offsets'],
                                  archive['mean'].reshape(forecast_shape),
                                  archive['variance'].reshape(forecast_shape), metadata)

    means, variances = np.empty(forecast_shape), np.empty(forecast_shape)
    context_times, forecast_times = spec.context_timestamps, spec.forecast_timestamps
    context_variances = np.full(spec.context_length, sigma ** 2)
    node_parts, weight_parts, offsets = [], [], [0]
    started = time.perf_counter()
    for index in range(count):
        if sigma == 0:
            # No singular Gaussian likelihood: use the identified noiseless continuation.
            means[index], variances[index] = dataset.clean_targets[index], 0.0
            offsets.append(0)
            continue
        try:
            posterior = context_posterior(spec, dataset.contexts[index, :, 0], context_times,
                                          context_variances, settings)
            for step, timestamp in enumerate(forecast_times):
                forecast = GaussianNoiseForecast(posterior, timestamp, dataset.target_noise_variance)
                means[index, step] = forecast.optimal_prediction
                variances[index, step] = forecast.clean_signal_variance
        except (ValueError, RuntimeError) as error:
            raise RuntimeError(f'Posterior failed for {dataset.path.name}, example {index}: {error}') from error
        nodes, weights = posterior.quadrature_distribution()
        node_parts.append(nodes)
        weight_parts.append(weights)
        offsets.append(offsets[-1] + len(weights))
        if (index + 1) % 64 == 0 or index + 1 == count:
            elapsed = time.perf_counter() - started
            print(f'  Posterior cache: {index + 1}/{count}, {elapsed:.1f}s', flush=True)
    cache = PosteriorCache(
        np.concatenate(node_parts) if node_parts else np.empty((0, len(spec.amplitudes))),
        np.concatenate(weight_parts) if weight_parts else np.empty(0),
        np.asarray(offsets, dtype=np.int64), means, variances,
        {'identity': identity, 'build_seconds': time.perf_counter() - started,
         'zero_noise_identified_continuation': sigma == 0},
    )
    # A failed/interrupted write cannot be mistaken for a complete cache.
    # Separate writers can build the same cache in parallel without sharing a partial file.
    with tempfile.NamedTemporaryFile(dir=directory, prefix=key + '.', suffix='.partial.npz', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        # Keep the original disk layout when publishing under a legacy cache key.
        stored_shape = (count,) if legacy else forecast_shape
        np.savez_compressed(temporary, nodes=cache.nodes, weights=cache.weights, offsets=cache.offsets,
                            mean=cache.mean.reshape(stored_shape), variance=cache.variance.reshape(stored_shape),
                            metadata=json.dumps(cache.metadata))
        if not path.exists():
            try:
                temporary.replace(path)
            except PermissionError:
                # Windows can reject concurrent replacements. A peer's atomic
                # publication is already a complete cache for the identical key.
                if not path.is_file():
                    raise
    finally:
        temporary.unlink(missing_ok=True)
    return cache


class CachedOracleSampler(OracleSampler):
    """OracleSampler using cached nodes/masses, with fresh parameter draws each call.

    The experiment supplies dataset row IDs in batched metadata. Cache arrays stay
    on CPU and outside state_dict; checkpoints refer to their dataset and settings.
    """

    def __init__(self, dataset, cache, seed):
        super().__init__(dataset.spec.signal, dataset.spec.log_prior, dataset.spec.frequency_bounds,
                         rng=np.random.default_rng(seed), log_prior=True)
        self.dataset, self.spec, self.cache = dataset, dataset.spec, cache

    def _example_ids(self, y, meta_data):
        validate_observations(y)
        if y.shape[1:] != (self.spec.context_length, 1):
            raise ValueError('Observations must match the cached context shape.')
        ids = meta_data['batched']['example_ids'].detach().cpu().numpy()
        if ids.shape != (y.shape[0],) or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError('example_ids must be one integer per batch row.')
        if np.any(ids < 0) or np.any(ids >= len(self.cache)):
            raise ValueError('example_ids are outside the posterior cache.')
        return ids

    def mean(self, y, meta_data=None):
        ids = self._example_ids(y, meta_data)
        means = self.cache.mean_contexts(self.dataset, ids)
        return torch.as_tensor(means, dtype=y.dtype, device=y.device)

    def forward(self, y, n_samples, meta_data=None):
        positive_integer(n_samples, 'n_samples')
        ids = self._example_ids(y, meta_data)
        parameters = []
        for index in ids:
            nodes, weights = self.cache.distribution(index)
            if not len(weights):
                raise ValueError('Zero-noise runs reuse the standard Transformer; no oracle sampling is needed.')
            parameters.append(nodes[self.rng.choice(len(weights), n_samples, p=weights)])
        samples = self.spec.evaluate(self.spec.context_timestamps, np.asarray(parameters))[..., None]
        return torch.as_tensor(samples, dtype=y.dtype, device=y.device)


def forecast_metrics(predictions, targets, posterior_mean, posterior_variance, noise_variance):
    """Average over repeats, examples, and forecast steps. noise_variance is for the targets."""
    predictions = np.asarray(predictions)
    bayes_risk = np.asarray(posterior_variance) + noise_variance
    squared_errors = (predictions - targets) ** 2
    excess = (predictions - posterior_mean) ** 2
    conditional_risks = bayes_risk + excess
    metrics = {
        'mse': float(squared_errors.mean()),
        'conditional_risk': float(conditional_risks.mean()),
        'bayes_risk': float(bayes_risk.mean()),
        'excess_risk': float(excess.mean()),
        'mse_minus_conditional_risk': float(squared_errors.mean() - conditional_risks.mean()),
    }
    return metrics, squared_errors, conditional_risks

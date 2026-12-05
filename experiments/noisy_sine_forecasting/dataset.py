"""Declarative signal families and portable, pickle-free datasets."""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import truncnorm

from data.generators import GaussianNoise, SineSignal


@dataclass(frozen=True)
class SignalSpec:
    amplitudes: tuple = (1.0,)
    phases: tuple = (0.0,)
    frequency_means: tuple = (1.5,)
    frequency_stds: tuple = (0.4,)
    frequency_bounds: tuple = ((0.0, 3.0),)
    delta_t: float = 0.1
    context_length: int = 30
    forecast_horizon: int = 7
    noisy_targets: bool = False

    def __post_init__(self):
        for name in ('amplitudes', 'phases', 'frequency_means', 'frequency_stds'):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, 'frequency_bounds', tuple(map(tuple, self.frequency_bounds)))
        count = len(self.amplitudes)
        if count not in (1, 2):
            raise ValueError('This experiment supports one or two sinusoidal components.')
        for name in ('amplitudes', 'phases', 'frequency_means', 'frequency_stds'):
            values = getattr(self, name)
            if len(values) != count or not np.isfinite(values).all():
                raise ValueError(f'{name} must contain one finite value per component.')
        bounds = np.asarray(self.frequency_bounds)
        if (bounds.shape != (count, 2) or not np.isfinite(bounds).all()
                or np.any(bounds[:, 0] < 0) or np.any(bounds[:, 0] >= bounds[:, 1])):
            raise ValueError('Frequency bounds must be finite increasing nonnegative pairs.')
        if np.any(np.asarray(self.frequency_stds) <= 0) or self.reference_power <= 0:
            raise ValueError('Frequency standard deviations and reference power must be positive.')
        if not np.isfinite(self.delta_t) or self.delta_t <= 0:
            raise ValueError('delta_t must be finite and positive.')
        if isinstance(self.context_length, bool) or not isinstance(self.context_length, int) or self.context_length < 4 * count:
            raise ValueError('Require at least four context points per sinusoid.')
        if (isinstance(self.forecast_horizon, bool) or not isinstance(self.forecast_horizon, int)
                or self.forecast_horizon < 1):
            raise ValueError('forecast_horizon must be a positive integer.')
        if not isinstance(self.noisy_targets, bool):
            raise ValueError('noisy_targets must be a boolean.')
        if np.any(bounds[:, 1] >= 0.5 / self.delta_t):
            raise ValueError('Keep frequency upper bounds strictly below the Nyquist frequency.')

    @property
    def timestamps(self):
        return np.arange(self.context_length + self.forecast_horizon, dtype=np.float64) * self.delta_t

    @property
    def context_timestamps(self):
        return self.timestamps[:self.context_length]

    @property
    def forecast_timestamps(self):
        return self.timestamps[self.context_length:]

    def noise_variances(self, sigma):
        variances = np.full(self.context_length + self.forecast_horizon, sigma ** 2, dtype=np.float64)
        if not self.noisy_targets:
            variances[self.context_length:] = 0.0
        return variances

    @property
    def reference_power(self):
        return float(np.sum(np.square(self.amplitudes)) / 2)

    def make_signal(self, theta):
        signals = [SineSignal(float(f), phase=p, amplitude=a)
                   for f, p, a in zip(theta, self.phases, self.amplitudes)]
        signal = signals[0]
        for other in signals[1:]:
            signal = signal + other
        return signal

    def signal(self, t, theta):
        """Scalar callback for GaussianNoisePosterior, without object construction."""
        return sum(a * math.sin(2 * math.pi * f * t + p)
                   for f, p, a in zip(theta, self.phases, self.amplitudes))

    def evaluate(self, times, parameters):
        """Evaluate [..., component] parameter arrays at a one-dimensional time grid."""
        angles = 2 * np.pi * np.asarray(parameters)[..., :, None] * np.asarray(times)
        return np.sum(np.asarray(self.amplitudes)[:, None]
                      * np.sin(angles + np.asarray(self.phases)[:, None]), axis=-2)

    def log_prior(self, theta):
        """Unnormalized independent truncated Gaussian density on declared bounds."""
        theta = np.asarray(theta)
        bounds = np.asarray(self.frequency_bounds)
        if np.any(theta < bounds[:, 0]) or np.any(theta > bounds[:, 1]):
            return -np.inf
        return float(-0.5 * np.sum(((theta - self.frequency_means) / self.frequency_stds) ** 2))

    def sample_frequencies(self, count, rng):
        bounds = np.asarray(self.frequency_bounds)
        means, stds = np.asarray(self.frequency_means), np.asarray(self.frequency_stds)
        return truncnorm.rvs((bounds[:, 0] - means) / stds, (bounds[:, 1] - means) / stds,
                             loc=means, scale=stds, size=(count, len(means)), random_state=rng)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def level_entries(manifest, indices=None):
    """Keep the original manifest indices when selecting part of a sweep."""
    entries = manifest['datasets']
    if indices is None:
        indices = range(len(entries))
    if (not indices or len(set(indices)) != len(indices)
            or min(indices) < 0 or max(indices) >= len(entries)):
        raise ValueError(f'Select distinct dataset level indices in [0, {len(entries)}).')
    return [(index, entries[index]) for index in indices]


def clear_generated_files(output, patterns):
    """Remove only named output artifacts, without traversing outside the output directory."""
    root = Path(output).resolve()
    paths = {path for pattern in patterns for path in root.glob(pattern)}
    for path in paths:
        if not path.resolve().is_relative_to(root):
            raise ValueError(f'Output artifact resolves outside the output directory: {path}')
        if not path.is_file():
            raise ValueError(f'Expected an output file: {path}')
    for path in paths:
        path.unlink()


def observe_windows(clean, noise_variances, seed):
    """Use the same standardized draws across noise levels and target-noise settings."""
    draws = GaussianNoise(seed=seed).sample(clean.shape)
    return clean + draws * np.sqrt(noise_variances)[:, None]


def generate_sweep(output, spec, n_examples, sigmas, frequency_seed=42, noise_seed=43, *, force=False):
    sigmas = np.asarray(sigmas, dtype=float)
    if n_examples < 3 or sigmas.ndim != 1 or not len(sigmas):
        raise ValueError('Require at least three examples and a nonempty sigma grid.')
    if not np.isfinite(sigmas).all() or np.any(sigmas < 0) or len(np.unique(sigmas)) != len(sigmas):
        raise ValueError('Sigma values must be finite, nonnegative, and distinct.')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    paths = [output / f'sigma_{i:03d}.npz' for i in range(len(sigmas))]
    if not force and ((output / 'manifest.json').exists() or any(path.exists() for path in paths)):
        raise FileExistsError('Dataset output already exists. Use --force to replace it.')
    frequencies = spec.sample_frequencies(n_examples, np.random.default_rng(frequency_seed))
    timestamps = spec.timestamps
    clean = np.stack([spec.make_signal(theta)(timestamps) for theta in frequencies])[..., None]
    family = {'format_version': 2, 'signal_spec': asdict(spec), 'n_examples': n_examples,
              'frequency_seed': frequency_seed, 'noise_seed': noise_seed}
    pairing_id = hashlib.sha256(json.dumps(family, sort_keys=True).encode()).hexdigest()
    if force:
        clear_generated_files(output, ('manifest.json', 'sigma_[0-9]*.npz'))
    entries = []
    for path, sigma in zip(paths, sigmas):
        variances = spec.noise_variances(sigma)
        observations = observe_windows(clean, variances, noise_seed)
        metadata = {**family, 'pairing_id': pairing_id, 'sigma': float(sigma),
                    'reference_power': spec.reference_power,
                    'shared': {'timestamps': timestamps.tolist(), 'noise_variances': variances.tolist()}}
        np.savez_compressed(path, observations=observations, clean=clean,
                            frequencies=frequencies, metadata=json.dumps(metadata))
        entries.append({'path': path.name, 'sigma': float(sigma), 'sha256': file_digest(path)})
    write_json(output / 'manifest.json', {**family, 'pairing_id': pairing_id, 'datasets': entries})
    return paths


@dataclass
class Dataset:
    """A window holds [context, forecast] in time order. Targets have shape [example, forecast step]."""

    path: Path
    observations: np.ndarray
    clean: np.ndarray
    frequencies: np.ndarray
    metadata: dict
    spec: SignalSpec

    @property
    def contexts(self):
        return self.observations[:, :self.spec.context_length]

    @property
    def targets(self):
        return self.observations[:, self.spec.context_length:, 0]

    @property
    def clean_targets(self):
        return self.clean[:, self.spec.context_length:, 0]

    @property
    def target_noise_variance(self):
        return self.metadata['sigma'] ** 2 if self.spec.noisy_targets else 0.0

    @classmethod
    def load(cls, path):
        path = Path(path)
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive['metadata']))
            version = metadata['format_version']
            parameters = metadata['signal_spec']
            if version == 1:
                parameters = dict(parameters, forecast_horizon=1, noisy_targets=True)
            elif version != 2:
                raise ValueError('Unsupported dataset format.')
            elif not {'forecast_horizon', 'noisy_targets'} <= parameters.keys():
                raise ValueError('Missing forecast settings in dataset.')
            spec = SignalSpec(**parameters)
            result = cls(path, archive['observations'], archive['clean'], archive['frequencies'], metadata, spec)
        expected = (metadata['n_examples'], spec.context_length + spec.forecast_horizon, 1)
        if result.observations.shape != expected or result.clean.shape != expected:
            raise ValueError('Invalid dataset observation shape.')
        if result.frequencies.shape != (expected[0], len(spec.amplitudes)):
            raise ValueError('Invalid frequency array shape.')
        if not all(np.isfinite(a).all() for a in (result.observations, result.clean, result.frequencies)):
            raise ValueError('Dataset contains nonfinite values.')
        sigma = metadata['sigma']
        expected_variances = sigma ** 2 if version == 1 else spec.noise_variances(sigma)
        if (not np.isfinite(sigma) or sigma < 0
                or not np.array_equal(metadata['shared']['noise_variances'], expected_variances)):
            raise ValueError('Inconsistent noise metadata.')
        if not np.array_equal(metadata['shared']['timestamps'], spec.timestamps):
            raise ValueError('Inconsistent timestamp metadata.')
        if not spec.noisy_targets and not np.array_equal(result.targets, result.clean_targets):
            raise ValueError('Expected clean forecast targets.')
        return result

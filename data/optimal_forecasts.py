"""Bayes-optimal scalar forecasts under squared error loss."""

import numpy as np

from data.signal_posteriors import GaussianNoisePosterior


class GaussianNoiseForecast:
    """Forecast with independent, zero-mean future Gaussian noise.

    Results are available as ``optimal_prediction``, ``clean_signal_variance``,
    and ``optimal_mse``. Future noise is independent of parameters and context.
    """

    def __init__(self, posterior: GaussianNoisePosterior, timestamp, noise_variance):
        if not np.isscalar(timestamp) or not np.isfinite(timestamp):
            raise ValueError('Forecast timestamp must be a finite scalar.')
        if not np.isscalar(noise_variance) or not np.isfinite(noise_variance) or noise_variance < 0:
            raise ValueError('Future noise variance must be a finite nonnegative scalar.')
        self.posterior = posterior
        self.timestamp = float(timestamp)
        self.noise_variance = float(noise_variance)
        self.optimal_prediction = posterior.expectation(
            lambda theta: posterior.signal(self.timestamp, theta))
        self.clean_signal_variance = posterior.expectation(
            lambda theta: (posterior.signal(self.timestamp, theta) - self.optimal_prediction) ** 2)
        self.optimal_mse = self.clean_signal_variance + self.noise_variance

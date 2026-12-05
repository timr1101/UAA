"""Compose independently interchangeable signals and additive noise."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .noises import Noise
from .signals import Signal


class Generator:
    """Evaluate a clean signal or draw noisy observations at supplied times.

    Inputs may be scalars, lists, or NumPy arrays of any shape. Outputs are
    floats for scalar inputs and NumPy arrays of the same shape otherwise.
    Repeated noisy evaluations draw fresh noise, even at identical times.
    """

    def __init__(self, signal: Signal, noise: Noise) -> None:
        self.signal = signal
        self.noise = noise

    def clean(self, t: ArrayLike) -> float | NDArray[np.float64]:
        """Evaluate the underlying signal without consuming random samples."""
        values = np.asarray(self.signal(t), dtype=np.float64)
        return float(values) if np.isscalar(t) else values

    def noisy(self, t: ArrayLike) -> float | NDArray[np.float64]:
        """Evaluate the signal and add a fresh noise sample at each entry."""
        values = self.clean(t)
        noisy_values = np.asarray(
            values + self.noise.sample(np.shape(values)), dtype=np.float64
        )
        return float(noisy_values) if np.isscalar(t) else noisy_values

    def __call__(self, t: ArrayLike) -> float | NDArray[np.float64]:
        """Shorthand for noisy(t)."""
        return self.noisy(t)

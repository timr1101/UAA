"""Noise distributions for synthetic observations."""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class Noise(Protocol):
    """Interface for noise that can be sampled with a requested array shape."""

    def sample(self, size: tuple[int, ...]) -> NDArray[np.float64]: ...


class GaussianNoise:
    """Independent Gaussian samples with the given mean and variance.

    Each instance owns a random number generator. A seed reproduces the same
    sequence of draws; successive calls produce fresh samples.
    """

    def __init__(
        self,
        mean: float = 0.0,
        variance: float = 1.0,
        *,
        seed: int | None = None,
    ) -> None:
        if not np.isfinite(mean):
            raise ValueError("mean must be finite")
        if not np.isfinite(variance) or variance < 0:
            raise ValueError("variance must be finite and nonnegative")
        self.mean = float(mean)
        self.variance = float(variance)
        self._rng = np.random.default_rng(seed)

    def sample(self, size: tuple[int, ...]) -> NDArray[np.float64]:
        """Draw noise of the requested shape (use () for a scalar array)."""
        return np.asarray(
            self._rng.normal(self.mean, np.sqrt(self.variance), size=size),
            dtype=np.float64,
        )

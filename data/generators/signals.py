"""Deterministic signals evaluated at arbitrary times."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray


class Signal(Protocol):
    """Interface for signals that preserve the shape of their input times."""

    def __call__(self, t: ArrayLike) -> float | NDArray[np.float64]: ...


@dataclass(frozen=True)
class MixedSignal:
    """The pointwise sum of two signals, including other mixed signals."""

    signal1: Signal
    signal2: Signal

    def __call__(self, t: ArrayLike) -> float | NDArray[np.float64]:
        values = np.asarray(self.signal1(t) + self.signal2(t), dtype=np.float64)
        return float(values) if np.isscalar(t) else values

    def __add__(self, other: Signal) -> "MixedSignal":
        if not callable(other):
            return NotImplemented
        return MixedSignal(self, other)


@dataclass(frozen=True)
class SineSignal:
    """A sine wave: amplitude * sin(2 * pi * frequency * t + phase).

    Frequency is measured in cycles per unit time; phase is in radians.
    """

    frequency: float
    phase: float = 0.0
    amplitude: float = 1.0

    def __post_init__(self) -> None:
        if not all(
            np.isfinite(value)
            for value in (self.frequency, self.phase, self.amplitude)
        ):
            raise ValueError("frequency, phase, and amplitude must be finite")

    def __call__(self, t: ArrayLike) -> float | NDArray[np.float64]:
        times = np.asarray(t, dtype=np.float64)
        values = np.asarray(
            self.amplitude * np.sin(2 * np.pi * self.frequency * times + self.phase),
            dtype=np.float64,
        )
        return float(values) if np.isscalar(t) else values

    def __add__(self, other: Signal) -> MixedSignal:
        if not callable(other):
            return NotImplemented
        return MixedSignal(self, other)

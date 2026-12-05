"""Numerical parameter posteriors for independent Gaussian observations."""

import itertools

import numpy as np
from scipy.special import logsumexp, roots_legendre


class GaussianNoisePosterior:
    """A continuous posterior on a finite rectangular parameter domain.

    ``signal(t, theta)`` and ``prior(theta)`` return scalars, where theta is
    a one-dimensional NumPy array. Bounds must cover the intended prior
    support. A prior is a nonnegative density and need not be normalized.
    Supply ``log_prior=True`` if the callable returns log densities instead.

    Tensor Gauss-Legendre quadrature suits low-dimensional, smooth problems.
    Increase order and check convergence for concentrated or multimodal
    posteriors. Numerical convergence cannot guarantee discovery of narrow
    modes between quadrature nodes. Context variances must be positive.
    """

    def __init__(self, signal, prior, timestamps, observations, noise_variances,
                 bounds, *, log_prior=False, order=16, max_order=128,
                 rtol=1e-7, atol=1e-10, max_nodes=1_000_000):
        self.signal = signal
        self.prior = prior
        self.log_prior = log_prior
        self.timestamps = np.array(timestamps, dtype=float, copy=True)
        self.observations = np.array(observations, dtype=float, copy=True)
        self.noise_variances = np.array(noise_variances, dtype=float, copy=True)
        self.bounds = np.array(bounds, dtype=float, copy=True)
        for values in (self.timestamps, self.observations, self.noise_variances):
            if values.ndim != 1 or not np.all(np.isfinite(values)):
                raise ValueError('Context inputs must be finite one-dimensional arrays.')
        if not (self.timestamps.shape == self.observations.shape == self.noise_variances.shape):
            raise ValueError('Context arrays must have matching shapes.')
        if np.any(self.noise_variances <= 0):
            raise ValueError('Context noise variances must be strictly positive.')
        if (self.bounds.ndim != 2 or self.bounds.shape[1] != 2
                or len(self.bounds) == 0 or not np.all(np.isfinite(self.bounds))
                or np.any(self.bounds[:, 0] >= self.bounds[:, 1])):
            raise ValueError('Bounds must contain finite increasing (lower, upper) pairs.')
        if (not isinstance(order, int) or not isinstance(max_order, int)
                or order < 2 or max_order < 2 * order):
            raise ValueError('Require integer order >= 2 and max_order >= 2 * order.')
        if not np.isfinite(rtol) or not np.isfinite(atol) or rtol <= 0 or atol < 0:
            raise ValueError('Require finite rtol > 0 and atol >= 0.')
        self.order, self.max_order = order, max_order
        self.rtol, self.atol, self.max_nodes = rtol, atol, max_nodes
        self._rules = []
        previous = None
        while order <= max_order:
            rule = self._quadrature(order)
            self._rules.append(rule)
            if previous is not None and abs(rule[2] - previous) <= np.log1p(rtol):
                self.log_normalization = rule[2]
                break
            previous = rule[2]
            order *= 2
        else:
            raise RuntimeError('Posterior normalization did not converge. Increase max_order.')

    def _log_density(self, theta):
        density = float(self.prior(theta))
        if self.log_prior:
            if np.isnan(density) or density == np.inf:
                raise ValueError('Log prior must be finite or negative infinity.')
        else:
            if not np.isfinite(density) or density < 0:
                raise ValueError('Prior density must be finite and nonnegative.')
            density = np.log(density) if density > 0 else -np.inf
        if density == -np.inf:
            return density
        predicted = np.array([self.signal(t, theta) for t in self.timestamps], dtype=float)
        if predicted.shape != self.observations.shape or not np.all(np.isfinite(predicted)):
            raise ValueError('Signal must return a finite scalar at each timestamp.')
        residual = (self.observations - predicted) / np.sqrt(self.noise_variances)
        return density - 0.5 * np.sum(residual ** 2 + np.log(2 * np.pi) + np.log(self.noise_variances))

    def _quadrature(self, order):
        if order ** len(self.bounds) > self.max_nodes:
            raise RuntimeError('Quadrature exceeds max_nodes. Reduce dimension or adjust settings.')
        nodes, weights = roots_legendre(order)
        half_width = (self.bounds[:, 1] - self.bounds[:, 0]) / 2
        centers = self.bounds[:, 0] + half_width
        indices = np.array(list(itertools.product(range(order), repeat=len(self.bounds))))
        parameters = centers + nodes[indices] * half_width
        log_weights = np.sum(np.log(weights[indices]) + np.log(half_width), axis=1)
        log_mass = log_weights + np.array([self._log_density(p) for p in parameters])
        normalization = float(logsumexp(log_mass))
        if not np.isfinite(normalization):
            raise ValueError('Posterior has no finite positive mass on quadrature nodes.')
        return parameters, np.exp(log_mass - normalization), normalization

    def pdf(self, theta):
        """Evaluate the normalized posterior density at one parameter vector."""
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (len(self.bounds),) or not np.all(np.isfinite(theta)):
            raise ValueError('theta must be a finite vector matching the parameter dimension.')
        if np.any(theta < self.bounds[:, 0]) or np.any(theta > self.bounds[:, 1]):
            return 0.0
        return float(np.exp(self._log_density(theta) - self.log_normalization))

    def sample(self, n_samples, rng=None):
        """Draw quadrature nodes with replacement using their posterior masses.

        Returns shape ``(n_samples, n_parameters)``. Pass a NumPy Generator
        to advance its state; otherwise each call creates one with seed 42.
        """
        if (isinstance(n_samples, (bool, np.bool_))
                or not isinstance(n_samples, (int, np.integer)) or n_samples < 0):
            raise ValueError('n_samples must be a nonnegative integer.')
        if rng is None:
            rng = np.random.default_rng(42)
        parameters, weights, _ = self._rules[-1]
        indices = rng.choice(len(parameters), size=n_samples, replace=True, p=weights)
        return parameters[indices]

    def quadrature_distribution(self):
        """Return copies of the finest available parameter nodes and posterior masses.

        Expectations may refine the quadrature; export after computing all desired
        moments when caching a posterior for later sampling.
        """
        parameters, weights, _ = self._rules[-1]
        return parameters.copy(), weights.copy()

    def expectation(self, function):
        """Integrate a finite scalar function against the posterior, refining as needed."""
        previous = None
        index = 0
        while True:
            parameters, weights, normalization = self._rules[index]
            values = np.array([function(p) for p in parameters], dtype=float)
            if values.shape != weights.shape or not np.all(np.isfinite(values)):
                raise ValueError('Integrand must return finite scalars.')
            result = float(np.sum(weights * values))
            if (previous is not None
                    and np.isclose(result, previous, rtol=self.rtol, atol=self.atol)
                    and abs(normalization - self._rules[index - 1][2]) <= np.log1p(self.rtol)):
                self.log_normalization = normalization
                return result
            previous = result
            index += 1
            if index == len(self._rules):
                next_order = self.order * 2 ** index
                if next_order > self.max_order:
                    raise RuntimeError('Posterior expectation did not converge. Increase max_order.')
                self._rules.append(self._quadrature(next_order))

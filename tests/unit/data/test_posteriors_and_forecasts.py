import unittest

import numpy as np
from scipy.stats import truncnorm

from data.optimal_forecasts import GaussianNoiseForecast
from data.signal_posteriors import GaussianNoisePosterior


class PosteriorTests(unittest.TestCase):
    def test_heteroscedastic_linear_signal_matches_truncated_normal(self):
        times = np.array([0.5, 1., 2.])
        y = np.array([0.3, 1.4, 1.8])
        variances = np.array([0.09, 0.25, 0.16])
        lower, upper = 0.5, 1.3
        prior_mean, prior_variance = 0.8, 0.12
        precision = 1 / prior_variance + np.sum(times ** 2 / variances)
        center = (prior_mean / prior_variance + np.sum(times * y / variances)) / precision
        scale = precision ** -0.5
        reference = truncnorm((lower - center) / scale, (upper - center) / scale, loc=center, scale=scale)

        def log_density(theta):
            return -0.5 * (theta[0] - prior_mean) ** 2 / prior_variance

        for use_log in (False, True):
            prior = log_density if use_log else lambda theta: np.exp(log_density(theta))
            with self.subTest(log_prior=use_log):
                posterior = GaussianNoisePosterior(lambda t, theta: t * theta[0], prior, times, y, variances,
                                                   [(lower, upper)], log_prior=use_log)
                for x in (lower, center, upper):
                    self.assertAlmostEqual(posterior.pdf([x]), reference.pdf(x), places=9)
                self.assertEqual(posterior.pdf([upper + 0.1]), 0)
                for observation_noise in (0., 0.25):
                    forecast = GaussianNoiseForecast(posterior, 1.7, observation_noise)
                    self.assertAlmostEqual(forecast.optimal_prediction, 1.7 * reference.mean(), places=9)
                    self.assertAlmostEqual(forecast.clean_signal_variance, 1.7 ** 2 * reference.var(), places=9)
                    self.assertAlmostEqual(forecast.optimal_mse, 1.7 ** 2 * reference.var() + observation_noise, places=9)

    def test_tensor_quadrature_refines_for_moments_and_exports_independent_arrays(self):
        # A constant likelihood and prior yield independent U[-1,1] and U[0,2] parameters.
        posterior = GaussianNoisePosterior(lambda t, p: 1., lambda p: 1., [0], [1], [1], [(-1, 1), (0, 2)],
                                           order=2, max_order=32)
        original_nodes, _ = posterior.quadrature_distribution()
        self.assertAlmostEqual(posterior.pdf([0., 1.]), 0.25)
        self.assertAlmostEqual(posterior.expectation(lambda p: p[0] ** 8 * p[1] ** 2), 4 / 27)
        nodes, weights = posterior.quadrature_distribution()
        self.assertGreater(len(nodes), len(original_nodes))
        self.assertAlmostEqual(weights.sum(), 1.)
        self.assertAlmostEqual(weights @ (nodes[:, 0] ** 8 * nodes[:, 1] ** 2), 4 / 27)
        weights[:] = 0
        nodes[:] = np.nan
        self.assertTrue(np.isfinite(posterior.sample(3)).all())

    def test_draws_use_posterior_mass_and_supplied_rng(self):
        # Density 2*x on [0,1] has mean 2/3 and CDF x**2.
        p = GaussianNoisePosterior(lambda t, x: 0., lambda x: x[0], [0], [0], [1], [(0, 1)])
        first, twin = np.random.default_rng(13), np.random.default_rng(13)
        draws = p.sample(8000, first)
        self.assertEqual(draws.shape, (8000, 1))
        np.testing.assert_array_equal(draws, p.sample(8000, twin))
        self.assertAlmostEqual(draws.mean(), 2 / 3, delta=0.015)
        self.assertAlmostEqual(np.mean(draws < 0.5), 0.25, delta=0.02)
        self.assertFalse(np.array_equal(draws[:10], p.sample(10, first)))
        self.assertEqual(p.sample(0).shape, (0, 1))

    def test_invalid_context_density_and_quadrature_limits(self):
        args = dict(signal=lambda t, p: p[0], prior=lambda p: 1., timestamps=[0.], observations=[0.],
                    noise_variances=[1.], bounds=[(0., 1.)])
        for changes in ({'noise_variances': [0.]}, {'observations': [0., 1.]}, {'bounds': [(1., 1.)]},
                        {'order': 8, 'max_order': 12}, {'prior': lambda p: -1.}, {'prior': lambda p: 0.}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                GaussianNoisePosterior(**(args | changes))
        with self.assertRaisesRegex(RuntimeError, 'max_nodes'):
            GaussianNoisePosterior(**args, max_nodes=4)
        p = GaussianNoisePosterior(**args)
        for invalid in (-1, True, 1.5):
            with self.subTest(count=invalid), self.assertRaises(ValueError):
                p.sample(invalid)
        with self.assertRaises(ValueError):
            p.expectation(lambda x: np.nan)
        for timestamp, variance in ((np.nan, 0), (1., -1.)):
            with self.subTest(timestamp=timestamp, variance=variance), self.assertRaises(ValueError):
                GaussianNoiseForecast(p, timestamp, variance)

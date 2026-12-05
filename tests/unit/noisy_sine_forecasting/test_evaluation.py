from contextlib import redirect_stdout
import io
import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.noisy_sine_forecasting import evaluation
from experiments.noisy_sine_forecasting.dataset import Dataset, SignalSpec, generate_sweep
from experiments.noisy_sine_forecasting.evaluation import CachedOracleSampler, build_cache, forecast_metrics
from experiments.noisy_sine_forecasting.forecasters import make_model, metadata_for, predict
from experiments.noisy_sine_forecasting.methods import Variant
from models.toy_models import TransformerConfig
from tests.support import TorchTestCase, temporary_directory


class RiskTests(unittest.TestCase):
    def test_horizon_repeats_noise_and_bayes_decomposition(self):
        mu = np.array([[2., -1.], [3., 5.]])
        predictions = np.array([mu + [[0, 3], [1, -2]], mu + [[2, -1], [3, 0]]])
        targets = mu + [[1, 2], [-1, 1]]
        variance = np.array([[0.1, 0.2], [0.3, 0.4]])
        for target_noise in (0., 0.75):
            with self.subTest(noise=target_noise):
                metrics, errors, risks = forecast_metrics(predictions, targets, mu, variance, target_noise)
                np.testing.assert_allclose(errors, [[[1, 1], [4, 9]], [[1, 9], [16, 1]]])
                np.testing.assert_allclose(risks, variance + target_noise + [[[0, 9], [1, 4]], [[4, 1], [9, 0]]])
                self.assertAlmostEqual(metrics['mse'], errors.mean())
                self.assertAlmostEqual(metrics['bayes_risk'], 0.25 + target_noise)
                self.assertAlmostEqual(metrics['excess_risk'], 3.5)
                self.assertAlmostEqual(metrics['conditional_risk'], 3.75 + target_noise)

    def test_near_bayes_excess_retains_precision(self):
        mu = np.zeros((2, 3))
        metrics, _, _ = forecast_metrics(mu[None] + 1e-12, mu, mu, np.ones_like(mu), 1.)
        self.assertEqual(metrics['conditional_risk'], metrics['bayes_risk'])
        np.testing.assert_allclose(metrics['excess_risk'], 1e-24, rtol=1e-12, atol=0)


class PosteriorCacheTests(TorchTestCase):
    def setUp(self):
        super().setUp()
        self.root = temporary_directory(self)
        self.settings = dict(order=16, max_order=512)
        self.spec = SignalSpec(context_length=6, forecast_horizon=2)
        zero, positive = generate_sweep(self.root / 'data', self.spec, 5, [0, 0.45])
        self.zero, self.positive = Dataset.load(zero), Dataset.load(positive)

    def test_cache_round_trip_matches_integrated_histories_and_forecast_moments(self):
        ds = self.positive
        with redirect_stdout(io.StringIO()):
            cache = build_cache(ds, self.root / 'cache', self.settings)
        with patch.object(evaluation, 'context_posterior', side_effect=AssertionError('unexpected reconstruction')):
            loaded = build_cache(ds, self.root / 'cache', self.settings)
        self.assertEqual(loaded.metadata['identity'], cache.metadata['identity'])
        rows = np.array([3, 0, 3])
        sampler = CachedOracleSampler(ds, loaded, 1)
        means = sampler.mean(torch.as_tensor(ds.contexts[rows]), metadata_for(ds, rows, 'cpu')).numpy()
        for row, i in enumerate(rows):
            nodes, weights = cache.distribution(i)
            time_series = ds.spec.evaluate(ds.spec.timestamps, nodes)
            expected = weights @ time_series
            np.testing.assert_allclose(means[row, :, 0], expected[:ds.spec.context_length])
            future = time_series[:, ds.spec.context_length:]
            np.testing.assert_allclose(loaded.mean[i], weights @ future, atol=1e-8)
            np.testing.assert_allclose(loaded.variance[i], weights @ (future - loaded.mean[i]) ** 2, atol=1e-8)
        with self.assertRaises(ValueError):
            sampler.mean(torch.as_tensor(ds.contexts[:1]), metadata_for(ds, [5], 'cpu'))

    def test_zero_noise_is_identified_without_quadrature(self):
        with patch.object(evaluation, 'context_posterior', side_effect=AssertionError('singular posterior')):
            cache = build_cache(self.zero, self.root / 'cache', self.settings)
        np.testing.assert_array_equal(cache.mean, self.zero.clean_targets)
        np.testing.assert_array_equal(cache.variance, np.zeros((5, 2)))
        np.testing.assert_array_equal(cache.mean_contexts(self.zero, [3, 1]), self.zero.contexts[[3, 1]])

    def test_interrupted_cache_write_can_be_retried(self):
        directory = self.root / 'cache'
        with patch.object(np, 'savez_compressed', side_effect=OSError('disk full')):
            with self.assertRaisesRegex(OSError, 'disk full'):
                build_cache(self.zero, directory, self.settings)
        self.assertEqual(list(directory.iterdir()), [])
        recovered = build_cache(self.zero, directory, self.settings)
        np.testing.assert_array_equal(recovered.mean, self.zero.clean_targets)

    def test_legacy_single_step_noisy_archive_and_flat_cache_reload(self):
        path, = generate_sweep(self.root / 'old', SignalSpec(context_length=6, forecast_horizon=1, noisy_targets=True), 4, [0.5])
        with np.load(path, allow_pickle=False) as archive:
            fields = dict(archive)
        meta = json.loads(str(fields['metadata']))
        meta['format_version'] = 1
        del meta['signal_spec']['forecast_horizon'], meta['signal_spec']['noisy_targets']
        meta['shared']['noise_variances'] = 0.25
        np.savez(path, **(fields | {'metadata': json.dumps(meta)}))
        ds = Dataset.load(path)
        self.assertEqual(ds.targets.shape, (4, 1))
        self.assertEqual(ds.target_noise_variance, 0.25)
        cache_dir = self.root / 'legacy_cache'
        with redirect_stdout(io.StringIO()):
            fresh = build_cache(ds, cache_dir, self.settings)
        with np.load(next(cache_dir.glob('*.npz'))) as archive:
            self.assertEqual(archive['mean'].shape, (4,))
        loaded = build_cache(ds, cache_dir, self.settings)
        self.assertEqual(loaded.mean.shape, (4, 1))
        np.testing.assert_array_equal(loaded.mean, fresh.mean)

    def test_predict_replays_draws_and_restores_training_mode_and_rng(self):
        ds = self.positive
        with redirect_stdout(io.StringIO()):
            cache = build_cache(ds, self.root / 'cache', self.settings)
        cfg = TransformerConfig(6, d_model=4, output_dim=2)
        model = make_model(Variant('oracle', 'full'), cfg, ds, cache, 2, 13, 2, 'cpu')
        oracle = model.input_to_h.sampler
        state = torch.get_rng_state()
        oracle_state = json.dumps(oracle.rng.bit_generator.state, sort_keys=True)
        ids = np.array([3, 0, 1])
        first = predict(model, ds, ids, batch_size=2, samples=5, repeats=3, seed=77, device='cpu')
        self.assertEqual(first.shape, (3, 3, 2))
        self.assertFalse(np.array_equal(first[0], first[1]))
        np.testing.assert_array_equal(first, predict(model, ds, ids, 2, 5, 3, 77, 'cpu'))
        # The first batch consumes draws before an invalid row interrupts the second.
        with self.assertRaises(IndexError):
            predict(model, ds, np.array([3, 0, len(ds.contexts)]), 2, 5, 3, 77, 'cpu')
        self.assertTrue(model.training)
        self.assertEqual(model.input_to_h.n_samples, 2)
        self.assertEqual(json.dumps(oracle.rng.bit_generator.state, sort_keys=True), oracle_state)
        torch.testing.assert_close(torch.get_rng_state(), state)

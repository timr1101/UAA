"""Stability of trained forecasts across noisy realizations of the same signal."""

from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments.noisy_sine_forecasting.dataset import Dataset, SignalSpec, generate_sweep
from experiments.noisy_sine_forecasting.plot_results import main as plot_forecasts
from experiments.noisy_sine_forecasting.stability.plot_stability import main as plot_stability
from experiments.noisy_sine_forecasting.run_experiment import main as run_main
from experiments.noisy_sine_forecasting.stability.run_stability import main as stability_main, stability_dataset, stability_metrics
from tests.support import TorchTestCase, run_cli


class StabilityTests(TorchTestCase):
    def setUp(self):
        super().setUp()
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.spec = SignalSpec(frequency_means=(1.,), frequency_stds=(0.25,),
                               frequency_bounds=((0.1, 2.),), context_length=6)
        self.paths = generate_sweep(self.root / 'data', self.spec, 12, [0, 0.3, 0.6, 0.9])

    def tearDown(self):
        self.directory.cleanup()

    def test_realizations_share_clean_signal_and_pair_across_sigma(self):
        first, second = Dataset.load(self.paths[1]), Dataset.load(self.paths[2])
        ids = np.array([3, 7])
        a = stability_dataset(first, ids, 5, 9, self.root / 'a.npz')
        b = stability_dataset(second, ids, 5, 9, self.root / 'b.npz')
        assert_array_equal(a.clean, np.repeat(first.clean[ids], 5, axis=0))
        assert_array_equal(a.frequencies[::5], first.frequencies[ids])
        assert_allclose((a.observations - a.clean) / 0.3, (b.observations - b.clean) / 0.6, atol=1e-14)
        noise = (a.observations - a.clean).reshape(2, 5, -1)
        self.assertFalse(np.allclose(noise[:, 0], noise[:, 1]))

    def test_variance_decomposition(self):
        rng = np.random.default_rng(0)
        signal = rng.normal(size=(1, 200, 50))            # varies across realizations
        mc = 0.5 * rng.normal(size=(40, 200, 50))          # varies across repeats
        metrics, _ = stability_metrics(signal + mc, np.zeros(200), np.zeros((200, 50)))
        self.assertAlmostEqual(metrics['noise_induced_variance'], 1.0, delta=0.05)
        self.assertAlmostEqual(metrics['monte_carlo_variance'], 0.25, delta=0.01)
        self.assertAlmostEqual(metrics['total_variance'], 1.25, delta=0.05)
        constant, _ = stability_metrics(np.ones((1, 3, 4)), np.ones(3), np.ones((3, 4)))
        self.assertEqual(constant['noise_induced_variance'], 0.)
        self.assertEqual(constant['clean_mse'], 0.)

    def test_stepwise_stability_for_a_deterministic_biased_forecaster(self):
        clean = np.array([[2., 4.]])
        predictions = clean + [1., -1.] + np.array([[-1., -2.], [0., 0.], [1., 2.]])
        predictions = predictions[None, None, :, :]
        reference = predictions[0] - 1
        metrics, per_step = stability_metrics(predictions, clean, reference)
        assert_allclose(per_step, [[1., 4.]])
        for name, expected in (('total_variance', 2.5), ('monte_carlo_variance', 0.),
                               ('squared_bias', 1.), ('clean_mse', 1 + 5 / 3),
                               ('deviation_from_bayes', 1.), ('mean_prediction_std', 1.5)):
            self.assertAlmostEqual(metrics[name], expected)

    def test_end_to_end(self):
        run = self.root / 'run'
        common = ['--cache-dir', str(self.root / 'cache')]
        arguments = ['run_experiment', '--data', str(self.root / 'data'), '--output', str(run), *common,
                     '--level-indices', '0', '1', '2', '--marginalisation', 'input', 'uaa', 'full',
                     '--epochs', '1', '--seeds', '0', '1', '--d-model', '4', '--n-layers', '1',
                     '--batch-size', '4', '--train-samples', '2', '--eval-samples', '2', '--eval-repeats', '2']
        with patch('sys.argv', arguments), redirect_stdout(io.StringIO()):
            run_main()
        config = json.loads((run / 'config.json').read_text())
        self.assertEqual(config['transformer']['output_dim'], self.spec.forecast_horizon)
        comparison = json.loads((run / 'results.json').read_text())['comparison']
        self.assertEqual(set(comparison['method_configs']), {'conditional_input', 'conditional_uaa', 'conditional_full'})
        sigma_dir = run / 'sigma_001'
        with np.load(sigma_dir / 'standard_seed_0.npz') as model, np.load(sigma_dir / 'bayes.npz') as bayes:
            targets = Dataset.load(self.paths[1]).clean_targets[bayes['example_ids']]
            assert_array_equal(bayes['targets'], targets)
            self.assertEqual(model['predictions'].shape, (1, *targets.shape))
            assert_allclose(model['squared_errors'], (model['predictions'] - targets) ** 2)
            assert_allclose(bayes['conditional_risks'][0], bayes['posterior_variance'])
        plots = self.root / 'forecast_plots'
        run_cli(plot_forecasts, '--results', run / 'results.json', '--output', plots, '--differences',
                '--methods', 'conditional', '--marginalisation', 'input', 'full')
        with (plots / 'summary.csv').open(newline='') as stream:
            curves = list(csv.DictReader(stream))
        self.assertEqual({(row['method'], row['marginalisation']) for row in curves},
                         {('conditional', 'input'), ('conditional', 'full')})
        with (plots / 'differences.csv').open(newline='') as stream:
            differences = list(csv.DictReader(stream))
        self.assertEqual({row['comparison'] for row in differences}, {'conditional_input_minus_conditional_full'})
        self.assertTrue(all(int(row['n_pairs']) == 2 for row in differences))
        before = {path: path.stat().st_mtime_ns for path in run.rglob('*')}
        output = self.root / 'stability'
        arguments = ['run_stability', '--run', str(run), '--output', str(output), *common,
                     '--n-examples', '2', '--n-realizations', '3']
        with patch('sys.argv', arguments), redirect_stdout(io.StringIO()):
            stability_main()
        self.assertFalse((output / 'sigma_003').exists())
        with np.load(output / 'sigma_001' / 'gaussian_full_seed_0.npz') as saved:
            self.assertEqual(saved['predictions'].shape, (2, 2, 3, self.spec.forecast_horizon))
        with np.load(output / 'sigma_001/gaussian_input_seed_0.npz') as gaussian, np.load(
                output / 'sigma_001/standard_seed_0.npz') as standard:
            assert_array_equal(gaussian['predictions'], standard['predictions'])
        self.assertEqual(before, {path: path.stat().st_mtime_ns for path in run.rglob('*')})
        payload = json.loads((output / 'results.json').read_text())
        self.assertTrue(payload['complete'])
        # Two positive sigmas x (Bayes + 10 method/position pairs x 2 seeds).
        self.assertEqual(len(payload['records']), 42)
        for row in payload['records']:
            sampled = row['method'] in ('gaussian', 'oracle') and row['marginalisation'] in ('uaa', 'full')
            self.assertEqual(row['eval_repeats'], 2 if sampled else 1)
            if not sampled:
                self.assertEqual(row['monte_carlo_variance'], 0.)
            if row['method'] != 'bayes':
                self.assertIn('checkpoint_sha256', row)
        self.assertIn('stability', payload['comparison'])
        run_cli(plot_stability, '--results', output / 'results.json', '--output', self.root / 'plots',
                '--differences')
        with (self.root / 'plots/stability_summary.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 22)
        plotted = next(r for r in rows if r['method'] == 'oracle' and r['marginalisation'] == 'uaa')
        sigma = float(plotted['sigma'])
        group = [r for r in payload['records'] if r['method'] == 'oracle' and r['marginalisation'] == 'uaa'
                 and r['sigma'] == sigma]
        power = self.spec.reference_power
        self.assertAlmostEqual(float(plotted['clean_mse']), np.mean([r['clean_mse'] for r in group]) / power)
        names = ['stability_summary.csv', 'stability_differences.csv', 'merged_stability.json']
        names += [f'{stem}.{ext}' for stem in ('stability_variance', 'stability_error',
                                               'stability_variance_differences') for ext in ('pdf', 'png')]
        for name in names:
            self.assertGreater((self.root / 'plots' / name).stat().st_size, 0)
        with (self.root / 'plots/stability_differences.csv').open(newline='') as stream:
            differences = list(csv.DictReader(stream))
        self.assertIn('oracle_uaa_minus_bayes', {row['comparison'] for row in differences})
        run_cli(plot_stability, '--results', output / 'results.json', '--output', self.root / 'filtered',
                '--methods', 'gaussian', '--marginalisation', 'full')
        with (self.root / 'filtered/stability_summary.csv').open(newline='') as stream:
            self.assertEqual({(r['method'], r['marginalisation']) for r in csv.DictReader(stream)},
                             {('gaussian', 'full')})
        for style in ('runs', 'errorbars', 'none'):
            run_cli(plot_stability, '--results', output / 'results.json', '--output', self.root / f'plots_{style}',
                    '--uncertainty', style)
        with patch('sys.argv', arguments), self.assertRaises(FileExistsError):
            stability_main()
        # --force reproduces the same results (seeds are derived, not additive offsets).
        with patch('sys.argv', arguments + ['--force']), redirect_stdout(io.StringIO()):
            stability_main()
        self.assertEqual(payload, json.loads((output / 'results.json').read_text()))
        # A run with different stability settings must not be pooled with this one.
        other = self.root / 'other'
        changed = ['run_stability', '--run', str(run), '--output', str(other), *common,
                   '--n-examples', '2', '--n-realizations', '4', '--methods', 'standard']
        with patch('sys.argv', changed), redirect_stdout(io.StringIO()):
            stability_main()
        with self.assertRaises(ValueError):
            run_cli(plot_stability, '--results', output / 'results.json', other / 'results.json',
                    '--output', self.root / 'pooled')


if __name__ == '__main__':
    unittest.main()

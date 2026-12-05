from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from experiments.noisy_sine_forecasting.dataset import Dataset, SignalSpec, generate_sweep
from experiments.noisy_sine_forecasting.generate_dataset import main as generate
from experiments.noisy_sine_forecasting.run_experiment import main as train
from tests.support import TorchTestCase, run_cli, temporary_directory


class ExperimentTests(TorchTestCase):
    def setUp(self):
        super().setUp()
        self.root = temporary_directory(self)
        self.data = self.root / 'data'
        self.cache = self.root / 'cache'
        self.args = ['--data', self.data, '--cache-dir', self.cache, '--methods', 'standard',
                     '--seeds', 5, '--d-model', 4, '--n-layers', 1, '--batch-size', 4, '--order', 16, '--max-order', 512]

    def test_generation_cli_supports_defaults_and_explicit_noisy_horizon(self):
        command = [sys.executable, '-m', 'experiments.noisy_sine_forecasting.generate_dataset', '--output', str(self.data),
                   '--components', '2', '--context-length', '8', '--n-examples', '4', '--variance-max', '0.5',
                   '--variance-levels', '3', '--frequency-bounds', '0.1', '2.0']
        subprocess.run(command, cwd=Path(__file__).resolve().parents[3], check=True, capture_output=True, timeout=30)
        manifest = json.loads((self.data / 'manifest.json').read_text())
        np.testing.assert_allclose([entry['sigma'] ** 2 for entry in manifest['datasets']], [0., 0.25, 0.5])
        ds = Dataset.load(self.data / 'sigma_002.npz')
        self.assertEqual(ds.targets.shape, (4, 7))
        np.testing.assert_array_equal(ds.targets, ds.clean_targets)
        self.assertEqual(ds.spec.frequency_bounds, ((0.1, 2.), (0.1, 2.)))
        run_cli(generate, '--output', self.data, '--force', '--context-length', 6, '--forecast-horizon', 1,
                '--noisy-targets', '--n-examples', 4, '--variances', 0.25)
        noisy = Dataset.load(self.data / 'sigma_000.npz')
        self.assertEqual(noisy.targets.shape, (4, 1))
        self.assertEqual(noisy.target_noise_variance, 0.25)
        for extra in (['--variances', 0, 0], ['--forecast-horizon', 0], ['--frequency-bounds', 1]):
            with self.subTest(args=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run_cli(generate, '--output', self.root / 'invalid', *extra)
        self.assertFalse((self.root / 'invalid').exists())

    def test_early_stopping_restores_first_epoch_and_scores_noisy_multistep_targets(self):
        path, = generate_sweep(self.data, SignalSpec(context_length=6, forecast_horizon=3, noisy_targets=True), 20, [0.5])
        ds = Dataset.load(path)
        first, stopped = self.root / 'epoch1', self.root / 'stopped'
        run_cli(train, *self.args, '--output', first, '--epochs', 1)
        run_cli(train, *self.args, '--output', stopped, '--epochs', 8, '--patience', 1, '--min-delta', 1e5)
        name = 'sigma_000/standard_seed_5'
        log = json.loads((stopped / f'{name}.json').read_text())
        self.assertEqual(log['training']['best_epoch'], 1)
        self.assertEqual(log['training']['epochs'], 2)
        self.assertEqual(log['training']['best_validation_mse'], log['training']['history'][0]['validation_mse'])
        first_state = torch.load(first / f'{name}.pt', weights_only=True)
        final_state = torch.load(stopped / f'{name}.pt', weights_only=True)
        self.assertEqual(final_state['transformer_config']['output_dim'], 3)
        for key, tensor in first_state['model_state_dict'].items():
            torch.testing.assert_close(final_state['model_state_dict'][key], tensor, rtol=0, atol=0)
        with np.load(stopped / f'{name}.npz') as saved, np.load(stopped / 'sigma_000/bayes.npz') as bayes:
            prediction = saved['predictions']
            ids = bayes['example_ids']
            self.assertEqual(prediction.shape, (1, len(ids), 3))
            np.testing.assert_array_equal(saved['example_ids'], ids)
            np.testing.assert_allclose(saved['squared_errors'], (prediction - ds.targets[ids]) ** 2)
            risk = bayes['posterior_variance'] + 0.25 + (prediction - bayes['posterior_mean']) ** 2
            np.testing.assert_allclose(saved['conditional_risks'], risk)
            self.assertAlmostEqual(log['metrics']['conditional_risk'], risk.mean())
        self.assertFalse((stopped / 'inference_cost.json').exists())
        with self.assertRaises(FileExistsError):
            run_cli(train, *self.args, '--output', stopped)

    def test_cache_only_and_calibration_are_independent_of_training(self):
        generate_sweep(self.data, SignalSpec(context_length=6), 12, [0.5])
        output = self.root / 'run'
        run_cli(train, *self.args, '--output', output, '--cache-only')
        self.assertEqual(len(list(self.cache.glob('*.npz'))), 1)
        report = run_cli(train, *self.args, '--output', output, '--calibrate', 2)
        calibration = json.loads(report[report.index('{'):])
        self.assertEqual(calibration['examples'], 2)
        self.assertEqual(calibration['training_steps']['standard']['batch_size'], 4)
        self.assertGreater(calibration['posterior_seconds_per_example'], 0)
        self.assertFalse(output.exists())

    def test_corrupt_dataset_fails_before_run_overwrite(self):
        path, = generate_sweep(self.data, SignalSpec(context_length=6), 10, [0.])
        output = self.root / 'run'
        output.mkdir()
        existing = output / 'results.json'
        existing.write_text('previous run')
        path.write_bytes(b'incomplete archive')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            run_cli(train, *self.args, '--output', output, '--force')
        self.assertEqual(existing.read_text(), 'previous run')

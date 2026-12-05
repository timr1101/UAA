import csv
from importlib.util import find_spec
import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.noisy_sine_forecasting.dataset import Dataset, SignalSpec, generate_sweep
from experiments.noisy_sine_forecasting.evaluation import build_cache
from experiments.noisy_sine_forecasting.forecasters import load_model, make_model, predict
from experiments.noisy_sine_forecasting.methods import Variant
from experiments.noisy_sine_forecasting.posterior_tracking import METRICS, SPLITS, PosteriorTracker, tracking_subsets
from experiments.noisy_sine_forecasting.posterior_tracking.plot_posterior_tracking import load_traces, main as plot
from experiments.noisy_sine_forecasting.run_experiment import main as train, parser, split_indices, train_model
from models.toy_models import TransformerConfig
from tests.support import TorchTestCase, run_cli, temporary_directory


@unittest.skipUnless(find_spec('ot'), 'requires POT')
class PosteriorTrackingWorkflowTests(TorchTestCase):
    def test_accelerator_forecasts_and_transport_match_cpu(self):
        if not (torch.cuda.is_available() or torch.backends.mps.is_available()):
            self.skipTest('Requires a CUDA or MPS device')
        device = 'cuda' if torch.cuda.is_available() else 'mps'
        root = temporary_directory(self)
        path, = generate_sweep(root / 'data', SignalSpec(context_length=6, forecast_horizon=2), 20, [.5])
        ds = Dataset.load(path)
        cache = build_cache(ds, root / 'cache', {'order': 16, 'max_order': 512})
        ids = tracking_subsets(split_indices(20, 44, .15, .2), 44, 6, None)
        model = make_model(Variant('conditional', 'full'), TransformerConfig(6, d_model=4, output_dim=2),
                           ds, cache, 3, 12, 4, 'cpu')
        cpu = PosteriorTracker(ds, cache, ids, 4, 'cpu')
        gpu = PosteriorTracker(ds, cache, ids, 4, device)
        cpu.record(0, model)
        gpu.record(0, model.to(device))
        for split in SPLITS:
            np.testing.assert_allclose(gpu.snapshots[0][split], cpu.snapshots[0][split], rtol=3e-4, atol=3e-6)

    def test_tracking_does_not_change_training_and_plots_paired_multistep_risk(self):
        root = temporary_directory(self)
        data = root / 'data'
        paths = generate_sweep(data, SignalSpec(context_length=6, forecast_horizon=3, noisy_targets=True),
                               24, [0., .5])
        common = ['--data', data, '--cache-dir', root / 'cache', '--d-model', 8, '--n-layers', 1, '--epochs', 2,
                  '--batch-size', 4, '--dropout', .25, '--order', 16, '--max-order', 512, '--conditional-conv-channels', 4]
        tracked, plain = root / 'tracked', root / 'plain'
        run_cli(train, *common, '--output', tracked, '--seeds', 3, 5, '--methods', 'standard', 'conditional',
                '--marginalisation', 'input', 'uaa', 'full', '--track-posterior',
                '--posterior-train-samples', 5, '--posterior-validation-samples', 'all')
        run_cli(train, *common, '--output', plain, '--seeds', 3, '--methods', 'conditional', '--marginalisation', 'uaa')
        self.assertFalse(list(plain.rglob('*.posterior.npz')))
        self.assertFalse(list(tracked.rglob('standard*.posterior.npz')))
        archives = sorted(tracked.rglob('*.posterior.npz'))
        self.assertEqual(len(archives), 12)
        with np.load(tracked / 'splits.npz') as splits:
            ids = tracking_subsets(splits, 44, 5, None)
        for archive in archives:
            with np.load(archive) as saved:
                np.testing.assert_array_equal(saved['epochs'], [0, 1, 2])
                for split in SPLITS:
                    np.testing.assert_array_equal(saved[f'{split}_ids'], ids[split])
                    for metric in METRICS:
                        self.assertEqual(saved[f'{split}_{metric}'].shape, (3, len(ids[split])))
                    np.testing.assert_allclose(saved[f'{split}_wasserstein_squared'],
                                               saved[f'{split}_mean_history_mse'] + saved[f'{split}_centered_wasserstein_squared'])
        for index, path in enumerate(paths):
            relative = f'sigma_{index:03d}/conditional_uaa_seed_3'
            checkpoints = [torch.load(run / (relative + '.pt'), weights_only=True) for run in (tracked, plain)]
            for key, tensor in checkpoints[0]['model_state_dict'].items():
                torch.testing.assert_close(tensor, checkpoints[1]['model_state_dict'][key], rtol=0, atol=0)
            logs = [json.loads((run / (relative + '.json')).read_text())['training'] for run in (tracked, plain)]
            self.assertEqual(logs[0]['history'], logs[1]['history'])
            self.assertEqual(logs[0]['best_epoch'], logs[1]['best_epoch'])
            with np.load(tracked / (relative + '.npz')) as a, np.load(plain / (relative + '.npz')) as b:
                np.testing.assert_array_equal(a['predictions'], b['predictions'])
            ds = Dataset.load(path)
            cache = build_cache(ds, root / 'cache', checkpoints[0]['cache_identity']['settings'])
            with np.load(tracked / (relative + '.posterior.npz')) as observations:
                epoch = logs[0]['best_epoch']
                for split, rows in ids.items():
                    model, _ = load_model(tracked / (relative + '.pt'), ds, cache, 12, 'cpu')
                    forecasts = predict(model, ds, rows, 4, 1, 1, 0, 'cpu')[0]
                    expected = np.mean((forecasts - cache.mean[rows]) ** 2, axis=1)
                    np.testing.assert_allclose(observations[f'{split}_excess_risk'][epoch], expected, atol=1e-7)

        output = root / 'figures'
        run_cli(plot, '--results', plain, tracked / 'results.json', '--output', output, '--marginalisation', 'uaa')
        for kind in ('learning', 'centered', 'risk'):
            stem = output / f'posterior_conditional_uaa_k4_{kind}'
            self.assertTrue(stem.with_suffix('.pdf').read_bytes().startswith(b'%PDF'))
            self.assertTrue(stem.with_suffix('.png').read_bytes().startswith(b'\x89PNG'))
        with (output / 'posterior_summary.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2 * 2 * 3)
        self.assertEqual({r['split'] for r in rows}, set(SPLITS))
        self.assertTrue(all(r['n_seeds'] == '2' for r in rows))
        row = next(r for r in rows if r['split'] == 'train' and float(r['noise_variance']) == .25 and r['epoch'] == '1')
        seed_means = []
        for seed in (3, 5):
            with np.load(tracked / f'sigma_001/conditional_uaa_seed_{seed}.posterior.npz') as obs:
                seed_means.append(obs['train_wasserstein_squared'][1].mean() / ds.spec.reference_power)
        self.assertAlmostEqual(float(row['wasserstein_squared_over_power']), np.mean(seed_means))
        # Cross-run diagnostics are comparable only when they use the same contexts.
        run_cli(train, *common, '--output', plain, '--force', '--seeds', 7, '--methods', 'conditional',
                '--track-posterior', '--posterior-train-samples', 2)
        with self.assertRaisesRegex(ValueError, 'different fixed diagnostic subsets'):
            load_traces([tracked, plain], ['uaa'])
        run_cli(train, *common, '--output', plain, '--force', '--seeds', 7, '--methods', 'standard')
        self.assertFalse(list(plain.rglob('*.posterior.npz')))

    def test_sparse_cadence_captures_restored_best_and_final_early_stop(self):
        root = temporary_directory(self)
        path, = generate_sweep(root / 'data', SignalSpec(context_length=6, forecast_horizon=2), 24, [0.])
        ds = Dataset.load(path)
        cache = build_cache(ds, root / 'cache', {})
        args = parser().parse_args(['--epochs', '9', '--posterior-every', '5', '--patience', '2'])
        splits = split_indices(24, 44, .15, .2)
        ids = tracking_subsets(splits, 44, 4, None)
        model = make_model(Variant('conditional', 'uaa'), TransformerConfig(6, d_model=4, output_dim=2),
                           ds, cache, 3, 12, 4, 'cpu')
        tracker = PosteriorTracker(ds, cache, ids, 4, 'cpu')
        # Prescribe four validation losses with epoch 2 best and early stopping at epoch 4.
        predictions = [ds.targets[splits['validation']][None] + delta for delta in (3., 1., 2., 4.)]
        with patch('experiments.noisy_sine_forecasting.run_experiment.predict', side_effect=predictions):
            training, _ = train_model(model, ds, splits, args, 3, 'cpu', tracker)
        self.assertEqual(training['best_epoch'], 2)
        self.assertEqual(training['epochs'], 4)
        self.assertEqual(sorted(tracker.snapshots), [0, 1, 2, 4])
        rows = ids['validation']
        pred = predict(model, ds, rows, 4, 1, 1, 0, 'cpu')[0]
        expected = ((pred - cache.mean[rows]) ** 2).mean(axis=1)
        np.testing.assert_allclose(tracker.snapshots[2]['validation'][:, 3], expected, atol=1e-7)

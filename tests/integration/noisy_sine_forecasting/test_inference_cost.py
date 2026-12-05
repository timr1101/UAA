import csv
import json
from unittest.mock import patch

import numpy as np

from experiments.noisy_sine_forecasting.dataset import Dataset, SignalSpec, file_digest, generate_sweep
from experiments.noisy_sine_forecasting.forecasters import load_model, predict
from experiments.noisy_sine_forecasting.inference_cost import COST_FILE, InferencePosteriors
from experiments.noisy_sine_forecasting.inference_cost.plot_cost_risk import main as plot
from experiments.noisy_sine_forecasting.run_experiment import main as train
from tests.support import TorchTestCase, run_cli, temporary_directory


class BenchmarkWorkflowTests(TorchTestCase):
    def test_time_validation_checkpoints_at_their_original_manifest_index(self):
        root = temporary_directory(self)
        generate_sweep(root / 'data', SignalSpec(context_length=6, forecast_horizon=3), 20, [0, 0.4])
        run, other = root / 'seed_0', root / 'seed_1'
        variants = ('standard', 'conditional_input', 'conditional_uaa', 'conditional_full', 'oracle_uaa')
        train_args = ['--data', root / 'data', '--cache-dir', root / 'cache',
                      '--level-indices', 1, '--variants', *variants, '--evaluation-split', 'validation',
                      '--epochs', 1, '--d-model', 4, '--batch-size', 4,
                      '--order', 16, '--max-order', 512]
        run_cli(train, *train_args, '--output', run, '--seeds', 0)
        run_cli(train, *train_args, '--output', other, '--seeds', 1)
        self.assertFalse((run / 'sigma_000').exists())
        results = json.loads((run / 'results.json').read_text())
        self.assertEqual(results['comparison']['experiment']['evaluation_split'], 'validation')
        records = results['records']
        self.assertEqual(len(records), len(variants) + 1)
        self.assertTrue(all(row['dataset'] == 'sigma_001.npz' and row['n_validation'] == 3 for row in records))
        with np.load(run / 'splits.npz', allow_pickle=False) as splits:
            validation_ids, test_ids = splits['validation'], splits['test']
        with np.load(run / 'sigma_001' / 'conditional_uaa_seed_0.npz', allow_pickle=False) as predictions:
            np.testing.assert_array_equal(predictions['example_ids'], validation_ids)

        cost_args = ['--cost-device', 'cpu', '--cost-batch-size', 2, '--cost-warmup', 1, '--cost-repeats', 2]
        prepare = InferencePosteriors.prepare
        with patch.object(InferencePosteriors, 'prepare', autospec=True, side_effect=prepare) as prepare_calls:
            run_cli(train, '--cost-only', run, other, *cost_args)
        self.assertEqual(prepare_calls.call_count, 1)
        for directory in (run, other):
            cost = json.loads((directory / COST_FILE).read_text())
            self.assertEqual(cost['results_sha256'], file_digest(directory / 'results.json'))
            self.assertEqual(cost['protocol']['evaluation_split'], 'validation')
            batch_ids = np.asarray(cost['batch_example_ids'])
            self.assertTrue(np.isin(batch_ids, validation_ids).all())
            self.assertFalse(np.isin(batch_ids, test_ids).any())
        with self.assertRaisesRegex(ValueError, 'match the saved run'):
            run_cli(train, '--cost-only', run, '--evaluation-split', 'test', *cost_args)
        before = file_digest(run / COST_FILE)
        run_cli(train, '--cost-only', run, '--level-indices', 0, '--force', '--cost-seed', 80, *cost_args)
        self.assertEqual(file_digest(run / COST_FILE), before)
        run_cli(plot, '--results', run, other, '--output', root / 'plots', '--methods', 'conditional')
        self.assertTrue((root / 'plots' / 'cost_risk.csv').is_file())

    def test_measure_retime_checkpoints_and_plot_matched_risk(self):
        root = temporary_directory(self)
        ds_path, = generate_sweep(root / 'data', SignalSpec(context_length=6, forecast_horizon=3), 20, [0.4])
        run = root / 'run'
        cost_args = ['--cost-device', 'cpu', '--cost-batch-size', 2, '--cost-warmup', 1, '--cost-repeats', 3]
        run_cli(train, '--data', root / 'data', '--cache-dir', root / 'cache', '--output', run,
                '--methods', 'standard', 'oracle', 'conditional', '--marginalisation', 'input', 'uaa', 'full',
                '--epochs', 1, '--seeds', 0, '--d-model', 4, '--train-samples', 3, '--eval-samples', 4,
                '--sampling-seed', 12, '--batch-size', 4, '--eval-repeats', 2,
                '--order', 16, '--max-order', 512, '--measure-cost', *cost_args)
        digest = file_digest(run / 'results.json')
        cost_file = run / COST_FILE
        first = json.loads(cost_file.read_text())
        self.assertEqual(first['results_sha256'], digest)
        self.assertEqual(len(first['records']), 7)
        self.assertEqual(first['protocol']['device'], 'cpu')
        for row in first['records']:
            self.assertEqual(set(row['timings']), {'forecast'})
            raw = row['timings']['forecast']['batch_ms']
            self.assertEqual(len(raw), 3)
            self.assertTrue(all(t > 0 for t in raw))
            self.assertAlmostEqual(np.median(raw) / 2, row['timings']['forecast']['median_ms_per_forecast'])

        checkpoint = run / 'sigma_000/oracle_uaa_seed_0.pt'
        saved = file_digest(checkpoint)
        run_cli(train, '--cost-only', '--output', run, '--methods', 'oracle', '--cost-samples', 4, 7,
                '--cost-include-posterior', *cost_args)
        measured = json.loads(cost_file.read_text())
        self.assertEqual(file_digest(checkpoint), saved)
        self.assertEqual(file_digest(run / 'results.json'), digest)
        self.assertEqual(measured['batch_example_ids'], first['batch_example_ids'])
        original_conditional = [r for r in first['records'] if r['method'] == 'conditional']
        self.assertEqual([r for r in measured['records'] if r['method'] == 'conditional'], original_conditional)
        oracle = [r for r in measured['records'] if r['method'] == 'oracle']
        self.assertEqual(sorted(r['marginalisation'] for r in oracle), ['full', 'full', 'input', 'uaa', 'uaa'])
        self.assertTrue(all(set(r['timings']) == {'forecast', 'with_posterior'} for r in oracle))
        for row in oracle:
            if row['marginalisation'] == 'input':
                self.assertEqual((row['train_candidates'], row['eval_candidates']), (None, None))
        ds = Dataset.load(ds_path)
        with np.load(run / 'sigma_000/bayes.npz') as bayes:
            ids, mu = bayes['example_ids'], bayes['posterior_mean']
        rules = InferencePosteriors(ds, measured['protocol']['quadrature'])
        rules.prepare(ids)
        model, _ = load_model(checkpoint, ds, rules, 12, 'cpu')
        sampled = [r for r in oracle if r['marginalisation'] == 'uaa']
        self.assertEqual({(r['train_candidates'], r['eval_candidates']) for r in sampled}, {(3, 4), (3, 7)})
        for row in sampled:
            prediction = predict(model, ds, ids, 4, row['eval_candidates'], 2, 12 + 200000, 'cpu')
            self.assertAlmostEqual(row['excess_risk'], np.mean((prediction - mu) ** 2))
        figure = root / 'figure'
        run_cli(plot, '--results', run, '--output', figure, '--methods', 'oracle', 'conditional')
        run_cli(plot, '--results', run, '--output', figure, '--methods', 'oracle', '--candidates', 7, '--cost-include-posterior')
        for stem, n_points in (('cost_risk', 8), ('cost_risk_with_posterior', 3)):
            self.assertTrue((figure / f'{stem}.pdf').read_bytes().startswith(b'%PDF'))
            self.assertTrue((figure / f'{stem}.png').read_bytes().startswith(b'\x89PNG'))
            with (figure / f'{stem}.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(sum(r['point'] == 'mean' for r in rows), n_points)
            self.assertEqual(sum(r['point'] == 'noise_level' for r in rows), n_points)
        before = file_digest(cost_file)
        with self.assertRaisesRegex(FileExistsError, 'different benchmark'):
            run_cli(train, '--cost-only', '--output', run, *cost_args, '--cost-seed', 80)
        self.assertEqual(file_digest(cost_file), before)

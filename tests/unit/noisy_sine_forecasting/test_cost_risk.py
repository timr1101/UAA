import json
import unittest
import warnings

from experiments.noisy_sine_forecasting.dataset import file_digest
from experiments.noisy_sine_forecasting.inference_cost import COST_FILE
from experiments.noisy_sine_forecasting.inference_cost.plot_cost_risk import summarize_cost_risk
from tests.support import temporary_directory


class CostRiskTests(unittest.TestCase):
    def setUp(self):
        self.root = temporary_directory(self)
        self.path = self.root / 'results.json'
        settings = {f'conditional_{p}': {'n_candidates': 4} for p in ('input', 'uaa', 'full')}
        comparison = {'dataset': {}, 'experiment': {}, 'transformer': {}, 'method_configs': settings}
        accuracy, timings = [], []
        for sigma, base in ((0., [0, 0]), (0.1, [1e-9, 2e-9]), (0.5, [1, 3, 100]), (1., [10, 10])):
            for seed, standard in enumerate(base):
                row = {'sigma': sigma, 'seed': seed, 'method': 'standard', 'marginalisation': None,
                       'reference_power': 2., 'n_test': 4, 'bayes_risk': 0.01, 'excess_risk': standard,
                       'mse': standard + 0.01, 'conditional_risk': standard + 0.01}
                accuracy.append(row)
                if seed == 2:  # Seed 2 has no matching sampled model.
                    continue
                for position in ('input', 'uaa', 'full'):
                    excess = 3. if seed == 1 and sigma == 1. else 1.
                    item = row | {'method': 'conditional', 'marginalisation': position, 'excess_risk': excess,
                                  'mse': excess + 0.01, 'conditional_risk': excess + 0.01}
                    accuracy.append(item)
                    timings.append(item | {'eval_candidates': 4, 'train_candidates': 4,
                                           'timings': {'forecast': {'batch_ms': [2., 6., 200.]}}})
        self.path.write_text(json.dumps({'complete': True, 'comparison': comparison, 'records': accuracy}))
        self.cost = {'protocol': {'batch_size': 2, 'timed_batches': 3}, 'records': timings,
                     'results_sha256': file_digest(self.path)}
        (self.root / COST_FILE).write_text(json.dumps(self.cost))

    def test_seed_matched_ratios_equal_weight_levels_and_exclusions(self):
        with warnings.catch_warnings(record=True):
            rows, methods, _ = summarize_cost_risk(self.root)
        self.assertEqual(methods, ['conditional'])
        omitted = [r for r in rows if r['point'] == 'excluded']
        self.assertEqual([r['noise_variance'] for r in omitted], [0.01])
        self.assertIn('Standard excess', omitted[0]['reason'])
        means = [r for r in rows if r['point'] == 'mean']
        self.assertEqual(len(means), 3)
        for r in means:
            self.assertEqual(r['n_noise_levels'], 2)
            # At sigma=.5, E/E_std = 1 / mean(1,3). At sigma=1 it is mean(1,3) / 10.
            self.assertAlmostEqual(r['relative_excess_risk'], (0.5 + 0.2) / 2)
            self.assertEqual(r['ms_per_forecast'], 3.)
        levels = [r for r in rows if r['point'] == 'noise_level']
        self.assertEqual({r['noise_variance'] for r in levels}, {0.25, 1.})
        self.assertTrue(all(r['seeds'] == '0 1' for r in levels))

    def test_incompatible_timings_and_stale_files_are_rejected(self):
        other = self.root / 'other'
        other.mkdir()
        (other / 'results.json').write_bytes(self.path.read_bytes())
        cost_path = other / COST_FILE
        cost_path.write_text(json.dumps(self.cost | {'protocol': self.cost['protocol'] | {'batch_size': 4}}))
        with self.assertRaisesRegex(ValueError, 'Incompatible benchmark'):
            summarize_cost_risk([self.root, other])
        cost_path.write_text(json.dumps(self.cost | {'results_sha256': 'wrong'}))
        with self.assertRaisesRegex(ValueError, 'different forecast results'):
            summarize_cost_risk(other)

    def test_candidate_filter_cannot_fill_a_missing_position(self):
        self.cost['records'] = [r for r in self.cost['records'] if r['marginalisation'] != 'full']
        (self.root / COST_FILE).write_text(json.dumps(self.cost))
        with self.assertRaisesRegex(ValueError, r'Missing Conditional \(Full\)'):
            summarize_cost_risk(self.root, ['conditional'], candidates=[4])

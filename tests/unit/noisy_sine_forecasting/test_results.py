import json
import unittest

import numpy as np

from experiments.noisy_sine_forecasting.methods import BAYES, MARGINALISATIONS, STANDARD, Variant, select_variants, variants_for
from experiments.noisy_sine_forecasting.plot_results import summarize_differences, summarize_results
from experiments.noisy_sine_forecasting.results import comparison_spec, merge_results
from experiments.noisy_sine_forecasting.run_experiment import split_indices, training_groups
from tests.support import temporary_directory


class DesignTests(unittest.TestCase):
    def test_sampler_and_position_identify_variants_and_training_aliases(self):
        all_variants = variants_for(['standard', 'gaussian', 'oracle', 'conditional'], MARGINALISATIONS)
        self.assertEqual(len(all_variants), 10)
        oracle = [Variant('oracle', pos) for pos in MARGINALISATIONS]
        self.assertEqual([v.label for v in oracle], ['Oracle (Input)', 'Oracle (UAA)', 'Oracle (Full)'])
        self.assertEqual([v.key for v in oracle], ['oracle_input', 'oracle_uaa', 'oracle_full'])
        self.assertEqual(STANDARD.label, 'Standard')
        for v in all_variants:
            self.assertEqual(Variant.from_record(v._asdict()), v)
        gaussian_input = Variant('gaussian', 'input')
        self.assertEqual(dict(training_groups(all_variants, 0.2))[STANDARD], [STANDARD, gaussian_input])
        self.assertEqual(set(dict(training_groups(all_variants, 0))[STANDARD]),
                         {v for v in all_variants if v.method != 'conditional'})
        self.assertEqual(training_groups(oracle, 0), [(oracle[0], oracle)])
        records = [v._asdict() for v in all_variants]
        self.assertEqual(select_variants(records, ['oracle'], ['full', 'uaa']), [oracle[2], oracle[1]])
        for positions in (['uaa', 'uaa'], ['full', 'uaa']):
            with self.subTest(positions=positions), self.assertRaises(ValueError):
                select_variants([oracle[1]._asdict()], ['oracle'], positions)

    def test_splits_partition_examples_and_are_reproducible(self):
        split = split_indices(40, 2, 0.2, 0.25)
        self.assertEqual({k: len(v) for k, v in split.items()}, {'train': 22, 'validation': 8, 'test': 10})
        np.testing.assert_array_equal(np.sort(np.concatenate(list(split.values()))), np.arange(40))
        for key, values in split.items():
            np.testing.assert_array_equal(values, split_indices(40, 2, 0.2, 0.25)[key])
        self.assertFalse(np.array_equal(split['test'], split_indices(40, 3, 0.2, 0.25)['test']))
        for count, validation, test in ((4, 0.01, 0.5), (10, 0.6, 0.5), (10, 0.2, 0.)):
            with self.subTest(count=count, validation=validation, test=test), self.assertRaises(ValueError):
                split_indices(count, 1, validation, test)


def metric_row(variant, seed, mse, risk, sigma=0.5):
    return {**variant._asdict(), 'seed': seed, 'sigma': sigma, 'reference_power': 2., 'n_test': 8,
            'mse': mse, 'conditional_risk': risk, 'bayes_risk': 1.}


class ResultTests(unittest.TestCase):
    def setUp(self):
        self.root = temporary_directory(self)
        self.variant = Variant('conditional', 'uaa')
        self.comparison = {'experiment': {'split_seed': 4}, 'dataset': {'signal_spec': {'forecast_horizon': 2}},
                           'transformer': {'output_dim': 2}}

    def save(self, name, records, *, comparison=None, complete=True):
        path = self.root / name
        path.write_text(json.dumps({'records': records, 'comparison': comparison or self.comparison,
                                    'complete': complete}))
        return path

    def test_merge_coalesces_runs_and_guards_incompatible_sources(self):
        one = metric_row(self.variant, 0, 2., 3.)
        two = metric_row(self.variant, 1, 2.5, 3.1)
        first = self.save('one.json', [one])
        next_file = self.save('two.json', [one, two])
        merged = merge_results([first, first, next_file])
        self.assertEqual([r['seed'] for r in merged['records']], [0, 1])
        self.assertTrue(all(r['noise_variance'] == 0.25 for r in merged['records']))
        for name, path in (
                ('Conflicting duplicate', self.save('conflict.json', [one | {'mse': 4.}])),
                ('Incompatible', self.save('split.json', [two], comparison=self.comparison | {'experiment': {'split_seed': 0}})),
                ('incomplete', self.save('partial.json', [two], complete=False)),
                ('noise metadata', self.save('noise.json', [two | {'noise_variance': 9.}]))):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                merge_results([first, path])

    def test_comparison_ignores_cost_settings_and_tracks_learned_sampler_per_position(self):
        manifest = {'signal_spec': {'forecast_horizon': 2}, 'n_examples': 40, 'frequency_seed': 2, 'noise_seed': 3}
        args = {'methods': ['conditional'], 'seeds': [0], 'epochs': 3, 'device': 'cpu', 'cost_batch_size': 2,
                'measure_cost': True, 'conditional_n_candidates': 4}
        config = {'dataset_manifest': manifest, 'arguments': args, 'transformer': {'output_dim': 2},
                  'conditional_sampler': {'n_candidates': 4}, 'variants': [self.variant._asdict()]}
        spec = comparison_spec(config)
        self.assertEqual(spec['experiment'], {'epochs': 3})
        self.assertEqual(spec['method_configs'], {'conditional_uaa': {'n_candidates': 4}})
        first = self.save('one.json', [], comparison=spec)
        changed = comparison_spec(config | {'conditional_sampler': {'n_candidates': 8}})
        with self.assertRaisesRegex(ValueError, 'sampler settings'):
            merge_results([first, self.save('two.json', [], comparison=changed)])

    def test_summary_subtracts_bayes_and_pairs_differences_by_seed(self):
        records = [metric_row(BAYES, None, 2., 1.), metric_row(STANDARD, 1, 8., 7.),
                   metric_row(STANDARD, 2, 12., 11.), metric_row(self.variant, 2, 8., 5.),
                   metric_row(self.variant, 3, 200., 201.)]
        rows, _ = summarize_results(records, 0.95, ['standard'])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['n_runs'], 2)
        self.assertEqual(rows[0]['mse'], 5.)
        self.assertEqual(rows[0]['excess_mse'], 4.)
        self.assertEqual(rows[0]['excess_risk'], 4.)
        paired, _ = summarize_differences(records, 0.95)
        self.assertEqual(len(paired), 1)
        self.assertEqual(paired[0]['comparison'], 'standard_minus_conditional_uaa')
        self.assertEqual(paired[0]['n_pairs'], 1)
        self.assertEqual(paired[0]['mse'], 2.)
        self.assertEqual(paired[0]['conditional_risk'], 3.)
        self.assertIsNone(paired[0]['mse_ci_half_width'])
        with self.assertRaisesRegex(ValueError, 'Bayes baseline'):
            summarize_results(records[1:], 0.95)
        with self.assertRaisesRegex(ValueError, 'matched training seeds'):
            summarize_differences([records[0], records[1], records[3]], 0.95)

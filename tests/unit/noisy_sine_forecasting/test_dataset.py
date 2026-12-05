from dataclasses import replace
import hashlib
import json
import unittest

import numpy as np

from experiments.noisy_sine_forecasting.dataset import Dataset, SignalSpec, generate_sweep
from tests.support import temporary_directory


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.root = temporary_directory(self)

    def test_two_component_signal_agrees_across_evaluation_interfaces(self):
        spec = SignalSpec(amplitudes=(2., -1.), phases=(0.2, -0.3), frequency_means=(1., 2.),
                          frequency_stds=(0.1, 0.5), frequency_bounds=((0.5, 1.5), (1.5, 2.5)), context_length=8)
        frequencies = spec.sample_frequencies(6, np.random.default_rng(4)).reshape(3, 2, 2)
        self.assertTrue((frequencies >= [0.5, 1.5]).all() and (frequencies <= [1.5, 2.5]).all())
        self.assertAlmostEqual(spec.reference_power, 2.5)
        self.assertAlmostEqual(spec.log_prior([1.1, 1.5]), -1.)
        self.assertEqual(spec.log_prior([1.1, 3.]), -np.inf)
        actual = spec.evaluate(spec.timestamps, frequencies)
        self.assertEqual(actual.shape, (3, 2, 15))
        for i, j in np.ndindex(3, 2):
            params = frequencies[i, j]
            np.testing.assert_allclose(actual[i, j], spec.make_signal(params)(spec.timestamps), atol=1e-14)
            np.testing.assert_allclose(actual[i, j], [spec.signal(t, params) for t in spec.timestamps], atol=1e-14)

    def test_paired_sweeps_clean_and_noisy_targets_and_checksums(self):
        spec = SignalSpec(context_length=6, forecast_horizon=3)
        paths = generate_sweep(self.root / 'clean', spec, 8, [0., 0.25, 0.75])
        noisy_path, = generate_sweep(self.root / 'noisy', replace(spec, noisy_targets=True), 8, [0.75])
        zero, low, high = map(Dataset.load, paths)
        noisy = Dataset.load(noisy_path)
        self.assertEqual(high.targets.shape, (8, 3))
        self.assertEqual(high.contexts.shape, (8, 6, 1))
        np.testing.assert_array_equal(zero.clean, zero.observations)
        np.testing.assert_array_equal(low.frequencies, high.frequencies)
        np.testing.assert_array_equal(high.clean, low.clean)
        np.testing.assert_allclose((high.contexts - zero.contexts) / 3, low.contexts - zero.contexts, atol=1e-14)
        np.testing.assert_array_equal(high.contexts, noisy.contexts)
        np.testing.assert_array_equal(high.targets, zero.targets)
        self.assertFalse(np.array_equal(high.targets, noisy.targets))
        self.assertEqual(high.target_noise_variance, 0.)
        self.assertEqual(noisy.target_noise_variance, 0.75 ** 2)
        manifest = json.loads((paths[0].parent / 'manifest.json').read_text())
        for path, entry, dataset in zip(paths, manifest['datasets'], (zero, low, high)):
            self.assertEqual(manifest['pairing_id'], dataset.metadata['pairing_id'])
            self.assertEqual(entry['sha256'], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_loading_rejects_inconsistent_archive_metadata_or_targets(self):
        path, = generate_sweep(self.root, SignalSpec(context_length=6, forecast_horizon=2), 4, [0.5])
        with np.load(path, allow_pickle=False) as archive:
            original = dict(archive)
        for corrupt in ('version', 'timestamps', 'variance', 'observations', 'targets', 'frequencies'):
            with self.subTest(corrupt=corrupt):
                fields = dict(original)
                meta = json.loads(str(original['metadata']))
                if corrupt == 'version':
                    meta['format_version'] = 20
                elif corrupt == 'timestamps':
                    meta['shared']['timestamps'][0] += 1
                elif corrupt == 'variance':
                    meta['shared']['noise_variances'][-1] = 0.25
                elif corrupt == 'observations':
                    fields['observations'] = original['observations'][:, :-1]
                elif corrupt == 'targets':
                    fields['observations'] = original['observations'].copy()
                    fields['observations'][0, -1, 0] += 1
                else:
                    fields['frequencies'] = np.full_like(original['frequencies'], np.nan)
                np.savez(self.root / 'bad.npz', **(fields | {'metadata': json.dumps(meta)}))
                with self.assertRaises(ValueError):
                    Dataset.load(self.root / 'bad.npz')

    def test_force_replaces_only_generated_files(self):
        generate_sweep(self.root, SignalSpec(), 4, [0., 0.5])
        notes = self.root / 'notes.npz'
        notes.write_bytes(b'keep')
        with self.assertRaises(FileExistsError):
            generate_sweep(self.root, SignalSpec(), 4, [0.])
        generate_sweep(self.root, SignalSpec(), 4, [0.], force=True)
        self.assertFalse((self.root / 'sigma_001.npz').exists())
        self.assertEqual(notes.read_bytes(), b'keep')

    def test_force_validates_all_artifacts_before_removing_any(self):
        path, = generate_sweep(self.root, SignalSpec(), 4, [0.])
        original = path.read_bytes()
        manifest = (self.root / 'manifest.json').read_bytes()
        (self.root / 'sigma_999.npz').mkdir()
        with self.assertRaisesRegex(ValueError, 'Expected an output file'):
            generate_sweep(self.root, SignalSpec(), 4, [0.5], force=True)
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual((self.root / 'manifest.json').read_bytes(), manifest)

    def test_invalid_signal_and_noise_grids(self):
        for kwargs in ({'forecast_horizon': 0}, {'noisy_targets': 1}, {'context_length': 3},
                       {'frequency_bounds': [(0, 5)]}, {'frequency_stds': [0.]}, {'amplitudes': [0.]}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SignalSpec(**kwargs)
        for sigmas in ([], [-0.2], [0.2, 0.2], [np.nan]):
            with self.subTest(sigmas=sigmas), self.assertRaises(ValueError):
                generate_sweep(self.root, SignalSpec(), 4, sigmas)

from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json

import numpy as np
import torch

from experiments.noisy_sine_forecasting.dataset import Dataset, SignalSpec, file_digest, generate_sweep
from experiments.noisy_sine_forecasting.evaluation import build_cache
from experiments.noisy_sine_forecasting.forecasters import load_model, metadata_for
from experiments.noisy_sine_forecasting.results import RESULT_FORMAT_VERSION
from experiments.noisy_sine_forecasting.sanitize import sanitize
from models.toy_models import StandardTransformer, TransformerConfig
from tests.support import TorchTestCase, temporary_directory


class SanitizeTests(TorchTestCase):
    def setUp(self):
        super().setUp()
        self.root = temporary_directory(self)
        self.source = self.root / 'runs' / 'experiment'
        self.sigma_dir = self.source / 'sigma_000'
        self.sigma_dir.mkdir(parents=True)
        self.destination = self.root / 'converted'
        self.data = self.root / 'data'
        path, _ = generate_sweep(self.data, SignalSpec(context_length=6, forecast_horizon=2), 4, [0.5, 0.])
        self.dataset = Dataset.load(path)
        self.model_config = TransformerConfig(6, d_model=4, output_dim=2)
        self.names = ['standard', 'gaussian', 'posterior_mean', 'oracle', 'conditional_mean', 'conditional']
        config = {'dataset_manifest': json.loads((self.data / 'manifest.json').read_text()),
                  'transformer': asdict(self.model_config), 'arguments': {'methods': self.names},
                  'conditional_sampler': {'n_candidates': 2}}
        (self.source / 'config.json').write_text(json.dumps(config))
        records = [{'method': name, 'seed': 0, 'sigma': 0.5} for name in self.names]
        records.extend([{'method': 'standard', 'seed': 0, 'sigma': 0.},
                        {'method': 'posterior_mean', 'seed': 0, 'sigma': 0., 'reused_from': 'standard'}])
        (self.source / 'results.json').write_text(json.dumps({'complete': True, 'records': records}))
        (self.sigma_dir / 'posterior_mean_seed_0.json').write_text(json.dumps({'metrics': records[2]}))

    def test_copied_legacy_checkpoint_produces_identical_forecasts(self):
        ds = self.dataset
        old = StandardTransformer(self.model_config).eval()
        with redirect_stdout(io.StringIO()):
            cache = build_cache(ds, self.root / 'cache', dict(order=16, max_order=512))
        indices = np.arange(4)
        histories = torch.as_tensor(cache.mean_contexts(ds, indices), dtype=torch.float32)
        with torch.no_grad():
            expected = old(histories)
        prefix = self.sigma_dir / 'posterior_mean_seed_0'
        torch.save({'model_state_dict': old.state_dict(), 'transformer_config': asdict(self.model_config),
                    'method': 'posterior_mean', 'seed': 0, 'train_samples': 2}, prefix.with_suffix('.pt'))
        np.savez(prefix.with_suffix('.npz'), predictions=expected.numpy())
        before = {p.relative_to(self.source): file_digest(p) for p in self.source.rglob('*') if p.is_file()}
        sanitize(self.source.parent, self.destination)
        self.assertEqual(before, {p.relative_to(self.source): file_digest(p) for p in self.source.rglob('*') if p.is_file()})
        copied = self.destination / 'experiment'
        results = json.loads((copied / 'results.json').read_text())
        self.assertEqual(results['format_version'], RESULT_FORMAT_VERSION)
        self.assertEqual([(r['method'], r['marginalisation']) for r in results['records'] if r['sigma'] > 0],
                         [('standard', None), ('gaussian', 'uaa'), ('oracle', 'input'), ('oracle', 'uaa'),
                          ('conditional', 'input'), ('conditional', 'uaa')])
        noiseless = next(r for r in results['records'] if r['sigma'] == 0. and r['method'] == 'oracle')
        self.assertEqual((noiseless['marginalisation'], noiseless['reused_from']), ('input', 'standard'))
        self.assertEqual(set(results['comparison']['method_configs']), {'conditional_input', 'conditional_uaa'})
        stem = copied / 'sigma_000/oracle_input_seed_0'
        self.assertEqual(json.loads(stem.with_suffix('.json').read_text())['metrics'], results['records'][2])
        model, _ = load_model(stem.with_suffix('.pt'), ds, cache, 0, 'cpu')
        model.eval()
        with torch.no_grad():
            actual = model(torch.as_tensor(ds.contexts, dtype=torch.float32), metadata_for(ds, indices, 'cpu'))
        torch.testing.assert_close(actual, expected)
        with np.load(stem.with_suffix('.npz')) as predictions:
            np.testing.assert_array_equal(predictions['predictions'], expected.numpy())

    def test_collision_leaves_source_intact_and_does_not_publish_partial_copy(self):
        collision = self.sigma_dir / 'oracle_input_seed_0.json'
        collision.write_text('existing')
        with self.assertRaises(FileExistsError):
            sanitize(self.source, self.destination)
        self.assertFalse(self.destination.exists())
        self.assertEqual(collision.read_text(), 'existing')
        with self.assertRaises(ValueError):
            sanitize(self.source, self.source / 'nested')

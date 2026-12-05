from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from experiments.noisy_sine_forecasting.inference_cost import benchmark
from experiments.noisy_sine_forecasting.dataset import Dataset, SignalSpec, generate_sweep
from experiments.noisy_sine_forecasting.evaluation import CachedOracleSampler
from experiments.noisy_sine_forecasting.forecasters import metadata_for
from experiments.noisy_sine_forecasting.inference_cost import InferencePosteriors, benchmark_batches, cost_device, time_forecasts
from experiments.noisy_sine_forecasting.run_experiment import parser
from models.toy_models import StandardTransformer, TransformerConfig
from tests.support import TorchTestCase, temporary_directory


class InferenceCostTests(TorchTestCase):
    def setUp(self):
        super().setUp()
        root = temporary_directory(self)
        path, = generate_sweep(root, SignalSpec(context_length=6, forecast_horizon=2), 8, [0.4])
        self.dataset = Dataset.load(path)
        self.args = SimpleNamespace(cost_seed=21, cost_batch_size=2, cost_warmup=1, cost_repeats=2, cost_samples=None)

    def test_inference_cost_and_candidate_defaults(self):
        args = parser().parse_args([])
        self.assertFalse(args.measure_cost)
        self.assertFalse(args.cost_only)
        self.assertFalse(args.cost_include_posterior)
        self.assertEqual((args.cost_device, args.cost_batch_size), ('gpu', 64))
        self.assertEqual((args.train_samples, args.eval_samples, args.conditional_n_candidates), (8, 64, 4))

    def test_batches_are_full_held_out_and_replayable(self):
        held_out = np.array([7, 2, 5, 3])
        batches = benchmark_batches(held_out, self.args)
        self.assertEqual(np.shape(batches), (3, 2))
        for batch in batches:
            self.assertEqual(len(set(batch)), 2)
            self.assertTrue(set(batch) <= set(held_out))
        np.testing.assert_array_equal(batches, benchmark_batches(held_out, self.args))
        with self.assertRaisesRegex(ValueError, 'test split'):
            benchmark_batches(held_out[:1], self.args)
        self.args.cost_samples = [2, 2]
        with self.assertRaises(ValueError):
            benchmark_batches(held_out, self.args)

    def test_oracle_recomputes_means_in_both_posterior_scopes(self):
        ds = self.dataset
        ids = np.array([3, 0])
        rules = InferencePosteriors(ds, dict(order=16, max_order=512))
        rules.prepare(ids)
        sampler = CachedOracleSampler(ds, rules, 1)
        y, meta = torch.as_tensor(ds.contexts[ids]), metadata_for(ds, ids, 'cpu')
        expected = np.stack([w @ ds.spec.evaluate(ds.spec.context_timestamps, nodes)
                             for nodes, w in (rules.distribution(i) for i in ids)])
        with patch.object(rules, 'construct', wraps=rules.construct) as build:
            with patch.object(SignalSpec, 'evaluate', autospec=True, side_effect=SignalSpec.evaluate) as evaluate:
                for _ in range(2):
                    np.testing.assert_allclose(sampler.mean(y, meta)[:, :, 0], expected)
                self.assertEqual(evaluate.call_count, 2 * len(ids))
            draws = sampler(y, 4, meta)
            build.assert_not_called()
            rules.include_construction = True
            np.testing.assert_allclose(sampler.mean(y, meta)[:, :, 0], expected)
            sampler.rng = np.random.default_rng(1)
            torch.testing.assert_close(sampler(y, 4, meta), draws)
            self.assertEqual(build.call_count, 2 * len(ids))

    def test_timer_discards_warmup_and_converts_batch_to_forecast_time(self):
        model = StandardTransformer(TransformerConfig(6, d_model=4, output_dim=2))
        batches = benchmark_batches(np.arange(8), self.args)
        # Batch durations are 100 ms (warmup), 4 ms and 12 ms.
        clock_ms = np.array([0, 100, 101, 105, 108, 120])
        with patch.object(benchmark, 'time') as clock:
            clock.perf_counter_ns.side_effect = clock_ms * 1_000_000
            stats = time_forecasts(model, self.dataset, batches, self.args, cost_device('cpu'))
        self.assertEqual(stats['batch_ms'], [4., 12.])
        self.assertEqual(stats['median_ms_per_forecast'], 4.)
        self.assertEqual(stats['q25_ms_per_forecast'], 3.)
        self.assertEqual(stats['q75_ms_per_forecast'], 5.)

    def test_gpu_selection_requires_an_available_accelerator(self):
        with patch.object(torch.cuda, 'is_available', return_value=False):
            with patch.object(torch.backends.mps, 'is_available', return_value=True):
                self.assertEqual(cost_device('gpu').type, 'mps')
            with patch.object(torch.backends.mps, 'is_available', return_value=False):
                with self.assertRaisesRegex(ValueError, 'No GPU'):
                    cost_device('gpu')
        with patch.object(torch.cuda, 'is_available', return_value=True), \
                patch.object(torch.cuda, 'device_count', return_value=2):
            self.assertEqual(cost_device('cuda:1'), torch.device('cuda:1'))
            with self.assertRaises(ValueError):
                cost_device('cuda:2')

    @torch.inference_mode()
    def test_available_gpu_runs_batched_forecasts_and_matches_cpu(self):
        if not (torch.cuda.is_available() or torch.backends.mps.is_available()):
            self.skipTest('Requires a CUDA or MPS device')
        device = cost_device('gpu')
        model = StandardTransformer(TransformerConfig(6, d_model=4, output_dim=2)).eval()
        x = torch.as_tensor(self.dataset.contexts[:2], dtype=torch.float32)
        expected = model(x)
        model.to(device)
        torch.testing.assert_close(model(x.to(device)).cpu(), expected, atol=2e-4, rtol=2e-4)
        batches = benchmark_batches(np.arange(8), self.args)
        timing = time_forecasts(model, self.dataset, batches, self.args, device)
        self.assertEqual(len(timing['batch_ms']), self.args.cost_repeats)
        self.assertGreater(timing['median_ms_per_forecast'], 0.)

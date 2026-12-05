from importlib.util import find_spec
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import linprog

from experiments.noisy_sine_forecasting.methods import Variant
from experiments.noisy_sine_forecasting.posterior_tracking import plot_posterior_tracking as plotting, tracking
from experiments.noisy_sine_forecasting.posterior_tracking.plot_posterior_tracking import Trace, summarize
from experiments.noisy_sine_forecasting.run_experiment import parser


class PosteriorDistanceTests(unittest.TestCase):
    @unittest.skipUnless(find_spec('ot'), 'requires POT')
    def test_weighted_joint_trajectory_transport_matches_independent_lp(self):
        rng = np.random.default_rng(17)
        oracle, candidates = rng.normal(size=(5, 4)), rng.normal(size=(3, 4))
        p, w = np.array([0., .17, .63, .05, .15]), np.array([.02, .91, .07])
        m, k = len(p), len(w)
        cost = ((oracle[:, None] - candidates) ** 2).mean(axis=-1)
        constraints = np.vstack((np.repeat(np.eye(m), k, axis=1), np.tile(np.eye(k), (1, m))))
        reference = linprog(cost.ravel(), A_eq=constraints, b_eq=np.r_[p, w], method='highs')
        self.assertTrue(reference.success)
        full, means, centered = tracking.trajectory_distances(oracle, p, candidates, w)
        self.assertAlmostEqual(full, reference.fun)
        self.assertAlmostEqual(means, np.mean((p @ oracle - w @ candidates) ** 2))
        self.assertAlmostEqual(centered, reference.fun - means)
        shifted = tracking.trajectory_distances(oracle[::-1], p[::-1], candidates + [7, 2, -5, 3], w)
        self.assertAlmostEqual(shifted[2], centered)
        # Both timestamp marginals agree, but their joint trajectory laws differ.
        distances = tracking.trajectory_distances([[-1, -1], [1, 1]], [.5, .5], [[-1, 1], [1, -1]], [.5, .5])
        np.testing.assert_allclose(distances, [2., 0., 2.])

    @unittest.skipUnless(find_spec('ot'), 'requires POT')
    def test_distant_candidate_with_tiny_mass_keeps_its_transport_cost(self):
        tail = 1e-14
        oracle, p = [[-.45], [.33], [1.25]], [.2, .3, .5]
        candidates, w = [[-.82], [.42], [1e5]], [.7, .3 - tail, tail]
        # In one dimension the optimal plan matches sorted quantiles.
        expected = (.2 * (-.45 + .82) ** 2 + .3 * (.33 + .82) ** 2 + .2 * (1.25 + .82) ** 2
                    + (.3 - tail) * (1.25 - .42) ** 2 + tail * (1.25 - 1e5) ** 2)
        full, _, _ = tracking.trajectory_distances(oracle, p, candidates, w)
        self.assertAlmostEqual(full, expected, places=10)

    def test_point_mass_keeps_candidate_spread_and_uses_context_length(self):
        with patch.object(tracking, 'transport_solver', side_effect=AssertionError):
            distances = tracking.trajectory_distances([[1, 2]], [1], [[1, 2], [3, 2]], [.75, .25])
            np.testing.assert_allclose(distances, [.5, .125, .375])
            reversed_laws = tracking.trajectory_distances([[1, 2], [3, 2]], [.75, .25], [[1, 2]], [1])
            np.testing.assert_allclose(reversed_laws, distances)
            np.testing.assert_array_equal(tracking.trajectory_distances([[1]], [1], [[3]], [1]), [4, 4, 0])

    def test_missing_optional_solver_names_the_installation_file(self):
        with patch.dict(sys.modules, {'ot': None}), self.assertRaisesRegex(ImportError, 'requirements-posterior.txt'):
            tracking.transport_solver()

    def test_solver_status_marginals_and_optimality_are_checked(self):
        args = ([[0.], [1.]], [.5, .5], [[0.], [1.]], [.5, .5])
        log = {'u': np.zeros(2), 'v': np.zeros(2), 'warning': None}
        for plan, info in [(np.eye(2) / 2, log | {'warning': 'iteration limit'}),
                           (np.zeros((2, 2)), log), (np.fliplr(np.eye(2)) / 2, log),
                           (np.eye(2) / 2, log | {'u': np.array([1., -1.])})]:
            with self.subTest(plan=plan, info=info), patch.object(tracking, 'transport_solver') as solver:
                solver.return_value.return_value = plan, info
                with self.assertRaisesRegex(RuntimeError, 'Optimal transport'):
                    tracking.trajectory_distances(*args)

    def test_subsets_are_reproducible_disjoint_and_capped(self):
        args = parser().parse_args([])
        self.assertFalse(args.track_posterior)
        self.assertEqual((args.posterior_every, args.posterior_train_samples, args.posterior_validation_samples),
                         (1, 128, 128))
        splits = {'train': np.arange(200), 'validation': np.arange(200, 210)}
        first = tracking.tracking_subsets(splits, 44, 128, None)
        other = tracking.tracking_subsets(splits, 44, 128, 128)
        self.assertEqual(len(np.unique(first['train'])), 128)
        np.testing.assert_array_equal(first['train'], other['train'])
        np.testing.assert_array_equal(first['validation'], splits['validation'])
        np.testing.assert_array_equal(first['validation'], other['validation'])
        self.assertFalse(np.intersect1d(first['train'], first['validation']).size)

    def test_mean_and_interval_only_use_epochs_seen_by_every_seed(self):
        key = 'train', 'excess_risk'
        runs = {2: Trace(np.array([0, 1, 2, 4]), {key: np.array([1., 2., 3., 100.])}),
                7: Trace(np.array([0, 1, 3]), {key: np.array([5., 4., 70.])})}
        panel = summarize(runs, .95)
        np.testing.assert_array_equal(panel.epochs, [0, 1])
        np.testing.assert_array_equal(panel.means[key], [3., 3.])
        self.assertTrue((panel.half_widths[key] > 0).all())
        one = summarize({2: runs[2]}, .95)
        np.testing.assert_array_equal(one.means[key], runs[2].values[key])
        self.assertTrue(np.isnan(one.half_widths[key]).all())

    def test_phase_paths_keep_epoch_order_and_split_line_styles(self):
        epochs = np.array([0, 1, 5])
        raw, centered, risk = np.array([3., 1., 2.]), np.array([1., .5, .6]), np.array([4., 3., 2.])
        series = {'wasserstein_squared': raw, 'centered_wasserstein_squared': centered, 'excess_risk': risk}
        values = {(split, metric): line for split in tracking.SPLITS for metric, line in series.items()}
        panel = summarize({11: Trace(epochs, values)}, .95)
        for splits in (tracking.SPLITS, ('validation',)):
            with self.subTest(splits=splits):
                figure = plotting.make_figure(Variant('conditional', 'uaa'), 4, {.25: panel}, [.25], splits,
                                              'risk', {'excess_risk': 5.})
                try:
                    for axis, expected_x in zip(figure.axes, (raw, centered)):
                        lines = {line.get_label(): line for line in axis.lines if not line.get_label().startswith('_')}
                        self.assertEqual(set(lines), {plotting.STYLES[s][0] for s in splits})
                        for s in splits:
                            line = lines[plotting.STYLES[s][0]]
                            self.assertEqual(line.get_linestyle(), '-' if s == 'train' else '--')
                            self.assertEqual(line.get_marker(), '.')
                            np.testing.assert_array_equal(line.get_xdata(), expected_x)
                            np.testing.assert_array_equal(line.get_ydata(), risk)
                finally:
                    plotting.plt.close(figure)

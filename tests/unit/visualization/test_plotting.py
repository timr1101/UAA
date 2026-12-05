import unittest

from matplotlib.figure import Figure
import numpy as np

from visualization.plotting import draw_uncertainty, mean_interval


class PlottingTests(unittest.TestCase):
    def test_student_t_interval_and_single_seed(self):
        mean, width = mean_interval([1., 3., 5.], 0.95)
        self.assertEqual(mean, 3.)
        # Two degrees of freedom, sample standard deviation 2.
        self.assertAlmostEqual(width, 4.30265273 * 2 / np.sqrt(3), places=7)
        self.assertEqual(mean_interval([4.]), (4., None))
        for values, confidence in (([], 0.95), ([np.nan], 0.95), ([[1.]], 0.9), ([1.], 1.)):
            with self.subTest(values=values, confidence=confidence), self.assertRaises(ValueError):
                mean_interval(values, confidence)

    def test_uncertainty_styles_keep_noise_coordinates_and_missing_intervals(self):
        x = np.array([0., 0.5, 2.])
        runs = np.array([[1., 3., 1.], [3., np.nan, 5.]])
        mean = np.nanmean(runs, axis=0)
        def draw(style, widths):
            axis = Figure().subplots()
            draw_uncertainty(axis, x, runs, mean, widths, 'k', style, markers=False)
            return axis

        axis = draw('runs', [1., None, 2.])
        self.assertEqual(len(axis.lines), 2)
        for line, series in zip(axis.lines, runs):
            np.testing.assert_array_equal(line.get_xdata(), x)
            np.testing.assert_array_equal(line.get_ydata(), series)
        band = draw('band', [1., None, 2.]).collections[0]
        self.assertEqual(len(band.get_paths()), 2)
        bars = draw('errorbars', [1., None, 2.]).containers[0]
        segments = [s for s in bars.lines[2][0].get_segments() if s.size]
        np.testing.assert_allclose(segments, [[[0., 1.], [0., 3.]], [[2., 1.], [2., 5.]]])
        for style, widths in (('none', [1., None, 2.]), ('band', [None] * 3)):
            axis = draw(style, widths)
            self.assertFalse(axis.lines or axis.collections)

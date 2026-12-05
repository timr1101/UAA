import unittest

import numpy as np

from data.generators import GaussianNoise, Generator, SineSignal


class GeneratorTests(unittest.TestCase):
    def test_mixed_sinusoids_preserve_scalar_and_array_shapes(self):
        tone = SineSignal(0.5, phase=np.pi / 2, amplitude=2)
        signal = tone + SineSignal(1.0) + SineSignal(0, phase=np.pi / 2, amplitude=3)
        for times in (0.25, [0, 0.5], np.arange(6.).reshape(2, 3) / 8):
            with self.subTest(times=times):
                t = np.asarray(times)
                expected = 2 * np.cos(np.pi * t) + np.sin(2 * np.pi * t) + 3
                actual = signal(times)
                self.assertEqual(np.shape(actual), t.shape)
                np.testing.assert_allclose(actual, expected)
                if np.isscalar(times):
                    self.assertIsInstance(actual, float)

    def test_noise_scales_by_standard_deviation_and_advances(self):
        standard = GaussianNoise(seed=17)
        shifted = GaussianNoise(mean=3, variance=4, seed=17)
        first = standard.sample((4, 3))
        np.testing.assert_allclose(shifted.sample((4, 3)), 3 + 2 * first)
        second = standard.sample((4, 3))
        self.assertFalse(np.array_equal(first, second))
        np.testing.assert_allclose(shifted.sample((4, 3)), 3 + 2 * second)
        self.assertEqual(GaussianNoise(mean=-2, variance=0).sample(()).item(), -2)

    def test_clean_evaluation_does_not_consume_observation_noise(self):
        signal = SineSignal(0.75)
        generator = Generator(signal, GaussianNoise(seed=5))
        replica = Generator(signal, GaussianNoise(seed=5))
        times = np.array([[0.1], [0.3]])
        np.testing.assert_array_equal(generator.clean(times), signal(times))
        np.testing.assert_array_equal(generator(times), replica.noisy(times))
        second = generator(0.2)
        self.assertIsInstance(second, float)
        self.assertEqual(second, replica(0.2))

    def test_invalid_signal_and_noise_parameters(self):
        for kwargs in ({'frequency': np.nan}, {'frequency': 1, 'amplitude': np.inf}, {'frequency': 1, 'phase': np.nan}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SineSignal(**kwargs)
        for kwargs in ({'variance': -1}, {'variance': np.inf}, {'mean': np.nan}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                GaussianNoise(**kwargs)

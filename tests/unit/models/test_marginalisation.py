import torch
from torch import nn

from models.uncertainty_aware_attention import UncertaintyAwareAttentionLayer
from tests.support import TorchTestCase


class TwoHistories(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.weights = weights

    def forward(self, y, n_samples, meta_data):
        histories = torch.stack((y - 1, y + 2), dim=1)
        return histories if self.weights is None else (histories, self.weights)


class Encoder(nn.Module):
    def forward(self, y, meta_data):
        return (y + meta_data['batched']['offset'][:, None, None]).square()


class Forecast(nn.Module):
    def forward(self, h, meta_data):
        z = h.mean(1) + meta_data['batched']['offset'][:, None]
        return torch.cat((z.square(), z.pow(3)), dim=1)


class MarginalisationTests(TorchTestCase):
    def test_weighted_and_unweighted_positions_match_per_example_formulas(self):
        y = torch.tensor([[[1.], [2.]], [[-1.], [0.5]]], dtype=torch.float64)
        offsets = torch.tensor([0.5, 1.5], dtype=y.dtype)
        meta = {'batched': {'offset': offsets}}
        weights = torch.tensor([[1., 3.], [4., 1.]], dtype=y.dtype)
        for supplied in (None, weights):
            for position in ('input', 'uaa', 'full'):
                with self.subTest(weighted=supplied is not None, position=position):
                    network = UncertaintyAwareAttentionLayer(Encoder(), TwoHistories(supplied), 2, marginalisation=position)
                    actual = network(y, meta, h_to_forecast=Forecast())
                    expected = []
                    for i, (x, offset) in enumerate(zip(y, offsets)):
                        p = 0.5 if supplied is None else weights[i, 0] / weights[i].sum()
                        left, right = x - 1, x + 2
                        def encode(history):
                            return (history + offset).square()
                        def forecast(encoded):
                            z = encoded.mean() + offset
                            return torch.stack((z ** 2, z ** 3))
                        if position == 'input':
                            value = forecast(encode(p * left + (1 - p) * right))
                        elif position == 'uaa':
                            value = forecast(p * encode(left) + (1 - p) * encode(right))
                        else:
                            value = p * forecast(encode(left)) + (1 - p) * forecast(encode(right))
                        expected.append(value)
                    torch.testing.assert_close(actual, torch.stack(expected))

    def test_exact_input_mean_bypasses_draws_at_every_candidate_count(self):
        class ExactMean(nn.Module):
            def mean(self, y, meta_data):
                return y + 3

            def forward(self, *args):
                raise AssertionError('The input mean must not draw candidates.')

        y = torch.ones(2, 3, 1)
        meta = {'batched': {'offset': torch.tensor([2., -1.])}}
        for k in (1, 9):
            layer = UncertaintyAwareAttentionLayer(Encoder(), ExactMean(), k, marginalisation='input')
            self.assertFalse(layer.stochastic)
            torch.testing.assert_close(layer(y, meta), Encoder()(y + 3, meta))

    def test_rejects_invalid_weights_sample_count_and_missing_tail(self):
        y = torch.ones(1, 2, 1)
        meta = {'batched': {'offset': torch.ones(1)}}
        for weights in (torch.tensor([[0., 0.]]), torch.tensor([[1., -0.1]]),
                        torch.tensor([[torch.nan, 1.]]), torch.ones(2)):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                UncertaintyAwareAttentionLayer(Encoder(), TwoHistories(weights), 2)(y, meta)
        with self.assertRaisesRegex(ValueError, 'shape'):
            UncertaintyAwareAttentionLayer(Encoder(), TwoHistories(None), 3)(y, meta)
        with self.assertRaisesRegex(ValueError, 'h_to_forecast'):
            UncertaintyAwareAttentionLayer(Encoder(), TwoHistories(None), 2, marginalisation='full')(y, meta)

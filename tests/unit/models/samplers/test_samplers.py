import numpy as np
from scipy.stats import truncnorm
import torch

from models.samplers import ConditionalResidualConfig, ConditionalResidualTrajectorySampler, GaussianSampler, OracleSampler
from tests.support import TorchTestCase


class GaussianSamplerTests(TorchTestCase):
    def test_variance_scaling_replay_and_gradients_at_zero(self):
        y = torch.tensor([[[1.], [2.]], [[3.], [4.]]], requires_grad=True)
        variances = torch.tensor([0., 4.], requires_grad=True)
        meta = {'shared': {'noise_variances': variances}}
        sampler = GaussianSampler()
        state = torch.get_rng_state()
        self.assertIs(sampler.mean(y, meta), y)
        samples = sampler(y, 5, meta)
        torch.set_rng_state(state)
        noise = torch.randn(2, 5, 2, 1)
        expected = y[:, None] + noise * torch.tensor([0., 2.]).reshape(1, 1, 2, 1)
        torch.testing.assert_close(samples, expected)
        samples.sum().backward()
        torch.testing.assert_close(y.grad, torch.full_like(y, 5))
        torch.testing.assert_close(variances.grad, torch.stack([torch.tensor(0.), noise[:, :, 1].sum() / 4]))
        for value in (-1., float('nan')):
            with self.subTest(variance=value), self.assertRaises(ValueError):
                sampler(y, 2, {'shared': {'noise_variances': value}})


class OracleSamplerTests(TorchTestCase):
    def test_mean_and_joint_draws_condition_only_on_unmasked_observations(self):
        times = torch.tensor([[0., 1., 2.], [0., 0.5, 1.5]], dtype=torch.float64)
        # With signal x(t)=theta+t and only the middle point visible, theta is truncated normal.
        y = torch.tensor([[1e5, 1.4, -1e6], [3e5, 0.25, 7e6]], dtype=times.dtype).unsqueeze(-1)
        meta = {'batched': {'timestamps': times, 'noise_variances': torch.tensor([0.25, 0.25])},
                'shared': {'key_padding_mask': [True, False, True]}}
        def make_sampler():
            return OracleSampler(lambda t, p: p[0] + t, lambda p: 1., [(-1, 1)], rng=np.random.default_rng(9))
        sampler = make_sampler()
        locations = np.array([0.4, -0.25])
        means = truncnorm.mean((-1 - locations) / 0.5, (1 - locations) / 0.5, loc=locations, scale=0.5)
        expected = times + torch.from_numpy(means)[:, None]
        torch.testing.assert_close(sampler.mean(y, meta)[:, :, 0], expected)
        draws = sampler(y, 32, meta)
        self.assertEqual(draws.shape, (2, 32, 3, 1))
        torch.testing.assert_close(draws, make_sampler()(y, 32, meta))
        theta = draws[..., 0] - times[:, None]
        torch.testing.assert_close(theta, theta[:, :, :1].expand_as(theta))
        self.assertTrue(((theta >= -1) & (theta <= 1)).all())
        self.assertFalse(torch.equal(draws, sampler(y, 32, meta)))
        with self.assertRaises(ValueError):
            sampler(y.expand(-1, -1, 2), 2, meta)


class ConditionalSamplerTests(TorchTestCase):
    def test_learned_candidates_are_deterministic_normalized_and_ignore_padding(self):
        y = torch.randn(2, 5, 1)
        embeddings = torch.randn(2, 5, 4)
        mask = torch.tensor([[False, True, False, False, True], [True, False, False, True, False]])
        metadata = {'batched': {'key_padding_mask': mask}}
        for pooling in ('mean', 'flatten'):
            with self.subTest(pooling=pooling):
                config = ConditionalResidualConfig(n_candidates=3, n_basis=2, conv_channels=(5, 4), pooling=pooling)
                sampler = ConditionalResidualTrajectorySampler(5, 4, config)
                histories, weights = sampler(y, 3, metadata, embeddings=embeddings)
                self.assertEqual(histories.shape, (2, 3, 5, 1))
                self.assertEqual(weights.shape, (2, 3))
                torch.testing.assert_close(weights.sum(1), torch.ones(2))
                self.assertTrue((weights > 0).all())
                self.assertFalse(torch.equal(histories[:, 0], histories[:, 1]))
                self.assertTrue((histories.masked_select(mask[:, None, :, None]) == 0).all())
                changed = sampler(y.masked_fill(mask[..., None], torch.nan), 3, metadata,
                                  embeddings=embeddings.masked_fill(mask[..., None], -1e6))
                for actual, expected in zip(changed, (histories, weights)):
                    torch.testing.assert_close(actual, expected)
                with self.assertRaises(ValueError):
                    sampler(y, 4, metadata, embeddings=embeddings)
                with self.assertRaises(ValueError):
                    sampler(y, 3, metadata, embeddings=embeddings[..., :2])

    def test_residual_basis_mixture_and_logits(self):
        config = ConditionalResidualConfig(n_candidates=2, n_basis=2, conv_channels=(3,), mlp_hidden_dims=())
        sampler = ConditionalResidualTrajectorySampler(4, 2, config)
        with torch.no_grad():
            sampler.pattern_head.weight.zero_()
            sampler.pattern_head.bias.copy_(torch.tensor([2., -3.]))
            sampler.coefficient_head.weight.zero_()
            sampler.coefficient_head.bias.copy_(torch.tensor([1., 2., -2., 1.]))
            sampler.logit_head.weight.zero_()
            sampler.logit_head.bias.copy_(torch.tensor([0., np.log(3.)]))
        y = torch.arange(4.).reshape(1, 4, 1)
        histories, weights = sampler(y, 2, embeddings=torch.zeros(1, 4, 2))
        torch.testing.assert_close(histories, torch.stack([y - 4, y - 7], dim=1))
        torch.testing.assert_close(weights, torch.tensor([[0.25, 0.75]]))

    def test_invalid_conditional_config(self):
        for changes in ({'n_candidates': 0}, {'conv_channels': ()}, {'conv_channels': (3, 4), 'conv_kernel_sizes': (3, 3, 3)},
                        {'pooling': 'last'}, {'init_scale': 0}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                ConditionalResidualConfig(**changes)

import math

import torch

from models.samplers import ConditionalResidualConfig, GaussianSampler
from models.toy_models import ConditionalResidualTransformer, StandardTransformer, TransformerConfig, UncertaintyAwareTransformer
from models.toy_models.transformer_components import HToForecast, InputToH, SinusoidalPositionalEncoding
from tests.support import TorchTestCase


class TransformerTests(TorchTestCase):
    def test_positional_encoding_handles_odd_width_and_custom_base(self):
        config = TransformerConfig(context_length=4, d_model=5, positional_encoding_base=100.)
        encoding = SinusoidalPositionalEncoding(config)
        expected = [[(math.sin if d % 2 == 0 else math.cos)(t / 100 ** (2 * (d // 2) / 5))
                     for d in range(5)] for t in range(3)]
        torch.testing.assert_close(encoding(torch.zeros(2, 3, 5)), torch.tensor(expected).expand(2, -1, -1))
        with self.assertRaises(ValueError):
            encoding(torch.zeros(1, 5, 5))

    def test_readouts_skip_padding_and_preserve_time_order(self):
        h = torch.tensor([[[1., 2.], [20., -51.], [3., 6.], [17., 13.]]])
        mask = torch.tensor([False, True, False, True])
        for mode, expected in (('flatten', [1., 2., 0., 0., 3., 6., 0., 0.]), ('mean', [2., 4.]), ('last', [3., 6.])):
            with self.subTest(readout=mode):
                config = TransformerConfig(context_length=4, d_model=2, n_layers=1, final_norm=False,
                                           readout=mode, output_dim=len(expected))
                tail = HToForecast(config)
                with torch.no_grad():
                    for p in tail.first_ffn.network.parameters():
                        p.zero_()
                    tail.head[0].weight.copy_(torch.eye(len(expected)))
                    tail.head[0].bias.zero_()
                actual = tail(h, {'shared': {'key_padding_mask': mask}})
                torch.testing.assert_close(actual, torch.tensor([expected]))

    def test_batched_attention_masks_match_individual_examples_with_multiple_heads(self):
        encoder = InputToH(TransformerConfig(4, d_model=6, n_heads=2)).eval()
        y = torch.randn(2, 4, 1)
        causal = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)
        masks = torch.stack((causal, causal.T))
        both = encoder(y, {'batched': {'attn_mask': masks}})
        for i, mask in enumerate(masks):
            additive = torch.zeros(4, 4).masked_fill(mask, -torch.inf)
            single = encoder(y[i:i+1], {'shared': {'attn_mask': additive}})
            torch.testing.assert_close(both[i], single[0])
        changed = y.clone()
        changed[0, 2:] += 20.
        torch.testing.assert_close(encoder(changed, {'batched': {'attn_mask': masks}})[0, :2], both[0, :2])
        with self.assertRaisesRegex(ValueError, 'unmasked key'):
            encoder(y, {'shared': {'attn_mask': causal, 'key_padding_mask': [True, False, False, False]}})

    def test_zero_variance_agrees_with_standard_for_all_positions(self):
        y = torch.randn(2, 4, 1)
        mask = torch.tensor([[False, True, False, False], [False, False, False, True]])
        meta = {'batched': {'key_padding_mask': mask}, 'shared': {'noise_variances': 0.}}
        for pre_norm, norm in ((True, 'rmsnorm'), (False, 'layernorm')):
            config = TransformerConfig(4, d_model=6, n_heads=2, n_layers=2, norm_type=norm, norm_first=pre_norm,
                                       activation='relu', output_dim=3, head_hidden_dims=(5,))
            standard = StandardTransformer(config).eval()
            expected = standard(y.masked_fill(mask[..., None], torch.nan), meta)
            self.assertEqual(expected.shape, (2, 3))
            for pos in ('input', 'uaa', 'full'):
                with self.subTest(position=pos, norm=norm):
                    model = UncertaintyAwareTransformer(config, GaussianSampler(), 3, marginalisation=pos).eval()
                    model.input_to_h.input_to_h.load_state_dict(standard.input_to_h.state_dict())
                    model.h_to_forecast.load_state_dict(standard.h_to_forecast.state_dict())
                    torch.testing.assert_close(model(y, meta), expected)

    def test_full_conditional_forecast_matches_independent_paths_and_backpropagates(self):
        config = TransformerConfig(5, d_model=4, output_dim=3, n_layers=2)
        model = ConditionalResidualTransformer(config, ConditionalResidualConfig(n_candidates=3, conv_channels=(5,)),
                                              marginalisation='full').eval()
        x = torch.randn(2, 5, 1, requires_grad=True)
        wrapper = model.input_to_h
        encoder = wrapper.input_to_h
        with torch.no_grad():
            histories, weights = wrapper.sampler(x, 3, embeddings=encoder.embed(x))
            forecasts = torch.stack([model.h_to_forecast(encoder(h)) for h in histories.unbind(1)], 1)
            expected = (forecasts * weights[:, :, None]).sum(1)
        prediction = model(x)
        torch.testing.assert_close(prediction, expected)
        prediction.square().mean().backward()
        for parameter in (encoder.embedding.weight, wrapper.sampler.coefficient_head.weight,
                          wrapper.sampler.logit_head.weight, wrapper.sampler.pattern_head.weight, x):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0.)

    def test_configuration_rejects_inconsistent_architectures(self):
        for params in ({'d_model': 3, 'n_heads': 2}, {'dropout': 1.}, {'readout': 'sum'},
                       {'head_hidden_dims': (0,)}, {'positional_encoding_base': 1}, {'norm_type': 'batchnorm'}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                TransformerConfig(4, **params)

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_t
import torch
from torch import nn

from experiments.patchtst.data import origins, split_ends
from experiments.patchtst.run import TrainingProgress
from models.patchtst import PatchTSTForecaster, normalize_visible, reference_backbone
from models.samplers.trajectory_supervision import TrajectorySupervision, contiguous_mask
from models.samplers.conditional_residual_sampler import ConditionalResidualConfig
from models.toy_models import AuxiliaryTrajectoryTransformer, ConditionalResidualTransformer, TransformerConfig


class IdentityCandidates(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.count = count

    def forward(self, x, hidden=None):
        return x[:, None].expand(-1, self.count, -1), x.new_full((len(x), self.count), 1 / self.count)


class BenchmarkTests(unittest.TestCase):
    def test_training_checkpoint_resumes_optimizer_scheduler_dropout_and_sampler_draws(self):
        def components():
            model = nn.Sequential(nn.Linear(3, 4), nn.Dropout(.4), nn.Linear(4, 1))
            opt = torch.optim.Adam(model.parameters(), lr=.01)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=.01, total_steps=5)
            return model, opt, sched, torch.Generator().manual_seed(27)

        def step(model, optimizer, schedule, mask_rng):
            optimizer.zero_grad()
            model(torch.randn(4, 3, generator=mask_rng)).square().mean().backward()
            optimizer.step()
            schedule.step()

        with TemporaryDirectory() as directory:
            path = Path(directory)
            torch.manual_seed(12)
            original = components()
            step(*original)
            torch.save(original[0].state_dict(), path / "best.pt")
            best = (path / "best.pt").read_bytes()
            history = [{"epoch": 1, "seconds": 4.2, "mse": .5}]
            TrainingProgress(path, ["example"], torch.device("cpu"), *original).save(history, 1, 0)
            step(*original)
            expected = original[0].state_dict()
            (path / "best.pt").write_bytes(b"interrupted update")
            replacement = components()
            progress = TrainingProgress(path, ["example"], torch.device("cpu"), *replacement)
            self.assertEqual(progress.restore(), (history, 1, 0))
            self.assertEqual((path / "best.pt").read_bytes(), best)
            step(*replacement)
            for name, value in replacement[0].state_dict().items():
                torch.testing.assert_close(value, expected[name], atol=0, rtol=0)

    def test_splits_and_forecast_dates(self):
        ends = split_ends("ETTh1", 17420)
        self.assertEqual(ends, (8640, 11520, 14400))
        for split, expected in (("train", (336, 8544)), ("validation", (8640, 11424)),
                                ("test", (11520, 14304))):
            dates = origins(ends, 336, 96, split)
            self.assertEqual((dates[0], dates[-1]), expected)
        self.assertEqual(split_ends("ILI", 966), (676, 773, 966))

    def test_hidden_values_cannot_affect_normalization(self):
        x = torch.randn(8, 17)
        hidden, _, _ = contiguous_mask(x, 5, probability=1)
        a = normalize_visible(x, hidden)
        b = normalize_visible(x.masked_fill(hidden, 1e6), hidden)
        for u, v in zip(a, b):
            torch.testing.assert_close(u, v, rtol=0, atol=0)

    def test_masked_student_mixture_matches_independent_density(self):
        torch.manual_seed(13)
        for rank in (0, 2):
            head = TrajectorySupervision(4, 3, 2, rank)
            features = torch.randn(2, 3, 6, 4)
            histories = torch.randn(2, 3, 8)
            weights = torch.randn(2, 3).softmax(1)
            block = torch.tensor([[0, 1], [3, 4]])
            selected = torch.tensor([[False], [True]])
            past, future = torch.randn(2, 8), torch.randn(2, 3)
            loss, _ = head(histories, weights, features, block, selected, past, future)
            with torch.no_grad():
                f = torch.cat((features.mean(-2), features[:, :, -1]), -1)
                mean_features = (f * weights[:, :, None]).sum(1)
                scales = torch.nn.functional.softplus(head.scale(mean_features)) + .03
                means = torch.cat((histories.gather(-1, block[:, None].expand(-1, 3, -1)), head.future(f)), -1)
                targets = torch.cat((past.gather(1, block), future), -1)
                expected = []
                for i, active in enumerate((slice(2, None), slice(None))):
                    cov = np.diag(scales[i].numpy() ** 2)
                    if rank:
                        factors = head.factor(mean_features[i]).reshape(-1, rank).numpy()
                        cov += factors @ factors.T
                    densities = [multivariate_t.logpdf(targets[i, active], mu[active], cov[active, active], df=5)
                                 for mu in means[i]]
                    expected.append(-logsumexp(np.log(weights[i].numpy()) + densities) / len(targets[i, active]))
            self.assertAlmostEqual(loss.item(), np.mean(expected), places=5)

    def test_auxiliary_toy_forecast_starts_at_conditional_baseline(self):
        config = TransformerConfig(context_length=12, output_dim=3, d_model=8)
        sampler = ConditionalResidualConfig(n_candidates=3, n_basis=2, conv_channels=(8,))
        x, future = torch.randn(5, 12, 1), torch.randn(5, 3)
        for position in ("input", "uaa", "full"):
            torch.manual_seed(23)
            base = ConditionalResidualTransformer(config, sampler, marginalisation=position)
            torch.manual_seed(23)
            model = AuxiliaryTrajectoryTransformer(config, sampler, marginalisation=position)
            torch.testing.assert_close(base(x), model(x), rtol=0, atol=0)
            loss, diagnostics = model.auxiliary_loss(x, future)
            loss.backward()
            self.assertTrue(torch.isfinite(diagnostics).all())
            self.assertGreater(model.input_to_h.sampler.coefficient_head.bias.grad.abs().sum().item(), 0)

    @unittest.skipUnless(os.getenv("PATCHTST_ROOT"), "requires the official PatchTST reference checkout")
    def test_each_position_matches_upstream_for_identical_candidates(self):
        root = Path(os.environ["PATCHTST_ROOT"])
        def build():
            torch.manual_seed(127)
            return reference_backbone(root, 48, 7, 8, 4, 16, 4, 32, .2)
        x = torch.randn(5, 48)
        reference = build().eval()
        expected = reference(x[:, None])[:, 0]
        from layers.PatchTST_backbone import PatchTST_backbone
        torch.manual_seed(127)
        official = PatchTST_backbone(c_in=5, context_window=48, target_window=7, patch_len=8, stride=4,
                                     n_layers=3, d_model=16, n_heads=4, d_ff=32, dropout=.2, fc_dropout=.2,
                                     padding_patch="end", affine=False).eval()
        torch.testing.assert_close(expected, official(x[None])[0], atol=3e-6, rtol=3e-6)
        for count in (1, 4):
            for position in ("input", "uaa", "full"):
                model = PatchTSTForecaster(build(), 48, position, sampler=IdentityCandidates(count)).eval()
                torch.testing.assert_close(model(x), expected, atol=3e-6, rtol=3e-6)
                model.train()
                torch.manual_seed(71)
                actual = model(x)
                torch.manual_seed(71)
                training_reference = reference.train()(x[:, None])[:, 0]
                torch.testing.assert_close(actual, training_reference, atol=1e-5, rtol=1e-5)

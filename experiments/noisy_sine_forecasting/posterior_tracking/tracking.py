"""Per-context diagnostics for the learned distribution over clean histories."""

import argparse
import json
import time

import numpy as np
from scipy.spatial.distance import cdist
import torch

from ..forecasters import metadata_for
from ..methods import MARGINALISATIONS


SPLITS = ('train', 'validation')
METRICS = ('wasserstein_squared', 'mean_history_mse', 'centered_wasserstein_squared', 'excess_risk')


def transport_solver():
    try:
        from ot import emd
    except ModuleNotFoundError as error:
        if error.name != 'ot':
            raise
        raise ImportError('Posterior tracking requires POT. Install requirements-posterior.txt.') from error
    return emd


def sample_count(value):
    if value == 'all':
        return None
    try:
        count = int(value)
    except ValueError:
        count = 0
    if count < 1:
        raise argparse.ArgumentTypeError("Choose a positive sample count or 'all'.")
    return count


def add_tracking_arguments(parser):
    group = parser.add_argument_group('learned sampler posterior tracking')
    group.add_argument('--track-posterior', action='store_true', help='Track posterior distances and forecast excess risk.')
    group.add_argument('--posterior-marginalisation', nargs='+', choices=MARGINALISATIONS,
                       help='Track only these learned-sampler positions. By default track all trained positions.')
    group.add_argument('--posterior-every', type=int, default=1, metavar='EPOCHS',
                       help='Epochs between diagnostics. Also record initialization, first, final and best epochs.')
    group.add_argument('--posterior-train-samples', type=sample_count, default=128, metavar='N|all',
                       help='Fixed training contexts per noise level (default: 128).')
    group.add_argument('--posterior-validation-samples', type=sample_count, default=128, metavar='N|all',
                       help='Fixed validation contexts per noise level (default: 128).')


def tracking_subsets(splits, seed, train_count, validation_count):
    """Fix a uniform sample without replacement in each split, shared by all runs."""
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0,)))
    return {split: np.sort(rng.permutation(splits[split])[:count])
            for split, count in zip(SPLITS, (train_count, validation_count))}


def _distribution(histories, weights):
    histories = np.asarray(histories, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if (histories.ndim != 2 or histories.shape[1] == 0 or weights.shape != (len(histories),)
            or not np.isfinite(histories).all() or not np.isfinite(weights).all() or (weights < 0).any()):
        raise ValueError('Expected finite trajectories and one nonnegative weight per trajectory.')
    total = weights.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError('A distribution needs finite, positive total mass.')
    positive = weights > 0
    if not positive.all():
        histories, weights = histories[positive], weights[positive]
    return histories, weights / total


def trajectory_distances(oracle, probabilities, candidates, weights):
    """Return squared W2, squared mean separation and centered squared W2 per timestamp.

    Centering changes the transport objective by the same constant for every feasible
    plan. Solving in centered coordinates gives both distances without cancellation.
    """
    oracle, p = _distribution(oracle, probabilities)
    candidates, w = _distribution(candidates, weights)
    if oracle.shape[1] != candidates.shape[1]:
        raise ValueError('Oracle and candidate histories must have the same timestamps.')
    oracle_mean, candidate_mean = p @ oracle, w @ candidates
    mean_mse = np.mean((oracle_mean - candidate_mean) ** 2)
    cost = cdist(oracle - oracle_mean, candidates - candidate_mean, 'sqeuclidean') / oracle.shape[1]
    if len(p) == 1:
        centered = cost[0] @ w
    elif len(w) == 1:
        centered = p @ cost[:, 0]
    else:
        # Each column carries fixed mass w[j]. Removing its common cost keeps a
        # distant, low-weight candidate from degrading the solver's precision.
        offsets = cost.min(axis=0)
        cost -= offsets
        emd = transport_solver()
        plan, log = emd(p, w, cost, log=True)
        if log['warning'] is not None:
            raise RuntimeError(f"Optimal transport failed: {log['warning']}")
        centered = np.sum(plan * cost)
        u, v = log['u'], log['v']
        tolerance = 1e-8 * max(1., cost.max())
        if not (plan.min() >= 0 and np.abs(plan.sum(axis=1) - p).sum() <= 1e-8
                and np.abs(plan.sum(axis=0) - w).sum() <= 1e-8
                and (u[:, None] + v - cost).max() <= tolerance
                and abs(centered - (p @ u + w @ v)) <= 1e-8 * max(1., centered)):
            raise RuntimeError('Optimal transport failed its marginal or primal–dual optimality check.')
        centered += w @ offsets
    return centered + mean_mse, mean_mse, centered


class PosteriorTracker:
    def __init__(self, dataset, cache, subsets, batch_size, device):
        self.dataset, self.cache, self.subsets = dataset, cache, subsets
        self.batch_size, self.device = batch_size, device
        self.snapshots = {}
        self.seconds = 0.

    def _measure_split(self, model, captured, split, epoch):
        ids = self.subsets[split]
        values = np.empty((len(ids), len(METRICS)))
        for start in range(0, len(ids), self.batch_size):
            rows = ids[start:start + self.batch_size]
            y = torch.as_tensor(self.dataset.contexts[rows], dtype=torch.float32, device=self.device)
            forecast = model(y, metadata_for(self.dataset, rows, self.device)).cpu().numpy()
            histories, weights = captured.pop()
            histories = histories[..., 0].cpu().numpy()
            weights = weights.cpu().numpy()
            batch = values[start:start + len(rows)]
            batch[:, -1] = np.mean((forecast - self.cache.mean[rows]) ** 2, axis=1)
            for i, row in enumerate(rows):
                if self.dataset.metadata['sigma'] == 0:
                    oracle, p = self.dataset.contexts[row, :, 0][None, :], [1.]
                else:
                    nodes, p = self.cache.distribution(row)
                    oracle = self.dataset.spec.evaluate(self.dataset.spec.context_timestamps, nodes)
                try:
                    batch[i, :-1] = trajectory_distances(oracle, p, histories[i], weights[i])
                except (ValueError, RuntimeError) as error:
                    raise RuntimeError(f'Posterior diagnostic at epoch {epoch}, {split} example {row}: {error}') from error
        if not np.isfinite(values).all():
            raise ValueError(f'Nonfinite posterior diagnostic at epoch {epoch} on {split}.')
        return values

    @torch.inference_mode()
    def record(self, epoch, model):
        if epoch in self.snapshots:
            return
        started = time.perf_counter()
        previous_mode = model.training
        model.eval()
        # Capture exactly the histories used for this forecast, in a single model pass.
        captured = []
        try:
            with model.input_to_h.sampler.register_forward_hook(lambda module, args, output: captured.append(output)):
                self.snapshots[epoch] = {split: self._measure_split(model, captured, split, epoch)
                                         for split in self.subsets}
        finally:
            model.train(previous_mode)
            self.seconds += time.perf_counter() - started

    def save(self, path):
        epochs = sorted(self.snapshots)
        arrays = {'epochs': epochs, 'cache_identity': json.dumps(self.cache.metadata['identity'], sort_keys=True)}
        for split, ids in self.subsets.items():
            arrays[f'{split}_ids'] = ids
            values = np.stack([self.snapshots[epoch][split] for epoch in epochs])
            for column, metric in enumerate(METRICS):
                arrays[f'{split}_{metric}'] = values[:, :, column]
        np.savez_compressed(path, **arrays)

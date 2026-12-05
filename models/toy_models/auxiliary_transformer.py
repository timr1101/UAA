"""A point forecaster with auxiliary supervision for its conditional sampler."""

from dataclasses import dataclass
import math

import torch
from torch import nn

from models.samplers.trajectory_supervision import TrajectorySupervision, contiguous_mask
from models.toy_models.point_predictive_transformers import ConditionalResidualTransformer


@dataclass(frozen=True)
class AuxiliaryConfig:
    weight: float = .1
    mask_fraction: float = .1
    rank: int = 0
    pretrain_epochs: int = 0

    def __post_init__(self):
        if not math.isfinite(self.weight) or self.weight < 0 or not 0 < self.mask_fraction < 1:
            raise ValueError("Invalid auxiliary objective weight or masked fraction")
        if self.rank < 0 or self.pretrain_epochs < 0:
            raise ValueError("Rank and pretraining epochs must be nonnegative")


class AuxiliaryTrajectoryTransformer(ConditionalResidualTransformer):
    """Use the established residual sampler with a training-only mixture likelihood."""

    def __init__(self, config, sampler_config, *, marginalisation, auxiliary_config=None):
        super().__init__(config, sampler_config, marginalisation=marginalisation)
        self.auxiliary_config = auxiliary_config or AuxiliaryConfig()
        masked = max(1, round(config.context_length * self.auxiliary_config.mask_fraction))
        if masked >= config.context_length:
            raise ValueError("The auxiliary objective needs at least one visible history value")
        self.supervision = TrajectorySupervision(config.d_model, config.output_dim, masked, self.auxiliary_config.rank)
        self.mask_embedding = nn.Parameter(torch.zeros(config.d_model))

    def auxiliary_loss(self, y, future, generator=None):
        x = y.squeeze(-1)
        hidden, indices, selected = contiguous_mask(x, self.supervision.masked_length, generator=generator)
        center = x.masked_fill(hidden, 0).sum(-1, keepdim=True) / (~hidden).sum(-1, keepdim=True)
        visible = torch.where(hidden, center, x)
        layer = self.input_to_h
        readings = visible.unsqueeze(-1)
        embedding = layer.input_to_h.embed(readings) + hidden.unsqueeze(-1) * self.mask_embedding
        trajectories, weights = layer.sampler(readings, layer.n_samples, embeddings=embedding)
        histories = trajectories.squeeze(-1)
        features = layer.input_to_h(histories.flatten(0, 1).unsqueeze(-1)).unflatten(0, weights.shape)
        return self.supervision(histories, weights, features, indices, selected, x, future)

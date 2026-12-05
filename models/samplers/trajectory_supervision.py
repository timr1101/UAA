"""Masked-history and future supervision for weighted trajectory hypotheses."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def contiguous_mask(x, length, probability=.75, generator=None):
    if not 0 < length < x.size(-1) or not 0 <= probability <= 1:
        raise ValueError("The withheld block must leave visible history")
    random_device = x.device if generator is None else generator.device
    start = torch.randint(x.size(-1) - length + 1, (len(x), 1), device=random_device, generator=generator).to(x.device)
    indices = start + torch.arange(length, device=x.device)
    selected = (torch.rand((len(x), 1), device=random_device, generator=generator) < probability).to(x.device)
    hidden = torch.zeros_like(x, dtype=torch.bool).scatter(1, indices, selected.expand_as(indices))
    return hidden, indices, selected


class TrajectorySupervision(nn.Module):
    """A shared-scale multivariate Student-t mixture on the recorded past and future."""

    def __init__(self, width, horizon, masked_length, rank=0, df=5.):
        super().__init__()
        self.horizon, self.masked_length, self.rank, self.df = horizon, masked_length, rank, df
        dims = horizon + masked_length
        if not 0 <= rank < dims or df <= 0:
            raise ValueError("Invalid Student-t rank or degrees of freedom")
        self.future = nn.Linear(2 * width, horizon)
        self.scale = nn.Linear(2 * width, dims)
        self.factor = nn.Linear(2 * width, dims * rank) if rank else None
        if self.factor is not None:
            nn.init.normal_(self.factor.weight, std=.003)
            nn.init.zeros_(self.factor.bias)

    def forward(self, histories, weights, representations, block_indices, masked, past, future):
        features = torch.cat((representations.mean(-2), representations[:, :, -1]), -1)
        shared = (features * weights[:, :, None]).sum(1)
        hidden_means = histories.gather(2, block_indices[:, None].expand(-1, histories.size(1), -1))
        locations = torch.cat((hidden_means, self.future(features)), -1)
        target = torch.cat((past.gather(1, block_indices), future), -1)
        active = torch.cat((masked.expand_as(block_indices), torch.ones_like(future, dtype=torch.bool)), -1)
        scales = F.softplus(self.scale(shared).float()) + .03
        scaled_error = ((target[:, None] - locations).float() / scales[:, None]) * active[:, None]
        distance = scaled_error.square().sum(-1)
        logdet = (2 * scales.log() * active).sum(-1)
        if self.factor is not None:
            # Matrix determinant lemma and Woodbury formula on active coordinates.
            scaled_factor = self.factor(shared).float().unflatten(-1, (-1, self.rank)) / scales[:, :, None]
            scaled_factor = scaled_factor * active[:, :, None]
            gram = torch.matmul(scaled_factor.transpose(1, 2), scaled_factor)
            chol = torch.linalg.cholesky(gram + torch.eye(self.rank, device=gram.device))
            rhs = torch.matmul(scaled_error, scaled_factor).transpose(1, 2)
            projected = torch.linalg.solve_triangular(chol, rhs, upper=False)
            distance = (distance - projected.square().sum(1)).clamp_min(0)
            logdet = logdet + 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)
        d = active.sum(-1).float()
        nu = self.df
        norm = torch.lgamma((nu + d) / 2) - math.lgamma(nu / 2) - .5 * (d * math.log(nu * math.pi) + logdet)
        log_density = norm[:, None] - .5 * (nu + d[:, None]) * torch.log1p(distance / nu)
        log_joint = weights.float().clamp_min(1e-30).log() + log_density
        loss = (-torch.logsumexp(log_joint, 1) / d).mean()
        with torch.no_grad():
            mean = (weights[:, :, None] * histories).sum(1, keepdim=True)
            diagnostics = torch.stack((loss.detach(), weights.square().sum(1).reciprocal().mean(),
                ((histories - mean).square() * weights[:, :, None]).sum(1).mean().sqrt(),
                scales.mean(), log_joint.softmax(1).square().sum(1).reciprocal().mean()))
        return loss, diagnostics

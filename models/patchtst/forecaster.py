"""Channel-independent PatchTST with marginalisation over conditional histories."""

import torch
from torch import nn
from torch.nn import functional as F

from models.samplers.conditional_residual_sampler import ConditionalResidualConfig, ConditionalResidualTrajectorySampler
from models.samplers.trajectory_supervision import TrajectorySupervision, contiguous_mask
from models.uncertainty_aware_attention import UncertaintyAwareAttentionLayer

from .backbone import paired_candidates


def normalize_visible(x, hidden=None):
    """RevIN in one coordinate system shared by the candidates and forecast."""
    if hidden is None:
        center = x.mean(-1, keepdim=True).detach()
        scale = (x.var(-1, keepdim=True, unbiased=False) + 1e-5).sqrt().detach()
        return (x - center) / scale, center, scale
    visible = ~hidden
    n = visible.sum(-1, keepdim=True).clamp_min(1)
    center = (x.masked_fill(hidden, 0).sum(-1, keepdim=True) / n).detach()
    centered = (x - center).masked_fill(hidden, 0)
    scale = (centered.square().sum(-1, keepdim=True) / n + 1e-5).sqrt().detach()
    return centered / scale, center, scale


class PatchTSTForecaster(nn.Module):
    """Input and output are matrices of channel histories and future trajectories."""

    def __init__(self, backbone, context, position="standard", sampler_config=None, sampler=None):
        super().__init__()
        if position not in ("standard", "input", "uaa", "full"):
            raise ValueError(f"Unknown marginalisation position: {position}")
        self.reference = backbone
        self.context = context
        self.position = position
        self.width = backbone.backbone.W_P.out_features
        self.horizon = backbone.head.linear.out_features
        self.sampler = sampler
        if position != "standard" and sampler is None:
            config = sampler_config or ConditionalResidualConfig()
            self.sampler = ConditionalResidualTrajectorySampler(context, self.width, config)
        if position == "standard" and sampler is not None:
            raise ValueError("Standard uses the observed input directly")

    def candidates(self, x, hidden=None):
        if self.sampler is None:
            return x[:, None], x.new_ones((len(x), 1))
        if not getattr(self.sampler, "requires_embeddings", False):
            return self.sampler(x, hidden=hidden)
        # The patch projection of a constant local reading supplies the shared
        # signal embedding. Interpolate its learned patch positions onto timestamps.
        encoder = self.reference.backbone
        scalar = F.linear(x.unsqueeze(-1), encoder.W_P.weight.sum(1, keepdim=True), encoder.W_P.bias)
        positions = F.interpolate(encoder.W_pos.T.unsqueeze(0), size=x.size(1),
                                  mode="linear", align_corners=False).squeeze(0).T
        embeddings = scalar + positions
        mask_embedding = getattr(self, "mask_embedding", None)
        if hidden is not None and mask_embedding is not None:
            embeddings = embeddings + hidden.unsqueeze(-1) * mask_embedding
        histories, weights = self.sampler(x.unsqueeze(-1), self.sampler.config.n_candidates, embeddings=embeddings)
        return histories.squeeze(-1), weights

    def first_attention(self, x):
        encoder = self.reference.backbone
        patches = self.reference.padding_patch_layer(x).unfold(-1, self.reference.patch_len, self.reference.stride)
        encoded = encoder.dropout(encoder.W_P(patches) + encoder.W_pos)
        layer = encoder.encoder.layers[0]
        attended, _, scores = layer.self_attn(encoded, encoded, encoded)
        return layer.norm_attn(encoded + layer.dropout_attn(attended)), scores

    def finish(self, representation, scores):
        layers = self.reference.backbone.encoder.layers
        first = layers[0]
        z = first.norm_ffn(representation + first.dropout_ffn(first.ff(representation)))
        for layer in layers[1:]:
            z, scores = layer(z, prev=scores)
        return self.reference.head(z.transpose(1, 2).unsqueeze(1)).squeeze(1)

    @staticmethod
    def average(z, weights):
        return UncertaintyAwareAttentionLayer._average(z, weights)

    def forward(self, x):
        if self.position == "standard":
            return self.reference(x.unsqueeze(1)).squeeze(1)
        z, center, scale = normalize_visible(x)
        histories, weights = self.candidates(z)
        if self.position == "input":
            representation, scores = self.first_attention(self.average(histories, weights))
            prediction = self.finish(representation, scores)
        else:
            groups = weights.shape
            with paired_candidates(groups[1]):
                representation, scores = self.first_attention(histories.flatten(0, 1))
                if self.position == "full":
                    forecasts = self.finish(representation, scores).unflatten(0, groups)
                    prediction = self.average(forecasts, weights)
            if self.position == "uaa":
                prediction = self.finish(self.average(representation.unflatten(0, groups), weights),
                                         self.average(scores.unflatten(0, groups), weights))
        return prediction * scale + center

    def encode_candidates(self, histories):
        with paired_candidates(histories.shape[1]):
            representations, _ = self.first_attention(histories.flatten(0, 1))
        return representations.unflatten(0, histories.shape[:2])

    def enable_supervision(self, masked_length, rank=0):
        self.supervision = TrajectorySupervision(self.width, self.horizon, masked_length, rank)
        if getattr(self.sampler, "requires_embeddings", False):
            self.mask_embedding = nn.Parameter(torch.zeros(self.width))

    def auxiliary_loss(self, x, future, generator=None):
        loss = self.supervision
        hidden, indices, masked = contiguous_mask(x, loss.masked_length, generator=generator)
        visible, center, scale = normalize_visible(x, hidden)
        histories, weights = self.candidates(visible, hidden)
        # Masked training examples use batch statistics without contaminating the
        # inference buffers fitted on chronologically available, unmasked inputs.
        norms = [module for module in self.reference.backbone.encoder.layers[0].norm_attn.modules()
                 if isinstance(module, nn.BatchNorm1d) and module.training and module.track_running_stats]
        for norm in norms:
            norm.track_running_stats = False
        try:
            representations = self.encode_candidates(histories)
        finally:
            for norm in norms:
                norm.track_running_stats = True
        return loss(histories, weights, representations, indices, masked, (x - center) / scale,
                    (future - center) / scale)

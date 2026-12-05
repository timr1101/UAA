"""Standard and uncertainty-aware point-predictive Transformers."""

from torch import Tensor, nn

from models.meta_data import MetaData
from models.samplers.conditional_residual_sampler import ConditionalResidualConfig, ConditionalResidualTrajectorySampler
from models.toy_models.config import TransformerConfig
from models.toy_models.transformer_components import HToForecast, InputToH
from models.uncertainty_aware_attention import UncertaintyAwareAttentionLayer

__all__ = ["TransformerConfig", "StandardTransformer", "UncertaintyAwareTransformer", "ConditionalResidualTransformer"]


class StandardTransformer(nn.Module):
    """Map [B,T,1] to [B,output_dim] using two independently usable modules."""

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        self.input_to_h = InputToH(config)
        self.h_to_forecast = HToForecast(config)

    def forward(self, y: Tensor, meta_data: MetaData | None = None) -> Tensor:
        return self.h_to_forecast(self.input_to_h(y, meta_data), meta_data)


class UncertaintyAwareTransformer(StandardTransformer):
    """Marginalise candidate inputs, attention outputs, or complete forecasts.

    Sampling settings belong to this architecture, not TransformerConfig.
    The sampler is a registered submodule, so its parameters, train/eval
    state, and device transfers participate in normal PyTorch workflows.
    """

    def __init__(self, config: TransformerConfig, sampler: nn.Module, n_samples: int = 8,
                 *, marginalisation: str = "uaa"):
        super().__init__(config)
        self.input_to_h = UncertaintyAwareAttentionLayer(self.input_to_h, sampler, n_samples,
                                                         marginalisation=marginalisation)

    def forward(self, y: Tensor, meta_data: MetaData | None = None) -> Tensor:
        return self.input_to_h(y, meta_data, h_to_forecast=self.h_to_forecast)


class ConditionalResidualTransformer(UncertaintyAwareTransformer):
    """Marginalise deterministic histories with learned weights."""

    def __init__(self, config: TransformerConfig, sampler_config: ConditionalResidualConfig | None = None,
                 *, marginalisation: str = "uaa"):
        # Initialise the common forecaster first, exactly as for the other samplers.
        StandardTransformer.__init__(self, config)
        self.sampler_config = sampler_config or ConditionalResidualConfig()
        sampler = ConditionalResidualTrajectorySampler(config.context_length, config.d_model, self.sampler_config)
        self.input_to_h = UncertaintyAwareAttentionLayer(
            self.input_to_h, sampler, self.sampler_config.n_candidates,
            marginalisation=marginalisation,
        )

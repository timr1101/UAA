# Models and samplers

## Toy models

`StandardTransformer` and `UncertaintyAwareTransformer` are small point-predictive
Transformer architectures with configurable hyperparameters, providing a baseline
and an uncertainty-aware variant.

`marginalisation` selects where `UncertaintyAwareAttentionLayer` averages over candidates.
The default `uaa` implements uncertainty-aware attention by averaging the first attention
sublayer's output across candidate histories. The `input` and `full` comparison baselines
average candidate histories before the forecaster and candidate forecasts at its output,
respectively.

Both models expose two modules:

- `input_to_h`: affine embedding, sinusoidal positional encoding, and the first attention
  sublayer. Its output, H, includes the attention message and residual connection.
- `h_to_forecast`: first FFN, remaining Transformer blocks, readout and head.

`UncertaintyAwareTransformer` uses the same forecaster weights for every candidate.

`ConditionalResidualTransformer` learns weighted candidate histories.
`AuxiliaryTrajectoryTransformer` extends it with a training-only loss on withheld observations
and their continuation. Both return point forecasts and are available from `models.toy_models`.

### Example

```python
import torch

from models.samplers import GaussianSampler
from models.toy_models import (
    StandardTransformer, TransformerConfig, UncertaintyAwareTransformer,
)

torch.manual_seed(42)
config = TransformerConfig(context_length=32)
baseline = StandardTransformer(config)
model = UncertaintyAwareTransformer(config, sampler=GaussianSampler(), n_samples=8, marginalisation="uaa")

y = torch.randn(16, 32, 1)  # [batch, time, channel]
meta_data = {"shared": {"noise_variances": 0.04}}
baseline_prediction = baseline(y, meta_data)  # [16, 1]
prediction = model(y, meta_data)              # [16, 1]
target = torch.randn(16, 1)  # Keep the output axis, even for scalar forecasts.
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
torch.nn.functional.mse_loss(prediction, target).backward()
optimizer.step()
```

### Configuration

| Option | Description | Default |
| --- | --- | --- |
| `context_length` | Fixed window length; pad shorter windows explicitly | Required |
| `d_model` | Embedding dimension; must be divisible by `n_heads` | `64` |
| `n_heads` | Number of attention heads | `1` |
| `n_layers` | Number of Transformer blocks | `2` |
| `norm_type` | Normalization type; `"layernorm"` also supported | `"rmsnorm"` |
| `norm_first` | `True` selects pre-norm; `False` selects post-norm | `True` |
| `norm_eps` | Normalization epsilon | `1e-5` |
| `ffn_dim` | Feed-forward hidden dimension; `None` resolves to `4*d_model` | `None` |
| `activation` | Activation function: `"relu"` or `"gelu"` | `"gelu"` |
| `positional_encoding_base` | Original sin/cos wavelength base; greater than one | `10000.0` |
| `readout` | `"mean"` and `"last"` also supported; readouts respect padding | `"flatten"` |
| `head_hidden_dims` | E.g. `(64, 32)` gives two hidden layers followed by the output layer | `()` |
| `output_dim` | Output shape is `[batch size, output_dim]` | `1` |
| `dropout` | Applied in attention, residual branches, FFNs and hidden head layers | `0.0` |
| `final_norm` | Final normalization before readout for pre-norm models | `True` |

Only univariate signals are supported by the toy models.
The output head has no final activation. Sinusoidal encoding uses indices.
It does not automatically substitute physical timestamps.
The default encoder sees the complete past context and uses no causal mask.
Set dropout to zero to isolate sampler stochasticity. The remainder of the
network is deterministic in evaluation mode. Stochastic samplers also draw candidates in `.eval()`.

## General uncertainty-aware Transformers

The following interface defines how to use `UncertaintyAwareAttentionLayer` in
Transformer architectures beyond the toy models.
First, model inputs are separated into observations `y`, which are sampled,
and additional `meta_data`, whose values remain fixed.

| Interface | Description |
| --- | --- |
| `input_to_h(y, meta_data=None)` | Computes the attention representation for one input realization |
| `h_to_forecast(h, meta_data=None)` | Runs the remaining network to produce a forecast |
| `sampler(y, n_samples, meta_data=None)` | Draws input realizations to marginalize over |

The sampler inserts an axis of size `n_samples` immediately after the batch axis, preserving all existing dimensions. Samples match the dtype and device of `y`. Averaging is uniform by default. For weighted averaging, return `(samples, weights)` with nonnegative weights of shape `[batch_size, n_samples]`.

Pass the remainder of the network as `layer(y, meta_data, h_to_forecast=h_to_forecast)`.
At `full`, each candidate passes through both modules before averaging.

### Metadata

In order to provide `meta_data`, use ordinary dictionaries with explicit batching:

```python
meta_data = {
    "batched": {
        "noise_variances": torch.full((16, 32, 1), 0.04),
        "key_padding_mask": torch.zeros(16, 32, dtype=torch.bool),
    },
    "shared": {"timestamps": torch.linspace(0.0, 1.0, 32)},
}
```

Either group can be omitted. `None` means no metadata. Batched values must be
tensors with leading dimension corresponding to the batch dimension.
Shared values have no batch dimension and
can include tensors, NumPy arrays, scalars, or other fixed objects understood
by the supplied components. Singleton observation axes are broadcasted.
Keys cannot occur in both groups simultaneously.

Pre-built metadata understood by the toy Transformers and specific samplers include
attention masks (`attn_mask`) and key padding masks (`key_padding_mask`).

### Samplers

| Sampler | Description | Expected metadata |
| --- | --- | --- |
| `GaussianSampler` | Draws independent $\mathcal{N}$(`y`, `noise_variances`) perturbations | `noise_variances` |
| `OracleSampler` | Constructs a `GaussianNoisePosterior` per context, samples signal parameters, and evaluates the signal at the context timestamps | `timestamps`, `noise_variances` |
| `ConditionalResidualTrajectorySampler` | Learns deterministic residual histories and their weights from the forecaster's shared embeddings | Optional padding mask |

`GaussianSampler` uses PyTorch's random number generator and supports gradients through `y`.

`OracleSampler` does not differentiate through the posterior.
This adapter rebuilds posteriors on each forward call and is intended for small controlled experiments.
The oracle owns an advancing NumPy generator, which can be supplied to make the sequence reproducible.

```python
import numpy as np

from data.generators import SineSignal
from models.samplers import OracleSampler
from models.toy_models import TransformerConfig, UncertaintyAwareTransformer


def parameterized_signal(t, theta):
    frequency, amplitude = theta
    return SineSignal(frequency=frequency, amplitude=amplitude)(t)


oracle = OracleSampler(
    signal=parameterized_signal,
    prior=lambda theta: 1.0,
    bounds=[(0.1, 0.5), (0.5, 1.5)],
    rng=np.random.default_rng(42),
    max_order=256,  # Other GaussianNoisePosterior settings are forwarded too.
)

oracle_model = UncertaintyAwareTransformer(
    TransformerConfig(context_length=6),
    oracle,
    n_samples=8
)
```

`ConditionalResidualTrajectorySampler` feeds the forecaster's position-encoded embeddings into
a length-preserving convolutional backbone. A linear convolution predicts signed basis
patterns $b_j$. Mean pooling or time-ordered flattening of the backbone features feeds a
shared MLP with two heads that output basis coefficients $a_{kj}$ and softmax weights $w_k$
for each candidate $k$.

The coefficients form the candidate histories

$$
y'_k = y + \sum_j a_{kj} b_j.
$$

The weights combine candidate histories at `input`, first-attention outputs at `uaa`, or forecasts at
`full`. The sampler and forecaster train end to end by minimizing forecast MSE. Evaluation
uses the configured number of deterministic candidates and a single pass.

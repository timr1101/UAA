# Uncertainty Is All You Need

We propose a novel attention operator that marginalises over plausible input realisations to
estimate the expected self-attention representation given uncertain or ambiguous observations.

In the noisy-sine experiment, we evaluate several sampling schemes, including an oracle
sampler based on the true signal posterior and a learned conditional sampler. We compare
forecasting performance and inference cost for the proposed approach, a standard Transformer,
and variants that marginalise at the model input or output. The Bayes-optimal forecast attains
the irreducible mean squared error set by the posterior predictive variance of the targets.

Install dependencies with `python -m pip install -r requirements.txt` from the repository root.
To track the squared 2-Wasserstein distance between the conditional sampler's distribution and
the true signal posterior during training, install the optional dependency with
`python -m pip install -r requirements-posterior.txt`.

## Documentation

- [Signals and Bayes-optimal forecasts](docs/signals-and-bayes-optimal-forecasts.md)
  - [Synthetic signals](docs/signals-and-bayes-optimal-forecasts.md#synthetic-signals)
  - [Signal posteriors](docs/signals-and-bayes-optimal-forecasts.md#signal-posteriors)
  - [Optimal forecasts](docs/signals-and-bayes-optimal-forecasts.md#optimal-forecasts)
- [Models and samplers](docs/models-and-samplers.md)
  - [Toy models](docs/models-and-samplers.md#toy-models)
  - [General uncertainty-aware Transformers](docs/models-and-samplers.md#general-uncertainty-aware-transformers)
- [Noisy-sine forecasting experiment](docs/noisy-sine-forecasting.md)
  - [Dataset generation](docs/noisy-sine-forecasting.md#dataset-generation)
  - [Training and evaluation](docs/noisy-sine-forecasting.md#training-and-evaluation)
  - [Metrics and visualization](docs/noisy-sine-forecasting.md#metrics-and-visualization)
- [Multivariate forecasting with PatchTST](docs/patchtst.md)
  - [Dataset preparation](docs/patchtst.md#dataset-preparation)
  - [Training and evaluation](docs/patchtst.md#training-and-evaluation)
  - [Inference timing](docs/patchtst.md#inference-timing)

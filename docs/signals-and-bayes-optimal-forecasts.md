# Signals and Bayes-optimal forecasts

## Synthetic signals

The `generators` module combines **signals** with **noise**. Adding signals creates a `MixedSignal`.

- **Signal classes** define the underlying clean signal.
  - `SineSignal`: Sinusoidal signal with configurable frequency, phase, and amplitude.
- **Noise classes** define the statistical distribution of measurement noise.
  - `GaussianNoise`: Gaussian noise with configurable mean, variance, and random seed.
- **Generator** combines a signal and a noise model to produce clean or noisy observations.

Custom signal and noise classes can be implemented by providing `__call__(t)` and `sample(size)`, respectively.


### Example

```python
import numpy as np

from data.generators import Generator, GaussianNoise, SineSignal

t = np.linspace(0, 2, 201)

signal = SineSignal(frequency=2.0, amplitude=1.5) + SineSignal(frequency=5.0)
noise = GaussianNoise(mean=0.0, variance=0.04, seed=42)

generator = Generator(signal, noise)

y_clean = generator.clean(t)
y_noisy = generator.noisy(t)
```

## Signal posteriors

`GaussianNoisePosterior` computes the posterior of the parameters of an underlying signal given its noisy context observations. It assumes independent, zero-mean Gaussian observation noise, with a known variance for each observation.

For context data $D = \{(t_j, y_j, \sigma_j^2)\}$ and parameters $\theta$, the normalized posterior is

$$
p(\theta \mid D) = \frac{p(\theta)\prod_j \mathcal{N}(y_j; f(t_j,\theta),\sigma_j^2)}{\int p(\vartheta)\prod_j \mathcal{N}(y_j; f(t_j,\vartheta),\sigma_j^2) \thinspace d\vartheta}.
$$

The constructor accepts a scalar-valued `signal(t, theta)`, a parameter density `prior(theta)`, matching one-dimensional arrays `timestamps`, `observations`, and `noise_variances`, and finite `(lower, upper)` `bounds` for each parameter. `theta` is a one-dimensional NumPy array.

The prior may be unnormalized. Use `log_prior=True` when the prior callable returns log densities. When parameters are sampled during dataset generation, use their sampling density as the prior. Bounds define the integration domain and should cover the intended prior support. Finite bounds on an unbounded prior truncate that prior.

- `pdf(theta)` evaluates the normalized posterior density at one parameter vector and returns zero outside the bounds.
- `expectation(function)` integrates a scalar function of the parameters against the posterior.
- `sample(n_samples, rng=None)` draws parameter vectors from the quadrature nodes according to their posterior masses, using a newly seeded RNG by default.

Normalization uses log-space calculations. Integration uses tensor Gauss-Legendre quadrature, with refinement controlled by `order`, `max_order`, `rtol`, and `atol`, and a node budget `max_nodes`. The quadrature is intended for smooth, low-dimensional posteriors.

### Example

```python
import numpy as np

from data.generators import Generator, GaussianNoise, SineSignal
from data.signal_posteriors import GaussianNoisePosterior


noise_variance = 0.04
timestamps = np.linspace(0.0, 1.0, 6)

generator = Generator(
    signal=SineSignal(frequency=0.3, amplitude=1.0),
    noise=GaussianNoise(variance=noise_variance, seed=42),
)
observations = generator.noisy(timestamps)


def parameterized_signal(t, theta):
    frequency, amplitude = theta
    return SineSignal(frequency=frequency, amplitude=amplitude)(t)


def prior(theta):
    return 1.0 # Uniform density on the rectangle specified by bounds


posterior = GaussianNoisePosterior(
    signal=parameterized_signal,
    prior=prior,
    timestamps=timestamps,
    observations=observations,
    noise_variances=np.full_like(timestamps, noise_variance),
    bounds=[(0.1, 0.5), (0.5, 1.5)],
)

parameter_density = posterior.pdf([0.3, 1.0])
mean_amplitude = posterior.expectation(lambda theta: theta[1])
parameter_samples = posterior.sample(1000)
```

## Optimal forecasts

`GaussianNoiseForecast` uses a `GaussianNoisePosterior`, a forecast `timestamp`, and a future `noise_variance` to compute the Bayes-optimal prediction under squared error loss. Future noise must be zero-mean and independent of both the parameters and context.

For a forecast time $t_*$, the class computes

$$
\mu_{\ast} = \int f(t_{\ast},\theta) \thinspace p(\theta\mid D) \thinspace d\theta,
$$

$$
v_{\ast} = \int \bigl(f(t_{\ast},\theta)-\mu_{\ast}\bigr)^2 \thinspace p(\theta\mid D) \thinspace d\theta,
$$

$$
\mathrm{MSE}_{\ast}^{\mathrm{optimal}} = v_{\ast} + \sigma_{\ast}^2.
$$

The results are available as attributes immediately after construction.

- `optimal_prediction` is the posterior mean $\mu_{\ast}$ of the clean signal at $t_{\ast}$. It's also the optimal prediction of the noisy observation at $t_{\ast}$.
- `clean_signal_variance` is the posterior variance $v_{\ast}$ of the clean signal at $t_{\ast}$.
- `optimal_mse` consists of the future observation noise variance and the clean-signal variance.

### Example

Continue in the same session with the posterior constructed above.

```python
from data.optimal_forecasts import GaussianNoiseForecast

forecast = GaussianNoiseForecast(
    posterior=posterior,
    timestamp=1.2,
    noise_variance=0.04,
)

prediction = forecast.optimal_prediction
signal_variance = forecast.clean_signal_variance
optimal_mse = forecast.optimal_mse
```

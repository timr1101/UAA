# Noisy-sine forecasting experiment

The experiment forecasts a superposition of sinusoids $X(t) = \sum_k A_k \sin(2\pi f_k t + \phi_k)$
with random frequencies $f_k$, fixed phases $\phi_k$ and amplitudes $A_k$, observed under
homoscedastic Gaussian noise with variance $\sigma^2$. We compare forecasts from a standard
Transformer and variants using Gaussian, oracle, and learned conditional samplers with the Bayes-optimal forecast.

Run from the repository root:

```bash
python -m experiments.noisy_sine_forecasting.generate_dataset
python -m experiments.noisy_sine_forecasting.run_experiment
python -m experiments.noisy_sine_forecasting.plot_results
```

## Dataset generation

Windows use independent frequency draws from truncated Gaussian priors.
Frequencies and standardized noise draws are paired across noise levels.
The default grid is uniform in noise variance $\sigma^2$.

| Option | Description | Default |
| --- | --- | --- |
| `--n-examples` | Windows per noise level | `1024` |
| `--components` | Number of sinusoids | `1` |
| `--amplitudes` | Sinusoid amplitudes | `1.0` |
| `--phases` | Sinusoid phases in radians | `0.0` |
| `--frequency-means` | Gaussian frequency means | `1.5` |
| `--frequency-stds` | Gaussian frequency standard deviations | `0.4` |
| `--frequency-bounds` | Frequency prior bounds | `0.0 3.0` |
| `--delta-t` | Time between observations | `0.1` |
| `--context-length` | Observations before the forecast window | `30` |
| `--forecast-horizon` | Consecutive future points to predict | `7` |
| `--noisy-targets` | Add observation noise to forecast targets | `False` |
| `--variance-max` | Maximum observation-noise variance | `1.0` |
| `--variance-levels` | Equally spaced variances, including zero | `6` |
| `--variances` | Explicit noise-variance grid | Unset |
| `--frequency-seed` | Frequency random seed | `42` |
| `--noise-seed` | Noise random seed | `43` |

## Training and evaluation

Models share splits, initial weights, and batch order.
Training restores the best validation checkpoint. Each sampled method runs at each selected
position. The default `uaa` implements uncertainty-aware attention by averaging first-attention
outputs. The `input` and `full` comparison baselines average candidate histories before the
forecaster and candidate forecasts at its output, respectively. Standard runs once per seed
and noise level.

At $\sigma=0$, the standard, Gaussian and oracle variants share one
training run per seed. The conditional Transformer is trained independently
at every noise level.
The identified noiseless Bayes continuation has zero risk.

| Option | Description | Default |
| --- | --- | --- |
| `--seeds` | Repeated training seeds | `0 1 2` |
| `--methods` | Forecasting methods to train from `standard`, `gaussian`, `oracle`, `conditional`, and `auxiliary` | `standard gaussian oracle conditional` |
| `--marginalisation` | One or more positions from `input`, `uaa`, `full` | `uaa` |
| `--variants` | Exact method and position keys, such as `standard gaussian_uaa oracle_full` | Use `--methods` and `--marginalisation` |
| `--level-indices` | Zero-based manifest indices, with output directories keyed by the original index | All levels |
| `--evaluation-split` | Split for saved predictions, scores and inference timing: `test` or `validation` | `test` for new runs, saved split with `--cost-only` |
| `--split-seed` | Randomized dataset split | `44` |
| `--validation-fraction` | Held-out validation fraction | `0.15` |
| `--test-fraction` | Held-out test fraction | `0.2` |
| `--epochs` | Maximum epochs | `100` |
| `--patience` | Early-stopping patience | `15` |
| `--batch-size` | Training and evaluation batch size | `64` |
| `--learning-rate` | Adam learning rate | `0.001` |
| `--train-samples` | Monte Carlo samples per training prediction | `8` |
| `--eval-samples` | Monte Carlo samples per evaluation prediction | `64` |
| `--eval-repeats` | Repeats on the evaluation split | `3` |
| `--d-model` | Transformer width | `64` |
| `--n-heads` | Number of attention heads | `1` |
| `--n-layers` | Transformer depth | `2` |
| `--device` | Compute device | `cpu` |
| `--threads` | CPU threads | `1` |
| `--cache-only` | Prepare posteriors without training | Off |
| `--calibrate` | Number of contexts used for timing | `0` (off) |
| `--force` | Replace existing output (timings only with `--cost-only`) | Off |


If the experiment uses a conditional residual trajectory sampler, set the additional options below.

| Option | Description | Default |
| --- | --- | --- |
| `--conditional-candidates` | Number of histories $K$ | `4` |
| `--conditional-basis` | Number of perturbation patterns $r$ | `3` |
| `--conditional-conv-channels` | Filter counts; one per backbone layer | `64 64` |
| `--conditional-conv-kernels` | Shared kernel width or one per backbone layer | `3` |
| `--conditional-pattern-kernel` | Final pattern convolution kernel width | `1` |
| `--conditional-activation` | Hidden activation: `gelu`, `relu`, `silu`, or `tanh` | `gelu` |
| `--conditional-pooling` | `mean` pooling or time-ordered `flatten` | `mean` |
| `--conditional-mlp-hidden-dims` | Shared MLP widths; one per hidden layer | `64` |

## Metrics and visualization

The `plot_results` script plots forecast MSE and conditional risk across noise levels.

| Option | Description | Default |
| --- | --- | --- |
| `--results` | One or more compatible results files | `results/noisy_sine_forecasting/default/results.json` |
| `--output` | Directory for plots and summaries | `visualization/plots/noisy_sine_forecasting/default` |
| `--methods` | Methods to show from `standard`, `gaussian`, `oracle`, `conditional`, `auxiliary`, and `bayes` | All available methods |
| `--marginalisation` | Positions to show from `input`, `uaa`, and `full` | All available positions |
| `--uncertainty` | Uncertainty display set to `band`, `runs`, `errorbars`, or `none` | `band` |
| `--confidence` | Confidence level for intervals | `0.95` |
| `--differences` | Also plot paired differences for supported comparisons | Off |

Forecasting performance is measured by the empirical MSE and the mean conditional risk,
which coincide in expectation. Both average over $N$ examples and $H$ forecast steps.
For each clean target, $\mu_{ih}$ and $v_{ih}$ are its posterior mean and variance.
The target noise variance $\tau^2$ is zero by default and equals $\sigma^2$ with `--noisy-targets`.

$$
\begin{aligned}
\widehat{\mathrm{MSE}} &= \frac{1}{NH}\sum_{i=1}^{N}\sum_{h=1}^{H}(y_{ih}-\hat y_{ih})^2, \\
\overline{R} &= \frac{1}{NH}\sum_{i=1}^{N}\sum_{h=1}^{H}\left[v_{ih}+\tau^2+(\hat y_{ih}-\mu_{ih})^2\right].
\end{aligned}
$$

The optimal Bayes forecast $\hat y_{ih}=\mu_{ih}$ minimizes the conditional risk.
Normalization uses the sinusoidal power

$$
P = \frac{1}{2}\sum_k A_k^2.
$$

Uncertainty is measured across training seeds on the fixed dataset and split: the sample
variance of each metric across seeds is estimated and used to compute Student-t confidence
intervals for its mean.

### Inference cost and excess risk

Use `run_experiment` to time saved checkpoints. The cost–risk plot compares a sampler
trained at `--marginalisation input uaa full` with Standard on the same seeds and noise levels.

```bash
python -m experiments.noisy_sine_forecasting.run_experiment --cost-only
python -m experiments.noisy_sine_forecasting.inference_cost.plot_cost_risk
```

The timing options apply to `run_experiment`.

| Option | Description | Default |
| --- | --- | --- |
| `--measure-cost` | Record fresh-context inference time in `inference_cost.json` after evaluation | Off |
| `--cost-only` | Benchmark saved run directories serially. With no paths, use `--output`. | Off |
| `--cost-device` | Inference benchmark device | `gpu` (CUDA or MPS) |
| `--cost-batch-size` | Evaluation contexts per timed batch | `64` |
| `--cost-warmup` | Untimed warmup batches per checkpoint and timing scope | `3` |
| `--cost-repeats` | Timed batches per checkpoint and timing scope | `10` |
| `--cost-seed` | Benchmark batches and sampling seed | `47` |
| `--cost-samples` | Monte Carlo candidate counts to benchmark | Run's evaluation count |
| `--cost-include-posterior` | Also measure oracle inference with posterior construction | Off |

Small markers show each positive noise level, dividing mean excess risk by Standard's mean over the same seeds.
Large markers give the arithmetic mean across levels.

| Option | Description | Default |
| --- | --- | --- |
| `--results` | One or more run directories or `results.json` files, including Standard results | `results/noisy_sine_forecasting/default` |
| `--output` | Directory for plots and summaries | `visualization/plots/noisy_sine_forecasting/default` |
| `--methods` | Panels for one or more of `oracle`, `conditional`, and `auxiliary` | Measured methods |
| `--candidates` | Evaluation candidate counts to show | All available |
| `--min-standard-excess` | Exclude levels at or below this Standard excess risk divided by signal power | `1e-6` |
| `--cost-include-posterior` | Use oracle timings that include posterior construction | Off |
| `--cost-scale` | Time axis scale set to `auto`, `linear`, or `log` | `auto` |

### Posterior approximation during training

Pass `--track-posterior` when training a learned sampler, then plot its saved diagnostics.

```bash
python -m experiments.noisy_sine_forecasting.posterior_tracking.plot_posterior_tracking
```

The tracking options apply to `run_experiment`.

| Option | Description | Default |
| --- | --- | --- |
| `--track-posterior` | Track posterior distances and forecast excess risk for learned samplers | Off |
| `--posterior-marginalisation` | Positions to track from `input`, `uaa`, and `full` | All trained positions of learned samplers |
| `--posterior-every` | Epochs between evaluations, also including initialization, first, final and best epochs | `1` |
| `--posterior-train-samples` | Fixed training contexts per noise level, or `all` | `128` |
| `--posterior-validation-samples` | Fixed validation contexts per noise level, or `all` | `128` |

Each tracked model writes per-context squared Wasserstein distance, squared mean-history
difference, centered squared Wasserstein distance, and forecast excess risk to `*.posterior.npz`.
The figures show learning curves and chronological distance–risk paths for each noise level,
scaled by signal power. Epoch curves give seed means and pointwise confidence intervals at shared
epochs. Distance–risk panels use a local distance axis for each noise level. Faint lines show
individual runs in these panels and beyond the shared epoch range in the learning curves.

| Option | Description | Default |
| --- | --- | --- |
| `--results` | Compatible tracked run directories or `results.json` files | `results/noisy_sine_forecasting/default` |
| `--output` | Directory for PDF, PNG and CSV outputs | `visualization/plots/noisy_sine_forecasting/default` |
| `--marginalisation` | Plot one or more tracked positions from `input`, `uaa`, and `full` separately | All tracked positions |
| `--variances` | Noise variances to show | All tracked levels |
| `--splits` | Curves to show from `train` and `validation` | `train validation` |
| `--confidence` | Confidence level across training seeds | `0.95` |

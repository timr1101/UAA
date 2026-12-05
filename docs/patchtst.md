# Multivariate forecasting with PatchTST

PatchTST forecasts each channel from its own history. Standard uses the observed history.
Input averages candidate histories before patching. UAA averages the first attention
residual and its residual-attention scores, then runs the remaining network once. Full
averages the candidates’ final forecasts. All candidates share the observed history’s
RevIN normalization and the same dropout draws during training. A given seed sets the
same initial backbone weights for all four positions. [Original paper](https://openreview.net/forum?id=Jbdc0vTOcol) · [Authors’ implementation](https://github.com/yuqinie98/PatchTST)

## Dataset preparation

Use Python 3.11 or later and install the project requirements. From the repository root,
check out the supervised reference implementation and prepare a dataset.

```bash
git clone https://github.com/yuqinie98/PatchTST.git tmp/PatchTST
git -C tmp/PatchTST checkout 204c21efe0b39603ad6e2ca640ef5896646ab1a9
python -m experiments.patchtst.data ETTh1
```

| Option | Description | Default |
| --- | --- | --- |
| `datasets` | One or more of `ETTh1`, `ETTh2`, `ETTm1`, `ETTm2`, `Weather`, `Electricity`, `Traffic`, `ILI` | Required |
| `--root` | Directory for prepared arrays and dataset manifests | `data/datasets/patchtst` |

Preparation uses the original chronological splits and fits channel means and standard
deviations on the training period. Each manifest records the source revision, CSV checksum,
split boundaries, and scaling statistics. [Benchmark data](https://huggingface.co/datasets/thuml/Time-Series-Library/tree/2b66e59ee19dac8f6f19fb5d4997f289fdfea357)

## Training and evaluation

Train a Conditional UAA forecaster and score its best validation checkpoint.

```bash
python -m experiments.patchtst.run fit --reference tmp/PatchTST --output results/patchtst/example --position uaa
python -m experiments.patchtst.run score --reference tmp/PatchTST --output results/patchtst/example
```

Scoring reads the saved model configuration and evaluates every eligible origin and
channel in the selected split. It writes MSE and MAE in train-standardized units to
`<split>.json` and per-origin errors to `<split>_by_origin.npy`.

| Option | Description | Default |
| --- | --- | --- |
| `action` | `fit` trains and selects a checkpoint. `score` evaluates that checkpoint. | Required |
| `--reference` | Root of the pinned PatchTST checkout containing `PatchTST_supervised/` | Required |
| `--output` | Run directory for the configuration, checkpoints, and scores | Required |
| `--data` | Prepared dataset directory | `data/datasets/patchtst` |
| `--device` | PyTorch device for training or scoring, e.g. `cuda` or `cpu` | `cuda` |
| `--eval-batch` | Channel histories per validation or scoring batch | `128` |
| `--split` | Split evaluated by `score`, either `validation` or `test` | `validation` |

### Training options

| Option | Description | Default |
| --- | --- | --- |
| `--dataset` | Prepared benchmark to fit | `ETTh1` |
| `--horizon` | Forecast steps per channel | `96` |
| `--position` | Forecasting position from `standard`, `input`, `uaa`, or `full` | `standard` |
| `--sampler` | `conditional` uses the residual sampler. `auxiliary` adds masked-history and future supervision. | `conditional` |
| `--seed` | Training seed | `2021` |
| `--epochs` | Maximum training epochs | `100` |
| `--patience` | Epochs without a lower validation MSE before stopping | `20` |
| `--batch` | Channel histories per update. Zero uses the dataset’s reference window batch times its channel count. | `0` |
| `--train-pairs` | Maximum window–channel pairs sampled without replacement per epoch. Zero uses all training windows and drops the final incomplete batch. | `0` |
| `--validation-pairs` | Fixed sample of channel histories for checkpoint selection. Zero uses the full validation period. | `0` |
| `--learning-rate` | Adam learning rate, or peak rate with a one-cycle schedule | Dataset setting (`0.0025` for ILI, `0.0001` otherwise) |
| `--schedule` | Learning-rate schedule from `reference`, `constant`, or `onecycle` | `reference` |
| `--resumable` | Set on the first fit to save the model, optimizer, schedule, and random draws each epoch. Repeat the command to resume from `progress.pt`. | Off |
| `--freeze-from` | Run directory supplying a compatible fitted sampler and its input embedding to freeze | Unset |

### Sampler options

The Conditional sampler learns weighted residual histories using the backbone’s patch projection
and patch positions interpolated onto the observation times. Auxiliary uses a shared forecast
head and a Student-t mixture likelihood to predict a withheld history block and the observed
continuation during training. Masking precedes normalization and candidate construction.
With `--position standard`, auxiliary supervision uses a single identity candidate.

| Option | Description | Default |
| --- | --- | --- |
| `--candidates` | Number of candidate histories | `4` |
| `--basis` | Number of basis perturbations | `4` |
| `--sampler-width` | Width of the sampler’s convolutional layers and hidden MLP layer | `24` |
| `--kernels` | Convolution kernel widths, one per sampler layer | `4 8` |
| `--mask-fraction` | Fraction of the context withheld in a masked auxiliary example | `0.1` |
| `--aux-weight` | Weight of the auxiliary likelihood loss during joint training | `0.1` |
| `--aux-rank` | Rank of the auxiliary covariance factor. Zero uses diagonal scale. | `0` |
| `--pretrain-epochs` | Initial epochs trained on the auxiliary objective alone | `0` |

## Inference timing

Benchmark a saved forecaster on one NVIDIA CUDA GPU. The timer uses the same validation
windows across models and repeats a reference measurement within each block. It records
end-to-end wall time, CUDA forward time, peak memory, clock speed, power, and temperature
in `profile.json`.

```bash
python -m experiments.patchtst.timing --reference tmp/PatchTST --dataset ETTh1 \
  --checkpoints results/patchtst/example --output results/patchtst/timing
```

| Option | Description | Default |
| --- | --- | --- |
| `--reference` | Root of the pinned PatchTST checkout | Required |
| `--dataset` | Prepared benchmark to time | Required |
| `--output` | Directory for the timing profile | Required |
| `--data` | Prepared dataset directory | `data/datasets/patchtst` |
| `--horizon` | Forecast steps per channel | `96` |
| `--checkpoints` | One or more fit directories matching the dataset and horizon | Fresh models at all four positions |
| `--windows` | Multivariate window batch sizes to time | `1 4` |
| `--channel-chunk` | Maximum channel histories per inference forward pass | `256` |
| `--train-batch` | Channel-history batch size for an optional Adam-step time and memory measurement. Repeat the flag for more sizes. | Unset |
| `--blocks` | Counterbalanced measurement blocks | `5` |
| `--warmup` | Untimed batches per measurement | `20` |
| `--repeats` | Timed batches per measurement | `50` |

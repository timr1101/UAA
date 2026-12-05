"""Generate paired noise-level datasets: python -m ...generate_dataset --help."""

import argparse
from pathlib import Path

import numpy as np

from .dataset import SignalSpec, generate_sweep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('data/datasets/noisy_sine_forecasting/default'))
    parser.add_argument('--force', action='store_true', help='Replace existing dataset outputs.')
    parser.add_argument('--n-examples', type=int, default=1024)
    parser.add_argument('--components', type=int, choices=(1, 2), default=1)
    parser.add_argument('--amplitudes', type=float, nargs='+', default=[1.0])
    parser.add_argument('--phases', type=float, nargs='+', default=[0.0])
    parser.add_argument('--frequency-means', type=float, nargs='+', default=[1.5])
    parser.add_argument('--frequency-stds', type=float, nargs='+', default=[0.4])
    parser.add_argument('--frequency-bounds', type=float, nargs='+', default=[0.0, 3.0],
                        help='Lower/upper pairs, shared or one pair per component.')
    parser.add_argument('--delta-t', type=float, default=0.1)
    parser.add_argument('--context-length', type=int, default=30)
    parser.add_argument('--forecast-horizon', type=int, default=SignalSpec.forecast_horizon,
                        help='Number of consecutive future points to forecast (default: %(default)s).')
    parser.add_argument('--noisy-targets', action=argparse.BooleanOptionalAction, default=SignalSpec.noisy_targets,
                        help='Add observation noise to forecast targets (default: off).')
    parser.add_argument('--variances', type=float, nargs='+', help='Explicit noise-variance grid. Overrides variance-max/levels.')
    parser.add_argument('--variance-max', type=float, default=1.0)
    parser.add_argument('--variance-levels', type=int, default=6)
    parser.add_argument('--frequency-seed', type=int, default=42)
    parser.add_argument('--noise-seed', type=int, default=43)
    args = parser.parse_args()

    def expand(values):
        return tuple(values * args.components if len(values) == 1 else values)

    if len(args.frequency_bounds) not in (2, 2 * args.components):
        parser.error('Supply a shared frequency-bound pair or one pair per component.')
    bounds = np.asarray(args.frequency_bounds).reshape(-1, 2).tolist()
    if len(bounds) == 1:
        bounds *= args.components
    if args.forecast_horizon < 1:
        parser.error('--forecast-horizon must be a positive integer.')
    spec = SignalSpec(expand(args.amplitudes), expand(args.phases), expand(args.frequency_means),
                      expand(args.frequency_stds), bounds, args.delta_t, args.context_length,
                      forecast_horizon=args.forecast_horizon, noisy_targets=args.noisy_targets)
    if args.variances is None and (args.variance_levels < 2 or not np.isfinite(args.variance_max) or args.variance_max <= 0):
        parser.error('Require variance-levels >= 2 and finite variance-max > 0, or explicit --variances.')
    variances = np.asarray(args.variances if args.variances is not None
                           else np.linspace(0, args.variance_max, args.variance_levels))
    if not np.isfinite(variances).all() or np.any(variances < 0) or len(np.unique(variances)) != len(variances):
        parser.error('Noise variances must be finite, nonnegative, and distinct.')
    sigmas = np.sqrt(variances)
    paths = generate_sweep(args.output, spec, args.n_examples, sigmas, args.frequency_seed, args.noise_seed,
                           force=args.force)
    print(f'Saved {len(paths)} paired datasets of {args.n_examples} examples to {args.output}.')


if __name__ == '__main__':
    main()

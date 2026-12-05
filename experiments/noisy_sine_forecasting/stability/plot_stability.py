"""Plot prediction variance and error under repeated noise on fixed clean signals."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from visualization.plotting import PAPER_STYLE, draw_uncertainty, mean_interval

from ..methods import BAYES, MARGINALISATIONS, METHODS, STANDARD, Variant, select_variants
from ..plot_results import DIFFERENCE_PAIRS, LINESTYLES, STYLES
from ..results import merge_results

METRICS = ('noise_induced_variance', 'total_variance', 'monte_carlo_variance',
           'squared_bias', 'clean_mse', 'deviation_from_bayes')
LABELS = {
    'noise_induced_variance': r'\overline{V}_{\varepsilon}',
    'monte_carlo_variance': r'\overline{V}_{\mathrm{MC}}',
    'clean_mse': r'\widehat{\mathrm{MSE}}_{x}',
    'squared_bias': r'\overline{b^2}',
}
# Figure name -> (left metric, right metric). Bayes is deterministic, so it has no MC panel.
FIGURES = {
    'stability_variance': ('noise_induced_variance', 'monte_carlo_variance'),
    'stability_error': ('clean_mse', 'squared_bias'),
}


def _group_results(records, methods=None, marginalisation=None):
    """Index records by method/position, noise level, and training seed; variants may be a subset."""
    if not records:
        raise ValueError('No results to plot.')
    if not all(np.isfinite([row[metric] for metric in METRICS]).all() for row in records):
        raise ValueError('Stability metrics must be finite.')
    variants = select_variants(records, methods, marginalisation)
    sigmas = sorted({row['sigma'] for row in records})
    groups = {}
    for variant in variants:
        for sigma in sigmas:
            group = [row for row in records if Variant.from_record(row) == variant and row['sigma'] == sigma]
            if not group:
                raise ValueError(f'Missing {variant.label} results at sigma={sigma}.')
            if len({row['seed'] for row in group}) != len(group):
                raise ValueError('Duplicate training seeds in results.')
            groups[variant, sigma] = {row['seed']: row for row in group}
    powers = {row['reference_power'] for row in records}
    if len(powers) != 1 or not np.isfinite(next(iter(powers))) or next(iter(powers)) <= 0:
        raise ValueError('The sweep must use one finite positive reference power.')
    return sigmas, variants, groups, powers.pop()


def summarize_stability(records, confidence, methods=None, marginalisation=None):
    """Seed-aligned sample matrices and Student-t summaries of each normalized metric."""
    sigmas, variants, groups, power = _group_results(records, methods, marginalisation)
    rows, curves = [], {}
    for variant in variants:
        seeds = sorted({seed for sigma in sigmas for seed in groups[variant, sigma]},
                       key=lambda seed: -1 if seed is None else seed)
        values = {metric: np.array([[groups[variant, sigma].get(seed, {}).get(metric, np.nan)
                                     for sigma in sigmas] for seed in seeds]) / power
                  for metric in METRICS}
        curves[variant] = values
        for index, sigma in enumerate(sigmas):
            row = {**variant._asdict(), 'sigma': sigma, 'noise_variance_over_power': sigma ** 2 / power,
                   'n_runs': len(groups[variant, sigma]), 'confidence': confidence}
            for metric, samples in values.items():
                available = samples[:, index][~np.isnan(samples[:, index])]
                row[metric], row[metric + '_ci_half_width'] = mean_interval(available, confidence)
            # Relative to the input noise: >1 amplifies it, <1 smooths it.
            row['noise_induced_variance_over_sigma2'] = row['noise_induced_variance'] * power / sigma ** 2
            rows.append(row)
    return rows, curves


def summarize_differences(records, confidence, methods=None, marginalisation=None):
    """Matched-seed differences of noise-induced variance, as in plot_results.summarize_differences."""
    sigmas, variants, groups, power = _group_results(records, methods, marginalisation)
    rows, curves = [], {}
    for pair, (first, second) in DIFFERENCE_PAIRS.items():
        if first not in variants or second not in variants:
            continue
        paired = {sigma: set(groups[first, sigma]) if second == BAYES
                  else set(groups[first, sigma]) & set(groups[second, sigma]) for sigma in sigmas}
        if not all(paired.values()):
            raise ValueError(f'No matched training seeds for {pair}.')
        seeds = sorted(set.union(*paired.values()))
        samples = np.full((len(seeds), len(sigmas)), np.nan)
        for column, sigma in enumerate(sigmas):
            for index, seed in enumerate(seeds):
                if seed in paired[sigma]:
                    other = groups[second, sigma][None if second == BAYES else seed]
                    samples[index, column] = (groups[first, sigma][seed]['noise_induced_variance']
                                              - other['noise_induced_variance']) / power
        curves[pair] = samples
        for index, sigma in enumerate(sigmas):
            available = samples[:, index][np.isfinite(samples[:, index])]
            mean, interval = mean_interval(available, confidence)
            rows.append({'comparison': pair, 'sigma': sigma, 'noise_variance_over_power': sigma ** 2 / power,
                         'n_pairs': len(paired[sigma]), 'confidence': confidence,
                         'noise_induced_variance': mean, 'noise_induced_variance_ci_half_width': interval})
    return rows, curves


def _curve(axis, x, samples, mean, widths, color, marker, uncertainty, markers, label=None, linestyle='-'):
    draw_uncertainty(axis, x, samples, mean, widths, color, uncertainty, markers=markers)
    axis.plot(x, mean, color=color, marker=marker if markers else None, markerfacecolor='white',
              markeredgecolor=color, markeredgewidth=1.1, markersize=4.8,
              linewidth=1.1, linestyle=linestyle, label=label, zorder=3)


def _finish(axis, letter, log_y):
    axis.set_xlabel(r'$\dfrac{\sigma^2}{P}$')
    axis.grid(axis='y', color='0.9', linewidth=0.5)
    axis.margins(x=0.04)
    if log_y:
        axis.set_yscale('log')
    axis.text(0, 1.025, f'({letter})', transform=axis.transAxes, va='bottom')


def make_figure(rows, curves, figure_name, uncertainty, markers=True, log_y=False):
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.4), sharex=True)
    for variant, (label, color, marker) in STYLES.items():
        if variant not in curves:
            continue
        group = [row for row in rows if Variant.from_record(row) == variant]
        x = np.array([row['noise_variance_over_power'] for row in group])
        for axis, metric in zip(axes, FIGURES[figure_name]):
            if metric == 'monte_carlo_variance' and variant == BAYES:
                continue
            mean = np.array([row[metric] for row in group])
            widths = [row[metric + '_ci_half_width'] for row in group]
            _curve(axis, x, curves[variant][metric], mean, widths, color, marker, uncertainty, markers,
                   label, LINESTYLES[variant.marginalisation])
    for axis, letter, metric in zip(axes, ('a', 'b'), FIGURES[figure_name]):
        _finish(axis, letter, log_y and metric != 'monte_carlo_variance')
        axis.set_ylabel(r'$\dfrac{' + LABELS[metric] + r'}{P}$')
    axes[0].legend(loc='best')
    fig.tight_layout(w_pad=1.8)
    return fig


def make_difference_figure(rows, curves, uncertainty, markers=True):
    pairs = {name: pair for name, pair in DIFFERENCE_PAIRS.items() if name in curves}
    ncols = min(3, len(pairs))
    nrows = (len(pairs) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.65 * ncols, 3.4 * nrows), sharex=True, squeeze=False)
    symbol = LABELS['noise_induced_variance']
    for index, (axis, (pair, (first, second))) in enumerate(zip(axes.flat, pairs.items())):
        _, color, marker = STYLES[second if first == STANDARD else first]
        group = [row for row in rows if row['comparison'] == pair]
        x = np.array([row['noise_variance_over_power'] for row in group])
        mean = np.array([row['noise_induced_variance'] for row in group])
        widths = [row['noise_induced_variance_ci_half_width'] for row in group]
        _curve(axis, x, curves[pair], mean, widths, color, marker, uncertainty, markers)
        axis.axhline(0, color='0.45', linewidth=0.7, linestyle='--', zorder=0)
        axis.set_title(f'{first.label} - {second.label}', fontsize=9)
        axis.set_ylabel(r'$\dfrac{\Delta ' + symbol + r'}{P}$')
        _finish(axis, chr(ord('a') + index), False)
    for axis in axes.flat[len(pairs):]:
        axis.remove()
    fig.tight_layout(w_pad=1.8)
    return fig


def _write_summary(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _save(fig, path_stem):
    try:
        for extension in ('pdf', 'png'):
            fig.savefig(path_stem.with_suffix(f'.{extension}'), bbox_inches='tight')
    finally:
        plt.close(fig)


def plot_stability(results, output, confidence=0.95, uncertainty='band', markers=True,
                   differences=False, log_y=False, methods=None, marginalisation=None):
    if uncertainty not in ('band', 'runs', 'errorbars', 'none'):
        raise ValueError('uncertainty must be band, runs, errorbars, or none.')
    # merge_results pools seeds/noise levels only when the stored comparison blocks agree.
    payload = merge_results(results)
    rows, curves = summarize_stability(payload['records'], confidence, methods, marginalisation)
    if differences:
        difference_rows, difference_curves = summarize_differences(payload['records'], confidence,
                                                                   methods, marginalisation)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'merged_stability.json').write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n',
                                                  encoding='utf-8')
    _write_summary(output / 'stability_summary.csv', rows)
    if differences and difference_rows:
        _write_summary(output / 'stability_differences.csv', difference_rows)
    with plt.rc_context(PAPER_STYLE):
        for name in FIGURES:
            _save(make_figure(rows, curves, name, uncertainty, markers, log_y), output / name)
        if differences and difference_rows:
            _save(make_difference_figure(difference_rows, difference_curves, uncertainty, markers),
                  output / 'stability_variance_differences')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, nargs='+',
                        default=[Path('results/noisy_sine_forecasting/stability/default/results.json')],
                        help='One or more completed stability results files with compatible settings.')
    parser.add_argument('--output', type=Path, default=Path('visualization/plots/noisy_sine_forecasting/stability/default'))
    parser.add_argument('--confidence', type=float, default=0.95)
    parser.add_argument('--methods', nargs='+', choices=(*METHODS, 'bayes'),
                        help='Curves to show. Defaults to all methods available in the results.')
    parser.add_argument('--marginalisation', nargs='+', choices=MARGINALISATIONS,
                        help='Positions to show. Defaults to all available positions.')
    parser.add_argument('--uncertainty', choices=('band', 'runs', 'errorbars', 'none'), default='band',
                        help='Confidence bands, individual training runs, error bars, or means only.')
    parser.add_argument('--markers', action=argparse.BooleanOptionalAction, default=True,
                        help='Use --no-markers for lines only, including background run curves.')
    parser.add_argument('--differences', action='store_true',
                        help='Also plot paired noise-induced variance differences for supported method pairs.')
    parser.add_argument('--log-y', action='store_true', help='Logarithmic variance and error axes.')
    args = parser.parse_args()
    plot_stability(args.results, args.output, args.confidence, args.uncertainty, args.markers,
                   args.differences, args.log_y, args.methods, args.marginalisation)
    print(f'Saved stability figures (PDF/PNG) and summary CSV to {args.output}.')


if __name__ == '__main__':
    main()

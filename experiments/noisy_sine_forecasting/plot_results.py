"""Plot empirical forecast MSE and mean conditional risk."""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from visualization.plotting import PAPER_STYLE, draw_uncertainty, mean_interval
from .methods import ALL_VARIANTS, BAYES, LEARNED_METHODS, MARGINALISATIONS, METHODS, STANDARD, Variant, select_variants
from .results import merge_results


COLORS = {'standard': '#0072B2', 'gaussian': '#D55E00', 'oracle': '#009E73',
          'conditional': '#E69F00', 'auxiliary': '#985297', 'bayes': '#333333'}
MARKERS = {'input': 'v', 'uaa': '^', 'full': 'D', None: 'o'}
LINESTYLES = {'input': '--', 'uaa': '-', 'full': ':', None: '-'}
STYLES = {v: (v.label, COLORS[v.method], 's' if v == BAYES else MARKERS[v.marginalisation])
          for v in ALL_VARIANTS}
FIGURES = {
    'forecast_mse': ('mse', 'excess_mse', r'$\dfrac{\widehat{\mathrm{MSE}}}{P}$',
                     r'$\dfrac{\widehat{\mathrm{MSE}} - \widehat{\mathrm{MSE}}_{\mathrm{Bayes}}}{P}$'),
    'conditional_risk': ('conditional_risk', 'excess_risk', r'$\dfrac{\overline{R}}{P}$',
                         r'$\dfrac{\overline{R} - \overline{R}_{\mathrm{Bayes}}}{P}$'),
}
def difference_pairs():
    pairs = []
    for pos in MARGINALISATIONS:
        pairs.extend([(STANDARD, Variant('gaussian', pos)), (Variant('oracle', pos), BAYES)])
        pairs.extend((STANDARD, Variant(method, pos)) for method in LEARNED_METHODS)
    for method in ('gaussian', 'oracle', *LEARNED_METHODS):
        pairs.extend(combinations([Variant(method, pos) for pos in MARGINALISATIONS], 2))
    return {f'{a.key}_minus_{b.key}': (a, b) for a, b in pairs}


DIFFERENCE_PAIRS = difference_pairs()


def _group_results(records, methods=None, marginalisation=None):
    """Validate metrics and index them by method, noise level, and training seed."""
    if not records:
        raise ValueError('No results to plot.')
    if not all(np.isfinite([row['mse'], row['conditional_risk']]).all() for row in records):
        raise ValueError('Result metrics must be finite.')
    variants = select_variants(records, methods, marginalisation)
    sigmas = sorted({row['sigma'] for row in records if Variant.from_record(row) in variants})
    # Bayes remains the reference for excess quantities even when its curve is hidden.
    groups = {(v, sigma): {} for v in [*variants, BAYES] for sigma in sigmas}
    for row in records:
        group = groups.get((Variant.from_record(row), row['sigma']))
        if group is not None:
            if row['seed'] in group:
                raise ValueError('Duplicate training seeds in results.')
            group[row['seed']] = row
    if any(len(groups[BAYES, sigma]) != 1 for sigma in sigmas):
        raise ValueError('Expected one deterministic Bayes baseline per noise level.')

    powers = {row['reference_power'] for row in records}
    if len(powers) != 1 or not np.isfinite(next(iter(powers))) or next(iter(powers)) <= 0:
        raise ValueError('The sweep must use one finite positive reference power.')
    return sigmas, groups, powers.pop(), variants


def summarize_results(records, confidence, methods=None, marginalisation=None):
    """Align repeated runs by seed and subtract the matching Bayes metric at each sigma."""
    sigmas, groups, power, variants = _group_results(records, methods, marginalisation)
    bayes = [next(iter(groups[BAYES, sigma].values())) for sigma in sigmas]
    bayes_mse = np.array([row['mse'] for row in bayes]) / power
    bayes_risk = np.array([row['conditional_risk'] for row in bayes]) / power
    rows, curves = [], {}
    for variant in variants:
        seeds = sorted({seed for sigma in sigmas for seed in groups[variant, sigma]},
                       key=lambda seed: -1 if seed is None else seed)
        def sample_matrix(metric):
            return np.array([[groups[variant, sigma].get(seed, {}).get(metric, np.nan)
                              for sigma in sigmas] for seed in seeds]) / power
        mse, risk = sample_matrix('mse'), sample_matrix('conditional_risk')
        # Read explicit metrics, never the mixed primary_mse field in older result files.
        values = {'mse': mse, 'conditional_risk': risk, 'excess_mse': mse - bayes_mse,
                  'excess_risk': risk - bayes_risk, 'mse_minus_conditional_risk': mse - risk}
        curves[variant] = values
        for index, sigma in enumerate(sigmas):
            row = {**variant._asdict(), 'sigma': sigma, 'noise_variance_over_power': sigma ** 2 / power,
                   'n_runs': len(groups[variant, sigma]), 'confidence': confidence,
                   'reused_standard': any(item.get('reused_from') == 'standard' for item in groups[variant, sigma].values())}
            for metric, samples in values.items():
                available = samples[:, index][~np.isnan(samples[:, index])]
                mean, interval = mean_interval(available, confidence) if len(available) else (np.nan, None)
                row[metric] = mean
                row[metric + '_ci_half_width'] = interval
            rows.append(row)
    return rows, curves


def summarize_differences(records, confidence, methods=None, marginalisation=None):
    """Estimate differences from matched training seeds on the fixed evaluation set.

    The Bayes baseline is deterministic, so each oracle seed uses the same
    baseline. Other comparisons use only the intersection of training seeds.
    """
    sigmas, groups, power, variants = _group_results(records, methods, marginalisation)
    rows, curves = [], {}
    for pair, (first, second) in DIFFERENCE_PAIRS.items():
        if first not in variants or second not in variants:
            continue
        paired = {}
        for sigma in sigmas:
            first_group, second_group = groups[first, sigma], groups[second, sigma]
            seeds = set(first_group) if second == BAYES else set(first_group) & set(second_group)
            if not seeds and first_group and second_group:
                raise ValueError(f'No matched training seeds for {pair} at sigma={sigma}.')
            paired[sigma] = seeds
        seeds = sorted(set.union(*paired.values()))
        if not seeds:
            continue
        values = {}
        for metric in ('mse', 'conditional_risk'):
            samples = np.full((len(seeds), len(sigmas)), np.nan)
            for column, sigma in enumerate(sigmas):
                baseline = next(iter(groups[second, sigma].values())) if second == BAYES else None
                for index, seed in enumerate(seeds):
                    if seed in paired[sigma]:
                        other = baseline if baseline is not None else groups[second, sigma][seed]
                        samples[index, column] = (groups[first, sigma][seed][metric] - other[metric]) / power
            values[metric] = samples
        curves[pair] = values
        for index, sigma in enumerate(sigmas):
            row = {'comparison': pair, 'sigma': sigma, 'noise_variance_over_power': sigma ** 2 / power,
                   'n_pairs': len(paired[sigma]), 'confidence': confidence}
            for metric, samples in values.items():
                available = samples[:, index][np.isfinite(samples[:, index])]
                row[metric], row[metric + '_ci_half_width'] = (
                    mean_interval(available, confidence) if len(available) else (np.nan, None))
            rows.append(row)
    if not curves:
        raise ValueError('Difference figures need matched training seeds for a supported method pair: '
                         + ', '.join(DIFFERENCE_PAIRS) + '.')
    return rows, curves


def make_figure(rows, curves, figure_name, uncertainty, markers=True):
    main_metric, excess_metric, main_label, excess_label = FIGURES[figure_name]
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.4), sharex=True)
    for variant, (label, color, marker) in STYLES.items():
        if variant not in curves:
            continue
        group = [row for row in rows if Variant.from_record(row) == variant]
        x = np.array([row['noise_variance_over_power'] for row in group])
        for index, (axis, metric) in enumerate(zip(axes, (main_metric, excess_metric))):
            if index == 1 and variant == BAYES:
                continue
            mean = np.array([row[metric] for row in group])
            half_widths = [row[metric + '_ci_half_width'] for row in group]
            draw_uncertainty(axis, x, curves[variant][metric], mean, half_widths, color, uncertainty,
                             markers=markers)
            axis.plot(x, mean, color=color, marker=marker if markers else None, markerfacecolor='white',
                      markeredgecolor=color, markeredgewidth=1.1, markersize=4.8,
                      linewidth=1.1, linestyle=LINESTYLES[variant.marginalisation], label=label, zorder=3)
    for axis, letter in zip(axes, ('a', 'b')):
        axis.set_xlabel(r'$\dfrac{\sigma^2}{P}$')
        axis.grid(axis='y', color='0.9', linewidth=0.5)
        axis.margins(x=0.04)
        axis.text(0, 1.025, f'({letter})', transform=axis.transAxes, va='bottom')
    axes[0].set_ylabel(main_label)
    axes[1].set_ylabel(excess_label)
    axes[0].legend(loc='best')
    fig.tight_layout(w_pad=1.8)
    return fig


def make_difference_figure(rows, curves, figure_name, uncertainty, markers=True):
    metric = FIGURES[figure_name][0]
    symbol = r'\widehat{\mathrm{MSE}}' if metric == 'mse' else r'\overline{R}'
    pairs = {name: pair for name, pair in DIFFERENCE_PAIRS.items() if name in curves}
    ncols = min(3, len(pairs))
    nrows = (len(pairs) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.65 * ncols, 3.4 * nrows), sharex=True, squeeze=False)
    for index, (axis, (pair, (first, second))) in enumerate(zip(axes.flat, pairs.items())):
        _, color, marker = STYLES[second if first == STANDARD else first]
        group = [row for row in rows if row['comparison'] == pair]
        x = np.array([row['noise_variance_over_power'] for row in group])
        mean = np.array([row[metric] for row in group])
        widths = [row[metric + '_ci_half_width'] for row in group]
        draw_uncertainty(axis, x, curves[pair][metric], mean, widths, color, uncertainty, markers=markers)
        axis.axhline(0, color='0.45', linewidth=0.7, linestyle='--', zorder=0)
        axis.plot(x, mean, color=color, marker=marker if markers else None, markerfacecolor='white',
                  markeredgecolor=color, markeredgewidth=1.1, markersize=4.8,
                  linewidth=1.1, zorder=3)
        axis.set_title(f'{first.label} - {second.label}', fontsize=9)
        axis.set_xlabel(r'$\dfrac{\sigma^2}{P}$')
        axis.set_ylabel(r'$\dfrac{\Delta ' + symbol + r'}{P}$')
        axis.grid(axis='y', color='0.9', linewidth=0.5)
        axis.margins(x=0.04)
        axis.text(0, 1.025, f'({chr(ord("a") + index)})', transform=axis.transAxes, va='bottom')
    for axis in axes.flat[len(pairs):]:
        axis.remove()
    fig.tight_layout(w_pad=1.8)
    return fig


def _write_summary(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(results, output, confidence=0.95, uncertainty='band', markers=True, differences=False,
                 methods=None, marginalisation=None):
    if uncertainty not in ('band', 'runs', 'errorbars', 'none'):
        raise ValueError('uncertainty must be band, runs, errorbars, or none.')
    payload = merge_results(results)
    rows, curves = summarize_results(payload['records'], confidence, methods, marginalisation)
    if differences:
        difference_rows, difference_curves = summarize_differences(payload['records'], confidence, methods, marginalisation)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'merged_results.json').write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    _write_summary(output / 'summary.csv', rows)
    if differences:
        _write_summary(output / 'differences.csv', difference_rows)

    with plt.rc_context(PAPER_STYLE):
        for name in FIGURES:
            fig = make_figure(rows, curves, name, uncertainty, markers)
            try:
                for extension in ('pdf', 'png'):
                    fig.savefig(output / f'{name}.{extension}', bbox_inches='tight')
            finally:
                plt.close(fig)
            if differences:
                fig = make_difference_figure(difference_rows, difference_curves, name, uncertainty, markers)
                try:
                    for extension in ('pdf', 'png'):
                        fig.savefig(output / f'{name}_differences.{extension}', bbox_inches='tight')
                finally:
                    plt.close(fig)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, nargs='+',
                        default=[Path('results/noisy_sine_forecasting/default/results.json')],
                        help='One or more completed results files with compatible experiment settings.')
    parser.add_argument('--output', type=Path, default=Path('visualization/plots/noisy_sine_forecasting/default'))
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
                        help='Also plot supported paired differences for selected methods and export their CSV. '
                             'Supported pairs: ' + ', '.join(DIFFERENCE_PAIRS) + '.')
    args = parser.parse_args()
    plot_results(args.results, args.output, args.confidence, args.uncertainty, args.markers, args.differences,
                 args.methods, args.marginalisation)
    print(f'Saved MSE and conditional-risk figures (PDF/PNG) and summary CSV to {args.output}.')


if __name__ == '__main__':
    main()

"""Plot posterior approximation and forecasting excess risk throughout training."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from visualization.plotting import PAPER_STYLE, mean_interval

from ..methods import LEARNED_METHODS, MARGINALISATIONS, Variant
from ..results import merge_results
from .tracking import METRICS, SPLITS


STYLES = {'train': ('Training', '#0072B2', '-'), 'validation': ('Validation', '#D55E00', '--')}
LABELS = {'wasserstein_squared': r'$W_2^2/P$', 'centered_wasserstein_squared': r'Centered $W_2^2/P$',
          'excess_risk': r'Excess conditional risk / $P$'}


@dataclass
class Trace:
    epochs: np.ndarray
    values: dict  # (split, metric) -> one per-context average per epoch, divided by signal power


def read_trace(path, power):
    curves, subsets = {}, {}
    with np.load(path, allow_pickle=False) as data:
        epochs = data['epochs']
        if (epochs.ndim != 1 or not len(epochs) or not np.issubdtype(epochs.dtype, np.integer)
                or epochs[0] != 0 or (np.diff(epochs) <= 0).any()):
            raise ValueError(f'Invalid evaluation epochs in {path}.')
        for split in SPLITS:
            ids = data[f'{split}_ids']
            if ids.ndim != 1 or not len(ids) or len(np.unique(ids)) != len(ids):
                raise ValueError(f'Invalid {split} example IDs in {path}.')
            subsets[split] = ids
            for metric in METRICS:
                values = data[f'{split}_{metric}']
                if (values.shape != (len(epochs), len(ids)) or not np.isfinite(values).all()
                        or (values < 0).any()):
                    raise ValueError(f'Invalid {split} {metric} observations in {path}.')
                curves[split, metric] = values.mean(axis=1) / power
        identity = json.loads(str(data['cache_identity']))
    return Trace(epochs, curves), subsets, identity


def load_traces(paths, positions=None, variances=None):
    if isinstance(paths, (str, Path)):
        paths = [paths]
    files = [Path(p) / 'results.json' if Path(p).is_dir() else Path(p) for p in paths]
    merged = merge_results(files)
    groups, cache_identities = defaultdict(dict), {}
    reference_ids = reference_power = None
    selected = None if variances is None else {float(format(v, '.15g')) for v in variances}
    for path in map(Path, merged['sources']):
        for record in json.loads(path.read_text(encoding='utf-8'))['records']:
            if record['method'] not in LEARNED_METHODS or 'posterior_tracking_file' not in record:
                continue
            variant = Variant.from_record(record)
            variance = float(format(record['noise_variance'], '.15g'))
            if (positions and variant.marginalisation not in positions) or (selected is not None and variance not in selected):
                continue
            power = record['reference_power']
            if not np.isfinite(power) or power <= 0 or (reference_power is not None and reference_power != power):
                raise ValueError('Tracked results must have the same positive signal power.')
            reference_power = power
            trace, ids, identity = read_trace(path.parent / record['posterior_tracking_file'], power)
            if reference_ids is not None and any(not np.array_equal(ids[s], reference_ids[s]) for s in SPLITS):
                raise ValueError('Tracked runs use different fixed diagnostic subsets.')
            reference_ids = ids
            if cache_identities.setdefault(variance, identity) != identity:
                raise ValueError(f'Incompatible posterior caches at noise variance {variance:g}.')
            runs = groups[variant, variance]
            seed = record['seed']
            if seed in runs:
                previous = runs[seed]
                if (not np.array_equal(previous.epochs, trace.epochs)
                        or any(not np.array_equal(previous.values[key], line) for key, line in trace.values.items())):
                    raise ValueError(f'Conflicting posterior histories for {variant.label}, variance {variance:g}, seed {seed}.')
            runs[seed] = trace
    if not groups:
        raise ValueError('No matching posterior histories. Train a conditional model with --track-posterior.')
    if positions and set(positions) - {v.marginalisation for v, _ in groups}:
        raise ValueError('Missing tracked results for a requested marginalisation position.')
    if selected and selected - {variance for _, variance in groups}:
        raise ValueError('Missing tracked results for a requested noise variance.')
    configs = merged['comparison']['method_configs']
    counts = {v: configs[v.key]['n_candidates'] for v, _ in groups}
    return groups, reference_ids, counts


@dataclass
class Panel:
    runs: dict
    epochs: np.ndarray
    means: dict
    half_widths: dict


def summarize(runs, confidence):
    """Give every seed equal weight at epochs observed for the entire cohort."""
    epochs = np.array(sorted(set.intersection(*(set(trace.epochs) for trace in runs.values()))))
    means, widths = {}, {}
    indices = {seed: np.searchsorted(trace.epochs, epochs) for seed, trace in runs.items()}
    for key in next(iter(runs.values())).values:
        samples = np.stack([trace.values[key][indices[seed]] for seed, trace in runs.items()])
        estimates = [mean_interval(column, confidence) for column in samples.T]
        means[key], widths[key] = np.asarray(estimates, dtype=float).T
    return Panel(runs, epochs, means, widths)


def make_figure(variant, candidates, panels, levels, splits, kind, limits):
    phase = kind == 'risk'
    distances = ('wasserstein_squared', 'centered_wasserstein_squared')
    y_metrics = ('excess_risk', 'excess_risk') if phase else (
        distances[1] if kind == 'centered' else distances[0], 'excess_risk')
    fig, axes = plt.subplots(2, len(levels), squeeze=False, sharex=not phase,
                             sharey='row', figsize=(max(3.3, 2.45 * len(levels)), 4.1))
    for col, variance in enumerate(levels):
        panel = panels[variance]
        axes[0, col].set_title(rf'$\sigma^2={variance:.3g}$', fontsize=10)
        for row, y_metric in enumerate(y_metrics):
            ax = axes[row, col]
            for split in splits:
                label, color, style = STYLES[split]
                key = split, y_metric
                x_key = split, distances[row]
                x = panel.means[x_key] if phase else panel.epochs
                y = panel.means[key]
                for trace in panel.runs.values():
                    # Faint paths show seed variation in the phase plot and the observed
                    # tail of each learning curve after the common epoch range.
                    if not phase and trace.epochs[-1] == panel.epochs[-1]:
                        continue
                    keep = slice(None) if phase else trace.epochs >= panel.epochs[-1]
                    run_x = trace.values[x_key] if phase else trace.epochs
                    ax.plot(run_x[keep], trace.values[key][keep], style, color=color, alpha=.17,
                            lw=.65, marker='.', markersize=1.7)
                if not phase:
                    width = panel.half_widths[key]
                    ax.fill_between(x, y - width, y + width, color=color, alpha=.15, linewidth=0)
                ax.plot(x, y, style, color=color, lw=1.35, marker='.', markersize=3.2, label=label)
                if phase:
                    ax.plot(x[0], y[0], 'o', markerfacecolor='white', markeredgecolor=color, markersize=4)
            ax.grid(axis='y', color='0.9', lw=.5)
            ax.set_ylim(0, limits[y_metric])
            if col == 0:
                ax.set_ylabel(LABELS[y_metric])
            if phase:
                ax.set_xlabel(LABELS[distances[row]])
                ax.margins(x=.08)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            elif row == 1:
                ax.set_xlabel('Training epoch')
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    handles, _ = axes[0, 0].get_legend_handles_labels()
    if phase:
        handles.append(Line2D([], [], ls='', marker='o', markerfacecolor='white',
                              markeredgecolor='0.3', markersize=4, label='Epoch 0'))
    fig.suptitle(rf'{variant.label}   ($K={candidates}$)', fontsize=11)
    fig.legend(handles=handles, loc='lower center', ncol=len(handles))
    fig.tight_layout(rect=(0, .055, 1, .97), h_pad=1.1, w_pad=.8)
    return fig


def plot_posterior_tracking(paths, output, positions=None, variances=None, splits=SPLITS, confidence=.95):
    if not splits or set(splits) - set(SPLITS) or len(set(splits)) != len(splits):
        raise ValueError('Select distinct train or validation splits.')
    if not 0 < confidence < 1:
        raise ValueError('Confidence must lie between zero and one.')
    groups, ids, counts = load_traces(paths, positions, variances)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for variant, candidates in counts.items():
        panels = {v: summarize(runs, confidence) for (method, v), runs in groups.items() if method == variant}
        levels = sorted(panels)
        limits = dict.fromkeys(LABELS, 0.)
        for variance in levels:
            panel = panels[variance]
            for split in splits:
                for metric in LABELS:
                    key = split, metric
                    upper = panel.means[key] + np.nan_to_num(panel.half_widths[key])
                    limits[metric] = max(limits[metric], upper.max(), *(t.values[key].max() for t in panel.runs.values()))
                for i, epoch in enumerate(panel.epochs):
                    row = {**variant._asdict(), 'candidates': candidates, 'noise_variance': variance,
                           'split': split, 'epoch': epoch, 'n_contexts': len(ids[split]),
                           'n_seeds': len(panel.runs), 'confidence': confidence}
                    for metric in METRICS:
                        row[metric + '_over_power'] = panel.means[split, metric][i]
                        width = panel.half_widths[split, metric][i]
                        row[metric + '_ci_half_width_over_power'] = width if np.isfinite(width) else None
                    rows.append(row)
        limits = {metric: 1.06 * value if value > 0 else 1. for metric, value in limits.items()}
        with plt.rc_context(PAPER_STYLE):
            for start in range(0, len(levels), 3):
                page = f'_p{start // 3 + 1}' if len(levels) > 3 else ''
                for kind in ('learning', 'centered', 'risk'):
                    fig = make_figure(variant, candidates, panels, levels[start:start + 3], splits, kind, limits)
                    try:
                        for ext in ('pdf', 'png'):
                            fig.savefig(output / f'posterior_{variant.key}_k{candidates}_{kind}{page}.{ext}', bbox_inches='tight')
                    finally:
                        plt.close(fig)
    with (output / 'posterior_summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, nargs='+', default=[Path('results/noisy_sine_forecasting/default')])
    parser.add_argument('--output', type=Path, default=Path('visualization/plots/noisy_sine_forecasting/default'))
    parser.add_argument('--marginalisation', nargs='+', choices=MARGINALISATIONS)
    parser.add_argument('--variances', nargs='+', type=float, help='Noise variances to show. Defaults to all tracked levels.')
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=SPLITS)
    parser.add_argument('--confidence', type=float, default=.95)
    args = parser.parse_args()
    plot_posterior_tracking(args.results, args.output, args.marginalisation, args.variances, args.splits, args.confidence)
    print(f'Saved posterior figures (PDF/PNG) and summary CSV to {args.output}.')


if __name__ == '__main__':
    main()

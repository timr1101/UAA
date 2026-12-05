"""Plot inference time against excess conditional risk relative to Standard."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
import numpy as np

from visualization.plotting import PAPER_STYLE

from ..dataset import file_digest
from ..methods import LEARNED_METHODS, MARGINALISATIONS, STANDARD, Variant
from ..results import merge_results
from .benchmark import COST_FILE


METHODS = ('oracle', *LEARNED_METHODS)
STYLE = {'input': ('#0072B2', 'v'), 'uaa': ('#009E73', '^'), 'full': ('#D55E00', 'D')}
MIN_STANDARD_EXCESS = 1e-6


def _check_risk(first, second):
    if not np.isclose(first, second, rtol=1e-9, atol=1e-14):
        raise ValueError('Conflicting excess risks for the same model, variance and training seed.')


def load_observations(paths, methods=None, candidates=None, include_posterior=False):
    """Join timings to their own accuracy run before matching across candidate counts."""
    baselines, observations, train_counts = defaultdict(dict), {}, {}
    bayes = {}
    protocol = reference = power = None
    learned_configs = {}
    if isinstance(paths, (str, Path)):
        paths = [paths]
    files = [Path(p) / 'results.json' if Path(p).is_dir() else Path(p) for p in paths]
    for path in dict.fromkeys(p.resolve() for p in files):
        run = merge_results(path)
        rows = [r for r in run['records'] if r['sigma'] > 0 and r['method'] in ('standard', *(methods or METHODS))]
        if not rows:
            continue
        spec = run['comparison']
        if spec is None:
            raise ValueError(f'Missing run comparison settings in {path}. Keep config.json beside results.json.')
        common = {**spec, 'experiment': {k: v for k, v in spec['experiment'].items()
                                         if k not in ('train_samples', 'eval_samples')}}
        configs = common.pop('method_configs', {})
        if reference is not None and common != reference:
            raise ValueError(f'Incompatible datasets, splits, or model/training settings: {path}')
        reference = common
        count_field = 'n_' + common['experiment'].get('evaluation_split', 'test')
        available = set()
        for row in rows:
            variant, variance, seed = Variant.from_record(row), row['noise_variance'], row['seed']
            if power is not None and row['reference_power'] != power:
                raise ValueError('All runs must have the same reference power.')
            power = row['reference_power']
            if not np.isfinite(power) or power <= 0:
                raise ValueError('Reference power must be finite and positive.')
            count, bayes_risk = bayes.setdefault(variance, (row[count_field], row['bayes_risk']))
            if count != row[count_field] or not np.isclose(bayes_risk, row['bayes_risk'], rtol=1e-9, atol=1e-12):
                raise ValueError(f'Incompatible evaluation sets or Bayes references at variance {variance:g}: {path}')
            if variant == STANDARD:
                excess = row['excess_risk'] / power
                if not np.isfinite(excess) or excess < 0:
                    raise ValueError('Standard excess conditional risk must be finite and nonnegative.')
                _check_risk(baselines[variance].setdefault(seed, excess), excess)
            else:
                available.add((variant, variance, seed))
        cost_path = path.with_name(COST_FILE)
        if not available or not cost_path.exists():
            continue
        cost = json.loads(cost_path.read_text())
        if cost['results_sha256'] != file_digest(path):
            raise ValueError(f'Timings belong to different forecast results: {cost_path}')
        missing_scope = False
        for timing in cost['records']:
            variant = Variant.from_record(timing)
            variance, seed = float(format(timing['sigma'] ** 2, '.15g')), timing['seed']
            if (variant, variance, seed) not in available:
                continue
            k, train_k = timing['eval_candidates'], timing['train_candidates']
            if k is not None and candidates and k not in candidates:
                continue
            scope = 'with_posterior' if include_posterior and variant.method == 'oracle' else 'forecast'
            if scope not in timing['timings']:
                missing_scope = True
                continue
            excess = timing['excess_risk'] / power
            if not np.isfinite(excess) or excess < 0:
                raise ValueError('Excess conditional risk must be finite and nonnegative.')
            if variant.method in LEARNED_METHODS:
                settings = dict(configs[variant.key])
                if settings.pop('n_candidates') != k or learned_configs.setdefault(variant.method, settings) != settings:
                    raise ValueError(f'Incompatible conditional sampler architectures: {path}')
            if train_counts.setdefault((variant.method, k), train_k) != train_k:
                raise ValueError(f'Incompatible training candidate counts for {variant.method} at evaluation K={k}.')
            current = cost['protocol']
            if protocol is not None and protocol != current:
                raise ValueError(f'Incompatible benchmark hardware or timing protocols: {cost_path}')
            protocol = current
            samples = timing['timings'][scope]['batch_ms']
            if len(samples) != protocol['timed_batches'] or not np.isfinite(samples).all() or np.any(np.asarray(samples) <= 0):
                raise ValueError(f'Invalid batch timings in {cost_path}')
            group = observations.setdefault((variant, k), defaultdict(dict))
            previous, batch_times = group[variance].setdefault(seed, (excess, []))
            _check_risk(previous, excess)
            batch_times.extend(samples)
        if missing_scope:
            warnings.warn(f'Skipped records missing the requested timing in {cost_path}. '
                          'Use --cost-include-posterior when benchmarking to record both oracle timings.', stacklevel=2)

    if not baselines:
        raise ValueError('Supply Standard forecast results for the positive noise levels used in the figure.')
    if not observations:
        raise ValueError('No matching inference costs for the selected methods, counts and timing scope. '
                         'Supply positive-noise runs measured with --measure-cost or --cost-only.')
    return baselines, observations, train_counts, protocol, power


def summarize_cost_risk(paths, methods=None, candidates=None, include_posterior=False,
                        min_standard_excess=MIN_STANDARD_EXCESS):
    if not np.isfinite(min_standard_excess) or min_standard_excess < 0:
        raise ValueError('--min-standard-excess must be finite and nonnegative.')
    if candidates and (min(candidates) < 1 or len(set(candidates)) != len(candidates)):
        raise ValueError('Candidate counts must be positive and distinct.')
    if methods and (set(methods) - set(METHODS) or len(methods) != len(set(methods))):
        raise ValueError(f'Select distinct sampling methods from {METHODS}.')
    base, obs, train_counts, protocol, power = load_observations(paths, methods, candidates, include_posterior)
    available = {v.method for v, _ in obs}
    selected = methods or [method for method in METHODS if method in available]
    complete, excluded = set(), []
    for method in selected:
        counts = candidates or sorted({k for v, k in obs if v.method == method and k is not None})
        for k in counts:
            keys = [(Variant(method, p), None if method == 'oracle' and p == 'input' else k) for p in MARGINALISATIONS]
            missing = [v.label for v, n in keys if (v, n) not in obs]
            if not missing:
                complete.update(keys)
                continue
            reason = f'Missing {", ".join(missing)} at K={k}'
            if candidates:
                raise ValueError(reason + '. Supply results for all three positions.')
            warnings.warn(reason + '. Skipping this candidate count.', stacklevel=2)
            excluded.append({'point': 'excluded', 'method': method, 'eval_candidates': k, 'reason': reason})
        if not any(v.method == method for v, _ in complete):
            message = f'No complete {method} comparison. Measure --marginalisation input uaa full.'
            if methods:
                raise ValueError(message)
            warnings.warn(message, stacklevel=2)
    if not complete:
        raise ValueError('No measured sampler has results for all three marginalisation positions.')
    methods = [m for m in selected if any(v.method == m for v, _ in complete)]
    obs = {key: group for key, group in obs.items() if key in complete}

    rows = []
    variances = sorted(set(base).union(*(levels.keys() for levels in obs.values())))
    for variance in variances:
        seed_sets = [set(base.get(variance, {})), *(set(levels.get(variance, {})) for levels in obs.values())]
        seeds = sorted(set.intersection(*seed_sets))
        standard = np.mean([base[variance][s] for s in seeds]) if seeds else None
        reason = None
        if not seeds:
            reason = 'No common training seed across Standard and the selected positions and counts'
        elif standard <= min_standard_excess:
            reason = f'Standard excess / signal power <= {min_standard_excess:g}'
        common = {'noise_variance': variance, 'noise_variance_over_power': variance / power,
                  'seeds': ' '.join(map(str, seeds)), 'standard_excess_over_power': standard}
        if reason:
            excluded.append({'point': 'excluded', **common, 'reason': reason})
            warnings.warn(f'Excluded variance {variance:g}: {reason}.', stacklevel=2)
            continue
        if set.union(*seed_sets) != set(seeds):
            warnings.warn(f'Using matched seeds {seeds} at variance {variance:g}.', stacklevel=2)
        for (variant, k), levels in obs.items():
            values = [levels[variance][seed] for seed in seeds]
            # First summarize repeated timings per checkpoint. Each seed and then each level has equal weight.
            risk = np.mean([excess for excess, _ in values])
            cost = np.mean([np.median(times) / protocol['batch_size'] for _, times in values])
            rows.append({'point': 'noise_level', **variant._asdict(), 'train_candidates': train_counts[variant.method, k],
                         'eval_candidates': k, **common, 'excess_over_power': risk, 'relative_excess_risk': risk / standard,
                         'ms_per_forecast': cost, 'n_noise_levels': 1})

    if not rows:
        raise ValueError('No comparable positive noise levels remain after seed matching and the Standard risk threshold.')
    for variant, k in obs:
        group = [row for row in rows if row['point'] == 'noise_level' and Variant.from_record(row) == variant
                 and row['eval_candidates'] == k]
        rows.append({'point': 'mean', **variant._asdict(), 'train_candidates': train_counts[variant.method, k],
                     'eval_candidates': k, 'n_noise_levels': len(group),
                     'ms_per_forecast': np.mean([r['ms_per_forecast'] for r in group]),
                     'relative_excess_risk': np.mean([r['relative_excess_risk'] for r in group])})
    return rows + excluded, methods, protocol


def make_figure(rows, methods, protocol, include_posterior, cost_scale):
    plotted = [r for r in rows if r['point'] != 'excluded']
    means = [r for r in plotted if r['point'] == 'mean']
    all_times = [r['ms_per_forecast'] for r in plotted]
    log = cost_scale == 'log' or (cost_scale == 'auto' and max(all_times) / min(all_times) >= 10)
    fig, axes = plt.subplots(1, len(methods), figsize=(3.75 * len(methods), 3.65), sharex=True, sharey=True,
                             squeeze=False)
    labels = {}
    for index, (axis, method) in enumerate(zip(axes.flat, methods)):
        counts = sorted({r['eval_candidates'] for r in means if r['method'] == method and r['eval_candidates'] is not None})
        title = method.title()
        if len(methods) > 1:
            title = f'({chr(97 + index)})  {title}'
        if len(counts) == 1:
            title += f'   ($K={counts[0]}$)'
        axis.set_title(title, loc='left', fontsize=10)
        axis.axhline(1, color='0.45', linewidth=0.8, linestyle=(0, (4, 3)), zorder=0)
        for position in MARGINALISATIONS:
            variant = Variant(method, position)
            color, marker = STYLE[position]
            group = [r for r in plotted if Variant.from_record(r) == variant]
            levels = [r for r in group if r['point'] == 'noise_level']
            centers = sorted((r for r in group if r['point'] == 'mean'), key=lambda r: r['eval_candidates'] or 0)
            axis.scatter([r['ms_per_forecast'] for r in levels], [r['relative_excess_risk'] for r in levels],
                         s=19, c=color, marker=marker, alpha=0.32, edgecolors='none', zorder=2)
            x = [r['ms_per_forecast'] for r in centers]
            y = [r['relative_excess_risk'] for r in centers]
            axis.plot(x, y, color=color, marker=marker, markersize=7, markeredgecolor='white',
                      markeredgewidth=0.65, linewidth=0.8, label=variant.label, zorder=3)
            if len(counts) > 1:
                labels.setdefault(axis, []).extend(centers)
        axis.set_xlabel('Inference time (ms per forecast)')
        axis.set_xscale('log' if log else 'linear')
        axis.grid(axis='y', color='0.91', linewidth=0.55, zorder=0)
        axis.margins(x=0.14, y=0.12)
        axis.legend(loc='upper center', bbox_to_anchor=(0.5, -0.24), ncol=3, columnspacing=0.65,
                    handlelength=0.85, handletextpad=0.3, fontsize=7.7)
    axes[0, 0].set_ylim(0, 1.1 * max(1, max(r['relative_excess_risk'] for r in plotted)))
    if not log and axes[0, 0].get_xlim()[0] < 0:
        axes[0, 0].set_xlim(left=0)
    axes[0, 0].set_ylabel('Excess conditional risk\nrelative to Standard')
    handles = [Line2D([], [], marker='o', color='0.45', markersize=4, alpha=0.4, linestyle='none', label='Noise level'),
               Line2D([], [], marker='o', color='0.25', markersize=6, linestyle='none', label='Mean across levels'),
               Line2D([], [], color='0.45', linestyle='--', linewidth=0.8, label='Standard')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.06), ncol=3,
               handlelength=1.4, columnspacing=1.3)
    scope = ''
    if 'oracle' in methods:
        scope = '  ·  Oracle posterior ' + ('constructed' if include_posterior else 'prepared')
    hardware = protocol['accelerator'] or protocol['device'].upper()
    if protocol['device'] == 'mps':
        hardware += ' GPU'
    fig.text(0.5, 0.04, f"{hardware}  ·  Batch {protocol['batch_size']}{scope}",
             ha='center', fontsize=8, color='0.3')
    fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=1.4)
    if labels:
        fig.canvas.draw()
        for axis, centers in labels.items():
            _label_counts(axis, centers)
    return fig


def _label_counts(axis, centers):
    """Place count labels clear of the mean markers and previously placed labels."""
    renderer = axis.figure.canvas.get_renderer()
    radius = renderer.points_to_pixels(4)
    occupied = []
    for r in centers:
        x, y = axis.transData.transform((r['ms_per_forecast'], r['relative_excess_risk']))
        occupied.append(Bbox.from_extents(x - radius, y - radius, x + radius, y + radius))
    offsets = [(x, y) for y in (8, -10, 18, -20, 28, -30) for x in (0, 12, -12, 24, -24)]
    for r in centers:
        if r['eval_candidates'] is None:
            continue
        xy = r['ms_per_forecast'], r['relative_excess_risk']
        color = STYLE[r['marginalisation']][0]
        for dx, dy in offsets:
            label = axis.annotate(f"$K={r['eval_candidates']}$", xy, xytext=(dx, dy), textcoords='offset points',
                                  ha='center', va='center', fontsize=7, color=color)
            box = label.get_window_extent(renderer).padded(1)
            if axis.bbox.contains(*box.min) and axis.bbox.contains(*box.max) and not box.count_overlaps(occupied):
                break
            if (dx, dy) != offsets[-1]:
                label.remove()
        occupied.append(box)
        if abs(dx) + abs(dy) > 12:
            axis.annotate('', xy, xytext=(dx, dy), textcoords='offset points',
                          arrowprops={'arrowstyle': '-', 'color': color, 'lw': 0.45, 'shrinkA': 5, 'shrinkB': 4})


def plot_cost_risk(paths, output, methods=None, candidates=None, include_posterior=False,
                   min_standard_excess=MIN_STANDARD_EXCESS, cost_scale='auto'):
    rows, methods, protocol = summarize_cost_risk(paths, methods, candidates, include_posterior, min_standard_excess)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    stem = 'cost_risk_with_posterior' if include_posterior and 'oracle' in methods else 'cost_risk'
    with plt.rc_context(PAPER_STYLE):
        figure = make_figure(rows, methods, protocol, include_posterior, cost_scale)
        try:
            for ext in ('pdf', 'png'):
                figure.savefig(output / f'{stem}.{ext}', bbox_inches='tight')
        finally:
            plt.close(figure)
    for row in rows:
        row.update(benchmark_device=protocol['accelerator'] or protocol['device'], batch_size=protocol['batch_size'],
                   min_standard_excess=min_standard_excess)
        if row.get('method') == 'oracle':
            row['posterior_construction_timed'] = include_posterior
    with (output / f'{stem}.csv').open('w', newline='', encoding='utf-8') as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, nargs='+', default=[Path('results/noisy_sine_forecasting/default')],
                        help='Completed run directories or results.json files. Standard can come from a separate run.')
    parser.add_argument('--output', type=Path, default=Path('visualization/plots/noisy_sine_forecasting/default'))
    parser.add_argument('--methods', nargs='+', choices=METHODS, help='Defaults to the measured methods.')
    parser.add_argument('--candidates', type=int, nargs='+', help='Evaluation candidate counts. Defaults to all available.')
    parser.add_argument('--cost-include-posterior', action='store_true', help='Use oracle timings with posterior construction.')
    parser.add_argument('--min-standard-excess', type=float, default=MIN_STANDARD_EXCESS,
                        help='Exclude levels with Standard excess / signal power at or below this threshold.')
    parser.add_argument('--cost-scale', choices=('auto', 'linear', 'log'), default='auto')
    args = parser.parse_args()
    plot_cost_risk(args.results, args.output, args.methods, args.candidates, args.cost_include_posterior,
                   args.min_standard_excess, args.cost_scale)
    print(f'Saved cost–risk figures (PDF/PNG) and summary CSV to {args.output}.')


if __name__ == '__main__':
    main()

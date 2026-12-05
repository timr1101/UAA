"""Merge compatible experiment outputs without counting a training run twice."""

import json
from pathlib import Path

import numpy as np

from .methods import LEARNED_METHODS, Variant

RESULT_FORMAT_VERSION = 2


def comparison_spec(config):
    """Settings that must agree when pooling seeds or noise levels.

    Paths, hardware, noise grids, seed lists, and numerical refinement limits may
    differ. Dataset sampling, splits, architectures, and training protocols must agree.
    """
    manifest = config['dataset_manifest']
    excluded = {'data', 'output', 'force', 'cache_dir', 'device', 'threads', 'seeds', 'methods', 'marginalisation',
                'level_indices', 'variants', 'evaluation_split',
                'calibrate', 'cache_only', 'order', 'max_order', 'max_nodes', 'rtol', 'atol', 'measure_cost', 'track_posterior'}
    comparison = {
        'dataset': {name: manifest[name] for name in ('signal_spec', 'n_examples', 'frequency_seed', 'noise_seed')},
        'transformer': config['transformer'],
        'experiment': {key: value for key, value in config['arguments'].items()
                       if key not in excluded and not key.startswith(('conditional_', 'auxiliary_', 'cost_', 'posterior_'))},
    }
    if config['arguments'].get('evaluation_split') == 'validation':
        comparison['experiment']['evaluation_split'] = 'validation'
    learned = {Variant.from_record(v).key: (config['conditional_sampler'] | {'auxiliary': config['auxiliary']}
                                           if v['method'] == 'auxiliary' else config['conditional_sampler'])
               for v in config.get('variants', ()) if v['method'] in LEARNED_METHODS}
    if learned:
        comparison['method_configs'] = learned
    return comparison


def merge_results(paths):
    """Load completed runs, validate comparability, and coalesce identical overlaps.

    Older result files get their comparison settings from the adjacent config.json.
    A single standalone file remains supported without comparison metadata.
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]
    paths = list(dict.fromkeys(Path(path).resolve() for path in paths))
    if not paths:
        raise ValueError('Supply at least one results file.')
    records, reference, method_configs = {}, None, {}
    for path in paths:
        payload = json.loads(path.read_text(encoding='utf-8'))
        if not payload.get('complete'):
            raise ValueError(f'Experiment is incomplete: {path}')
        comparison = payload.get('comparison')
        if comparison is None and (path.parent / 'config.json').exists():
            comparison = comparison_spec(json.loads((path.parent / 'config.json').read_text(encoding='utf-8')))
        if len(paths) > 1 and comparison is None:
            raise ValueError(f'Missing comparison metadata for {path}. Keep its original config.json alongside it.')
        if comparison is not None:
            comparison = dict(comparison)
            # Historical runs predicted a single noisy target.
            dataset_settings = comparison.get('dataset')
            if isinstance(dataset_settings, dict) and 'signal_spec' in dataset_settings:
                signal_spec = dataset_settings['signal_spec']
                signal_spec.setdefault('forecast_horizon', 1)
                signal_spec.setdefault('noisy_targets', True)
            for method, settings in comparison.pop('method_configs', {}).items():
                auxiliary = settings.get('auxiliary')
                if isinstance(auxiliary, dict) and auxiliary.get('spread_factor') is None:
                    auxiliary.pop('spread_factor', None)
                if method in method_configs and settings != method_configs[method]:
                    raise ValueError(f'Incompatible sampler settings for {method}: {path}')
                method_configs[method] = settings
        if reference is not None and comparison != reference:
            raise ValueError(f'Incompatible datasets, splits, or model/training settings: {path}')
        reference = comparison
        for original in payload['records']:
            row = dict(original)
            sigma = float(row['sigma'])
            variance = float(row.get('noise_variance', sigma ** 2))
            if (not np.isfinite(sigma) or sigma < 0 or not np.isfinite(variance) or variance < 0
                    or not np.isclose(variance, sigma ** 2, rtol=1e-12, atol=0)):
                raise ValueError(f'Inconsistent noise metadata in {path}')
            # Ignore only floating-point roundoff from squaring/square-rooting a grid.
            variance = float(format(variance, '.15g'))
            row.update(noise_variance=variance, sigma=float(np.sqrt(variance)))
            variant = Variant.from_record(row)
            key = (variance, variant, row['seed'])
            if key in records:
                previous = records[key]
                for name in ('mse', 'conditional_risk', 'reference_power', 'n_test', 'n_validation', 'bayes_risk'):
                    if (name in previous) != (name in row) or (
                            name in row and not np.isclose(previous[name], row[name], rtol=1e-9, atol=1e-12)):
                        raise ValueError(f'Conflicting duplicate for variance={variance}, method={variant.label}, '
                                         f'seed={row["seed"]} in {path}. Check evaluation data and posterior settings.')
                continue
            records[key] = row
    if method_configs:
        reference = {**reference, 'method_configs': method_configs}
    return {'format_version': RESULT_FORMAT_VERSION, 'complete': True, 'comparison': reference,
            'sources': [str(path) for path in paths], 'records': list(records.values())}

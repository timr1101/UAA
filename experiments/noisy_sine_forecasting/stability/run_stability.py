"""Stability of trained forecasters under repeated noise on the same clean signal.

Implements the proposal's stability criterion: for a fixed clean context x, draw
R fresh noisy realizations y^(r) = x + sigma * z^(r) and study the distribution of
f(y^(r)). Requires a completed ``run_experiment`` output (checkpoints, splits, and
config) and leaves it unchanged. Only test-split signals are used.

For uncertainty-aware models, a prediction also varies with the Monte Carlo
sampler for a fixed input. With K evaluation repeats per realization, the law of
total variance separates the two sources:

    total variance        = mean over repeats of the across-realization variance
    Monte Carlo variance  = mean over realizations of the across-repeat variance
    noise-induced variance = variance across realizations of the repeat mean,
                             minus (Monte Carlo variance) / K  (unbiased)

The Bayes reference is the context-only posterior mean for each realization.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..dataset import Dataset, clear_generated_files, file_digest, level_entries, observe_windows, write_json
from ..evaluation import build_cache
from ..methods import BAYES, MARGINALISATIONS, METHODS, TRAINABLE_VARIANTS, Variant, select_variants
from ..results import RESULT_FORMAT_VERSION, comparison_spec
from ..forecasters import load_model, predict

STABILITY_FORMAT_VERSION = 1
# Settings that must agree before stability runs are pooled; see results.comparison_spec.
STABILITY_SETTINGS = ('n_examples', 'n_realizations', 'noise_seed', 'sampling_seed')


def derived_seed(*coordinates):
    """Independent integer seed for a tuple of run coordinates (no additive collisions)."""
    root, *spawn_key = coordinates
    return int(np.random.SeedSequence(root, spawn_key=tuple(spawn_key)).generate_state(1, dtype=np.uint64)[0])


def stability_dataset(source, ids, n_realizations, noise_seed, path):
    """Write R fresh noisy copies of each selected clean signal in the Dataset format.

    Row ``i * R + r`` holds realization r of example ``ids[i]``. Standardized noise
    draws depend only on the seed, so they are paired across noise levels.
    """
    sigma = source.metadata['sigma']
    clean = np.repeat(source.clean[ids], n_realizations, axis=0)
    observations = observe_windows(clean, source.spec.noise_variances(sigma), noise_seed)
    count = len(ids) * n_realizations
    metadata = {**source.metadata, 'n_examples': count,
                'stability': {'format_version': STABILITY_FORMAT_VERSION,
                              'source_dataset': source.path.name,
                              'source_sha256': file_digest(source.path),
                              'source_example_ids': [int(i) for i in ids],
                              'n_realizations': n_realizations, 'noise_seed': noise_seed}}
    np.savez_compressed(path, observations=observations, clean=clean,
                        frequencies=np.repeat(source.frequencies[ids], n_realizations, axis=0),
                        metadata=json.dumps(metadata))
    return Dataset.load(path)


def stability_metrics(predictions, clean_targets, posterior_means):
    """Average stepwise metrics for [repeat, example, realization, forecast step] predictions.

    Single-step inputs can omit the final axis.
    """
    predictions = np.asarray(predictions, dtype=np.float64)
    repeats, _, realizations = predictions.shape[:3]
    if realizations < 2:
        raise ValueError('Stability needs at least two noise realizations.')
    across_noise = predictions.var(axis=2, ddof=1)
    mc = predictions.var(axis=0, ddof=1) if repeats > 1 else np.zeros(predictions.shape[1:])
    repeat_mean = predictions.mean(axis=0)
    noise_induced = repeat_mean.var(axis=1, ddof=1) - mc.mean(axis=1) / repeats
    errors = predictions - np.asarray(clean_targets)[None, :, None]
    bias = repeat_mean.mean(axis=1) - clean_targets
    return {
        'total_variance': float(across_noise.mean()),
        'noise_induced_variance': float(noise_induced.mean()),
        'monte_carlo_variance': float(mc.mean()),
        'squared_bias': float(np.mean(bias ** 2)),
        'clean_mse': float(np.mean(errors ** 2)),
        'deviation_from_bayes': float(np.mean((predictions - posterior_means[None]) ** 2)),
        'mean_prediction_std': float(np.sqrt(across_noise).mean()),
    }, noise_induced


def parser():
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument('--run', type=Path, default=Path('results/noisy_sine_forecasting/default'),
                        help='Completed run_experiment output directory.')
    result.add_argument('--data', type=Path, help='Dataset sweep; defaults to the one recorded in the run.')
    result.add_argument('--output', type=Path, default=Path('results/noisy_sine_forecasting/stability/default'))
    result.add_argument('--force', action='store_true', help='Replace existing stability outputs. Reuse valid posterior caches.')
    result.add_argument('--cache-dir', type=Path, default=Path('results/noisy_sine_forecasting/posterior_cache'))
    result.add_argument('--n-examples', type=int, default=64, help='Test signals to hold fixed (taken from the test split).')
    result.add_argument('--n-realizations', type=int, default=16, help='Noise realizations R per clean signal.')
    result.add_argument('--noise-seed', type=int, default=1000)
    result.add_argument('--sampling-seed', type=int, default=2000)
    result.add_argument('--eval-samples', type=int, help='Monte Carlo samples; defaults to the run setting.')
    result.add_argument('--eval-repeats', type=int, help='Repeats per realization; defaults to the run setting.')
    result.add_argument('--methods', nargs='+', choices=METHODS,
                        help='Defaults to the methods selected in the training run.')
    result.add_argument('--marginalisation', nargs='+', choices=MARGINALISATIONS,
                        help='Filter the positions present in the training run.')
    result.add_argument('--batch-size', type=int, default=256)
    result.add_argument('--device', default='cpu')
    result.add_argument('--threads', type=int, default=1)
    return result


def main():
    args = parser().parse_args()
    config = json.loads((args.run / 'config.json').read_text(encoding='utf-8'))
    run_args = config['arguments']
    training = json.loads((args.run / 'results.json').read_text(encoding='utf-8'))
    if not training.get('complete'):
        raise ValueError('The training run is incomplete.')
    trained = [row for row in training['records'] if row['method'] != 'bayes']
    variants = select_variants(trained, args.methods, args.marginalisation)
    eval_samples = args.eval_samples or run_args['eval_samples']
    eval_repeats = args.eval_repeats or run_args['eval_repeats']
    for name, value in (('n_examples', args.n_examples), ('batch_size', args.batch_size),
                        ('threads', args.threads), ('eval_samples', eval_samples), ('eval_repeats', eval_repeats)):
        if value < 1:
            raise ValueError(f'{name} must be positive.')
    if args.n_realizations < 2:
        raise ValueError('n_realizations must be at least two.')
    if not args.force and args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Stability output already contains files. Use --force to replace it.')
    torch.set_num_threads(args.threads)

    data_dir = args.data or Path(run_args['data'])
    manifest = json.loads((data_dir / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['pairing_id'] != config['dataset_manifest']['pairing_id']:
        raise ValueError('Dataset sweep does not match the training run.')
    test_ids = np.load(args.run / 'splits.npz')['test']
    ids = test_ids[:min(args.n_examples, len(test_ids))]
    settings = {name: run_args[name] for name in ('order', 'max_order', 'rtol', 'atol', 'max_nodes')}

    args.output.mkdir(parents=True, exist_ok=True)
    if args.force:
        clear_generated_files(args.output, ['config.json', 'results.json', 'sigma_[0-9]*/realizations.npz',
                                            'sigma_[0-9]*/bayes.npz']
                              + [f'sigma_[0-9]*/{key}_seed_[0-9]*.npz' for key in TRAINABLE_VARIANTS])
    # Older runs lack a stored comparison block; derive it from their config as merge_results does.
    comparison = training.get('comparison') or comparison_spec(config)
    comparison = {**comparison, 'stability': {**{name: getattr(args, name) for name in STABILITY_SETTINGS},
                                              'eval_samples': eval_samples, 'eval_repeats': eval_repeats}}
    write_json(args.output / 'config.json', {
        'format_version': RESULT_FORMAT_VERSION, 'variants': [v._asdict() for v in variants],
        'arguments': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        'run': str(args.run), 'eval_samples': eval_samples, 'eval_repeats': eval_repeats,
        'example_ids': ids.tolist(), 'comparison': comparison})

    def save(records, complete):
        write_json(args.output / 'results.json', {'format_version': RESULT_FORMAT_VERSION,
                                                  'comparison': comparison, 'records': records,
                                                  'complete': complete})

    save([], False)

    records = []
    for index, entry in level_entries(config['dataset_manifest'], run_args.get('level_indices')):
        source_path = data_dir / entry['path']
        if file_digest(source_path) != entry['sha256']:
            raise ValueError(f'Dataset checksum mismatch: {source_path}')
        source = Dataset.load(source_path)
        sigma = source.metadata['sigma']
        if sigma == 0:
            print('Sigma=0: skipped (noise-free inputs give zero variance by construction).', flush=True)
            continue
        sigma_dir = args.output / f'sigma_{index:03d}'
        sigma_dir.mkdir(exist_ok=True)
        print(f'Sigma={sigma:g}: {len(ids)} signals x {args.n_realizations} realizations', flush=True)
        dataset = stability_dataset(source, ids, args.n_realizations, args.noise_seed, sigma_dir / 'realizations.npz')
        cache = build_cache(dataset, args.cache_dir, settings)
        shape = (len(ids), args.n_realizations, source.spec.forecast_horizon)
        rows = np.arange(len(dataset.observations))
        clean_targets = source.clean_targets[ids]
        posterior_means = cache.mean.reshape(shape)
        common = {'sigma': sigma, 'noise_variance': sigma ** 2,
                  'reference_power': source.spec.reference_power,
                  'n_examples': len(ids), 'n_realizations': args.n_realizations}

        metrics, per_example = stability_metrics(posterior_means[None], clean_targets, posterior_means)
        records.append({**common, **BAYES._asdict(), 'seed': None, 'eval_repeats': 1, **metrics})
        np.savez_compressed(sigma_dir / 'bayes.npz', example_ids=ids, clean_targets=clean_targets,
                            predictions=posterior_means[None], posterior_means=posterior_means,
                            posterior_variances=cache.variance.reshape(shape),
                            noise_induced_variance=per_example)

        run_sigma_dir = args.run / f'sigma_{index:03d}'
        for row in trained:
            variant = Variant.from_record(row)
            if variant not in variants or row['sigma'] != sigma:
                continue
            checkpoint_key = row.get('reused_from') or variant.key
            checkpoint = run_sigma_dir / f'{checkpoint_key}_seed_{row["seed"]}.pt'
            model, payload = load_model(checkpoint, dataset, cache, args.sampling_seed, args.device)
            if Variant.from_record(payload).key != checkpoint_key or payload['seed'] != row['seed']:
                raise ValueError(f'Checkpoint method, position, or seed does not match its result: {checkpoint}')
            if entry['sha256'] != payload['dataset_sha256']:
                raise ValueError(f'{checkpoint} was trained on a different dataset.')
            print(f'  Evaluating {variant.label}, seed={payload["seed"]}', flush=True)
            predictions = predict(model, dataset, rows, args.batch_size, eval_samples, eval_repeats,
                                  derived_seed(args.sampling_seed, payload['seed'], index), args.device)
            predictions = predictions.reshape(len(predictions), *shape)
            metrics, per_example = stability_metrics(predictions, clean_targets, posterior_means)
            records.append({**common, **variant._asdict(), 'seed': payload['seed'],
                            'eval_repeats': len(predictions), 'checkpoint_sha256': file_digest(checkpoint),
                            **metrics})
            np.savez_compressed(sigma_dir / f'{variant.key}_seed_{payload["seed"]}.npz', example_ids=ids,
                                clean_targets=clean_targets, predictions=predictions,
                                noise_induced_variance=per_example)
            save(records, False)  # Incremental results survive later failures.
    save(records, True)
    print(f'Saved stability results to {args.output}', flush=True)


if __name__ == '__main__':
    main()

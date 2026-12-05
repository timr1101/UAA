"""Train matched baselines on a paired sigma sweep and save per-example results."""

import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np
import torch

from models.samplers import ConditionalResidualConfig
from models.toy_models import AuxiliaryConfig, TransformerConfig

from .dataset import Dataset, clear_generated_files, file_digest, level_entries, write_json
from .evaluation import build_cache, forecast_metrics
from .forecasters import make_model, metadata_for, predict, uses_standard
from .inference_cost import COST_FILE, add_cost_arguments, benchmark_batches, cost_device, measure_run
from .methods import ALL_VARIANTS, BASE_METHODS, BAYES, LEARNED_METHODS, MARGINALISATIONS, METHODS, STANDARD, TRAINABLE_VARIANTS, variants_for
from .posterior_tracking import PosteriorTracker, add_tracking_arguments, tracking_subsets, transport_solver
from .results import RESULT_FORMAT_VERSION, comparison_spec


def conditional_config(args):
    return ConditionalResidualConfig(**{name: getattr(args, 'conditional_' + name)
                                        for name in ConditionalResidualConfig.__dataclass_fields__})


def auxiliary_config(args):
    return AuxiliaryConfig(**{name: getattr(args, 'auxiliary_' + name) for name in AuxiliaryConfig.__dataclass_fields__})


def training_groups(variants, sigma):
    """Choose one checkpoint for variants that have identical inputs and architecture."""
    groups = {}
    for variant in variants:
        key = STANDARD if uses_standard(variant, sigma) else variant
        groups.setdefault(key, []).append(variant)
    return [(key if key in group else group[0], group) for key, group in groups.items()]


def split_indices(count, seed, validation_fraction, test_fraction):
    if not (0 < validation_fraction < 1 and 0 < test_fraction < 1
            and validation_fraction + test_fraction < 1):
        raise ValueError('Validation/test fractions must be positive and sum to less than one.')
    n_validation, n_test = int(count * validation_fraction), int(count * test_fraction)
    if min(n_validation, n_test, count - n_validation - n_test) < 1:
        raise ValueError('Dataset is too small for the requested split.')
    order = np.random.default_rng(seed).permutation(count)
    return {'test': order[:n_test], 'validation': order[n_test:n_test + n_validation],
            'train': order[n_test + n_validation:]}


def train_model(model, dataset, splits, args, seed, device, tracker=None):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    shuffle_rng = np.random.default_rng(args.shuffle_seed + seed)
    auxiliary = getattr(model, 'auxiliary_config', None)
    if auxiliary:
        random_device = device if torch.device(device).type == 'cuda' else 'cpu'
        mask_rng = torch.Generator(device=random_device).manual_seed(args.sampling_seed + seed + 8191)
    best_loss, best_state, best_epoch, stale = np.inf, None, 0, 0
    history = []
    started = time.perf_counter()
    if tracker is not None:
        tracker.record(0, model)
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = shuffle_rng.permutation(splits['train'])
        total = 0.0
        for start in range(0, len(order), args.batch_size):
            rows = order[start:start + args.batch_size]
            y = torch.as_tensor(dataset.contexts[rows], dtype=torch.float32, device=device)
            target = torch.as_tensor(dataset.targets[rows], dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(y, metadata_for(dataset, rows, device))
            forecast_loss = torch.nn.functional.mse_loss(prediction, target)
            loss = forecast_loss
            if auxiliary:
                likelihood, _ = model.auxiliary_loss(y, target, mask_rng)
                loss = likelihood if epoch <= auxiliary.pretrain_epochs else forecast_loss + auxiliary.weight * likelihood
            if not torch.isfinite(loss):
                raise RuntimeError('Training loss is not finite.')
            loss.backward()
            optimizer.step()
            total += forecast_loss.item() * len(rows)
        validation = predict(model, dataset, splits['validation'], args.batch_size,
                             args.eval_samples, 1, args.sampling_seed + seed + 100000, device)
        validation_loss = float(np.mean((validation - dataset.targets[splits['validation']]) ** 2))
        if not np.isfinite(validation_loss):
            raise RuntimeError('Validation loss is not finite.')
        history.append({'epoch': epoch, 'train_mse': total / len(order), 'validation_mse': validation_loss})
        if auxiliary is None or epoch > auxiliary.pretrain_epochs:
            if validation_loss < best_loss - args.min_delta:
                best_loss, best_epoch, stale = validation_loss, epoch, 0
                best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            else:
                stale += 1
        if epoch == 1 or epoch % 10 == 0 or stale >= args.patience:
            print(f'    Epoch {epoch}: train={total / len(order):.5g}, validation={validation_loss:.5g}', flush=True)
        if tracker is not None and (epoch == 1 or epoch % args.posterior_every == 0
                                    or epoch == args.epochs or stale >= args.patience):
            tracker.record(epoch, model)
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    training = {'best_epoch': best_epoch, 'best_validation_mse': best_loss, 'epochs': len(history), 'history': history}
    diagnostic_seconds = 0.
    if tracker is not None:
        tracker.record(best_epoch, model)
        diagnostic_seconds = training['posterior_tracking_seconds'] = tracker.seconds
    training['training_seconds'] = time.perf_counter() - started - diagnostic_seconds
    return training, best_state


def calibrate(dataset, config, settings, args, device, variants):
    count = min(args.calibrate, len(dataset.observations))
    # A fresh temporary cache measures construction rather than a cache hit.
    import tempfile
    with tempfile.TemporaryDirectory(prefix='posterior-calibration-') as directory:
        cache = build_cache(dataset, directory, settings, limit=count)
        per_example = cache.metadata['build_seconds'] / count
        report = {'sigma': dataset.metadata['sigma'], 'examples': count,
                  'posterior_seconds_per_example': per_example,
                  'estimated_full_cache_seconds': per_example * len(dataset.observations), 'training_steps': {}}
        for variant, _ in training_groups(variants, dataset.metadata['sigma']):
            model = make_model(variant, config, dataset, cache, 0, 1, args.train_samples, device, conditional_config(args),
                               auxiliary_config(args))
            rows = np.arange(args.batch_size) % count
            y = torch.as_tensor(dataset.contexts[rows], dtype=torch.float32, device=device)
            target = torch.as_tensor(dataset.targets[rows], dtype=torch.float32, device=device)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
            def step():
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.mse_loss(model(y, metadata_for(dataset, rows, device)), target)
                if getattr(model, 'auxiliary_config', None):
                    likelihood, _ = model.auxiliary_loss(y, target)
                    loss = loss + model.auxiliary_config.weight * likelihood
                loss.backward()
                optimizer.step()
                if torch.device(device).type == 'cuda':
                    torch.cuda.synchronize()
            step()
            started = time.perf_counter()
            for _ in range(3):
                step()
            report['training_steps'][variant.key] = {'batch_size': args.batch_size,
                                                     'seconds_per_step': (time.perf_counter() - started) / 3}
            started = time.perf_counter()
            predict(model, dataset, rows, args.batch_size, args.eval_samples, 1, 10, device)
            report['training_steps'][variant.key]['validation_seconds_per_batch'] = time.perf_counter() - started
    print(json.dumps(report, indent=2), flush=True)
    return report


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--data', type=Path, help='Dataset sweep. With --cost-only, defaults to the saved run setting.')
    result.add_argument('--level-indices', type=int, nargs='+', metavar='INDEX',
                        help='Zero-based manifest indices to run (default: all levels).')
    result.add_argument('--output', type=Path, default=Path('results/noisy_sine_forecasting/default'))
    result.add_argument('--force', action='store_true', help='Replace existing run outputs. Reuse valid posterior caches.')
    result.add_argument('--cache-dir', type=Path, default=Path('results/noisy_sine_forecasting/posterior_cache'))
    result.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    result.add_argument('--methods', nargs='+', choices=METHODS,
                        help='Forecasting methods to train (default: Standard, Gaussian, Oracle and Conditional).')
    result.add_argument('--marginalisation', nargs='+', choices=MARGINALISATIONS,
                        help='Where to average candidates for each selected sampler (default: uaa).')
    result.add_argument('--variants', nargs='+', choices=tuple(TRAINABLE_VARIANTS), metavar='VARIANT',
                        help='Exact variant keys instead of --methods and --marginalisation, e.g. standard gaussian_uaa oracle_full.')
    result.add_argument('--split-seed', type=int, default=44)
    result.add_argument('--shuffle-seed', type=int, default=45)
    result.add_argument('--sampling-seed', type=int, default=46)
    result.add_argument('--validation-fraction', type=float, default=0.15)
    result.add_argument('--test-fraction', type=float, default=0.2)
    result.add_argument('--evaluation-split', choices=('test', 'validation'),
                        help='Split for saved predictions and timing batches. Defaults to test for new runs.')
    result.add_argument('--epochs', type=int, default=100)
    result.add_argument('--patience', type=int, default=15)
    result.add_argument('--min-delta', type=float, default=0.0)
    result.add_argument('--batch-size', type=int, default=64)
    result.add_argument('--learning-rate', type=float, default=0.001)
    result.add_argument('--weight-decay', type=float, default=0.0)
    result.add_argument('--train-samples', type=int, default=8)
    result.add_argument('--eval-samples', type=int, default=64)
    result.add_argument('--eval-repeats', type=int, default=3)
    sampler = result.add_argument_group('conditional residual sampler')
    sampler.add_argument('--conditional-candidates', dest='conditional_n_candidates', type=int, default=4)
    sampler.add_argument('--conditional-basis', dest='conditional_n_basis', type=int, default=3)
    sampler.add_argument('--conditional-conv-channels', type=int, nargs='+', default=[64, 64],
                         help='One filter count per backbone layer, setting both depth and widths.')
    sampler.add_argument('--conditional-conv-kernels', dest='conditional_conv_kernel_sizes',
                         type=int, nargs='+', default=[3], help='One shared kernel width or one per backbone layer.')
    sampler.add_argument('--conditional-pattern-kernel', dest='conditional_pattern_kernel_size', type=int, default=1)
    sampler.add_argument('--conditional-activation', choices=('gelu', 'relu', 'silu', 'tanh'), default='gelu')
    sampler.add_argument('--conditional-pooling', choices=('mean', 'flatten'), default='mean')
    sampler.add_argument('--conditional-mlp-hidden-dims', type=int, nargs='*', default=[64],
                         help='One width per shared MLP hidden layer. An empty list uses linear heads directly.')
    sampler.add_argument('--conditional-init-scale', type=float, default=0.02)
    supervision = result.add_argument_group('auxiliary sampler supervision')
    supervision.add_argument('--auxiliary-weight', type=float, default=.1)
    supervision.add_argument('--auxiliary-mask-fraction', type=float, default=.1)
    supervision.add_argument('--auxiliary-rank', type=int, default=0)
    supervision.add_argument('--auxiliary-pretrain-epochs', type=int, default=0)
    add_tracking_arguments(result)
    result.add_argument('--device', default='cpu', help='PyTorch device, e.g. cpu or cuda:0.')
    result.add_argument('--threads', type=int, default=1, help='CPU threads; small models often favor few threads.')
    result.add_argument('--order', type=int, default=64)
    result.add_argument('--max-order', type=int, default=2048)
    result.add_argument('--rtol', type=float, default=1e-5)
    result.add_argument('--atol', type=float, default=1e-8)
    result.add_argument('--max-nodes', type=int, default=1000000)
    result.add_argument('--cache-only', action='store_true')
    result.add_argument('--calibrate', type=int, default=0, metavar='N', help='Time N contexts and training steps, then exit.')
    result.add_argument('--d-model', type=int, default=64)
    result.add_argument('--n-heads', type=int, default=1)
    result.add_argument('--n-layers', type=int, default=2)
    result.add_argument('--norm-type', choices=('rmsnorm', 'layernorm'), default='rmsnorm')
    result.add_argument('--norm-first', action=argparse.BooleanOptionalAction, default=True)
    result.add_argument('--norm-eps', type=float, default=1e-5)
    result.add_argument('--ffn-dim', type=int)
    result.add_argument('--activation', choices=('gelu', 'relu'), default='gelu')
    result.add_argument('--positional-encoding-base', type=float, default=10000.0)
    result.add_argument('--readout', choices=('flatten', 'mean', 'last'), default='flatten')
    result.add_argument('--head-hidden-dims', type=int, nargs='*', default=[])
    result.add_argument('--dropout', type=float, default=0.0)
    result.add_argument('--final-norm', action=argparse.BooleanOptionalAction, default=True)
    add_cost_arguments(result)
    return result


def main():
    args = parser().parse_args()
    cost_only = args.cost_only is not None
    if args.variants and (args.methods or args.marginalisation or len(set(args.variants)) != len(args.variants)):
        raise ValueError('Select distinct --variants without --methods or --marginalisation.')
    if args.posterior_every < 1:
        raise ValueError('--posterior-every must be positive.')
    if args.posterior_marginalisation and not args.track_posterior:
        raise ValueError('Select --track-posterior to restrict tracked marginalisation positions.')
    if args.track_posterior and (args.cache_only or cost_only or args.calibrate):
        raise ValueError('--track-posterior requires training the conditional method.')
    benchmark_device = None
    if args.measure_cost or cost_only:
        if args.cache_only or args.calibrate:
            raise ValueError('Inference cost requires trained checkpoints. Use a training run or --cost-only.')
        benchmark_device = cost_device(args.cost_device)
    elif args.cost_include_posterior or args.cost_samples:
        raise ValueError('Cost options require --measure-cost or --cost-only.')
    if args.threads < 1:
        raise ValueError('threads must be positive.')
    torch.set_num_threads(args.threads)
    if not cost_only:
        run_training(args)
    if benchmark_device is not None:
        runs = dict.fromkeys(path.resolve() for path in (args.cost_only or [args.output]))
        prepared_posteriors = {} if len(runs) > 1 else None
        for run in runs:
            measure_run(args, benchmark_device, run=run, prepared_posteriors=prepared_posteriors)


def run_training(args):
    args.data = args.data or Path('data/datasets/noisy_sine_forecasting/default')
    args.evaluation_split = args.evaluation_split or 'test'
    if args.variants is None:
        args.methods = args.methods or list(BASE_METHODS)
        args.marginalisation = args.marginalisation or ['uaa']
        if len(set(args.methods)) != len(args.methods) or len(set(args.marginalisation)) != len(args.marginalisation):
            raise ValueError('Methods and marginalisation positions must be distinct.')
        variants = variants_for(args.methods, args.marginalisation)
    else:
        variants = [TRAINABLE_VARIANTS[key] for key in args.variants]
    if args.track_posterior and all(variant.method not in LEARNED_METHODS for variant in variants):
        raise ValueError('--track-posterior requires training the conditional or auxiliary method.')
    if args.posterior_marginalisation and (not args.track_posterior or
            set(args.posterior_marginalisation) - {v.marginalisation for v in variants if v.method in LEARNED_METHODS}):
        raise ValueError('Select trained learned-sampler positions together with --track-posterior.')
    for name in ('epochs', 'patience', 'batch_size', 'train_samples', 'eval_samples', 'eval_repeats'):
        if getattr(args, name) < 1:
            raise ValueError(f'{name} must be positive.')
    if args.calibrate < 0 or args.min_delta < 0 or not np.isfinite(args.min_delta):
        raise ValueError('calibrate and min_delta must be nonnegative.')
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0 or not np.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ValueError('Require finite learning_rate > 0 and weight_decay >= 0.')
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        raise ValueError('Training seeds must be distinct and nonnegative.')
    if min(args.split_seed, args.shuffle_seed, args.sampling_seed) < 0:
        raise ValueError('Random seeds must be nonnegative.')
    sampler_config = conditional_config(args)
    auxiliary = auxiliary_config(args)
    if auxiliary.pretrain_epochs >= args.epochs and any(v.method == 'auxiliary' for v in variants):
        raise ValueError('Auxiliary pretraining must leave at least one joint forecasting epoch.')
    manifest = json.loads((args.data / 'manifest.json').read_text(encoding='utf-8'))
    datasets = []
    for index, entry in level_entries(manifest, args.level_indices):
        path = args.data / entry['path']
        if file_digest(path) != entry['sha256']:
            raise ValueError(f'Dataset checksum mismatch: {path}')
        dataset = Dataset.load(path)
        if dataset.metadata['pairing_id'] != manifest['pairing_id']:
            raise ValueError('Datasets must belong to the same paired sweep.')
        datasets.append((index, dataset))
    first = datasets[0][1]
    config_names = set(TransformerConfig.__dataclass_fields__) - {'context_length', 'output_dim'}
    config = TransformerConfig(context_length=first.spec.context_length, output_dim=first.spec.forecast_horizon,
                               **{name: getattr(args, name) for name in config_names})
    settings = {name: getattr(args, name) for name in ('order', 'max_order', 'rtol', 'atol', 'max_nodes')}
    splits = split_indices(len(first.observations), args.split_seed, args.validation_fraction, args.test_fraction)
    ids = splits[args.evaluation_split]
    count_field = f'n_{args.evaluation_split}'
    subsets = None
    if args.track_posterior:
        transport_solver()
        subsets = tracking_subsets(splits, args.split_seed, args.posterior_train_samples, args.posterior_validation_samples)
    if args.measure_cost:
        benchmark_batches(ids, args, args.evaluation_split)
    if args.calibrate:
        for _, dataset in datasets:
            calibrate(dataset, config, settings, args, args.device, variants)
        return
    if not args.cache_only and not args.force and args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Run output already contains files. Use --force to replace it.')
    if not args.cache_only:
        args.output.mkdir(parents=True, exist_ok=True)
        if args.force:
            patterns = ['config.json', 'splits.npz', 'results.json', COST_FILE, 'sigma_[0-9]*/bayes.npz']
            patterns += [f'sigma_[0-9]*/{variant.key}_seed_[0-9]*.{extension}'
                         for variant in ALL_VARIANTS if variant != BAYES
                         for extension in ('pt', 'json', 'npz')]
            clear_generated_files(args.output, patterns)
        run_config = {
            'format_version': RESULT_FORMAT_VERSION, 'arguments': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            'variants': [variant._asdict() for variant in variants],
            'transformer': asdict(config), 'dataset_manifest': manifest,
            'conditional_sampler': asdict(sampler_config),
            'auxiliary': asdict(auxiliary),
            'versions': {'torch': torch.__version__, 'numpy': np.__version__},
            'interval_scope': 'Training seeds and finite Monte Carlo evaluation on a fixed dataset/split.'}
        if subsets is not None:
            run_config['versions']['pot'] = version('POT')
        write_json(args.output / 'config.json', run_config)
        comparison = comparison_spec(run_config)
        np.savez(args.output / 'splits.npz', **splits)
        write_json(args.output / 'results.json', {'format_version': RESULT_FORMAT_VERSION, 'comparison': comparison,
                                                'records': [], 'complete': False})
    records = []
    for dataset_index, dataset in datasets:
        sigma = dataset.metadata['sigma']
        print(f'Sigma={sigma:g}: preparing posterior cache', flush=True)
        cache = build_cache(dataset, args.cache_dir, settings)
        if args.cache_only:
            continue
        targets = dataset.targets[ids]
        mean, variance = cache.mean[ids], cache.variance[ids]
        target_noise_variance = dataset.target_noise_variance
        bayes_metrics, bayes_errors, bayes_risks = forecast_metrics(
            mean[None], targets, mean, variance, target_noise_variance)
        common = {'sigma': sigma, 'noise_variance': sigma ** 2, 'target_noise_variance': target_noise_variance,
                  'reference_power': dataset.spec.reference_power, 'dataset': dataset.path.name, count_field: len(ids)}
        records.append({**common, **BAYES._asdict(), 'seed': None, **bayes_metrics,
                        'primary_mse': bayes_metrics['mse']})
        sigma_dir = args.output / f'sigma_{dataset_index:03d}'
        sigma_dir.mkdir(exist_ok=True)
        np.savez_compressed(sigma_dir / 'bayes.npz', example_ids=ids, targets=targets,
                            posterior_mean=mean, posterior_variance=variance,
                            squared_errors=bayes_errors, conditional_risks=bayes_risks)
        for seed in args.seeds:
            for variant, group in training_groups(variants, sigma):
                print(f'  Training {variant.label}, seed={seed}', flush=True)
                model = make_model(variant, config, dataset, cache, seed, args.sampling_seed + seed,
                                   args.train_samples, args.device, sampler_config, auxiliary)
                tracker = (PosteriorTracker(dataset, cache, subsets, args.batch_size, args.device)
                           if subsets is not None and variant.method in LEARNED_METHODS and
                           (not args.posterior_marginalisation or variant.marginalisation in args.posterior_marginalisation)
                           else None)
                training, state = train_model(model, dataset, splits, args, seed, args.device, tracker)
                predictions = predict(model, dataset, ids, args.batch_size, args.eval_samples,
                                      args.eval_repeats, args.sampling_seed + seed + 200000, args.device)
                metrics, errors, risks = forecast_metrics(predictions, targets, mean, variance, target_noise_variance)
                record = {**common, **variant._asdict(), 'seed': seed, **metrics, 'primary_mse': metrics['mse'],
                          'best_epoch': training['best_epoch'], 'training_seconds': training['training_seconds'],
                          'reused_from': None}
                stem = sigma_dir / f'{variant.key}_seed_{seed}'
                if tracker is not None:
                    archive = stem.with_suffix('.posterior.npz')
                    tracker.save(archive)
                    record['posterior_tracking_file'] = str(archive.relative_to(args.output))
                records.append(record)
                torch.save({'model_state_dict': state, 'transformer_config': asdict(config), **variant._asdict(),
                            'conditional_sampler': asdict(sampler_config) if variant.method in LEARNED_METHODS else None,
                            'auxiliary': asdict(auxiliary) if variant.method == 'auxiliary' else None,
                            'seed': seed, 'dataset_sha256': file_digest(dataset.path),
                            'cache_identity': cache.metadata['identity'], 'train_samples': args.train_samples}, stem.with_suffix('.pt'))
                write_json(stem.with_suffix('.json'), {'metrics': record, 'training': training})
                np.savez_compressed(stem.with_suffix('.npz'), example_ids=ids, predictions=predictions,
                                    squared_errors=errors, conditional_risks=risks)
                records.extend({**record, **other._asdict(), 'reused_from': variant.key, 'training_seconds': 0.0}
                               for other in group if other != variant)
                # Incremental results survive failures in later methods/noise levels.
                write_json(args.output / 'results.json', {'format_version': RESULT_FORMAT_VERSION, 'comparison': comparison,
                                                        'records': records, 'complete': False})
    if not args.cache_only:
        write_json(args.output / 'results.json', {'format_version': RESULT_FORMAT_VERSION, 'comparison': comparison,
                                                'records': records, 'complete': True})
        print(f'Saved experiment results to {args.output}', flush=True)


if __name__ == '__main__':
    main()

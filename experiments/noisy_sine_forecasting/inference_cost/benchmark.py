"""Time one complete forecast per held-out context in synchronized, full batches."""

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import time

import numpy as np
import scipy
import torch

from models.toy_models import UncertaintyAwareTransformer

from ..dataset import Dataset, file_digest, level_entries
from ..evaluation import CachedOracleSampler, context_posterior, posterior_context_means
from ..forecasters import load_model, metadata_for, predict
from ..methods import Variant, select_variants


COST_FILE = 'inference_cost.json'


def add_cost_arguments(parser):
    group = parser.add_argument_group('inference cost')
    group.add_argument('--measure-cost', action='store_true', help='Benchmark the restored checkpoints after evaluation.')
    group.add_argument('--cost-only', type=Path, nargs='*', metavar='RUN',
                       help='Benchmark completed run directories serially. With no paths, use --output.')
    group.add_argument('--cost-include-posterior', action='store_true',
                       help='Also time oracle inference with fresh posterior construction.')
    group.add_argument('--cost-device', default='gpu', help='Benchmark device: gpu (CUDA or MPS), cuda:N, mps, or cpu.')
    group.add_argument('--cost-batch-size', type=int, default=64)
    group.add_argument('--cost-warmup', type=int, default=3, help='Untimed batches per checkpoint and scope.')
    group.add_argument('--cost-repeats', type=int, default=10, help='Timed batches per checkpoint and scope.')
    group.add_argument('--cost-seed', type=int, default=47, help='Seed for benchmark batches and sampler draws.')
    group.add_argument('--cost-samples', type=int, nargs='+', metavar='K',
                       help='Monte Carlo candidate counts to score and time on the same checkpoint. Defaults to --eval-samples.')


def cost_device(name):
    if name == 'gpu':
        if torch.cuda.is_available():
            name = 'cuda'
        elif torch.backends.mps.is_available():
            name = 'mps'
        else:
            raise ValueError('No GPU is available for the benchmark. Select --cost-device cpu to measure CPU inference.')
    device = torch.device(name)
    if device.type == 'cuda' and torch.cuda.is_available():
        index = torch.cuda.current_device() if device.index is None else device.index
        if index < torch.cuda.device_count():
            return torch.device('cuda', index)
    if device.type == 'mps' and torch.backends.mps.is_available() and device.index in (None, 0):
        return torch.device('mps')
    if device.type == 'cpu':
        return torch.device('cpu')
    raise ValueError(f'Unavailable or unsupported benchmark device: {name}')


def benchmark_batches(test_ids, args, evaluation_split='test'):
    if min(args.cost_batch_size, args.cost_warmup, args.cost_repeats) < 1 or args.cost_seed < 0:
        raise ValueError('Cost batch size, warmup and repeats must be positive, and the cost seed nonnegative.')
    if args.cost_batch_size > len(test_ids):
        raise ValueError(f'The {evaluation_split} split has {len(test_ids)} contexts. Reduce --cost-batch-size to fit a full batch.')
    if args.cost_samples and (min(args.cost_samples) < 1 or len(set(args.cost_samples)) != len(args.cost_samples)):
        raise ValueError('--cost-samples requires distinct positive candidate counts.')
    rng = np.random.default_rng(args.cost_seed)
    return [rng.choice(test_ids, args.cost_batch_size, replace=False)
            for _ in range(args.cost_warmup + args.cost_repeats)]


def _cpu_name():
    if platform.system() == 'Darwin':
        info = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True)
        if info.stdout.strip():
            return info.stdout.strip()
    if Path('/proc/cpuinfo').is_file():
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                return line.partition(':')[2].strip()
    return platform.processor() or platform.machine()


def benchmark_protocol(args, device, settings):
    cpu = _cpu_name()
    accelerator = None
    cores = None
    if device.type == 'cuda':
        accelerator = torch.cuda.get_device_name(device)
        cores = torch.cuda.get_device_properties(device).multi_processor_count
    elif device.type == 'mps':
        accelerator = torch.backends.mps.get_name() if hasattr(torch.backends.mps, 'get_name') else cpu
        if hasattr(torch.backends.mps, 'get_core_count'):
            cores = torch.backends.mps.get_core_count()
    blas = getattr(np.__config__, 'CONFIG', {}).get('Build Dependencies', {}).get('blas', {})
    return {
        'version': 1, 'device': str(device), 'processor': cpu, 'accelerator': accelerator, 'accelerator_cores': cores,
        'platform': platform.platform(), 'python': platform.python_version(),
        'torch': str(torch.__version__), 'numpy': np.__version__, 'scipy': scipy.__version__,
        'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
        'threads': torch.get_num_threads(), 'interop_threads': torch.get_num_interop_threads(),
        'blas': {key: blas.get(key) for key in ('name', 'version')},
        'thread_environment': {key: os.environ.get(key) for key in
                               ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')},
        'dtype': 'float32', 'matmul_precision': torch.get_float32_matmul_precision(),
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        'cudnn_benchmark': torch.backends.cudnn.benchmark, 'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'batch_size': args.cost_batch_size, 'warmup_batches': args.cost_warmup,
        'timed_batches': args.cost_repeats, 'seed': args.cost_seed, 'quadrature': settings,
    }


class InferencePosteriors:
    """The same context-only quadrature rule can be prepared before or inside the timer."""

    def __init__(self, dataset, settings):
        self.dataset, self.settings = dataset, settings
        self.times = dataset.spec.context_timestamps
        self.variances = np.full(len(self.times), dataset.metadata['sigma'] ** 2)
        self.prepared = {}
        self.include_construction = False

    def __len__(self):
        return len(self.dataset.contexts)

    def construct(self, index):
        posterior = context_posterior(self.dataset.spec, self.dataset.contexts[index, :, 0],
                                      self.times, self.variances, self.settings)
        return posterior.quadrature_distribution()

    def prepare(self, ids):
        for index in ids:
            self.prepared[index] = self.construct(index)

    def distribution(self, index):
        return self.construct(index) if self.include_construction else self.prepared[index]

    def mean_contexts(self, dataset, ids):
        return posterior_context_means(dataset, self, ids)


def _synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


@torch.inference_mode()
def time_forecasts(model, dataset, batches, args, device):
    """Time in-memory observations through host-readable forecasts. Each call includes the sampler."""
    model.eval()
    torch.manual_seed(args.cost_seed)
    if isinstance(model, UncertaintyAwareTransformer) and isinstance(model.input_to_h.sampler, CachedOracleSampler):
        model.input_to_h.sampler.rng = np.random.default_rng(args.cost_seed)
    batch_ms = []
    for number, rows in enumerate(batches):
        contexts = dataset.contexts[rows]
        metadata = metadata_for(dataset, rows, 'cpu')
        _synchronize(device)
        start = time.perf_counter_ns()
        y = torch.as_tensor(contexts, dtype=torch.float32, device=device)
        model(y, metadata).cpu()
        _synchronize(device)
        elapsed_ms = (time.perf_counter_ns() - start) / 1e6
        if number >= args.cost_warmup:
            batch_ms.append(elapsed_ms)
    q25, median, q75 = np.percentile(np.array(batch_ms) / args.cost_batch_size, [25, 50, 75])
    return {'batch_ms': batch_ms, 'median_ms_per_forecast': float(median),
            'q25_ms_per_forecast': float(q25), 'q75_ms_per_forecast': float(q75)}


def measure_checkpoint(model, saved, row, dataset, ids, bayes_mean, batches, run_args, args, device):
    layer = model.input_to_h if isinstance(model, UncertaintyAwareTransformer) else None
    oracle = layer.sampler if layer is not None and isinstance(layer.sampler, CachedOracleSampler) else None
    train_k, counts = None, [None]
    if layer is not None and getattr(layer.sampler, 'deterministic', False):
        train_k, counts = layer.n_samples, [layer.n_samples]
    elif layer is not None and layer.stochastic:
        train_k, counts = saved['train_samples'], args.cost_samples or [run_args['eval_samples']]
    measurements = []
    for k in counts:
        if k is not None:
            layer.n_samples = k
        if oracle is not None:
            oracle.cache.include_construction = False
        excess = row['excess_risk']
        if oracle is not None or (layer is not None and layer.stochastic and k != run_args['eval_samples']):
            # Bayes moment integration can refine the training cache further. Score the
            # actual inference rule and draw count on the entire original evaluation split.
            predictions = predict(model, dataset, ids, run_args['batch_size'], k or run_args['eval_samples'],
                                  run_args['eval_repeats'], run_args['sampling_seed'] + row['seed'] + 200000, device)
            excess = float(np.mean((predictions - bayes_mean) ** 2))
        timings = {'forecast': time_forecasts(model, dataset, batches, args, device)}
        if oracle is not None and args.cost_include_posterior:
            oracle.cache.include_construction = True
            timings['with_posterior'] = time_forecasts(model, dataset, batches, args, device)
        measurements.append({'train_candidates': train_k, 'eval_candidates': k, 'excess_risk': excess, 'timings': timings})
    return measurements


def measure_run(args, device, *, run=None, prepared_posteriors=None):
    run = args.output if run is None else run
    config = json.loads((run / 'config.json').read_text())
    result_path = run / 'results.json'
    result_bytes = result_path.read_bytes()
    result_digest = hashlib.sha256(result_bytes).hexdigest()
    results = json.loads(result_bytes)
    if not results.get('complete'):
        raise ValueError(f'Cost measurement requires a completed run: {run}')
    levels = level_entries(config['dataset_manifest'], args.level_indices)
    sigmas = {entry['sigma'] for _, entry in levels}
    trained = [r for r in results['records'] if r['method'] != 'bayes' and r['sigma'] in sigmas]
    if args.level_indices and not trained:
        print(f'Skipping {run}: no checkpoints at the selected noise levels.', flush=True)
        return
    variants = select_variants(trained, args.methods, args.marginalisation, args.variants)
    run_args = config['arguments']
    data = args.data or Path(run_args['data'])
    evaluation_split = run_args.get('evaluation_split', 'test')
    if args.evaluation_split is not None and args.evaluation_split != evaluation_split:
        raise ValueError('--evaluation-split must match the saved run when timing checkpoints.')
    with np.load(run / 'splits.npz', allow_pickle=False) as splits:
        ids = splits[evaluation_split]
        batches = benchmark_batches(ids, args, evaluation_split)
    settings = {name: run_args[name] for name in ('order', 'max_order', 'rtol', 'atol', 'max_nodes')}
    protocol = benchmark_protocol(args, device, settings)
    protocol['batch_ids_sha256'] = hashlib.sha256(np.asarray(batches, dtype='<i8').tobytes()).hexdigest()
    if evaluation_split == 'validation':
        protocol['evaluation_split'] = evaluation_split
    cost_path = run / COST_FILE
    previous = json.loads(cost_path.read_text()) if cost_path.exists() else None
    if previous and (previous['protocol'] != protocol or previous['results_sha256'] != result_digest):
        if not args.force:
            raise FileExistsError(f'{cost_path} contains a different benchmark. Use --cost-only --force to replace its timings.')
        previous = None
    records = []
    print(f'Benchmarking {device} at batch size {args.cost_batch_size}', flush=True)
    for index, entry in levels:
        rows = [r for r in trained if r['sigma'] == entry['sigma'] and Variant.from_record(r) in variants]
        if not rows:
            continue
        path = data / entry['path']
        if file_digest(path) != entry['sha256']:
            raise ValueError(f'Dataset checksum mismatch: {path}')
        dataset = Dataset.load(path)
        sigma = dataset.metadata['sigma']
        sigma_dir = run / f'sigma_{index:03d}'
        posteriors = InferencePosteriors(dataset, settings)
        if sigma > 0 and any(row['method'] == 'oracle' for row in rows):
            cache = {} if prepared_posteriors is None else prepared_posteriors
            cache_key = (entry['sha256'], tuple(settings.items()), tuple(ids))
            if cache_key not in cache:
                posteriors.prepare(ids)
                cache[cache_key] = posteriors
            posteriors = cache[cache_key]
        with np.load(sigma_dir / 'bayes.npz', allow_pickle=False) as bayes:
            if not np.array_equal(bayes['example_ids'], ids):
                raise ValueError('Bayes reference and inference evaluation contexts must match.')
            bayes_mean = bayes['posterior_mean'].reshape(len(ids), dataset.spec.forecast_horizon)
        measured = {}
        for row in rows:
            variant = Variant.from_record(row)
            key = row.get('reused_from') or variant.key
            seed = row['seed']
            if (key, seed) not in measured:
                checkpoint = sigma_dir / f'{key}_seed_{seed}.pt'
                model, saved = load_model(checkpoint, dataset, posteriors, args.cost_seed, device)
                if (saved['dataset_sha256'] != entry['sha256'] or saved['seed'] != seed
                        or Variant.from_record(saved).key != key):
                    raise ValueError(f'Checkpoint does not match the forecast result: {checkpoint}')
                print(f'  Sigma={sigma:g}, {key}, seed={seed}', flush=True)
                measured[key, seed] = measure_checkpoint(model, saved, row, dataset, ids, bayes_mean,
                                                          batches, run_args, args, device)
            records.extend({**variant._asdict(), 'sigma': sigma, 'seed': seed,
                            'reused_from': row.get('reused_from'), **item} for item in measured[key, seed])

    if file_digest(result_path) != result_digest:
        raise ValueError('Forecast results changed during the benchmark.')
    if previous:
        def measurement_key(r):
            return (Variant.from_record(r), r['sigma'], r['seed'], r['eval_candidates'])
        merged = {measurement_key(r): r for r in previous['records']}
        for r in records:
            key = measurement_key(r)
            if key in merged:
                r['timings'] = {**merged[key]['timings'], **r['timings']}
            merged[key] = r
        records = list(merged.values())
    payload = {'protocol': protocol, 'results_sha256': result_digest,
               'batch_example_ids': [batch.tolist() for batch in batches], 'records': records}
    # Preserve the previous complete benchmark if remeasurement is interrupted.
    with tempfile.TemporaryDirectory(dir=run) as directory:
        temporary = Path(directory) / COST_FILE
        with temporary.open('w', encoding='utf-8') as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write('\n')
        temporary.replace(cost_path)
    print(f'Saved inference costs to {cost_path}', flush=True)

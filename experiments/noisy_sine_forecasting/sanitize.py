"""Copy a training or stability results directory using the current experiment names."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile

import torch

from .dataset import write_json
from .methods import BAYES, STANDARD, Variant
from .results import RESULT_FORMAT_VERSION, comparison_spec


NAMES = {
    'standard': STANDARD, 'bayes': BAYES,
    'gaussian': Variant('gaussian', 'uaa'), 'oracle': Variant('oracle', 'uaa'),
    'posterior_mean': Variant('oracle', 'input'), 'conditional': Variant('conditional', 'uaa'),
    'conditional_mean': Variant('conditional', 'input'),
}


def update_record(row):
    row.update(NAMES[row['method']]._asdict())
    if row.get('reused_from'):
        row['reused_from'] = NAMES[row['reused_from']].key


def convert_run(directory):
    result_path, config_path = directory / 'results.json', directory / 'config.json'
    results = json.loads(result_path.read_text())
    if results.get('format_version') == RESULT_FORMAT_VERSION:
        return
    config = json.loads(config_path.read_text())
    args = config['arguments']
    names = args.get('methods') or [row['method'] for row in results['records'] if row['method'] != 'bayes']
    variants = list(dict.fromkeys(NAMES[name] for name in names))
    args['methods'] = list(dict.fromkeys(v.method for v in variants))
    args['marginalisation'] = list(dict.fromkeys(v.marginalisation for v in variants if v.marginalisation))
    config.update(format_version=RESULT_FORMAT_VERSION, variants=[v._asdict() for v in variants])
    for row in results['records']:
        update_record(row)
    comparison = results.get('comparison')
    if comparison and 'method_configs' in comparison:
        comparison['method_configs'] = {NAMES[name].key: value for name, value in comparison['method_configs'].items()}
    elif comparison is None and 'dataset_manifest' in config:
        results['comparison'] = comparison_spec(config)

    for path in sorted(directory.glob('sigma_*/*_seed_*.*')):
        name, seed = path.stem.rsplit('_seed_', 1)
        if name not in NAMES or path.suffix not in ('.npz', '.json', '.pt'):
            continue
        variant = NAMES[name]
        target = path.with_name(f'{variant.key}_seed_{seed}{path.suffix}')
        if target != path and target.exists():
            raise FileExistsError(target)
        if path.suffix == '.json':
            log = json.loads(path.read_text())
            update_record(log['metrics'])
            write_json(path, log)
        elif path.suffix == '.pt':
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            update_record(checkpoint)
            if name == 'posterior_mean':
                index = int(path.parent.name.split('_')[1])
                if config['dataset_manifest']['datasets'][index]['sigma'] > 0:
                    # The quadrature input transform now lives inside the model.
                    checkpoint['model_state_dict'] = {
                        ('input_to_h.' + key if key.startswith('input_to_h.') else key): value
                        for key, value in checkpoint['model_state_dict'].items()}
            torch.save(checkpoint, path)
        if target != path:
            path.rename(target)
    results['format_version'] = RESULT_FORMAT_VERSION
    write_json(config_path, config)
    write_json(result_path, results)


def sanitize(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists() or output.is_relative_to(source):
        raise ValueError('Choose a new output directory outside the source tree.')
    runs = [path.parent.relative_to(source) for path in source.rglob('results.json')]
    if not runs:
        raise ValueError(f'No experiment results found in {source}.')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        copy = Path(temporary) / 'results'
        shutil.copytree(source, copy)
        for run in runs:
            convert_run(copy / run)
        copy.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    sanitize(args.source, args.output)

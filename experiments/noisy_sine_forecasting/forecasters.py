"""Construct and restore the forecasting models used by the noisy-sine experiment."""

import copy

import numpy as np
import torch

from models.samplers import ConditionalResidualConfig, GaussianSampler
from models.toy_models import (
    AuxiliaryConfig, AuxiliaryTrajectoryTransformer, ConditionalResidualTransformer,
    StandardTransformer, TransformerConfig, UncertaintyAwareTransformer,
)

from .evaluation import CachedOracleSampler
from .methods import ALL_VARIANTS, BAYES, LEARNED_METHODS, STANDARD, Variant


def uses_standard(variant, sigma):
    return (variant == STANDARD or variant == Variant('gaussian', 'input')
            or (sigma == 0 and variant.method not in LEARNED_METHODS))


def metadata_for(dataset, ids, device):
    return {'shared': {'timestamps': dataset.spec.context_timestamps,
                       'noise_variances': dataset.metadata['sigma'] ** 2},
            'batched': {'example_ids': torch.as_tensor(ids, dtype=torch.long, device=device)}}


def make_model(variant, config, dataset, cache, initialization_seed, sampling_seed, samples, device, sampler_config=None,
               auxiliary_config=None):
    if variant not in ALL_VARIANTS or variant == BAYES:
        raise ValueError(f'Unknown forecasting model: {variant}')
    torch.manual_seed(initialization_seed)
    if uses_standard(variant, dataset.metadata['sigma']):
        model = StandardTransformer(config)
    elif variant.method == 'conditional':
        model = ConditionalResidualTransformer(config, sampler_config, marginalisation=variant.marginalisation)
    elif variant.method == 'auxiliary':
        model = AuxiliaryTrajectoryTransformer(config, sampler_config, marginalisation=variant.marginalisation,
                                             auxiliary_config=auxiliary_config)
    else:
        sampler = GaussianSampler() if variant.method == 'gaussian' else CachedOracleSampler(dataset, cache, sampling_seed)
        model = UncertaintyAwareTransformer(config, sampler, samples, marginalisation=variant.marginalisation)
    model = model.to(device)
    torch.manual_seed(sampling_seed)
    return model


def load_model(checkpoint, dataset, cache, sampling_seed, device):
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    config = TransformerConfig(**payload['transformer_config'])
    sampler_config = ConditionalResidualConfig(**payload['conditional_sampler']) if payload.get('conditional_sampler') else None
    auxiliary_config = None
    if payload.get('auxiliary'):
        settings = dict(payload['auxiliary'])
        if settings.pop('spread_factor', None) is not None:
            raise ValueError('This checkpoint uses the experimental bounded sampler.')
        auxiliary_config = AuxiliaryConfig(**settings)
    model = make_model(Variant.from_record(payload), config, dataset, cache, payload['seed'],
                       sampling_seed, payload['train_samples'], device, sampler_config, auxiliary_config)
    model.load_state_dict(payload['model_state_dict'])
    return model, payload


def predict(model, dataset, ids, batch_size, samples, repeats, seed, device):
    """Return [repeat, example, forecast step] predictions with reproducible evaluation draws."""
    uncertain = isinstance(model, UncertaintyAwareTransformer) and model.input_to_h.stochastic
    previous_mode = model.training
    previous_samples = model.input_to_h.n_samples if uncertain else None
    sampler = model.input_to_h.sampler if uncertain else None
    oracle_state = copy.deepcopy(sampler.rng.bit_generator.state) if isinstance(sampler, CachedOracleSampler) else None
    devices = [torch.device(device).index or 0] if torch.device(device).type == 'cuda' else []
    predictions = []
    try:
        model.eval()
        if uncertain:
            model.input_to_h.n_samples = samples
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            for repeat in range(repeats if uncertain else 1):
                # Separate run and repeat coordinates instead of adding them.
                repeat_seed = int(np.random.SeedSequence(seed, spawn_key=(repeat,))
                                  .generate_state(1, dtype=np.uint64)[0])
                torch.manual_seed(repeat_seed)
                if oracle_state is not None:
                    sampler.rng = np.random.default_rng(repeat_seed)
                chunks = []
                for start in range(0, len(ids), batch_size):
                    rows = ids[start:start + batch_size]
                    y = torch.as_tensor(dataset.contexts[rows], dtype=torch.float32, device=device)
                    chunks.append(model(y, metadata_for(dataset, rows, device)).cpu().numpy())
                predictions.append(np.concatenate(chunks))
    finally:
        model.train(previous_mode)
        if uncertain:
            model.input_to_h.n_samples = previous_samples
        if oracle_state is not None:
            sampler.rng.bit_generator.state = oracle_state
    return np.asarray(predictions, dtype=np.float64)

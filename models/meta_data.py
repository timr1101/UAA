"""Explicit metadata batching for samplers and neural network components.

``meta_data = {"batched": {name: tensor}, "shared": {name: value}}``.
Batched tensors have batch as their first dimension. Shared values have no
batch dimension. Either group can be omitted; ``None`` means no metadata.
No tensor shape is used to guess whether a value is batched or shared.
"""

from collections.abc import Mapping
from numbers import Integral
from typing import Any

import torch
from torch import Tensor

MetaData = Mapping[str, Mapping[str, Any]]


def positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def split_meta_data(meta_data: MetaData | None, batch_size: int):
    """Validate the convention and return the two mappings without copying."""
    if meta_data is None:
        return {}, {}
    if not isinstance(meta_data, Mapping):
        raise TypeError("meta_data must be a mapping or None.")
    if set(meta_data) - {"batched", "shared"}:
        raise ValueError("Put metadata inside 'batched' or 'shared' dictionaries.")
    batched, shared = meta_data.get("batched", {}), meta_data.get("shared", {})
    if not isinstance(batched, Mapping) or not isinstance(shared, Mapping):
        raise TypeError("The batched and shared metadata groups must be mappings.")
    if set(batched) & set(shared):
        raise ValueError("A metadata key cannot be both batched and shared.")
    for name, value in batched.items():
        if not isinstance(value, Tensor) or value.ndim == 0 or value.shape[0] != batch_size:
            raise ValueError(f"Batched metadata {name!r} must be a tensor starting with B={batch_size}.")
    return batched, shared


def repeat_meta_data(meta_data: MetaData | None, batch_size: int, n_samples: int):
    """Match the row order of samples.reshape(B*S, ...), retaining gradients."""
    batched, shared = split_meta_data(meta_data, batch_size)
    if meta_data is None:
        return None
    return {
        "batched": {name: value.repeat_interleave(n_samples, dim=0)
                    for name, value in batched.items()},
        "shared": shared,
    }


def observation_metadata(meta_data: MetaData | None, name: str, y: Tensor) -> Tensor:
    """Broadcast scalar or per-observation metadata to y's [B,T,C] shape.

    Shared values: scalar, [T], [T,1], or [T,C]. Batched values: [B],
    [B,T], [B,T,1], or [B,T,C]; singleton time/channel axes also broadcast.
    Values are converted to y's device and dtype without detaching tensors.
    """
    batched, shared = split_meta_data(meta_data, y.shape[0])
    if name in batched:
        value = batched[name].to(device=y.device, dtype=y.dtype)
        if value.ndim == 1:
            value = value[:, None, None]
        elif value.ndim == 2:
            value = value.unsqueeze(-1)
    elif name in shared:
        value = torch.as_tensor(shared[name], device=y.device, dtype=y.dtype)
        if value.ndim > 2:
            raise ValueError(f"Shared {name} must not contain a batch dimension.")
        if value.ndim == 1:
            value = value.unsqueeze(-1)
        value = value.unsqueeze(0)
    else:
        raise ValueError(f"Missing metadata: {name}.")
    try:
        return torch.broadcast_to(value, y.shape)
    except RuntimeError as error:
        raise ValueError(f"{name} cannot broadcast to y with shape {tuple(y.shape)}.") from error


def key_padding_mask(meta_data: MetaData | None, reference: Tensor) -> Tensor | None:
    """Return a boolean [B,T] mask; True means an ignored observation."""
    batch_size, length = reference.shape[:2]
    batched, shared = split_meta_data(meta_data, batch_size)
    if "key_padding_mask" in batched:
        mask = batched["key_padding_mask"].to(device=reference.device)
        expected = (batch_size, length)
    elif "key_padding_mask" in shared:
        mask = torch.as_tensor(shared["key_padding_mask"], device=reference.device)
        expected = (length,)
    else:
        return None
    if mask.dtype != torch.bool or tuple(mask.shape) != expected:
        raise ValueError(f"key_padding_mask must be boolean with shape {expected}.")
    mask = torch.broadcast_to(mask, (batch_size, length))
    if mask.all(dim=1).any():
        raise ValueError("Each context must contain at least one unmasked observation.")
    return mask


def validate_observations(y: Tensor) -> None:
    if not isinstance(y, Tensor) or y.ndim != 3 or min(y.shape) < 1:
        raise ValueError("y must be a nonempty tensor with shape [B,T,C].")
    if not y.is_floating_point():
        raise TypeError("y must be a floating-point tensor.")

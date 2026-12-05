"""Load the pinned supervised PatchTST backbone and pair dropout across candidates."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import hashlib
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F


REFERENCE_REVISION = "204c21efe0b39603ad6e2ca640ef5896646ab1a9"
_candidate_count = ContextVar("patchtst_dropout_candidates", default=1)


@lru_cache
def _verified_layers(source):
    checksums = {
        "PatchTST_backbone.py": "df67173153787c2356bdfb6491159cd754332ef7382986efe879e1fbea8ebf26",
        "PatchTST_layers.py": "21c06c70a90c60ee2a269b5c600c702834dea22cdfd72915e6b0f8b4a28db3f6",
        "RevIN.py": "e64c0ccded9228b347134e7368420d3fb10f70c75145b5ff2d8bdd8c3af59df6",
    }
    for name, sha256 in checksums.items():
        path = source / "layers" / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
            raise ValueError(f"Expected PatchTST revision {REFERENCE_REVISION} at {source}: {name}")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from layers.PatchTST_backbone import PatchTST_backbone
    return PatchTST_backbone


class _PairedDropout(nn.Dropout):
    """Use the same dropout draw for each hypothesis of a training example."""
    def forward(self, x):
        count = _candidate_count.get()
        if not self.training or not self.p or count == 1:
            return super().forward(x)
        grouped = x.unflatten(0, (-1, count))
        mask = F.dropout(torch.ones_like(grouped[:, :1]), self.p, training=True)
        return (grouped * mask).flatten(0, 1)


@contextmanager
def paired_candidates(count):
    token = _candidate_count.set(count)
    try:
        yield
    finally:
        _candidate_count.reset(token)


def _pair_dropout(module):
    for name, child in module.named_children():
        if isinstance(child, nn.Dropout):
            setattr(module, name, _PairedDropout(child.p))
        else:
            _pair_dropout(child)


def reference_backbone(root, context, horizon, patch, stride, width, heads, ff_width, dropout):
    """Load the authors' supervised implementation from a local checkout."""
    source = Path(root).resolve() / "PatchTST_supervised"
    backbone = _verified_layers(source)
    model = backbone(c_in=1, context_window=context, target_window=horizon, patch_len=patch,
                     stride=stride, n_layers=3, d_model=width, n_heads=heads, d_ff=ff_width,
                     dropout=dropout, fc_dropout=dropout, head_dropout=0, padding_patch="end",
                     revin=True, affine=False, subtract_last=False, res_attention=True)
    _pair_dropout(model)
    return model

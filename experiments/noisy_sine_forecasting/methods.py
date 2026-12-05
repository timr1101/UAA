"""Method and marginalisation identifiers shared by experiment outputs and figures."""

from typing import NamedTuple

from models import MARGINALISATIONS

BASE_METHODS = ('standard', 'gaussian', 'oracle', 'conditional')
LEARNED_METHODS = ('conditional', 'auxiliary')
METHODS = (*BASE_METHODS, *LEARNED_METHODS[1:])


class Variant(NamedTuple):
    method: str
    marginalisation: str | None = None

    @property
    def key(self):
        return f'{self.method}_{self.marginalisation}' if self.marginalisation else self.method

    @property
    def label(self):
        if self.marginalisation is None:
            return 'Bayes optimum' if self.method == 'bayes' else 'Standard'
        position = 'UAA' if self.marginalisation == 'uaa' else self.marginalisation.title()
        return f'{self.method.title()} ({position})'

    @classmethod
    def from_record(cls, record):
        variant = cls(record['method'], record.get('marginalisation'))
        if variant not in ALL_VARIANTS:
            raise ValueError(f'Unknown method and marginalisation: {variant}')
        return variant


def variants_for(methods, positions):
    return [Variant(method, position) for method in methods
            for position in ((None,) if method in ('standard', 'bayes') else positions)]


STANDARD = Variant('standard')
BAYES = Variant('bayes')
ALL_VARIANTS = variants_for((*METHODS, 'bayes'), MARGINALISATIONS)
TRAINABLE_VARIANTS = {variant.key: variant for variant in ALL_VARIANTS if variant != BAYES}


def select_variants(records, methods=None, positions=None, keys=None):
    """Select available method/position pairs in a consistent plotting order."""
    available = {Variant.from_record(row) for row in records}
    if keys is not None:
        selected = [TRAINABLE_VARIANTS[key] for key in keys]
        if set(selected) - available:
            raise ValueError('Missing results for one or more selected variants.')
        return selected
    candidates = variants_for(methods if methods is not None else (*METHODS, 'bayes'),
                              positions if positions is not None else MARGINALISATIONS)
    selected = [variant for variant in candidates if variant in available]
    if len(set(candidates)) != len(candidates):
        raise ValueError('Method and marginalisation selections must be distinct.')
    if not selected or (methods and set(methods) - {v.method for v in selected}):
        raise ValueError('No matching results for the selected methods and marginalisation positions.')
    if positions and any(v.marginalisation and (methods is None or v.method in methods) for v in available):
        missing = set(positions) - {v.marginalisation for v in selected}
        if missing:
            raise ValueError(f'No results at the selected positions: {sorted(missing)}')
    return selected

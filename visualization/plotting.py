"""Shared publication plotting defaults and repeated-run uncertainty intervals."""

import numpy as np
from scipy.stats import t


PAPER_STYLE = {
    'font.family': 'serif', 'font.size': 9, 'axes.labelsize': 10,
    'font.serif': ['STIXGeneral'], 'mathtext.fontset': 'stix',
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.7, 'lines.linewidth': 1.0,
    'xtick.direction': 'out', 'ytick.direction': 'out',
    'legend.frameon': False, 'legend.fontsize': 8,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300,
}


def mean_interval(values, confidence=0.95):
    """Student-t interval across independent training runs on a fixed test set.

    A single run has no estimable interval (represented as None).
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Expected a nonempty finite vector of run metrics.')
    if not 0 < confidence < 1:
        raise ValueError('confidence must lie in (0, 1).')
    half_width = None if len(values) < 2 else float(
        t.ppf((1 + confidence) / 2, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
    return float(values.mean()), half_width


def draw_uncertainty(axis, x, samples, mean, half_widths, color, style, markers=True):
    """Draw faint uncertainty behind the mean curve without shifting x coordinates."""
    if style == 'none':
        return
    if style == 'runs':
        if len(samples) > 1:
            for values in samples:
                # NaNs leave gaps where this seed has no run. Optional dots show isolated observations.
                axis.plot(x, values, color=color, alpha=0.2, linewidth=0.75,
                          marker='.' if markers else None, markersize=2, zorder=1)
        return
    widths = np.array([np.nan if width is None else width for width in half_widths])
    if not np.isfinite(widths).any():
        return
    if style == 'band':
        axis.fill_between(x, mean - widths, mean + widths, color=color, alpha=0.14,
                          linewidth=0, zorder=1)
    elif style == 'errorbars':
        axis.errorbar(x, mean, yerr=widths, fmt='none', ecolor=color, alpha=0.7,
                      elinewidth=0.7, capsize=2, zorder=2)
    else:
        raise ValueError(f'Unknown uncertainty style: {style}')

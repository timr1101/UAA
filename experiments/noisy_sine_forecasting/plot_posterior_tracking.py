"""Compatibility entry point for the noisy-sine posterior plots."""

from .posterior_tracking.plot_posterior_tracking import (
    LABELS, METRICS, SPLITS, STYLES, Panel, Trace, load_traces, main, make_figure,
    plot_posterior_tracking, read_trace, summarize,
)

if __name__ == "__main__":
    main()

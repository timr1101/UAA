"""Compatibility entry point for the noisy-sine cost–risk plot."""

from .inference_cost.plot_cost_risk import (
    METHODS, MIN_STANDARD_EXCESS, STYLE, load_observations, main, make_figure, plot_cost_risk, summarize_cost_risk,
)

if __name__ == "__main__":
    main()

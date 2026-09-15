# Utils

This directory contains reusable analysis helpers used by the experiment scripts. Functions here load model outputs, compute shared reductions or metrics, and provide plotting primitives without acting as command-line experiment entry points.

## Main Files

- `exp_utils.py`: shared experiment constants, task dictionaries, checkpoint and pickle loading helpers, epoch-bound helpers, and small data utilities.
- `plot_utils.py`: common Matplotlib figure styling, axis formatting, directory creation, and save helpers used across analyses.
- `reduction_utils.py`: PCA and dimensionality-reduction helpers for hidden activity and muscle activity.
- `compositionality_utils.py`: composite rule-input optimization, rule-input alignment analyses, and compositionality figures.
- `dynamics_utils.py`: helpers for fixed-point and dynamics analyses.
- `manifold_utils.py`: shared routines for manifold comparisons and subspace analyses.
- `fp_utils.py`: fixed-point interpolation, collection, and analysis helpers.
- `regression.py`: regression utilities used by analysis scripts.

## Conventions

Utilities should expose functions that can be called from `experiments/` without parsing command-line arguments directly. If a function saves figures or cached data, it should use the same `results/<model_name>/...` and `checkpoints/<model_name>/...` conventions used elsewhere in the repository.

Keep plotting style decisions in `plot_utils.py` when they are reused by more than one analysis. Keep task names and environment mappings in `exp_utils.py` so experiment scripts do not duplicate task bookkeeping.

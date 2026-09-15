# Modules

This directory contains the model, training, testing, and environment code that the analysis scripts operate on. Files here define recurrent-network behavior and task environments; analysis-specific plotting should generally live in `experiments/` or `utils/`.

## Main Files

- `models.py`: recurrent policy definitions, including RNN and GRU policy classes used during training and evaluation.
- `multitask_training.py`: multitask training loop, loss functions, optimizer setup, transfer-training parameter freezing, and checkpoint output.
- `test.py`: `Test` wrapper for loading trained checkpoints and running trials with the newer trial-data structure.
- `tdr.py`: targeted dimensionality-reduction implementation and axis utilities.
- `jPCA.py`: jPCA implementation for rotational dynamics analyses.
- `clustering.py`: clustering helpers used by analysis scripts.

## Environments

The `envs/` subdirectory defines the motor tasks:

- `env_base.py`: shared environment base behavior.
- Extension tasks: `reach.py`, `clk_curved_reach.py`, `cclk_curved_reach.py`, `sinusoid.py`, and `inv_sinusoid.py`.
- Extension-retraction tasks: `reach_back.py`, `clk_cycle.py`, `cclk_cycle.py`, `figure_eight.py`, and `inv_figure_eight.py`.

## Conventions

Model and environment code should avoid figure-generation side effects. Trial outputs should remain compatible with the dictionary structure expected by the analysis utilities: hidden activity `h`, recurrent state `x`, actions, muscle activations, endpoint kinematics, targets, and `epoch_bounds`.

Training-related losses should be added to `MultitaskTrainer` when they are part of the objective, so evaluation and optimization utilities can reuse the same definitions.

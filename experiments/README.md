# Experiments

This directory contains command-line analysis and experiment entry points. These scripts coordinate model loading, trial generation, dimensionality reduction, statistics, and figure saving for the project. Most numerical helper code should live in `utils/`; most model and environment behavior should live in `modules/`.

## Running Experiments

Most scripts use the shared parser in `config.py` and dispatch based on an experiment name:

```bash
python experiments/<script>.py --model_name <checkpoint_name> --experiment <experiment_name>
```

Outputs are generally written under `results/`, and model-specific inputs are loaded from `checkpoints/<model_name>/`.

## Main Files

- `run_train.py`: training entry points and training configurations.
- `performance.py`: validation and held-out performance analyses.
- `kinematics.py`: endpoint and trajectory kinematic analyses.
- `pcs.py`: PCA-based trajectory and subspace visualizations.
- `dynamics.py`: dynamics and state-space analyses.
- `fps.py`: fixed-point analyses.
- `manifold.py`: manifold and principal-angle experiments.
- `compositionality.py`: composite rule-input optimization and alignment experiments.
- `transfer_analysis.py`: transfer-learning analyses and visualizations.
- `psth.py`: peri-stimulus time histogram style analyses.
- `clustering.py`: clustering experiments.
- `muscle_act_data.py`: muscle-activity data extraction and analysis.
- `env_inp_out.py`: analyses of environment inputs and outputs.
- `colorschemes.py`: shared color definitions used by figures.

## Conventions

Experiment functions should be thin orchestration layers: load the model and options, call reusable utilities, and save outputs. Keep figure names stable because downstream manuscript scripts and Illustrator workflows may depend on the saved filenames.

When adding a new analysis, prefer adding reusable computation to `utils/` and a small dispatch function here. If the analysis depends on the trained network or task dynamics, use `modules.test.Test` rather than older ad hoc testing code.

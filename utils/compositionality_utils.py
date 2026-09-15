import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

import warnings

warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.optim as optim
import motornet as mn
import os
import matplotlib.pyplot as plt
import numpy as np
import tqdm as tqdm
from sklearn.decomposition import PCA
import matplotlib.patches as mpatches
from utils.exp_utils import (
    load_pickle,
    env_dict,
    get_middle_movement,
    extension_dict,
    retraction_dict,
)
from modules.test import Test
from modules.multitask_training import MultitaskTrainer
from modules.tdr import TDR, TDR_VARIABLE_NAMES
from utils.plot_utils import (
    save_fig,
    ax_3d_no_grid,
    no_ticks_2d_ax,
    empty_2d_ax,
    create_dir,
)

plt.rcParams.update({"font.size": 18})  # Sets default font size for all text


EXTENSION_RULE_TASKS = [
    ("Reach", "Reach"),
    ("ClkCR", "ClkCurvedReach"),
    ("CClkCR", "CClkCurvedReach"),
    ("Sin", "Sinusoid"),
    ("InvSin", "InvSinusoid"),
]


def _pca_components_to_variance_threshold(pca, threshold=0.95):
    """Return PCA components needed to reach the requested cumulative variance."""

    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
    n_components = int(np.searchsorted(cumulative_variance, threshold) + 1)
    return pca.components_[:n_components], pca.explained_variance_ratio_[:n_components]


def _fit_epoch_pca(epoch_activity):
    """Fit PCA to concatenated epoch activity."""

    flat_activity = [
        activity.reshape(-1, activity.shape[-1]) for activity in epoch_activity
    ]
    pca = PCA()
    pca.fit(np.concatenate(flat_activity, axis=0))
    return pca


def _fit_epoch_pca_to_threshold(epoch_activity, threshold=0.90):
    """Fit PCA to concatenated epoch activity and keep components through threshold."""

    pca = _fit_epoch_pca(epoch_activity)
    return _pca_components_to_variance_threshold(pca, threshold=threshold)


def _rule_input_vectors(test, n_rule_inputs=5):
    """Return hidden-space input weight vectors for the first extension task rules."""

    input_weights = test.policy.mrnn.W_inp.detach().cpu().numpy()
    hidden_size = test.hid_size

    if (
        input_weights.shape[0] == hidden_size
        and input_weights.shape[1] >= n_rule_inputs
    ):
        return input_weights[:, :n_rule_inputs].T
    if (
        input_weights.shape[1] == hidden_size
        and input_weights.shape[0] >= n_rule_inputs
    ):
        return input_weights[:n_rule_inputs]
    raise ValueError(
        "Could not infer rule-input weight orientation from "
        f"W_inp shape {input_weights.shape} and hidden size {hidden_size}."
    )


def _weighted_rule_pc_inner_products(rule_vectors, components, variance_weights):
    """Compute variance-weighted unsigned alignment with selected axes.

    ``rule_vectors`` can be either ``[tasks, hidden]`` for one vector per task or
    ``[tasks, batch, hidden]`` for optimized composite drives. In the batched
    case, each condition is scored independently and the task value is the mean
    across batch conditions.
    """

    normalized_weights = variance_weights / variance_weights.sum()
    rule_vectors = np.asarray(rule_vectors)
    pc_alignments = np.abs(rule_vectors @ components.T)
    weighted_alignments = pc_alignments @ normalized_weights

    if weighted_alignments.ndim == 1:
        return weighted_alignments
    if weighted_alignments.ndim == 2:
        return weighted_alignments.mean(axis=1)
    raise ValueError(
        "Expected rule vectors with shape [tasks, hidden] or [tasks, batch, hidden], "
        f"got {rule_vectors.shape}."
    )


def _composite_rule_input_vectors(model_path, rule_vectors):
    """Reconstruct hidden-space drives from optimized composite inputs."""

    composite_data = load_pickle(os.path.join(model_path, "composite_rule_inputs.pkl"))
    composite_vectors = []
    for _, env_name in EXTENSION_RULE_TASKS:
        composite_rule_input = composite_data[env_name]["rule_input"]
        if hasattr(composite_rule_input, "detach"):
            composite_rule_input = composite_rule_input.detach().cpu().numpy()
        else:
            composite_rule_input = np.asarray(composite_rule_input)

        composite_coefficients = composite_rule_input[:, : len(EXTENSION_RULE_TASKS)]
        composite_vectors.append(composite_coefficients @ rule_vectors)

    return np.stack(composite_vectors, axis=0)


def _heatmap_rule_vectors(model_path, test, rule_input_type):
    """Return standard or optimized composite rule vectors for the heatmap."""

    rule_vectors = _rule_input_vectors(test, n_rule_inputs=len(EXTENSION_RULE_TASKS))
    if rule_input_type == "standard":
        return rule_vectors
    if rule_input_type == "composite":
        return _composite_rule_input_vectors(model_path, rule_vectors)
    raise ValueError(
        "rule_input_type must be either 'standard' or 'composite', "
        f"got {rule_input_type!r}."
    )


def _output_weight_vectors(test):
    output_weights = test.policy.fc.weight.detach().cpu().numpy()
    hidden_size = test.hid_size
    if output_weights.shape[1] == hidden_size:
        return output_weights
    if output_weights.shape[0] == hidden_size:
        return output_weights.T
    raise ValueError(
        f"Could not infer output-weight orientation from fc.weight shape {output_weights.shape} and hidden size {hidden_size}."
    )


def _orthonormalize_row_vectors(vectors):
    q, r = np.linalg.qr(vectors.T)
    rank = np.sum(np.abs(np.diag(r)) > 1e-10)
    return q[:, :rank].T


def _basis_variance_weights(activity, basis):
    centered_activity = activity - activity.mean(axis=0, keepdims=True)
    projected_activity = centered_activity @ basis.T
    component_variances = np.var(projected_activity, axis=0)
    total_variance = component_variances.sum()
    return component_variances / np.maximum(total_variance, np.finfo(float).eps)


def rule_input_epoch_pc_heatmap(
    model_name, variance_threshold=0.90, use_readout=False, rule_input_type="standard"
):
    """Plot rule-input alignment with delay and movement PCA axes.

    The analysis uses the five extension tasks: Reach, clockwise curved reach,
    counterclockwise curved reach, sinusoid, and inverse sinusoid. For each task,
    the trained model is run on 16 deterministic direction conditions. Hidden
    activity is split into delay and movement epochs, and separate PCA models are
    fit to the pooled activity for each epoch. For each epoch, only the leading
    PCs required to explain ``variance_threshold`` cumulative variance are kept.

    ``rule_input_type`` selects which vectors are tested. ``"standard"`` uses
    the native rule-input weight vector for each task. ``"composite"`` rebuilds
    the optimized composite drive by multiplying the first five optimized
    composite coefficients by the five native extension-task rule-input weight
    vectors, then averages the heatmap alignment over optimized batch
    conditions for each task.

    The heatmap value is the weighted mean absolute inner product between the
    selected hidden-space rule-input vector and the axes for each row. Delay and
    movement rows use PCA variance weights. If ``use_readout`` is true, an
    output row is added using an orthonormalized output-weight basis weighted by
    the movement-activity variance captured by each output-basis vector. Taking
    the absolute value treats alignment and anti-alignment equivalently, so
    opposing signs across axes cannot cancel and make a non-orthogonal input
    appear orthogonal.
    """

    model_path = f"checkpoints/{model_name}"
    test = Test(model_path, model_name)
    options = {
        "batch_size": 16,
        "reach_conds": np.arange(0, 32, 2),
        "speed_cond": 1,
        "delay_cond": 1,
        "deterministic": True,
    }

    delay_activity = []
    movement_activity = []
    for _, env_name in EXTENSION_RULE_TASKS:
        trial_data = test.trial(options, env=env_dict[env_name], noise=False)
        delay_beg, delay_end = trial_data["epoch_bounds"]["delay"]
        mov_beg, mov_end = trial_data["epoch_bounds"]["movement"]
        delay_activity.append(
            trial_data["h"][:, delay_beg:delay_end].detach().cpu().numpy()
        )
        movement_activity.append(
            trial_data["h"][:, mov_beg:mov_end].detach().cpu().numpy()
        )

    delay_components, delay_weights = _fit_epoch_pca_to_threshold(
        delay_activity, threshold=variance_threshold
    )
    movement_pca = _fit_epoch_pca(movement_activity)
    movement_components, movement_weights = _pca_components_to_variance_threshold(
        movement_pca, threshold=variance_threshold
    )
    rule_vectors = _heatmap_rule_vectors(model_path, test, rule_input_type)
    movement_activity_flat = np.concatenate(
        [activity.reshape(-1, activity.shape[-1]) for activity in movement_activity],
        axis=0,
    )
    heatmap_rows = [
        _weighted_rule_pc_inner_products(rule_vectors, delay_components, delay_weights),
        _weighted_rule_pc_inner_products(
            rule_vectors, movement_components, movement_weights
        ),
    ]
    if use_readout:
        output_basis = _orthonormalize_row_vectors(_output_weight_vectors(test))
        output_weights = _basis_variance_weights(movement_activity_flat, output_basis)
        heatmap_rows.append(
            _weighted_rule_pc_inner_products(rule_vectors, output_basis, output_weights)
        )
    heatmap = np.vstack(heatmap_rows)

    exp_path = f"results/{model_name}/compositionality/rule_input_epoch_pc_heatmap"
    create_dir(exp_path)

    fig, ax = plt.subplots(figsize=(5, 2.5 + 0.5 * int(use_readout)))
    im = ax.imshow(heatmap, cmap="Purples", vmin=0, vmax=1.5, aspect="auto")
    ax.set_xticks(np.arange(len(EXTENSION_RULE_TASKS)))
    ax.set_xticklabels([])
    ax.set_yticks(np.arange(len(heatmap_rows)))
    ax.set_yticklabels([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_ticks([0, 1.5])
    cbar.set_ticklabels(["0", "1.5"])

    print(f"Delay PCs to {variance_threshold:.0%} variance: {len(delay_weights)}")
    print(f"Movement PCs to {variance_threshold:.0%} variance: {len(movement_weights)}")
    if use_readout:
        print(f"Output basis vectors: {len(output_weights)}")
    save_name = (
        "rule_input_epoch_pc_heatmap"
        if rule_input_type == "standard"
        else "composite_rule_input_epoch_pc_heatmap"
    )
    print(f"Rule input type: {rule_input_type}")
    save_fig(os.path.join(exp_path, save_name), eps=True)


def composite_rule_input_vector_alignment(model_name, variance_threshold=0.95):
    """Compare optimized composite rule drives with their native rule vectors.

    The optimized composite-rule experiment stores, for each extension task, an
    ``[batch, rule_inputs]`` tensor under ``rule_input``. The first five entries
    are the optimized coefficients over the native extension-task rule inputs.
    This analysis multiplies those coefficients by the corresponding hidden-space
    input vectors from ``mrnn.W_inp`` to reconstruct the effective composite
    input drive for each batch condition. It then projects both the composite
    drive and the native rule-input vector into a shared PCA subspace fit to
    extension-task hidden activity from delay onset through movement end.

    The saved bar plot contains one bar per extension task. Bar height is the
    mean cosine similarity across the eight optimized batch conditions, and the
    error bar is the batch standard deviation.
    """

    model_path = f"checkpoints/{model_name}"
    composite_data = load_pickle(os.path.join(model_path, "composite_rule_inputs.pkl"))
    test = Test(model_path, model_name)
    rule_vectors = _rule_input_vectors(test, n_rule_inputs=len(EXTENSION_RULE_TASKS))

    pca_options = {
        "batch_size": 32,
        "reach_conds": np.arange(32),
        "speed_cond": 1,
        "delay_cond": 1,
        "deterministic": True,
    }
    pca_activity = []
    for _, env_name in EXTENSION_RULE_TASKS:
        trial_data = test.trial(pca_options, env=env_dict[env_name], noise=False)
        delay_start = trial_data["epoch_bounds"]["delay"][0]
        movement_end = trial_data["epoch_bounds"]["movement"][1]
        activity = trial_data["h"][:, delay_start:movement_end]
        pca_activity.append(
            activity.reshape(-1, activity.shape[-1]).detach().cpu().numpy()
        )

    activity_pca = PCA()
    activity_pca.fit(np.concatenate(pca_activity, axis=0))
    components, _ = _pca_components_to_variance_threshold(
        activity_pca, threshold=variance_threshold
    )
    print(
        f"Rule-vector alignment PCs to {variance_threshold:.0%} variance: {components.shape[0]}"
    )

    task_means = []
    task_stds = []
    task_cosines = {}
    for task_idx, (task_label, env_name) in enumerate(EXTENSION_RULE_TASKS):
        composite_rule_input = composite_data[env_name]["rule_input"]
        if hasattr(composite_rule_input, "detach"):
            composite_rule_input = composite_rule_input.detach().cpu().numpy()
        else:
            composite_rule_input = np.asarray(composite_rule_input)

        composite_coefficients = composite_rule_input[:, : len(EXTENSION_RULE_TASKS)]
        composite_drive = composite_coefficients @ rule_vectors
        native_rule_vector = rule_vectors[task_idx]

        composite_drive_reduced = composite_drive @ components.T
        native_rule_vector_reduced = native_rule_vector @ components.T

        numerator = composite_drive_reduced @ native_rule_vector_reduced
        denominator = np.linalg.norm(composite_drive_reduced, axis=1) * np.linalg.norm(
            native_rule_vector_reduced
        )
        cosines = numerator / np.maximum(denominator, np.finfo(float).eps)
        task_cosines[task_label] = cosines
        task_means.append(cosines.mean())
        task_stds.append(cosines.std(ddof=1))

    exp_path = f"results/{model_name}/compositionality/composite_rule_inputs"
    create_dir(exp_path)

    labels = [task_label for task_label, _ in EXTENSION_RULE_TASKS]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(
        labels,
        task_means,
        yerr=task_stds,
        capsize=6,
        color=plt.cm.tab10(np.linspace(0, 1, len(env_dict)))[: len(labels)],
        edgecolor="black",
    )
    ax.axhline(0, color="black", linewidth=1)
    ax.set_ylim((0.0, 1.0))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_fig(os.path.join(exp_path, "composite_rule_input_vector_alignment"), eps=True)

    return task_cosines


def _tdr_selected_timepoint(details, axes):
    """Internal helper for the analysis routines in this module.

    Parameters are supplied by the public experiment functions rather than the
    command line directly. The helper keeps repeated data preparation, plotting,
    or numerical logic in one place so figure-generation wrappers stay concise.
    """
    return TDR.selected_timepoint(details, axes)


def tdr(
    model_name,
    system="h",
    epoch="delay",
    delay_cond=2,
    n_components=12,
    movement_target_len=None,
    return_details=False,
):
    """
    Compute task-derived regression axes from hidden or muscle activity.

    The design matrix uses rows for rotation, frequency, and bias.
    Returned axes are orthogonalized vectors in the first `n_components` PCA dimensions.
    """
    tdr_model = TDR(
        model_name,
        system=system,
        epoch=epoch,
        delay_cond=delay_cond,
        n_components=n_components,
        movement_target_len=movement_target_len,
    )
    return tdr_model.compute(return_details=return_details)


def _tdr_validate_variables(x_var, y_var):
    """Internal helper for the analysis routines in this module.

    Parameters are supplied by the public experiment functions rather than the
    command line directly. The helper keeps repeated data preparation, plotting,
    or numerical logic in one place so figure-generation wrappers stay concise.
    """
    if x_var not in range(len(TDR_VARIABLE_NAMES)):
        raise ValueError("x_var must be an integer from 0 to 1")
    if y_var not in range(len(TDR_VARIABLE_NAMES)):
        raise ValueError("y_var must be an integer from 0 to 1")


def _tdr_epoch_for_epoch_pcs(epoch):
    """Prepare PCA-projected activity for the analysis represented by this helper.

    Activity is gathered from the configured trials, reshaped into the sample by
    feature format expected by scikit-learn, projected into the requested PC
    space, and returned or plotted by the surrounding analysis code.
    """
    if epoch == "delay":
        return "delay"
    if epoch == "hold":
        return "hold"
    return "movement"


def _project_epoch_activity_onto_tdr(env_data, details, axis1, axis2):
    """Internal helper for the analysis routines in this module.

    Parameters are supplied by the public experiment functions rather than the
    command line directly. The helper keeps repeated data preparation, plotting,
    or numerical logic in one place so figure-generation wrappers stay concise.
    """
    pca = details["pca"]
    tdr_axes = details["tdr_axes"][[axis1, axis2]].detach().cpu().numpy()
    env_reduced = pca.transform(env_data.detach().cpu().numpy())
    return env_reduced @ tdr_axes.T


def get_epoch_act(
    model_name,
    epoch,
    movement_type,
    system,
    average=True,
    speed_cond=None,
    delay_cond=1,
    batch_size=32,
    use_tdr=False,
    tdr_timepoint=None,
):
    """
    Extract trial-aligned activity vectors at a specified epoch across environments.

    Runs a trained model across extension or extension-retraction environments
    and returns activity from hidden state or muscle activations.

    Parameters
    ----------
    model_name : str
        Name of the trained model (used to locate checkpoints and hyperparameters).
    epoch : str
        Epoch from which to extract activity (e.g., 'delay', 'stable', 'extension', 'retraction', 'hold').
    system : str
        Trial-data key to analyze, typically "h" or "muscle_acts".
    movement_type : str
        Movement type: "extension" (single movement) or "extension_retraction" (compound movement).
    speed_cond : int, sequence of int, or None, optional
        Speed condition(s) for the trials. If None, uses all 10 speed conditions.
    delay_cond : int, optional
        Delay condition for the trials (default: 1).
    batch_size : int, optional
        Number of trials to simulate per environment (default: 256).
    use_tdr : bool, optional
        If True, extracts activity at the supplied TDR max-norm timepoint.
    tdr_timepoint : int, optional
        TDR timepoint within the TDR epoch to use when `use_tdr=True`.

    Returns
    -------
    epoch_pca : sklearn.decomposition.PCA
        PCA object fitted on activity vectors at the specified epoch across all environments.
    env_hs : list of Tensor
        List containing `[batch_size, 1, size]` tensors of activity for each environment.

    Raises
    ------
    ValueError
        If an unknown `system`, `movement_type`, or `epoch` is provided.
    """

    model_path = f"checkpoints/{model_name}"
    test = Test(model_path, model_name)

    if use_tdr and tdr_timepoint is None:
        raise ValueError("tdr_timepoint is required when use_tdr=True")

    if speed_cond is None:
        speed_conds = range(10)
    elif np.isscalar(speed_cond):
        speed_conds = [int(speed_cond)]
    else:
        speed_conds = [int(speed) for speed in speed_cond]

    base_options = {
        "batch_size": batch_size,
        "reach_conds": np.arange(0, 32, int(32 / batch_size)),
        "deterministic": True,
        "delay_cond": delay_cond,
    }

    env_hs = []

    if movement_type == "extension":
        envs_to_use = extension_dict.copy()
    elif movement_type == "extension_retraction":
        envs_to_use = retraction_dict.copy()
    else:
        raise ValueError

    for env in envs_to_use:
        speed_hs = []
        for speed in speed_conds:
            options = base_options.copy()
            options["speed_cond"] = speed
            trial_data = test.trial(
                options,
                env_dict[env],
            )

            # Do not include to first 10-20 timesteps of movement epoch
            end_stable = trial_data["epoch_bounds"]["stable"][1] - 1
            end_delay = trial_data["epoch_bounds"]["delay"][1] - 1
            end_movement = trial_data["epoch_bounds"]["movement"][1] - 1
            end_hold = trial_data["epoch_bounds"]["hold"][1] - 1

            if use_tdr:
                tdr_epoch = _tdr_epoch_for_epoch_pcs(epoch)
                epoch_start, epoch_end = trial_data["epoch_bounds"][tdr_epoch]
                timestep = min(epoch_start + int(tdr_timepoint), epoch_end - 1)
                act = trial_data[system][:, timestep]
            elif epoch == "stable":
                act = trial_data[system][:, end_stable]
            elif epoch == "delay":
                act = trial_data[system][:, end_delay]
            elif epoch == "hold":
                act = trial_data[system][:, end_hold]
            elif epoch == "extension" and movement_type == "extension_retraction":
                middle_movement = get_middle_movement(trial_data)
                act = trial_data[system][:, middle_movement]
            elif epoch == "extension" and movement_type == "extension":
                act = trial_data[system][:, end_movement]
            elif epoch == "retraction":
                assert movement_type == "extension_retraction"
                act = trial_data[system][:, end_movement]
            else:
                raise ValueError

            speed_hs.append(act)

        act = torch.cat(speed_hs, dim=0)
        if average:
            env_hs.append(act.mean(dim=0).unsqueeze(0))
        else:
            env_hs.append(act)

    return env_hs, envs_to_use


def plot_primitive_axes(
    model_name,
    epoch,
    movement_type,
    system,
    average=True,
    add_new_rule_inputs=False,
    plot_3d=False,
    use_tdr=True,
    axis1=0,
    axis2=1,
):
    """Generate and save the plot associated with this analysis helper.

    The helper prepares the model path, loads or simulates the required trial
    data, applies the local analysis transform, and writes the resulting figure
    to the corresponding ``results`` subdirectory. It does not return analysis
    data; downstream use should read the saved figure or the cached inputs used
    to create it.
    """
    exp_path = f"results/{model_name}/compositionality/pcs"
    create_dir(exp_path)

    assert system == "h" or system == "muscle_acts"
    if use_tdr:
        if plot_3d:
            raise ValueError("TDR projection plotting is 2D only")
        _tdr_validate_variables(axis1, axis2)

    if use_tdr:
        tdr_details = tdr(
            model_name,
            system=system,
            epoch=_tdr_epoch_for_epoch_pcs(epoch),
            delay_cond=2,
            return_details=True,
        )
        tdr_timepoint = _tdr_selected_timepoint(tdr_details, (axis1, axis2))
    else:
        tdr_details = None
        tdr_timepoint = None

    env_hs, envs_to_use = get_epoch_act(
        model_name,
        epoch,
        movement_type,
        system,
        average=average,
        use_tdr=use_tdr,
        tdr_timepoint=tdr_timepoint,
    )

    if not use_tdr:
        epoch_pca = PCA(n_components=3)
        epoch_pca.fit(torch.cat(env_hs, dim=0))

    colors = plt.cm.tab10(np.linspace(0, 1, len(env_dict)))
    env_color_dict = {}

    # Adding colors for easier indexing
    for env, color in zip(env_dict, colors):
        env_color_dict[env] = color

    handles = []

    if plot_3d:
        _, ax = ax_3d_no_grid()
    else:
        _, ax = no_ticks_2d_ax()

    for env_data, env in zip(env_hs, envs_to_use):
        # Create patches with no border
        handles.append(
            mpatches.Patch(color=env_color_dict[env], label=env, edgecolor="none")
        )

        # transform
        if use_tdr:
            h_proj = _project_epoch_activity_onto_tdr(
                env_data, tdr_details, axis1, axis2
            )
        else:
            h_proj = epoch_pca.transform(env_data)

        # Plot the 3D line
        if plot_3d:
            ax.scatter(
                h_proj[:, 0],
                h_proj[:, 1],
                h_proj[:, 2],
                color=env_color_dict[env],
                s=250,
                alpha=0.75,
            )
        else:
            ax.scatter(
                h_proj[:, 0],
                h_proj[:, 1],
                color=env_color_dict[env],
                s=250,
                alpha=0.75,
            )

    if use_tdr:
        ax.set_xlabel(TDR_VARIABLE_NAMES[axis1])
        ax.set_ylabel(TDR_VARIABLE_NAMES[axis2])
        save_path = os.path.join(
            f"results/{model_name}/compositionality/tdr",
            system,
            f"{epoch}_{movement_type}_{TDR_VARIABLE_NAMES[axis1]}_{TDR_VARIABLE_NAMES[axis2]}",
        )
    else:
        save_path = os.path.join(exp_path, system, f"{epoch}_{movement_type}_pcs")

    save_fig(save_path, eps=True)


######################################################
#            Rule Input Experiments                  #
######################################################


def _replace_rule_input(composite_inp, obs):
    """Internal helper for the analysis routines in this module.

    Parameters are supplied by the public experiment functions rather than the
    command line directly. The helper keeps repeated data preparation, plotting,
    or numerical logic in one place so figure-generation wrappers stay concise.
    """
    B, _ = obs.shape
    # This will not account for greater than two
    if composite_inp.dim() < 2:
        composite_inp = composite_inp.repeat(B, 1)
    obs_new_rule = torch.cat([composite_inp, obs[:, 10:]], dim=1)
    return obs_new_rule


def _create_composite_input(desired_movement, options, rule_per_batch=True):
    # desired movement represents the end result kinematic (say a curved reach)
    # The composite inputs that generate that movement will be manually crafted and tested

    # Desired movement can be any movement except reach and reachback
    """Internal helper for the analysis routines in this module.

    Parameters are supplied by the public experiment functions rather than the
    command line directly. The helper keeps repeated data preparation, plotting,
    or numerical logic in one place so figure-generation wrappers stay concise.
    """
    if rule_per_batch:
        batch_size = options["batch_size"]
    else:
        batch_size = 1

    if desired_movement == "Reach":
        reach_inp = torch.zeros(size=(batch_size, 1))
        clkcr_inp = nn.Parameter(torch.ones(size=(batch_size, 1)))
        cclkcr_inp = nn.Parameter(torch.ones(size=(batch_size, 1)))
        sin_inp = nn.Parameter(torch.ones(size=(batch_size, 1)))
        invsin_inp = nn.Parameter(torch.ones(size=(batch_size, 1)))
        other_inputs = torch.zeros(size=(batch_size, 5))

        optimizer = optim.Adam([clkcr_inp, cclkcr_inp, sin_inp, invsin_inp], lr=0.1)

    # Desired movement can be any movement except reach and reachback
    elif desired_movement == "ClkCurvedReach":
        reach_inp = nn.Parameter(torch.ones(size=(batch_size, 1)))
        clkcr_inp = torch.zeros(size=(batch_size, 1))
        cclkcr_inp = nn.Parameter(torch.ones(size=(batch_size, 1)))
        sin_inp = nn.Parameter(torch.ones(size=(batch_size, 1)))
        invsin_inp = nn.Parameter(torch.ones(size=(batch_size, 1)))
        other_inputs = torch.zeros(size=(batch_size, 5))

        optimizer = optim.Adam([reach_inp, cclkcr_inp, sin_inp, invsin_inp], lr=0.1)

    elif desired_movement == "CClkCurvedReach":
        reach_inp = nn.Parameter(torch.ones(size=(batch_size, 1)))
        clkcr_inp = nn.Parameter(torch.ones(size=(batch_size, 1)))
        cclkcr_inp = torch.zeros(size=(batch_size, 1))
        sin_inp = nn.Parameter(torch.ones(size=(batch_size, 1)))
        invsin_inp = nn.Parameter(torch.ones(size=(batch_size, 1)))
        other_inputs = torch.zeros(size=(batch_size, 5))

        optimizer = optim.Adam([reach_inp, clkcr_inp, sin_inp, invsin_inp], lr=0.1)

    elif desired_movement == "Sinusoid":
        reach_inp = nn.Parameter(torch.ones(size=(batch_size, 1)))
        clkcr_inp = nn.Parameter(torch.ones(size=(batch_size, 1)))
        cclkcr_inp = nn.Parameter(torch.ones(size=(batch_size, 1)))
        sin_inp = torch.zeros(size=(batch_size, 1))
        invsin_inp = nn.Parameter(torch.ones(size=(batch_size, 1)))
        other_inputs = torch.zeros(size=(batch_size, 5))

        optimizer = optim.Adam([reach_inp, clkcr_inp, cclkcr_inp, invsin_inp], lr=0.1)

    elif desired_movement == "InvSinusoid":
        reach_inp = nn.Parameter(torch.ones(size=(batch_size, 1)))
        clkcr_inp = nn.Parameter(torch.ones(size=(batch_size, 1)))
        cclkcr_inp = nn.Parameter(torch.ones(size=(batch_size, 1)))
        sin_inp = nn.Parameter(torch.ones(size=(batch_size, 1)))
        invsin_inp = torch.zeros(size=(batch_size, 1))
        other_inputs = torch.zeros(size=(batch_size, 5))

        optimizer = optim.Adam([reach_inp, clkcr_inp, cclkcr_inp, sin_inp], lr=0.1)
    else:
        raise ValueError

    return (
        reach_inp,
        clkcr_inp,
        cclkcr_inp,
        sin_inp,
        invsin_inp,
        other_inputs,
        optimizer,
    )


def composite_input_optimization(
    model_path,
    model_name,
    options,
    env,
    desired_movement,
    noise=False,
    noise_act=0.1,
    noise_inp=0.01,
    num_iters=250,
    rule_per_batch=True,
):
    """
    Runs a test episode in the specified environment using a trained RNN or GRU policy.

    Parameters:
    -----------
    model_path : str
        Path to the trained model directory.
    model_file : str
        Filename of the model checkpoint.
    options : dict
        Dictionary of environment and test configuration options (e.g., batch size).
    env : callable
        Environment constructor. Should accept an effector keyword argument.
    stim : torch.Tensor, optional
        Tensor to silence or stimulate specific hidden units. Default is None.
    noise : bool, optional
        Whether to inject noise into the network. Default is False.
    noise_act : float, optional
        Standard deviation of noise added to activations. Default is 0.1.
    noise_inp : float, optional
        Standard deviation of noise added to inputs. Default is 0.01.
    add_new_rule_inputs : bool, optional
        Whether to add additional rule inputs to the RNN. Default is False.
    num_new_inputs : int, optional
        Number of new rule inputs to add if `add_new_rule_inputs` is True. Default is 10.

    Returns:
    --------
    trial_data : dict
        Dictionary containing recorded trajectories and internal states for the episode, including:
        - 'h', 'x': hidden and internal states
        - 'action': actions taken by the model
        - 'obs': observations received
        - 'xy', 'tg': fingertip positions and target positions
        - 'muscle_acts': muscle activations
        - 'epoch_bounds': dictionary from the environment
    """

    test = Test(
        model_path,
        model_name,
        noise_level_act=noise_act,
        noise_level_inp=noise_inp,
        device="cpu",
    )
    test.batch_size = options["batch_size"]
    policy = test.policy

    effector = mn.effector.RigidTendonArm26(mn.muscle.MujocoHillMuscle())
    inp1, inp2, inp3, inp4, inp5, inp6, optimizer = _create_composite_input(
        desired_movement, options, rule_per_batch=rule_per_batch
    )

    best_trial_data = {}
    best_loss = np.inf
    training_losses = []

    print(f"\nBeginning optimization for {desired_movement}")

    for it in range(num_iters):
        # initialize batch
        x = torch.zeros(size=(test.batch_size, test.hid_size))
        h = torch.zeros(size=(test.batch_size, test.hid_size))

        env_tmp = env(
            effector=effector,
            zero_feedback=test.zero_feedback,
            single_env=test.single_env,
        )
        obs, info = env_tmp.reset(testing=True, options=options)

        terminated = False
        trial_data = {}
        timesteps = 0

        trial_data["h"] = []
        trial_data["x"] = []
        trial_data["action"] = []
        trial_data["muscle_acts"] = []
        trial_data["obs"] = []
        trial_data["xy"] = []
        trial_data["tg"] = []

        ep_t = 0
        # simulate whole episode
        while not terminated:
            # Check if doing composite inputs
            composite_inp = torch.cat([inp1, inp2, inp3, inp4, inp5, inp6], dim=1)
            if not rule_per_batch:
                composite_inp = composite_inp.repeat(test.batch_size, 1)
            obs = _replace_rule_input(composite_inp, obs)

            x, h, action = policy(obs, x, h, noise=noise)

            # Advance the environment with the current policy action.
            obs, _, terminated, info = env_tmp.step(timesteps, action=action)

            timesteps += 1

            # Store step-wise model state, inputs, actions, and endpoint position.
            trial_data["h"].append(h.unsqueeze(1))  # trajectories
            trial_data["x"].append(x.unsqueeze(1))  # trajectories
            trial_data["action"].append(action.unsqueeze(1))  # targets
            trial_data["obs"].append(obs.unsqueeze(1))  # targets
            trial_data["xy"].append(
                info["states"]["fingertip"][:, None, :]
            )  # trajectories
            trial_data["tg"].append(info["goal"][:, None, :])  # targets
            trial_data["muscle_acts"].append(
                info["states"]["muscle"][:, 0].unsqueeze(1)
            )

            # small check just in case something goes wrong in here
            ep_t += 1
            if ep_t > 10000:
                terminated = True

        # Concatenate all data into single tensor
        for key in trial_data:
            trial_data[key] = torch.cat(trial_data[key], dim=1)

        position_loss = MultitaskTrainer.l1_dist(
            trial_data["xy"], trial_data["tg"]
        )  # L1 loss on position
        muscle_act_loss = MultitaskTrainer.l1_muscle_act(
            trial_data["muscle_acts"], test.l1_muscle_act_scale
        )
        rate_loss = MultitaskTrainer.l1_rate(trial_data["h"], test.l1_rate_scale)
        if test.activation_name != "tanh":
            dynamics_loss = MultitaskTrainer.simple_dynamics(
                trial_data["h"], policy.mrnn, weight=test.simple_dynamics_weight
            )
        else:
            dynamics_loss = torch.zeros_like(position_loss)

        loss = position_loss + muscle_act_loss + rate_loss + dynamics_loss
        if it % 25 == 0:
            print(
                f"Iteration {it:04d} | "
                f"total={loss.item():.6f} | "
                f"position={position_loss.item():.6f} | "
                f"muscle_act={muscle_act_loss.item():.6f} | "
                f"rate={rate_loss.item():.6f} | "
                f"dynamics={dynamics_loss.item():.6f}"
            )
        training_losses.append(loss.item())

        trial_data["rule_input"] = composite_inp.detach().clone()

        if loss < best_loss:
            best_trial_data = trial_data
            best_loss = loss.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    for key in trial_data:
        best_trial_data[key] = best_trial_data[key].detach()
    best_trial_data["epoch_bounds"] = env_tmp.epoch_bounds
    best_trial_data["test_loss"] = training_losses

    return best_trial_data


def test_sequential_inputs(
    model_path,
    model_name,
    options,
    extension,
    retraction,
    noise=False,
    noise_act=0.1,
    noise_inp=0.01,
):
    """
    Runs a test episode in the specified environment using a trained RNN or GRU policy.

    Parameters:
    -----------
    model_path : str
        Path to the trained model directory.
    model_file : str
        Filename of the model checkpoint.
    options : dict
        Dictionary of environment and test configuration options (e.g., batch size).
    env : callable
        Environment constructor. Should accept an effector keyword argument.
    stim : torch.Tensor, optional
        Tensor to silence or stimulate specific hidden units. Default is None.
    noise : bool, optional
        Whether to inject noise into the network. Default is False.
    noise_act : float, optional
        Standard deviation of noise added to activations. Default is 0.1.
    noise_inp : float, optional
        Standard deviation of noise added to inputs. Default is 0.01.
    add_new_rule_inputs : bool, optional
        Whether to add additional rule inputs to the RNN. Default is False.
    num_new_inputs : int, optional
        Number of new rule inputs to add if `add_new_rule_inputs` is True. Default is 10.

    Returns:
    --------
    trial_data : dict
        Dictionary containing recorded trajectories and internal states for the episode, including:
        - 'h', 'x': hidden and internal states
        - 'action': actions taken by the model
        - 'obs': observations received
        - 'xy', 'tg': fingertip positions and target positions
        - 'muscle_acts': muscle activations
        - 'epoch_bounds': dictionary from the environment
    """

    effector = mn.effector.RigidTendonArm26(mn.muscle.MujocoHillMuscle())
    test = Test(
        model_path,
        model_name,
        noise_level_act=noise_act,
        noise_level_inp=noise_inp,
        device="cpu",
    )
    extension_env = extension(
        effector=effector,
        zero_feedback=test.zero_feedback,
        single_env=test.single_env,
    )
    retraction_env = retraction(
        effector=effector,
        zero_feedback=test.zero_feedback,
        single_env=test.single_env,
    )
    test.batch_size = options["batch_size"]
    policy = test.policy

    # initialize batch
    x = torch.zeros(size=(test.batch_size, test.hid_size))
    h = torch.zeros(size=(test.batch_size, test.hid_size))

    obs, info = retraction_env.reset(testing=True, options=options)
    _, _ = extension_env.reset(testing=True, options=options)

    extension_rule_input = extension_env.rule_input
    retraction_rule_input = retraction_env.rule_input

    middle_movement = int(
        (
            retraction_env.epoch_bounds["movement"][1]
            + retraction_env.epoch_bounds["movement"][0]
        )
        / 2
    )
    terminated = False
    trial_data = {}
    timesteps = 0

    trial_data["h"] = []
    trial_data["x"] = []
    trial_data["action"] = []
    trial_data["muscle_acts"] = []
    trial_data["obs"] = []
    trial_data["xy"] = []
    trial_data["tg"] = []

    # simulate whole episode
    while not terminated:  # will run until `max_ep_duration` is reached
        with torch.no_grad():
            if timesteps < middle_movement:
                obs = _replace_rule_input(extension_rule_input, obs)

            if timesteps >= middle_movement:
                obs = _replace_rule_input(retraction_rule_input, obs)

            x, h, action = policy(obs, x, h, noise=noise)

            # Advance the environment with the current policy action.
            obs, _, terminated, info = retraction_env.step(timesteps, action=action)

        timesteps += 1

        # Store step-wise model state, inputs, actions, and endpoint position.
        trial_data["h"].append(h.unsqueeze(1))  # trajectories
        trial_data["x"].append(x.unsqueeze(1))  # trajectories
        trial_data["action"].append(action.unsqueeze(1))  # targets
        trial_data["obs"].append(obs.unsqueeze(1))  # targets
        trial_data["xy"].append(info["states"]["fingertip"][:, None, :])  # trajectories
        trial_data["tg"].append(info["goal"][:, None, :])  # targets
        trial_data["muscle_acts"].append(info["states"]["muscle"][:, 0].unsqueeze(1))

    # Concatenate all data into single tensor
    for key in trial_data:
        trial_data[key] = torch.cat(trial_data[key], dim=1)

    loss = MultitaskTrainer.l1_dist(
        trial_data["xy"], trial_data["tg"]
    )  # L1 loss on position
    trial_data["test_loss"] = loss

    trial_data["epoch_bounds"] = retraction_env.epoch_bounds

    return trial_data


def sequential_input_kinematics(model_name, extension, retraction):
    """Run the research analysis encoded by ``sequential_input_kinematics``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    model_path = f"checkpoints/{model_name}"
    exp_path = (
        f"results/{model_name}/compositionality/sequential_rule_inputs/kinematics"
    )
    colors_conds = plt.cm.inferno(np.linspace(0, 1, 8))
    options = {
        "batch_size": 4,
        "reach_conds": np.arange(0, 32, 8),
        "speed_cond": 5,
        "deterministic": True,
        "delay_cond": 2,
    }

    extension_env = env_dict[extension]
    retraction_env = env_dict[retraction]

    trial_data = test_sequential_inputs(
        model_path, model_name, options, extension_env, retraction_env
    )
    kinematics = trial_data["xy"]
    middle_movement = get_middle_movement(trial_data)

    _, ax = empty_2d_ax()
    for cond in range(kinematics.shape[0]):
        ax.plot(
            kinematics[cond, :middle_movement, 0],
            kinematics[cond, :middle_movement, 1],
            linewidth=4,
            color=colors_conds[cond],
            alpha=0.25,
            linestyle="dashed",
        )
        ax.plot(
            kinematics[cond, middle_movement:, 0],
            kinematics[cond, middle_movement:, 1],
            linewidth=4,
            color=colors_conds[cond],
        )
        ax.scatter(
            kinematics[cond, 0, 0],
            kinematics[cond, 0, 1],
            s=100,
            marker="^",
            color=colors_conds[cond],
        )
        ax.scatter(
            kinematics[cond, -1, 0],
            kinematics[cond, -1, 1],
            s=100,
            marker="x",
            color=colors_conds[cond],
        )
    save_fig(os.path.join(exp_path, f"{extension}_{retraction}"), eps=True)

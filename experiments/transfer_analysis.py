import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

import warnings

warnings.filterwarnings("ignore")

import os
from utils.plot_utils import empty_3d, save_fig
import matplotlib.pyplot as plt
import numpy as np
import config
import tqdm as tqdm
from utils.exp_utils import env_dict
from modules.test import Test
import itertools
import scipy
import torch
from sklearn.decomposition import PCA
from utils.exp_utils import (
    convert_motif_dict_to_list,
    angles_from_combinations,
    shapes_from_combinations,
)

plt.rcParams.update({"font.size": 18})  # Sets default font size for all text

cclkcurvedreach = ["CClkCurvedReach"]
cclkcycle = ["CClkCycle2"]

# These are included in task pairings
extension_movements_half_cclkcurvedreach = [
    "Reach",
    "ClkCurvedReach",
    "Sinusoid",
    "InvSinusoid",
]

extension_movements_full_cclkcurvedreach = [
    "ReachBack1",
    "ClkCycle1",
    "CClkCycle1",
    "Figure81",
    "InvFigure81",
]

retraction_movements_full_cclkcurvedreach = [
    "ReachBack2",
    "ClkCycle2",
    "CClkCycle2",
    "Figure82",
    "InvFigure82",
]

# InvSinusoid combinations
cclkcurvedreach_extension1 = list(
    itertools.product(extension_movements_half_cclkcurvedreach, cclkcurvedreach)
)
cclkcurvedreach_extension2 = list(
    itertools.product(extension_movements_full_cclkcurvedreach, cclkcurvedreach)
)
cclkcurvedreach_extension = [*cclkcurvedreach_extension1, *cclkcurvedreach_extension2]
cclkcurvedreach_retraction = list(
    itertools.product(retraction_movements_full_cclkcurvedreach, cclkcurvedreach)
)

# These are included in task pairings
extension_movements_half_cclkcycle = [
    "Reach",
    "ClkCurvedReach",
    "CClkCurvedReach",
    "Sinusoid",
    "InvSinusoid",
]

extension_movements_full_cclkcycle = [
    "ReachBack1",
    "ClkCycle1",
    "CClkCycle1",
    "Figure81",
    "InvFigure81",
]

retraction_movements_full_cclkcycle = [
    "ReachBack2",
    "ClkCycle2",
    "Figure82",
    "InvFigure82",
]


# InvFigure8 combinations
cclkcycle_extension1 = list(
    itertools.product(extension_movements_half_cclkcycle, cclkcycle)
)
cclkcycle_extension2 = list(
    itertools.product(extension_movements_full_cclkcycle, cclkcycle)
)
cclkcycle_extension = [*cclkcycle_extension1, *cclkcycle_extension2]
cclkcycle_retraction = list(
    itertools.product(retraction_movements_full_cclkcycle, cclkcycle)
)


def _plot_bar(
    combinations,
    metric,
    exp_path,
    metric_name,
    combination_labels,
    combination_colors,
    heldout_task,
):
    """Internal helper for the analysis routines in this module.

    Parameters are supplied by the public experiment functions rather than the
    command line directly. The helper keeps repeated data preparation, plotting,
    or numerical logic in one place so figure-generation wrappers stay concise.
    """
    fig = plt.figure(figsize=(2, 4))
    ax = fig.add_subplot(111)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    combination_means = []
    combination_stds = []
    combination_data = {}
    for l, combination in enumerate(combinations):
        task_metric = convert_motif_dict_to_list(combination, metric)
        combination_data[combination_labels[l]] = task_metric
        combination_means.append(sum(task_metric) / len(task_metric))
        combination_stds.append(np.std(task_metric, ddof=1))
    plt.bar(
        combination_labels,
        combination_means,
        yerr=combination_stds,
        capsize=10,
        color=combination_colors,
        edgecolor="black",
    )

    if "angles" in metric_name:
        plt.yticks([0, 1.5])
    elif "shapes" in metric_name:
        plt.yticks([0, 1])
    plt.xticks([])
    save_fig(
        os.path.join(exp_path, "movement", metric_name + f"_{heldout_task}"), eps=True
    )

    combination_labels = list(itertools.combinations(combination_data, 2))
    # Print out significance here
    for combination in combination_labels:
        result = scipy.stats.mannwhitneyu(
            combination_data[combination[0]], combination_data[combination[1]]
        )
        pvalue = result[1]
        if pvalue < 0.001:
            pvalue_str = "***"
        elif pvalue < 0.01:
            pvalue_str = "**"
        elif pvalue < 0.05:
            pvalue_str = "*"
        else:
            pvalue_str = " "
        print(
            f"pvalue for {combination[0]} and {combination[1]} in metric {metric_name} is: {pvalue_str}"
        )


def _project_trial_data_h_with_shared_pca(trial_data_h, n_components=12):
    """Project all collected hidden-state trajectories into one shared PCA space.

    The transfer-alignment metrics compare trajectories from many tasks. This
    helper first fits PCA on the concatenation of every condition and timestep
    across all entries in ``trial_data_h`` so all tasks are represented in the
    same low-dimensional basis. Each task is then transformed independently and
    reshaped back to ``[conditions, timesteps, components]`` for the downstream
    angle and Procrustes-shape calculations.
    """

    flattened_activity = []
    for activity in trial_data_h.values():
        activity_np = activity.detach().cpu().numpy()
        flattened_activity.append(activity_np.reshape(-1, activity_np.shape[-1]))

    pca = PCA(n_components=n_components)
    pca.fit(np.concatenate(flattened_activity, axis=0))

    projected_trial_data_h = {}
    for env, activity in trial_data_h.items():
        activity_np = activity.detach().cpu().numpy()
        original_shape = activity_np.shape[:-1]
        projected = pca.transform(activity_np.reshape(-1, activity_np.shape[-1]))
        projected = projected.reshape(*original_shape, n_components)
        projected_trial_data_h[env] = torch.as_tensor(
            projected, dtype=activity.dtype, device=activity.device
        )

    return projected_trial_data_h


def _movement_activity(trial_data):
    """Return hidden activity from the full movement epoch."""

    mov_beg = trial_data["epoch_bounds"]["movement"][0]
    mov_end = trial_data["epoch_bounds"]["movement"][1]
    return trial_data["h"][:, mov_beg + 10 : mov_end]


def _cclkcycle_activity(trial_data, movement_portion):
    """Return hidden activity from one half of the CClkCycle movement epoch."""

    mov_beg = trial_data["epoch_bounds"]["movement"][0]
    mov_end = trial_data["epoch_bounds"]["movement"][1]
    mov_mid = int((mov_beg + mov_end) / 2)

    if movement_portion == "extension":
        return trial_data["h"][:, mov_beg + 10 : mov_mid]
    if movement_portion == "retraction":
        return trial_data["h"][:, mov_mid + 10 : mov_end]
    raise ValueError(f"Unknown movement_portion: {movement_portion}")


def _project_two_activities(activity_1, activity_2, n_components=3):
    """Fit PCA on two activity arrays and return both trajectories in PCA space."""

    activity_1_np = activity_1.detach().cpu().numpy()
    activity_2_np = activity_2.detach().cpu().numpy()

    flat_activity = np.concatenate(
        [
            activity_1_np.reshape(-1, activity_1_np.shape[-1]),
            activity_2_np.reshape(-1, activity_2_np.shape[-1]),
        ],
        axis=0,
    )
    pca = PCA(n_components=n_components)
    pca.fit(flat_activity)

    projected_1 = pca.transform(activity_1_np.reshape(-1, activity_1_np.shape[-1]))
    projected_2 = pca.transform(activity_2_np.reshape(-1, activity_2_np.shape[-1]))

    projected_1 = projected_1.reshape(*activity_1_np.shape[:-1], n_components)
    projected_2 = projected_2.reshape(*activity_2_np.shape[:-1], n_components)

    return projected_1, projected_2


def _plot_cclkcurvedreach_cclkcycle_overlay(model_name, movement_portion):
    """Plot transfer-model CClkCurvedReach and CClkCycle activity in shared 3D PCA space."""

    model_path = f"checkpoints/{model_name}"
    transfer_test = Test(model_path, model_name)
    exp_path = f"results/{model_name}/transfer_analysis"

    options = {
        "batch_size": 16,
        "reach_conds": np.arange(0, 32, 2),
        "speed_cond": 1,
        "deterministic": True,
    }

    cclkcurvedreach_trial_data = transfer_test.trial(
        options, env=env_dict["CClkCurvedReach"], noise=False
    )
    cclkcycle_trial_data = transfer_test.trial(
        options, env=env_dict["CClkCycle"], noise=False
    )

    cclkcurvedreach_activity = _movement_activity(cclkcurvedreach_trial_data)
    cclkcycle_activity = _cclkcycle_activity(cclkcycle_trial_data, movement_portion)
    cclkcurvedreach_pca, cclkcycle_pca = _project_two_activities(
        cclkcurvedreach_activity, cclkcycle_activity, n_components=3
    )

    fig, ax = empty_3d()
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_alpha(0)

    all_projected = np.concatenate([cclkcurvedreach_pca, cclkcycle_pca], axis=0)
    z_min = all_projected[:, :, 2].min()
    z_range = np.ptp(all_projected[:, :, 2])
    shadow_z = z_min - 0.08 * z_range

    for trajectory in cclkcycle_pca:
        ax.plot(
            trajectory[:, 0],
            trajectory[:, 1],
            np.full(trajectory.shape[0], shadow_z),
            color="0.75",
            linewidth=3,
            alpha=0.35,
            zorder=0,
        )
        ax.plot(
            trajectory[:, 0],
            trajectory[:, 1],
            trajectory[:, 2],
            color="orange",
            linewidth=3,
            alpha=0.5,
        )
        ax.scatter(
            trajectory[0, 0],
            trajectory[0, 1],
            trajectory[0, 2],
            color="orange",
            marker="^",
            s=80,
            depthshade=False,
        )
        ax.scatter(
            trajectory[-1, 0],
            trajectory[-1, 1],
            trajectory[-1, 2],
            color="orange",
            marker="x",
            s=80,
            depthshade=False,
        )
    for trajectory in cclkcurvedreach_pca:
        ax.plot(
            trajectory[:, 0],
            trajectory[:, 1],
            np.full(trajectory.shape[0], shadow_z),
            color="0.75",
            linewidth=3,
            alpha=0.35,
            zorder=0,
        )
        ax.plot(
            trajectory[:, 0],
            trajectory[:, 1],
            trajectory[:, 2],
            color="black",
            linewidth=3,
            alpha=0.5,
        )
        ax.scatter(
            trajectory[0, 0],
            trajectory[0, 1],
            trajectory[0, 2],
            color="black",
            marker="^",
            s=80,
            depthshade=False,
        )
        ax.scatter(
            trajectory[-1, 0],
            trajectory[-1, 1],
            trajectory[-1, 2],
            color="black",
            marker="x",
            s=80,
            depthshade=False,
        )

    save_fig(
        os.path.join(
            exp_path,
            "movement",
            f"cclkcurvedreach_cclkcycle_{movement_portion}_pca_overlay",
        ),
        eps=True,
    )


def _trajectory_alignment(
    model_name, all_subsets, all_subset_labels, all_subset_colors, heldout_task
):
    """Internal helper for the analysis routines in this module.

    Parameters are supplied by the public experiment functions rather than the
    command line directly. The helper keeps repeated data preparation, plotting,
    or numerical logic in one place so figure-generation wrappers stay concise.
    """
    model_path_heldout = "checkpoints/rnn256_softplus_heldout"
    model_name_heldout = "rnn256_softplus_heldout"

    model_path_heldout_transfer = "checkpoints/rnn256_softplus_heldout_transfer"
    model_name_heldout_transfer = "rnn256_softplus_heldout_transfer"

    exp_path = f"results/{model_name}/transfer_analysis"

    options = {
        "batch_size": 32,
        "reach_conds": np.tile(np.arange(0, 32, 1), int(32 / 32)),
        "speed_cond": 1,
    }

    heldout_test = Test(model_path_heldout, model_name_heldout)
    heldout_transfer_test = Test(
        model_path_heldout_transfer, model_name_heldout_transfer
    )

    trial_data_h = {}
    combinations_h = {}
    for env in env_dict:
        if env == "CClkCurvedReach" or env == "CClkCycle":
            trial_data = heldout_transfer_test.trial(
                options,
                env=env_dict[env],
                noise=False,
            )
        else:
            trial_data = heldout_test.trial(
                options,
                env=env_dict[env],
                noise=False,
            )

        if (
            env == "ReachBack"
            or env == "ClkCycle"
            or env == "CClkCycle"
            or env == "Figure8"
            or env == "InvFigure8"
        ):
            halfway = int(
                (
                    trial_data["epoch_bounds"]["movement"][0]
                    + trial_data["epoch_bounds"]["movement"][1]
                )
                / 2
            )
            trial_data_h[env + "1"] = trial_data["h"][
                :, trial_data["epoch_bounds"]["movement"][0] : halfway
            ]
            trial_data_h[env + "2"] = trial_data["h"][
                :, halfway : trial_data["epoch_bounds"]["movement"][1]
            ]

        else:
            trial_data_h[env] = trial_data["h"][
                :,
                trial_data["epoch_bounds"]["movement"][0] : trial_data["epoch_bounds"][
                    "movement"
                ][1],
            ]

    trial_data_h = _project_trial_data_h_with_shared_pca(trial_data_h, n_components=12)

    # Get all unique pairs of unit activity across tasks
    combination_labels = list(itertools.combinations(trial_data_h, 2))
    for combination_label in combination_labels:
        combinations_h[combination_label] = (
            trial_data_h[combination_label[0]],
            trial_data_h[combination_label[1]],
        )

    print("Computing Angles...")
    angles_h = angles_from_combinations(combinations_h, options["batch_size"])
    print("Computing Shapes...")
    shapes_h = shapes_from_combinations(combinations_h, options["batch_size"])

    all_metrics = {
        "neural_angles": angles_h,
        "neural_shapes": shapes_h,
    }

    # Make each bar plot
    for metric in all_metrics:
        _plot_bar(
            all_subsets,
            all_metrics[metric],
            exp_path,
            metric,
            all_subset_labels,
            all_subset_colors,
            heldout_task,
        )


def cclkcurvedreach_cclkcycle_extension_pca_overlay(model_name):
    """Overlay CClkCurvedReach movement with CClkCycle extension trajectories."""

    _plot_cclkcurvedreach_cclkcycle_overlay(model_name, "extension")


def cclkcurvedreach_cclkcycle_retraction_pca_overlay(model_name):
    """Overlay CClkCurvedReach movement with CClkCycle retraction trajectories."""

    _plot_cclkcurvedreach_cclkcycle_overlay(model_name, "retraction")


def trajectory_alignment_cclkcurvedreach(model_name):
    """Run the research analysis encoded by ``trajectory_alignment_cclkhalfcircle``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    all_subsets = [cclkcurvedreach_extension, cclkcurvedreach_retraction]
    all_subset_labels = ["extension_tasks", "retraction_tasks"]
    all_subset_colors = ["blue", "pink"]
    _trajectory_alignment(
        model_name,
        all_subsets,
        all_subset_labels,
        all_subset_colors,
        "CClkCurvedReach",
    )


def trajectory_alignment_cclkcycle(model_name):
    """Run the research analysis encoded by ``trajectory_alignment_cclkfullcircle``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    all_subsets = [cclkcycle_extension, cclkcycle_retraction]
    all_subset_labels = ["extension_tasks", "retraction_tasks"]
    all_subset_colors = ["blue", "pink"]
    _trajectory_alignment(
        model_name,
        all_subsets,
        all_subset_labels,
        all_subset_colors,
        "CClkCycle",
    )


if __name__ == "__main__":
    # Dispatch the experiment selected by config.config_parser().
    parser = config.config_parser()
    args = parser.parse_args()

    if args.experiment == "trajectory_alignment_cclkcycle":
        trajectory_alignment_cclkcycle(args.model_name)
    elif args.experiment == "trajectory_alignment_cclkcurvedreach":
        trajectory_alignment_cclkcurvedreach(args.model_name)
    elif args.experiment == "cclkcurvedreach_cclkcycle_extension_pca_overlay":
        cclkcurvedreach_cclkcycle_extension_pca_overlay(args.model_name)
    elif args.experiment == "cclkcurvedreach_cclkcycle_retraction_pca_overlay":
        cclkcurvedreach_cclkcycle_retraction_pca_overlay(args.model_name)
    else:
        raise ValueError("Experiment not in this file")

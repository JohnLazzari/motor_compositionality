import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

import warnings

warnings.filterwarnings("ignore")

import os
import matplotlib.pyplot as plt
import numpy as np
import config
import tqdm as tqdm
from utils.manifold_utils import (
    gather_principal_angles,
    gather_vaf_ratio,
    plot_principal_angles,
    plot_vaf_ratio,
    task_ccs,
    network_muscle_mode_similarity,
    gather_all_traj_metrics,
    trajectory_metric_bar_plot,
    plot_metric_scatter,
    task_vaf_ratio,
)
from utils.exp_utils import convert_motif_dict_to_list, env_dict, mov_bounds
from utils.plot_utils import save_fig, standard_2d_ax
from modules.test import Test
from sklearn.decomposition import PCA

plt.rcParams.update({"font.size": 18})  # Sets default font size for all text


def neural_principal_angles_task(model_name):
    """Run the research analysis encoded by ``neural_principal_angles_task``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    exp_path = f"results/{model_name}/pc_angles"
    x, angles_dict, control_array = gather_principal_angles(
        model_name, "neural", "task"
    )
    plt.figure(figsize=(4, 4))
    plot_principal_angles(angles_dict, control_array, x, color="blue", alpha=0.5)
    save_fig(os.path.join(exp_path, "neural_task_principal_angles"), eps=True)


def neural_principal_angles_epoch(model_name):
    """Run the research analysis encoded by ``neural_principal_angles_epoch``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    exp_path = f"results/{model_name}/pc_angles"
    x, angles_dict, control_array = gather_principal_angles(
        model_name, "neural", "epoch"
    )
    plt.figure(figsize=(4, 4))
    plot_principal_angles(angles_dict, control_array, x, color="blue", alpha=0.75)
    save_fig(os.path.join(exp_path, "neural_epoch_principal_angles"), eps=True)


def muscle_principal_angles_task(model_name):
    """Run the research analysis encoded by ``muscle_principal_angles_task``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    exp_path = f"results/{model_name}/pc_angles"
    x, angles_dict, control_array = gather_principal_angles(
        model_name, "muscle", "task"
    )
    plt.figure(figsize=(4, 4))
    plot_principal_angles(angles_dict, control_array, x, color="blue", alpha=0.25)
    save_fig(os.path.join(exp_path, "muscle_task_principal_angles"), eps=True)


def neural_vaf_ratio_task(model_name):
    """Run the research analysis encoded by ``neural_vaf_ratio_task``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    exp_path = f"results/{model_name}/pc_angles"
    vaf_ratio_list, vaf_ratio_control = gather_vaf_ratio(model_name, "neural", "task")
    plt.figure(figsize=(4, 4))
    plot_vaf_ratio(vaf_ratio_list, vaf_ratio_control, color="purple")
    save_fig(os.path.join(exp_path, "neural_task_vaf_ratio"), eps=True)


def _vaf_ratio_task_models(system):
    """Internal helper for the analysis routines in this module.

    Parameters are supplied by the public experiment functions rather than the
    command line directly. The helper keeps repeated data preparation, plotting,
    or numerical logic in one place so figure-generation wrappers stay concise.
    """
    exp_path = "results/compositionality/pc_angles"
    plt.figure(figsize=(4, 4))
    model_names = [
        "rnn256_softplus_latest",
        "rnn256_softplus_muscle_act_feedback",
        "rnn256_softplus_muscle_act_feedback_multitask",
        "rnn256_softplus_nofeedback",
    ]
    model_labels = [
        "feedback",
        "muscle act feedback",
        "muscle act feedback multitask",
        "no feedback",
    ]
    colors = plt.cm.tab10(np.linspace(0, 1, len(model_names)))

    for name, label, color in zip(model_names, model_labels, colors):
        vaf_ratio_list, vaf_ratio_control = gather_vaf_ratio(name, system, "task")
        plot_vaf_ratio(vaf_ratio_list, vaf_ratio_control, color=color, label=label)

    plt.legend(frameon=False, fontsize=8)
    save_fig(os.path.join(exp_path, f"{system}_task_vaf_ratio_models"), eps=True)


def neural_vaf_ratio_task_models():
    """Run the research analysis encoded by ``neural_vaf_ratio_task_models``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    _vaf_ratio_task_models("neural")


def muscle_vaf_ratio_task_models():
    """Run the research analysis encoded by ``muscle_vaf_ratio_task_models``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    _vaf_ratio_task_models("muscle")


def neural_vaf_ratio_epoch(model_name):
    """Run the research analysis encoded by ``neural_vaf_ratio_epoch``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    exp_path = f"results/{model_name}/pc_angles"
    vaf_ratio_list, vaf_ratio_control = gather_vaf_ratio(model_name, "neural", "epoch")
    plt.figure(figsize=(4, 4))
    plot_vaf_ratio(vaf_ratio_list, vaf_ratio_control, color="purple")
    save_fig(os.path.join(exp_path, "neural_epoch_vaf_ratio"), eps=True)


def muscle_vaf_ratio_task(model_name):
    """Run the research analysis encoded by ``muscle_vaf_ratio_task``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    exp_path = f"results/{model_name}/pc_angles"
    vaf_ratio_list, vaf_ratio_control = gather_vaf_ratio(model_name, "muscle", "task")
    plt.figure(figsize=(4, 4))
    plot_vaf_ratio(vaf_ratio_list, vaf_ratio_control, color="purple")
    save_fig(os.path.join(exp_path, "muscle_task_vaf_ratio"), eps=True)


def plot_network_vs_muscle_ccs(model_name):
    """Generate and save the plot associated with this analysis helper.

    The helper prepares the model path, loads or simulates the required trial
    data, applies the local analysis transform, and writes the resulting figure
    to the corresponding ``results`` subdirectory. It does not return analysis
    data; downstream use should read the saved figure or the cached inputs used
    to create it.
    """
    exp_path = f"results/{model_name}/pc_angles"

    network_ccs = task_ccs(model_name, "h")
    muscle_ccs = task_ccs(model_name, "muscle_acts")

    x_muscle = np.arange(1, 5)
    x_network = np.arange(1, 11)
    _, ax = standard_2d_ax()
    for cc in network_ccs:
        ax.plot(x_network, cc, linewidth=4, color="blue", alpha=0.5)
    for cc in muscle_ccs:
        ax.plot(x_muscle, cc, linewidth=4, color="purple", alpha=0.5)
    ax.set_xticks([10])

    save_fig(os.path.join(exp_path, "network_muscle_ccs"), eps=True)


################### Task Metric Experiments ################################


def plot_trajectory_metric_bar_h(model_name):
    """Generate and save the plot associated with this analysis helper.

    The helper prepares the model path, loads or simulates the required trial
    data, applies the local analysis transform, and writes the resulting figure
    to the corresponding ``results`` subdirectory. It does not return analysis
    data; downstream use should read the saved figure or the cached inputs used
    to create it.
    """
    trajectory_metric_bar_plot(model_name, "h")


def plot_trajectory_metric_bar_m(model_name):
    """Generate and save the plot associated with this analysis helper.

    The helper prepares the model path, loads or simulates the required trial
    data, applies the local analysis transform, and writes the resulting figure
    to the corresponding ``results`` subdirectory. It does not return analysis
    data; downstream use should read the saved figure or the cached inputs used
    to create it.
    """
    trajectory_metric_bar_plot(model_name, "muscle_acts")


def plot_shape_dists(model_name):
    """Generate and save the plot associated with this analysis helper.

    The helper prepares the model path, loads or simulates the required trial
    data, applies the local analysis transform, and writes the resulting figure
    to the corresponding ``results`` subdirectory. It does not return analysis
    data; downstream use should read the saved figure or the cached inputs used
    to create it.
    """
    exp_path = f"results/{model_name}/compositionality/alignment"

    _, _, all_metrics_h = gather_all_traj_metrics(model_name, "h")
    _, _, all_metrics_m = gather_all_traj_metrics(model_name, "muscle_acts")

    all_shapes_h = convert_motif_dict_to_list(
        [key for key in all_metrics_h["shapes"].keys()], all_metrics_h["shapes"]
    )
    all_shapes_muscle = convert_motif_dict_to_list(
        [key for key in all_metrics_m["shapes"].keys()], all_metrics_m["shapes"]
    )

    bins = tuple(np.linspace(0, 1, 15))
    weights_data_h = np.ones_like(all_shapes_h) / len(all_shapes_h)
    weights_data_muscle = np.ones_like(all_shapes_muscle) / len(all_shapes_muscle)
    plt.hist(all_shapes_h, color="blue", alpha=0.5, bins=bins, weights=weights_data_h)
    plt.hist(
        all_shapes_muscle,
        color="purple",
        alpha=0.5,
        bins=bins,
        weights=weights_data_muscle,
    )
    plt.axvline(
        sum(all_shapes_h) / len(all_shapes_h),
        color="blue",
        linestyle="dashed",
        linewidth=2,
    )
    plt.axvline(
        sum(all_shapes_muscle) / len(all_shapes_muscle),
        color="purple",
        linestyle="dashed",
        linewidth=2,
    )
    plt.xlim([0, 1])
    save_fig(os.path.join(exp_path, "movement", "neural_muscle_shape_dists"), eps=True)


def _plot_shape_dists_models(system):
    """Internal helper for the analysis routines in this module.

    Parameters are supplied by the public experiment functions rather than the
    command line directly. The helper keeps repeated data preparation, plotting,
    or numerical logic in one place so figure-generation wrappers stay concise.
    """
    exp_path = "results/compositionality/alignment"
    model_names = [
        "rnn256_softplus_latest",
        "rnn256_softplus_nofeedback",
        "rnn256_softplus_muscle_act_feedback_multitask",
        "rnn256_softplus_muscle_act_feedback",
    ]
    model_labels = [
        "feedback",
        "no feedback",
        "muscle act feedback multitask",
        "muscle act feedback",
    ]
    model_colors = {
        "feedback": "#4C78A8",
        "no feedback": "#7F6AAD",
        "muscle act feedback multitask": "#E45756",
        "muscle act feedback": "#72B7B2",
    }
    colors = [model_colors[model_label] for model_label in model_labels]
    bins = tuple(np.linspace(0, 1, 25))

    for name, label, color in zip(model_names, model_labels, colors):
        _, _, all_metrics_h = gather_all_traj_metrics(
            name, system, combination_type="similar_pairs"
        )

        all_shapes_h = convert_motif_dict_to_list(
            [key for key in all_metrics_h["shapes"].keys()], all_metrics_h["shapes"]
        )

        weights_data_h = np.ones_like(all_shapes_h) / len(all_shapes_h)
        plt.hist(
            all_shapes_h,
            alpha=0.5,
            bins=bins,
            weights=weights_data_h,
            color=color,
            label=label,
        )
        plt.axvline(
            sum(all_shapes_h) / len(all_shapes_h),
            color=color,
            linestyle="dashed",
            linewidth=2,
        )

    plt.xlim([0, 0.5])
    plt.xticks([0, 0.5])
    plt.yticks([0, 0.4])
    plt.legend(frameon=False, fontsize=8)
    save_fig(os.path.join(exp_path, f"{system}_shape_dists_all_models"), eps=True)


def plot_shape_dists_models_h():
    """Generate and save the plot associated with this analysis helper.

    The helper prepares the model path, loads or simulates the required trial
    data, applies the local analysis transform, and writes the resulting figure
    to the corresponding ``results`` subdirectory. It does not return analysis
    data; downstream use should read the saved figure or the cached inputs used
    to create it.
    """
    _plot_shape_dists_models("h")


def plot_shape_dists_models_m():
    """Generate and save the plot associated with this analysis helper.

    The helper prepares the model path, loads or simulates the required trial
    data, applies the local analysis transform, and writes the resulting figure
    to the corresponding ``results`` subdirectory. It does not return analysis
    data; downstream use should read the saved figure or the cached inputs used
    to create it.
    """
    _plot_shape_dists_models("muscle_acts")


def plot_angle_dists(model_name):
    """Generate and save the plot associated with this analysis helper.

    The helper prepares the model path, loads or simulates the required trial
    data, applies the local analysis transform, and writes the resulting figure
    to the corresponding ``results`` subdirectory. It does not return analysis
    data; downstream use should read the saved figure or the cached inputs used
    to create it.
    """
    exp_path = f"results/{model_name}/compositionality/alignment"

    _, _, all_metrics_h = gather_all_traj_metrics(model_name, "h")
    _, _, all_metrics_m = gather_all_traj_metrics(model_name, "muscle_acts")

    angle_h_dist = convert_motif_dict_to_list(
        [key for key in all_metrics_h["angles"].keys()], all_metrics_h["angles"]
    )
    angle_muscle_dist = convert_motif_dict_to_list(
        [key for key in all_metrics_m["angles"].keys()], all_metrics_m["angles"]
    )

    bins = tuple(np.linspace(0, 1.5, 15))
    weights_data_h = np.ones_like(angle_h_dist) / len(angle_h_dist)
    weights_data_muscle = np.ones_like(angle_muscle_dist) / len(angle_muscle_dist)
    plt.hist(angle_h_dist, color="blue", alpha=0.5, bins=bins, weights=weights_data_h)
    plt.hist(
        angle_muscle_dist,
        color="purple",
        alpha=0.5,
        bins=bins,
        weights=weights_data_muscle,
    )
    plt.axvline(
        sum(angle_h_dist) / len(angle_h_dist),
        color="blue",
        linestyle="dashed",
        linewidth=2,
    )
    plt.axvline(
        sum(angle_muscle_dist) / len(angle_muscle_dist),
        color="purple",
        linestyle="dashed",
        linewidth=2,
    )
    plt.xlim([0, 1.5])
    save_fig(os.path.join(exp_path, "movement", "neural_muscle_angle_dists"), eps=True)


def plot_metric_scatter_h(model_name):
    """Generate and save the plot associated with this analysis helper.

    The helper prepares the model path, loads or simulates the required trial
    data, applies the local analysis transform, and writes the resulting figure
    to the corresponding ``results`` subdirectory. It does not return analysis
    data; downstream use should read the saved figure or the cached inputs used
    to create it.
    """
    plot_metric_scatter(model_name, "h")


def plot_metric_scatter_m(model_name):
    """Generate and save the plot associated with this analysis helper.

    The helper prepares the model path, loads or simulates the required trial
    data, applies the local analysis transform, and writes the resulting figure
    to the corresponding ``results`` subdirectory. It does not return analysis
    data; downstream use should read the saved figure or the cached inputs used
    to create it.
    """
    plot_metric_scatter(model_name, "muscle_acts")


def _orthonormal_row_basis(vectors):
    """Return an orthonormal row basis spanning the supplied row vectors."""

    q, r = np.linalg.qr(vectors.T)
    rank = np.sum(np.abs(np.diag(r)) > 1e-10)
    return q[:, :rank].T


def _principal_angles_from_row_bases(basis1, basis2):
    """Compute principal angles in degrees between two row-space bases."""

    singular_values = np.linalg.svd(basis1 @ basis2.T, compute_uv=False)
    singular_values = np.clip(singular_values, -1, 1)
    return np.degrees(np.arccos(singular_values))


def output_weights_in_movement_subspace(model_name):
    """Test whether output readout vectors lie in the shared movement subspace.

    The movement subspace is defined as the top 17 PCs of hidden activity pooled
    across every task and all 32 direction conditions during the movement epoch.
    The output subspace is defined by the six hidden-to-muscle readout vectors in
    ``policy.fc.weight``. Principal angles are computed between the 17D movement
    PC basis and the at-most-6D output-weight basis. Because the smaller subspace
    has six vectors, the comparison yields six angles; the remaining movement PCs
    are not directly paired.
    """

    model_path = f"checkpoints/{model_name}"
    exp_path = f"results/{model_name}/pc_angles"
    test = Test(model_path, model_name)
    options = {
        "batch_size": 32,
        "reach_conds": np.arange(32),
        "speed_cond": 1,
        "delay_cond": 1,
        "deterministic": True,
    }

    movement_activity = []
    for env_name, env in tqdm.tqdm(
        env_dict.items(), desc="Gathering movement activity"
    ):
        trial_data = test.trial(options, env, noise=False)
        mov_beg, mov_end = mov_bounds(trial_data)
        h = trial_data["h"][:, mov_beg:mov_end]
        movement_activity.append(h.reshape(-1, h.shape[-1]).detach().cpu().numpy())

    movement_activity = np.concatenate(movement_activity, axis=0)
    movement_pca = PCA(n_components=25)
    movement_pca.fit(movement_activity)
    movement_basis = movement_pca.components_

    output_weights = test.policy.fc.weight.detach().cpu().numpy()
    if (
        output_weights.shape[1] != test.hid_size
        and output_weights.shape[0] == test.hid_size
    ):
        output_weights = output_weights.T
    elif output_weights.shape[1] != test.hid_size:
        raise ValueError(
            "Could not infer output-weight orientation from "
            f"fc.weight shape {output_weights.shape} and hidden size {test.hid_size}."
        )
    output_basis = _orthonormal_row_basis(output_weights)

    angles = _principal_angles_from_row_bases(movement_basis, output_basis)
    print("Principal angles between output weights and 17D movement subspace:")
    for i, angle in enumerate(angles, start=1):
        print(f"  angle {i}: {angle:.3f} degrees")

    _, ax = standard_2d_ax()
    ax.plot(
        np.arange(1, len(angles) + 1), angles, marker="o", linewidth=3, color="black"
    )
    ax.set_xlabel("Output subspace dimension")
    ax.set_ylabel("Principal angle (degrees)")
    ax.set_ylim([0, 90])
    ax.set_xticks(np.arange(1, len(angles) + 1))
    save_fig(
        os.path.join(exp_path, "output_weights_movement_subspace_angles"), eps=True
    )

    return angles


if __name__ == "__main__":
    # Dispatch the experiment selected by config.config_parser().
    parser = config.config_parser()
    args = parser.parse_args()

    # Principal angle analyses.
    if args.experiment == "neural_principal_angles_task":
        neural_principal_angles_task(args.model_name)
    elif args.experiment == "muscle_principal_angles_task":
        muscle_principal_angles_task(args.model_name)
    elif args.experiment == "neural_principal_angles_epoch":
        neural_principal_angles_epoch(args.model_name)
    elif args.experiment == "output_weights_in_movement_subspace":
        output_weights_in_movement_subspace(args.model_name)

    # VAF
    elif args.experiment == "neural_vaf_ratio_task":
        neural_vaf_ratio_task(args.model_name)
    elif args.experiment == "muscle_vaf_ratio_task":
        muscle_vaf_ratio_task(args.model_name)
    elif args.experiment == "neural_vaf_ratio_epoch":
        neural_vaf_ratio_epoch(args.model_name)

    elif args.experiment == "neural_vaf_ratio_task_models":
        neural_vaf_ratio_task_models()
    elif args.experiment == "muscle_vaf_ratio_task_models":
        muscle_vaf_ratio_task_models()

    elif args.experiment == "plot_network_vs_muscle_ccs":
        plot_network_vs_muscle_ccs(args.model_name)

    elif args.experiment == "network_muscle_mode_similarity":
        network_muscle_mode_similarity(args.model_name)

    elif args.experiment == "plot_trajectory_metric_bar_h":
        plot_trajectory_metric_bar_h(args.model_name)
    elif args.experiment == "plot_trajectory_metric_bar_m":
        plot_trajectory_metric_bar_m(args.model_name)
    elif args.experiment == "plot_shape_dists":
        plot_shape_dists(args.model_name)
    elif args.experiment == "plot_angle_dists":
        plot_angle_dists(args.model_name)
    elif args.experiment == "plot_metric_scatter_h":
        plot_metric_scatter_h(args.model_name)
    elif args.experiment == "plot_metric_scatter_m":
        plot_metric_scatter_m(args.model_name)
    elif args.experiment == "task_vaf_ratio":
        task_vaf_ratio(args.model_name)

    elif args.experiment == "plot_shape_dists_models_h":
        plot_shape_dists_models_h()
    elif args.experiment == "plot_shape_dists_models_m":
        plot_shape_dists_models_m()

    else:
        raise ValueError("Experiment not in this file")

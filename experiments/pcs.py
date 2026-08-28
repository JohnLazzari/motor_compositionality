import sys
import os
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

import warnings

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import config
import numpy as np
import scipy
from utils.plot_utils import save_fig, ax_3d_no_grid, standard_2d_ax
from sklearn.decomposition import PCA
from modules.test import Test
from utils.exp_utils import env_dict, extension_dict, retraction_dict, mov_bounds
import tqdm as tqdm
from utils.reduction_utils import plot_pca3d, plot_jpcs

"""PCA and jPCA analysis entry points for task, condition, and model comparisons."""

plt.rcParams.update({"font.size": 18})  # Sets default font size for all text


def plot_neural_pca_delay(model_name):
    """Generate and save the plot associated with this analysis helper.

        The helper prepares the model path, loads or simulates the required trial
        data, applies the local analysis transform, and writes the resulting figure
        to the corresponding ``results`` subdirectory. It does not return analysis
        data; downstream use should read the saved figure or the cached inputs used
        to create it.
    """
    plot_pca3d(model_name, "delay", "neural", "direction")


def plot_neural_pca_movement(model_name):
    """Generate and save the plot associated with this analysis helper.

        The helper prepares the model path, loads or simulates the required trial
        data, applies the local analysis transform, and writes the resulting figure
        to the corresponding ``results`` subdirectory. It does not return analysis
        data; downstream use should read the saved figure or the cached inputs used
        to create it.
    """
    plot_pca3d(model_name, "movement", "neural", "direction")


def plot_motor_pca_delay(model_name):
    """Generate and save the plot associated with this analysis helper.

        The helper prepares the model path, loads or simulates the required trial
        data, applies the local analysis transform, and writes the resulting figure
        to the corresponding ``results`` subdirectory. It does not return analysis
        data; downstream use should read the saved figure or the cached inputs used
        to create it.
    """
    plot_pca3d(model_name, "delay", "muscle", "direction")


def plot_motor_pca_movement(model_name):
    """Generate and save the plot associated with this analysis helper.

        The helper prepares the model path, loads or simulates the required trial
        data, applies the local analysis transform, and writes the resulting figure
        to the corresponding ``results`` subdirectory. It does not return analysis
        data; downstream use should read the saved figure or the cached inputs used
        to create it.
    """
    plot_pca3d(model_name, "movement", "muscle", "direction")


def plot_neural_pca_speeds_delay(model_name):
    """Generate and save the plot associated with this analysis helper.

        The helper prepares the model path, loads or simulates the required trial
        data, applies the local analysis transform, and writes the resulting figure
        to the corresponding ``results`` subdirectory. It does not return analysis
        data; downstream use should read the saved figure or the cached inputs used
        to create it.
    """
    plot_pca3d(model_name, "delay", "neural", "speed")


def plot_neural_pca_speeds_movement(model_name):
    """Generate and save the plot associated with this analysis helper.

        The helper prepares the model path, loads or simulates the required trial
        data, applies the local analysis transform, and writes the resulting figure
        to the corresponding ``results`` subdirectory. It does not return analysis
        data; downstream use should read the saved figure or the cached inputs used
        to create it.
    """
    plot_pca3d(model_name, "movement", "neural", "speed")


def plot_motor_pca_speeds_delay(model_name):
    """Generate and save the plot associated with this analysis helper.

        The helper prepares the model path, loads or simulates the required trial
        data, applies the local analysis transform, and writes the resulting figure
        to the corresponding ``results`` subdirectory. It does not return analysis
        data; downstream use should read the saved figure or the cached inputs used
        to create it.
    """
    plot_pca3d(model_name, "delay", "muscle", "speed")


def plot_motor_pca_speeds_movement(model_name):
    """Generate and save the plot associated with this analysis helper.

        The helper prepares the model path, loads or simulates the required trial
        data, applies the local analysis transform, and writes the resulting figure
        to the corresponding ``results`` subdirectory. It does not return analysis
        data; downstream use should read the saved figure or the cached inputs used
        to create it.
    """
    plot_pca3d(model_name, "movement", "muscle", "speed")


def plot_jpcs_delay(model_name):
    """Generate and save the plot associated with this analysis helper.

        The helper prepares the model path, loads or simulates the required trial
        data, applies the local analysis transform, and writes the resulting figure
        to the corresponding ``results`` subdirectory. It does not return analysis
        data; downstream use should read the saved figure or the cached inputs used
        to create it.
    """
    plot_jpcs(model_name, "delay")


def plot_jpcs_movement(model_name):
    """Generate and save the plot associated with this analysis helper.

        The helper prepares the model path, loads or simulates the required trial
        data, applies the local analysis transform, and writes the resulting figure
        to the corresponding ``results`` subdirectory. It does not return analysis
        data; downstream use should read the saved figure or the cached inputs used
        to create it.
    """
    plot_jpcs(model_name, "movement")


def _model_name_from_checkpoint(model_path):
    """Return the final path component of a checkpoint directory.

        This is used when a function receives a checkpoint path but downstream
        ``Test`` helpers expect the corresponding model-name string.
    """
    return os.path.basename(os.path.normpath(model_path))


def _to_numpy(data):
    """Convert tensors or array-like objects to NumPy arrays for analysis code.

        Torch tensors are detached and moved to CPU before conversion so plotting,
        scikit-learn, and SciPy functions can consume the result without preserving
        autograd state.
    """
    if hasattr(data, "detach"):
        return data.detach().cpu().numpy()
    return np.asarray(data)


def _condition_variance_curve(pca, condition_activity, num_components):
    """Compute PCA/procrustes quantities for condition-level trajectory comparisons.

        The helper projects task activity into a low-dimensional PCA space, treats
        each direction condition as a trajectory, and summarizes pairwise trajectory
        shape differences for network or muscle activity. These values feed the
        network-versus-muscle disparity plots.
    """
    condition_proj = pca.transform(condition_activity)
    total_var = condition_activity.var(axis=0).sum()

    return np.array(
        [
            condition_proj[:, :components].var(axis=0).sum() / total_var
            for components in range(1, num_components + 1)
        ]
    )


def _act_var(system):
    """Plot condition-wise cumulative PCA variance curves for four model variants.

    Each model is run across all tasks, speeds, and directions with delay_cond=1.
    PCA is fit once per model and system. Error bars show standard deviation
    across task/speed/direction condition curves.
    """
    model_paths = [
        "checkpoints/rnn256_softplus_latest",
        "checkpoints/rnn256_softplus_nofeedback",
        "checkpoints/rnn256_softplus_muscle_act_feedback_multitask",
        "checkpoints/rnn256_softplus_muscle_act_feedback",
    ]
    model_labels = [
        "feedback",
        "no feedback",
        "muscle act feedback multitask",
        "muscle act feedback",
    ]

    if system == "muscle_acts":
        num_components = 6
        components = np.arange(1, 7)
    elif system == "h":
        num_components = 12
        components = np.arange(1, 13)
    else:
        raise ValueError

    model_colors = {
        "feedback": "#4C78A8",
        "no feedback": "#7F6AAD",
        "muscle act feedback multitask": "#E45756",
        "muscle act feedback": "#72B7B2",
    }
    colors = [model_colors[model_label] for model_label in model_labels]

    fig, ax = plt.subplots(figsize=(3, 6))

    for model_path, model_label, color in zip(model_paths, model_labels, colors):
        model_name = _model_name_from_checkpoint(model_path)
        test = Test(model_path, model_name)
        condition_activities = []

        for env_name, env in tqdm.tqdm(
            env_dict.items(), desc=f"Gathering {system} activity: {model_name}"
        ):
            for speed_cond in range(10):
                options = {
                    "batch_size": 32,
                    "reach_conds": np.arange(0, 32),
                    "speed_cond": speed_cond,
                    "delay_cond": 1,
                    "deterministic": True,
                }
                trial_data = test.trial(options, env)
                beg, end = trial_data["epoch_bounds"]["movement"]
                acts = _to_numpy(trial_data[system][:, beg:end])

                for direction_cond in range(acts.shape[0]):
                    condition_activities.append(acts[direction_cond])

        all_activity = np.concatenate(condition_activities, axis=0)
        pca = PCA(n_components=num_components)
        pca.fit(all_activity)

        condition_curves = np.stack(
            [
                _condition_variance_curve(pca, condition_activity, num_components)
                for condition_activity in condition_activities
            ]
        )

        condition_mean = condition_curves.mean(axis=0)
        condition_std = condition_curves.std(axis=0)

        ax.errorbar(
            components,
            condition_mean,
            yerr=condition_std,
            color=color,
            marker="o",
            linewidth=3,
            markersize=15,
            alpha=0.75,
            capsize=4,
            label=model_label,
        )

    ax.set_xlim(1, num_components)
    ax.set_ylim(0, 1)
    ax.set_xticks([1, num_components])
    ax.set_yticks([0, 1])
    ax.tick_params(axis="both", labelsize=24)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.legend(frameon=False, fontsize=8)
    save_fig(
        os.path.join("results", "compositionality", "variance", f"{system}_act_var"),
        eps=True,
    )


def muscle_act_var():
    """Run the research analysis encoded by ``muscle_act_var``.

        This function is part of the experiment/utility layer used to reproduce
        model analyses. Inputs are provided by the command-line dispatcher or by
        higher-level wrappers, and outputs are saved to the established checkpoint
        or results directories.
    """
    _act_var("muscle_acts")


def network_act_var():
    """Run the research analysis encoded by ``network_act_var``.

        This function is part of the experiment/utility layer used to reproduce
        model analyses. Inputs are provided by the command-line dispatcher or by
        higher-level wrappers, and outputs are saved to the established checkpoint
        or results directories.
    """
    _act_var("h")


def _project_env_direction_pcs(test, env, system, speed_cond=5, n_components=3):
    """Compute PCA/procrustes quantities for condition-level trajectory comparisons.

        The helper projects task activity into a low-dimensional PCA space, treats
        each direction condition as a trajectory, and summarizes pairwise trajectory
        shape differences for network or muscle activity. These values feed the
        network-versus-muscle disparity plots.
    """
    options = {
        "batch_size": 32,
        "reach_conds": np.arange(0, 32),
        "speed_cond": speed_cond,
        "delay_cond": 2,
        "deterministic": True,
    }
    trial_data = test.trial(options, env)
    mov_beg, mov_end = mov_bounds(trial_data)
    activity = _to_numpy(trial_data[system][:, mov_beg:mov_end])

    pca = PCA(n_components=n_components)
    pca.fit(activity.reshape(-1, activity.shape[-1]))

    return np.stack([pca.transform(condition) for condition in activity])


def _pairwise_condition_disparities(projected_activity):
    """Compute PCA/procrustes quantities for condition-level trajectory comparisons.

        The helper projects task activity into a low-dimensional PCA space, treats
        each direction condition as a trajectory, and summarizes pairwise trajectory
        shape differences for network or muscle activity. These values feed the
        network-versus-muscle disparity plots.
    """
    disparities = []
    num_conditions = projected_activity.shape[0]
    for condition_1 in range(num_conditions):
        for condition_2 in range(condition_1 + 1, num_conditions):
            _, _, disparity = scipy.spatial.procrustes(
                projected_activity[condition_1], projected_activity[condition_2]
            )
            disparities.append(disparity)
    return np.array(disparities)


def network_vs_muscle_cond_disparity(model_name):
    """Compute PCA/procrustes quantities for condition-level trajectory comparisons.

        The helper projects task activity into a low-dimensional PCA space, treats
        each direction condition as a trajectory, and summarizes pairwise trajectory
        shape differences for network or muscle activity. These values feed the
        network-versus-muscle disparity plots.
    """
    model_path = f"checkpoints/{model_name}"
    test = Test(model_path, model_name)
    exp_path = os.path.join(
        "results", model_name, "pca", "network_vs_muscle_cond_disparity"
    )

    colors = ["#4C78A8", "#72B7B2"]
    labels = ["network", "muscle"]

    for env_name, env in tqdm.tqdm(
        env_dict.items(), desc=f"Computing condition disparities: {model_name}"
    ):
        network_projected = _project_env_direction_pcs(test, env, "h")
        muscle_projected = _project_env_direction_pcs(test, env, "muscle_acts")

        disparity_data = [
            _pairwise_condition_disparities(network_projected),
            _pairwise_condition_disparities(muscle_projected),
        ]
        means = [data.mean() for data in disparity_data]
        stes = [data.std(ddof=1) / np.sqrt(len(data)) for data in disparity_data]

        _, ax = standard_2d_ax(w=3, h=4)
        ax.bar(
            np.arange(len(labels)),
            means,
            yerr=stes,
            color=colors,
            capsize=4,
            edgecolor="black",
            linewidth=1,
            alpha=0.85,
        )
        ax.set_xticks([])
        ax.set_ylabel("")
        ax.set_xlabel("")
        save_fig(os.path.join(exp_path, f"{env_name}_disparity"), eps=True)


def _task_pca_system(model_name, system, speed_cond=1, plot_3d=True):
    """Fit PCA to task-mean movement segments and plot extension/retraction trajectories.

    Direction conditions are averaged before PCA. Extension-retraction tasks are
    split into separate cleaned extension and retraction segments before fitting
    and plotting.
    """
    if system == "h":
        num_components = 12
        system_label = "h"
    elif system == "muscle_acts":
        num_components = 6
        system_label = "muscle"
    else:
        raise ValueError

    model_path = f"checkpoints/{model_name}"
    test = Test(model_path, model_name)
    options = {
        "batch_size": 32,
        "reach_conds": np.arange(0, 32),
        "speed_cond": speed_cond,
        "delay_cond": 1,
        "deterministic": True,
    }

    task_segments = {}
    for env_name, env in tqdm.tqdm(
        env_dict.items(), desc=f"Gathering task PCA activity: {model_name}, {system}"
    ):
        trial_data = test.trial(options, env)
        mov_beg, mov_end = mov_bounds(trial_data)
        activity = trial_data[system]

        if env_name in retraction_dict:
            halfway = int((mov_beg + mov_end) / 2)
            extension_activity = _to_numpy(activity[:, mov_beg + 15 : halfway]).mean(
                axis=0
            )
            retraction_activity = _to_numpy(activity[:, halfway + 15 : mov_end]).mean(
                axis=0
            )
            task_segments[env_name] = {
                "extension": extension_activity,
                "retraction": retraction_activity,
            }
        else:
            extension_activity = _to_numpy(activity[:, mov_beg + 15 : mov_end]).mean(
                axis=0
            )
            task_segments[env_name] = {"extension": extension_activity}

    all_activity = np.concatenate(
        [
            segment
            for env_segments in task_segments.values()
            for segment in env_segments.values()
        ],
        axis=0,
    )
    pca = PCA(n_components=num_components)
    pca.fit(all_activity)

    task_colors = dict(zip(env_dict, plt.cm.tab10(np.linspace(0, 1, len(env_dict)))))

    def _plot_projected(ax, projected, color, label=None, linestyle="-"):
        """Internal helper for the analysis routines in this module.

            Parameters are supplied by the public experiment functions rather than the
            command line directly. The helper keeps repeated data preparation, plotting,
            or numerical logic in one place so figure-generation wrappers stay concise.
        """
        if plot_3d:
            ax.plot(
                projected[:, 0],
                projected[:, 1],
                projected[:, 2],
                color=color,
                linewidth=4,
                alpha=0.8,
                label=label,
                linestyle=linestyle,
                zorder=10,
            )
            ax.scatter(
                projected[0, 0],
                projected[0, 1],
                projected[0, 2],
                marker="^",
                color=color,
                s=200,
                zorder=10,
            )
            ax.scatter(
                projected[-1, 0],
                projected[-1, 1],
                projected[-1, 2],
                marker="X",
                color=color,
                s=200,
                zorder=10,
            )
        else:
            ax.plot(
                projected[:, 0],
                projected[:, 1],
                color=color,
                linewidth=4,
                alpha=0.8,
                label=label,
                linestyle=linestyle,
                zorder=10,
            )
            ax.scatter(
                projected[0, 0],
                projected[0, 1],
                marker="^",
                color=color,
                s=200,
                zorder=10,
            )
            ax.scatter(
                projected[-1, 0],
                projected[-1, 1],
                marker="X",
                color=color,
                s=200,
                zorder=10,
            )

    def plot_task_group(task_dict, group_name):
        """Generate and save the plot associated with this analysis helper.

            The helper prepares the model path, loads or simulates the required trial
            data, applies the local analysis transform, and writes the resulting figure
            to the corresponding ``results`` subdirectory. It does not return analysis
            data; downstream use should read the saved figure or the cached inputs used
            to create it.
        """
        if plot_3d:
            fig, ax = ax_3d_no_grid()
        else:
            fig, ax = plt.subplots(figsize=(4, 4))

        projected_segments = {}
        for env_name in task_dict:
            projected_segments[env_name] = {
                segment_name: pca.transform(segment)
                for segment_name, segment in task_segments[env_name].items()
            }

        if plot_3d:
            min_z = min(
                projected[:, 2].min()
                for env_segments in projected_segments.values()
                for projected in env_segments.values()
            )

        for env_name in task_dict:
            color = task_colors[env_name]
            if group_name == "extension_retraction":
                extension_projected = projected_segments[env_name]["extension"]
                retraction_projected = projected_segments[env_name]["retraction"]
                _plot_projected(ax, extension_projected, color, label=env_name)
                _plot_projected(ax, retraction_projected, color, linestyle="--")

                if plot_3d:
                    for projected in (extension_projected, retraction_projected):
                        ax.plot(
                            projected[:, 0],
                            projected[:, 1],
                            min_z,
                            color="grey",
                            linewidth=2,
                            alpha=0.35,
                        )
            else:
                projected = projected_segments[env_name]["extension"]
                _plot_projected(ax, projected, color, label=env_name)

                if plot_3d:
                    ax.plot(
                        projected[:, 0],
                        projected[:, 1],
                        min_z,
                        color="grey",
                        linewidth=2,
                        alpha=0.35,
                    )

        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")
        if not plot_3d:
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
        save_fig(
            os.path.join(
                "results",
                model_name,
                "pca",
                "task_pca",
                system_label,
                f"{group_name}_trajectories{'_3d' if plot_3d else '_2d'}",
            ),
            eps=True,
        )

    plot_task_group(extension_dict, "extension")
    plot_task_group(retraction_dict, "extension_retraction")


def task_pca_h(model_name):
    """Prepare PCA-projected activity for the analysis represented by this helper.

        Activity is gathered from the configured trials, reshaped into the sample by
        feature format expected by scikit-learn, projected into the requested PC
        space, and returned or plotted by the surrounding analysis code.
    """
    _task_pca_system(model_name, "h")


def task_pca_muscle(model_name):
    """Prepare PCA-projected activity for the analysis represented by this helper.

        Activity is gathered from the configured trials, reshaped into the sample by
        feature format expected by scikit-learn, projected into the requested PC
        space, and returned or plotted by the surrounding analysis code.
    """
    _task_pca_system(model_name, "muscle_acts")


def task_pca_h_2d(model_name):
    """Prepare PCA-projected activity for the analysis represented by this helper.

        Activity is gathered from the configured trials, reshaped into the sample by
        feature format expected by scikit-learn, projected into the requested PC
        space, and returned or plotted by the surrounding analysis code.
    """
    _task_pca_system(model_name, "h", plot_3d=False)


def task_pca_muscle_2d(model_name):
    """Prepare PCA-projected activity for the analysis represented by this helper.

        Activity is gathered from the configured trials, reshaped into the sample by
        feature format expected by scikit-learn, projected into the requested PC
        space, and returned or plotted by the surrounding analysis code.
    """
    _task_pca_system(model_name, "muscle_acts", plot_3d=False)


if __name__ == "__main__":
    # Dispatch the experiment selected by config.config_parser().
    parser = config.config_parser()
    args = parser.parse_args()

    if args.experiment == "plot_neural_pca_delay":
        plot_neural_pca_delay(args.model_name)
    elif args.experiment == "plot_neural_pca_movement":
        plot_neural_pca_movement(args.model_name)
    elif args.experiment == "plot_motor_pca_delay":
        plot_motor_pca_delay(args.model_name)
    elif args.experiment == "plot_motor_pca_movement":
        plot_motor_pca_movement(args.model_name)

    elif args.experiment == "plot_neural_pca_speeds_delay":
        plot_neural_pca_speeds_delay(args.model_name)
    elif args.experiment == "plot_neural_pca_speeds_movement":
        plot_neural_pca_speeds_movement(args.model_name)
    elif args.experiment == "plot_motor_pca_speeds_delay":
        plot_motor_pca_speeds_delay(args.model_name)
    elif args.experiment == "plot_motor_pca_speeds_movement":
        plot_motor_pca_speeds_movement(args.model_name)

    elif args.experiment == "plot_jpcs_delay":
        plot_jpcs_delay(args.model_name)
    elif args.experiment == "plot_jpcs_movement":
        plot_jpcs_movement(args.model_name)

    elif args.experiment == "muscle_act_var":
        muscle_act_var()
    elif args.experiment == "network_act_var":
        network_act_var()

    elif args.experiment == "task_pca_h":
        task_pca_h(args.model_name)
    elif args.experiment == "task_pca_muscle":
        task_pca_muscle(args.model_name)
    elif args.experiment == "task_pca_h_2d":
        task_pca_h_2d(args.model_name)
    elif args.experiment == "task_pca_muscle_2d":
        task_pca_muscle_2d(args.model_name)
    elif args.experiment == "network_vs_muscle_cond_disparity":
        network_vs_muscle_cond_disparity(args.model_name)

    else:
        raise ValueError("Experiment not in this file")

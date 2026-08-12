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
from utils.plot_utils import save_fig
from sklearn.decomposition import PCA
from modules.test import Test
from utils.exp_utils import env_dict
import tqdm as tqdm
from utils.reduction_utils import plot_pca3d, plot_jpcs

""" The functions here are currently doing pca on each environment then plotting, this may change
"""

plt.rcParams.update({"font.size": 18})  # Sets default font size for all text


def plot_neural_pca_delay(model_name):
    plot_pca3d(model_name, "delay", "neural", "direction")


def plot_neural_pca_movement(model_name):
    plot_pca3d(model_name, "movement", "neural", "direction")


def plot_motor_pca_delay(model_name):
    plot_pca3d(model_name, "delay", "muscle", "direction")


def plot_motor_pca_movement(model_name):
    plot_pca3d(model_name, "movement", "muscle", "direction")


def plot_neural_pca_speeds_delay(model_name):
    plot_pca3d(model_name, "delay", "neural", "speed")


def plot_neural_pca_speeds_movement(model_name):
    plot_pca3d(model_name, "movement", "neural", "speed")


def plot_motor_pca_speeds_delay(model_name):
    plot_pca3d(model_name, "delay", "muscle", "speed")


def plot_motor_pca_speeds_movement(model_name):
    plot_pca3d(model_name, "movement", "muscle", "speed")


def plot_jpcs_delay(model_name):
    plot_jpcs(model_name, "delay")


def plot_jpcs_movement(model_name):
    plot_jpcs(model_name, "movement")


def _model_name_from_checkpoint(model_path):
    return os.path.basename(os.path.normpath(model_path))


def _to_numpy(data):
    if hasattr(data, "detach"):
        return data.detach().cpu().numpy()
    return np.asarray(data)


def _condition_variance_curve(pca, condition_activity, num_components):
    """Cumulative PCA variance captured for one condition trajectory."""
    condition_proj = pca.transform(condition_activity)
    total_var = condition_activity.var(axis=0).sum()

    return np.array(
        [
            condition_proj[:, :components].var(axis=0).sum() / total_var
            for components in range(1, num_components + 1)
        ]
    )


def _act_var(system):
    """
    Plot condition-wise muscle-activity PCA variance curves for four models.

    Each model is run across all tasks, speeds, and directions with delay_cond=1.
    PCA is fit once per model on all generated muscle activity. Error bars show
    standard deviation across task/speed/direction condition curves.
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
    _act_var("muscle_acts")


def network_act_var():
    _act_var("h")


if __name__ == "__main__":
    ### PARAMETERS ###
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

    else:
        raise ValueError("Experiment not in this file")

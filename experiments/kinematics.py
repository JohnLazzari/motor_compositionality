import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

import warnings

warnings.filterwarnings("ignore")

import torch
import motornet as mn
import os
import matplotlib.pyplot as plt
import numpy as np
import config
import tqdm as tqdm
from utils.exp_utils import env_dict, extension_dict, retraction_dict, load_pickle
from modules.test import Test
from experiments.muscle_act_data import iter_muscle_conditions
from utils.plot_utils import save_fig, standard_2d_ax

# Keep all the envs in case transfer to other envs in future
from modules.envs.cclk_curved_reach import CClkCurvedReach
from modules.envs.cclk_cycle import CClkCycle

plt.rcParams.update({"font.size": 18})  # Sets default font size for all text


def plot_kin_2d(ax, tg, xy, color, linestyle="solid", alpha=0.75):
    """Generate and save the plot associated with this analysis helper.

        The helper prepares the model path, loads or simulates the required trial
        data, applies the local analysis transform, and writes the resulting figure
        to the corresponding ``results`` subdirectory. It does not return analysis
        data; downstream use should read the saved figure or the cached inputs used
        to create it.
    """
    ax.plot(
        xy[:, 0], xy[:, 1], linewidth=4, linestyle=linestyle, alpha=alpha, color=color
    )
    ax.scatter(xy[0, 0], xy[0, 1], s=150, marker="x", color=color)
    ax.scatter(tg[0], tg[1], s=150, marker="^", color=color)


def plot_1d(pos, env, color):
    """Generate and save the plot associated with this analysis helper.

        The helper prepares the model path, loads or simulates the required trial
        data, applies the local analysis transform, and writes the resulting figure
        to the corresponding ``results`` subdirectory. It does not return analysis
        data; downstream use should read the saved figure or the cached inputs used
        to create it.
    """
    plt.plot(pos, linewidth=4, color=color)
    if env in extension_dict:
        plt.xlim([0, 150])
    elif env in retraction_dict:
        plt.xlim([0, 300])
    else:
        raise Exception
    ax = plt.gca()
    # Remove everything
    ax.axis("off")


def _to_numpy(data):
    """Convert tensors or array-like objects to NumPy arrays for analysis code.

        Torch tensors are detached and moved to CPU before conversion so plotting,
        scikit-learn, and SciPy functions can consume the result without preserving
        autograd state.
    """
    if hasattr(data, "detach"):
        return data.detach().cpu().numpy()
    return np.asarray(data)


def _static_action_trial(actions, env, reach_conds, speed, delay_cond=1):
    """Internal helper for the analysis routines in this module.

        Parameters are supplied by the public experiment functions rather than the
        command line directly. The helper keeps repeated data preparation, plotting,
        or numerical logic in one place so figure-generation wrappers stay concise.
    """
    effector = mn.effector.RigidTendonArm26(mn.muscle.MujocoHillMuscle())
    env = env(effector=effector)
    actions = torch.as_tensor(actions, dtype=torch.float32)

    options = {
        "batch_size": actions.shape[0],
        "reach_conds": torch.as_tensor(reach_conds, dtype=torch.long),
        "speed_cond": int(speed),
        "delay_cond": int(delay_cond),
        "deterministic": True,
    }
    _, info = env.reset(testing=True, options=options)

    trial_data = {"action": [], "xy": [], "tg": []}
    for timestep in range(actions.shape[1]):
        _, _, terminated, info = env.step(timestep, action=actions[:, timestep, :])
        trial_data["action"].append(actions[:, timestep : timestep + 1, :])
        trial_data["xy"].append(info["states"]["fingertip"][:, None, :])
        trial_data["tg"].append(info["goal"][:, None, :])
        if terminated:
            break

    for key in trial_data:
        trial_data[key] = torch.cat(trial_data[key], dim=1)
    trial_data["epoch_bounds"] = env.epoch_bounds
    return trial_data


def _plot_static_action_trials(exp_path, muscle_data, action_key, direction_step):
    """Internal helper for the analysis routines in this module.

        Parameters are supplied by the public experiment functions rather than the
        command line directly. The helper keeps repeated data preparation, plotting,
        or numerical logic in one place so figure-generation wrappers stay concise.
    """
    reach_conds = _to_numpy(muscle_data["reach_conds"])
    direction_indices = np.arange(0, len(reach_conds), direction_step)

    plt.rc("figure", figsize=(4, 4))

    for env_name, speed, delay_cond, data in tqdm.tqdm(
        iter_muscle_conditions(muscle_data), desc=f"Plotting {action_key} kinematics"
    ):
        actions = _to_numpy(data[action_key])[direction_indices]
        selected_reach_conds = reach_conds[direction_indices]
        trial_delay_cond = 1 if delay_cond is None else delay_cond

        trial_data = _static_action_trial(
            actions,
            env_dict[env_name],
            selected_reach_conds,
            int(speed),
            trial_delay_cond,
        )

        _, ax = standard_2d_ax()
        colors = plt.cm.inferno(np.linspace(0, 1, trial_data["xy"].shape[0]))
        for i, (tg, xy) in enumerate(zip(trial_data["tg"], trial_data["xy"])):
            plot_kin_2d(
                ax,
                tg[trial_data["epoch_bounds"]["movement"][0]],
                xy,
                colors[i],
            )

        suffix = f"{env_name}_speed{speed}"
        if delay_cond is not None:
            suffix = f"{suffix}_delay{delay_cond}"
        save_fig(
            os.path.join(exp_path, "scatter", f"{suffix}_kinematics"),
            eps=True,
        )


def plot_saved_action_kinematics(model_name, direction_step=4):
    """Generate endpoint-kinematic plots for model or saved-action trials.

        The function runs or replays the configured task conditions, extracts the
        fingertip trajectory, and saves task-specific figures for checking movement
        geometry, speed dependence, and transfer behavior.
    """
    model_path = f"checkpoints/{model_name}"
    exp_path = f"results/{model_name}/kinematics/saved_actions"
    muscle_data = load_pickle(os.path.join(model_path, "muscle_act_data.pkl"))
    _plot_static_action_trials(exp_path, muscle_data, "action", direction_step)


def plot_task_kinematics(model_name):
    """Generate endpoint-kinematic plots for model or saved-action trials.

        The function runs or replays the configured task conditions, extracts the
        fingertip trajectory, and saves task-specific figures for checking movement
        geometry, speed dependence, and transfer behavior.
    """
    model_path = f"checkpoints/{model_name}"
    exp_path = f"results/{model_name}/kinematics"

    plt.rc("figure", figsize=(4, 4))

    test = Test(model_path, model_name)

    for env in env_dict:
        for speed in range(10):
            _, ax = standard_2d_ax()

            options = {
                "batch_size": 8,
                "reach_conds": torch.arange(0, 32, 4),
                "speed_cond": speed,
                "deterministic": True,
                "delay_cond": 1,
            }

            trial_data = test.trial(options, env_dict[env])

            colors = plt.cm.inferno(np.linspace(0, 1, trial_data["xy"].shape[0]))

            for i, (obs, xy) in enumerate(zip(trial_data["obs"], trial_data["xy"])):
                plot_kin_2d(
                    ax,
                    obs[trial_data["epoch_bounds"]["movement"][0], 12:14],
                    xy,
                    colors[i],
                )

            save_fig(
                os.path.join(exp_path, "scatter", f"{env}_speed{speed}_kinematics"),
                eps=True,
            )


def plot_speed_kinematics(model_name):
    """Generate endpoint-kinematic plots for model or saved-action trials.

        The function runs or replays the configured task conditions, extracts the
        fingertip trajectory, and saves task-specific figures for checking movement
        geometry, speed dependence, and transfer behavior.
    """

    model_path = f"checkpoints/{model_name}"
    exp_path = os.path.join(
        f"results/{model_name}/kinematics", "speeds", "speed_kinematics"
    )

    test = Test(model_path, model_name)

    plt.rc("figure", figsize=(8, 4))

    colors = plt.cm.Reds(np.linspace(0, 1, 10))

    for env in env_dict:
        for speed in range(10):
            options = {
                "batch_size": 16,
                "reach_conds": torch.arange(0, 32, 2),
                "speed_cond": speed,
                "delay_cond": 1,
            }
            trial_data = test.trial(options, env_dict[env], noise=True)

            start = trial_data["epoch_bounds"]["movement"][0]
            end = trial_data["epoch_bounds"]["movement"][1]

            x_pos = trial_data["xy"][0, start:end, 0]
            y_pos = trial_data["xy"][0, start:end, 1]

            # Save x-position trace for this task and speed.
            plot_1d(x_pos, env, colors[speed])
            save_fig(
                os.path.join(
                    exp_path,
                    f"{env}_x_kinematics_speed_{speed}",
                ),
                eps=True,
            )

            # Save y-position trace for this task and speed.
            plot_1d(y_pos, env, colors[speed])
            save_fig(
                os.path.join(
                    exp_path,
                    f"{env}_y_kinematics_speed_{speed}",
                ),
                eps=True,
            )


def plot_task_kinematics_held_out_transfer(model_name):
    """Generate endpoint-kinematic plots for model or saved-action trials.

        The function runs or replays the configured task conditions, extracts the
        fingertip trajectory, and saves task-specific figures for checking movement
        geometry, speed dependence, and transfer behavior.
    """
    transfer_model_name = f"{model_name}_heldout"
    base_model_path = f"checkpoints/{model_name}"
    transfer_model_path = f"checkpoints/{model_name}_heldout"

    exp_path = f"results/{model_name}/kinematics/held_out_transfer"

    transfer_env_dict = {
        "CClkCurvedReach": CClkCurvedReach,
        "CClkCycle": CClkCycle,
    }

    base_test = Test(base_model_path, model_name)
    transfer_test = Test(
        transfer_model_path, transfer_model_name, add_new_rule_inputs=True
    )

    plt.rc("figure", figsize=(4, 4))

    for env in env_dict:
        options = {
            "batch_size": 8,
            "reach_conds": torch.arange(0, 32, 4),
            "speed_cond": 5,
            "delay_cond": 1,
        }

        base_trial_data = base_test.trial(
            options,
            transfer_env_dict[env],
        )

        transfer_trial_data = transfer_test.trial(
            options,
            env=transfer_env_dict[env],
        )

        # Get kinematics and activity in a center out setting
        # On random and delay
        colors = plt.cm.inferno(np.linspace(0, 1, transfer_trial_data["xy"].shape[0]))

        for i, (tg, xy) in enumerate(zip(base_trial_data["tg"], base_trial_data["xy"])):
            plot_kin_2d(tg, xy, colors[i])

        # Access current axes and hide top/right spines
        plt.gca().spines["top"].set_visible(False)
        plt.gca().spines["right"].set_visible(False)
        save_fig(
            os.path.join(exp_path, "scatter", f"{env}_before_kinematics"), eps=True
        )

        for i, (tg, xy) in enumerate(
            zip(transfer_trial_data["tg"], transfer_trial_data["xy"])
        ):
            plot_kin_2d(tg, xy, colors[i], linestyle="dashed", alpha=0.5)

        # Access current axes and hide top/right spines
        plt.gca().spines["top"].set_visible(False)
        plt.gca().spines["right"].set_visible(False)
        save_fig(os.path.join(exp_path, "scatter", f"{env}_kinematics"), eps=True)


if __name__ == "__main__":
    # Dispatch the experiment selected by config.config_parser().
    parser = config.config_parser()
    args = parser.parse_args()

    if args.experiment == "plot_task_kinematics":
        plot_task_kinematics(args.model_name)
    elif args.experiment == "plot_saved_action_kinematics":
        plot_saved_action_kinematics(args.model_name)
    elif args.experiment == "plot_speed_kinematics":
        plot_speed_kinematics(args.model_name)
    elif args.experiment == "plot_task_kinematics_held_out_transfer":
        plot_task_kinematics_held_out_transfer(args.model_name)
    else:
        raise ValueError("Experiment not in this file")

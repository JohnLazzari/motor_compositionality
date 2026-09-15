import os
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

import warnings

warnings.filterwarnings("ignore")

from utils.compositionality_utils import (
    get_epoch_act,
    plot_primitive_axes,
    composite_input_optimization,
    sequential_input_kinematics,
    rule_input_epoch_pc_heatmap,
    composite_rule_input_vector_alignment,
)
from utils.plot_utils import (
    save_fig,
    standard_2d_ax,
    no_ticks_2d_ax,
    empty_2d_ax,
    ax_3d_no_grid,
)
from utils.exp_utils import (
    load_pickle,
    env_dict,
    extension_dict,
    retraction_dict,
    delay_bounds,
)
from sklearn.decomposition import PCA
from modules.test import Test
import matplotlib.pyplot as plt
import numpy as np
import scipy
import config
import pickle

plt.rcParams.update({"font.size": 18})  # Sets default font size for all text

################### PCA Axis Experiments ################################


def delay_primitives_neural_extension(
    model_name, use_tdr=True, average=True, add_new_rule_inputs=False, plot_3d=False
):
    """Run the research analysis encoded by ``delay_primitives_neural_extension``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    plot_primitive_axes(
        model_name,
        "delay",
        "extension",
        "h",
        use_tdr=use_tdr,
        average=average,
        add_new_rule_inputs=add_new_rule_inputs,
        plot_3d=plot_3d,
    )


def movement_primitives_neural_extension(
    model_name, use_tdr=True, average=True, add_new_rule_inputs=False, plot_3d=False
):
    """Run the research analysis encoded by ``movement_primitives_neural_extension``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    plot_primitive_axes(
        model_name,
        "extension",
        "extension",
        "h",
        use_tdr=use_tdr,
        average=average,
        add_new_rule_inputs=add_new_rule_inputs,
        plot_3d=plot_3d,
    )


def hold_primitives_neural_extension(
    model_name, use_tdr=True, average=True, add_new_rule_inputs=False, plot_3d=False
):
    """Run the research analysis encoded by ``hold_primitives_neural_extension``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    plot_primitive_axes(
        model_name,
        "hold",
        "extension",
        "h",
        use_tdr=use_tdr,
        average=average,
        add_new_rule_inputs=add_new_rule_inputs,
        plot_3d=plot_3d,
    )


def delay_primitives_neural_extension_retraction(
    model_name, use_tdr=True, average=True, add_new_rule_inputs=False, plot_3d=False
):
    """Run the research analysis encoded by ``delay_primitives_neural_extension_retraction``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    plot_primitive_axes(
        model_name,
        "delay",
        "extension_retraction",
        "h",
        use_tdr=use_tdr,
        average=average,
        add_new_rule_inputs=add_new_rule_inputs,
        plot_3d=plot_3d,
    )


def extension_primitives_neural_extension_retraction(
    model_name, use_tdr=True, average=True, add_new_rule_inputs=False, plot_3d=False
):
    """Run the research analysis encoded by ``extension_primitives_neural_extension_retraction``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    plot_primitive_axes(
        model_name,
        "extension",
        "extension_retraction",
        "h",
        use_tdr=use_tdr,
        average=average,
        add_new_rule_inputs=add_new_rule_inputs,
        plot_3d=plot_3d,
    )


def retraction_primitives_neural_extension_retraction(
    model_name, use_tdr=True, average=True, add_new_rule_inputs=False, plot_3d=False
):
    """Run the research analysis encoded by ``retraction_primitives_neural_extension_retraction``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    plot_primitive_axes(
        model_name,
        "retraction",
        "extension_retraction",
        "h",
        use_tdr=use_tdr,
        average=average,
        add_new_rule_inputs=add_new_rule_inputs,
        plot_3d=plot_3d,
    )


def run_all_neural_epoch_tdr(model_name):
    """Run the full batch of related analyses defined by this helper.

    The function calls the individual experiment wrappers in a fixed order so
    that a complete figure or analysis panel can be regenerated from a single
    command. Outputs are written by the called functions to their standard
    results directories.
    """
    delay_primitives_neural_extension(model_name)
    movement_primitives_neural_extension(model_name)
    hold_primitives_neural_extension(model_name)

    delay_primitives_neural_extension_retraction(model_name)
    extension_primitives_neural_extension_retraction(model_name)


def run_all_neural_epoch_pcs(model_name):
    """Run the full batch of related analyses defined by this helper.

    The function calls the individual experiment wrappers in a fixed order so
    that a complete figure or analysis panel can be regenerated from a single
    command. Outputs are written by the called functions to their standard
    results directories.
    """
    delay_primitives_neural_extension(model_name, use_tdr=False)
    movement_primitives_neural_extension(model_name, use_tdr=False)
    delay_primitives_neural_extension_retraction(model_name, use_tdr=False)
    extension_primitives_neural_extension_retraction(model_name, use_tdr=False)
    retraction_primitives_neural_extension_retraction(model_name, use_tdr=False)


def run_all_neural_epoch_pcs_noaverage(model_name):
    """Run the full batch of related analyses defined by this helper.

    The function calls the individual experiment wrappers in a fixed order so
    that a complete figure or analysis panel can be regenerated from a single
    command. Outputs are written by the called functions to their standard
    results directories.
    """
    delay_primitives_neural_extension(model_name, average=False, use_tdr=False)
    movement_primitives_neural_extension(model_name, average=False, use_tdr=False)
    delay_primitives_neural_extension_retraction(
        model_name, average=False, use_tdr=False
    )
    extension_primitives_neural_extension_retraction(
        model_name, average=False, use_tdr=False
    )
    retraction_primitives_neural_extension_retraction(
        model_name, average=False, use_tdr=False
    )


def run_all_neural_epoch_pcs_noaverage_3d(model_name):
    """Run the full batch of related analyses defined by this helper.

    The function calls the individual experiment wrappers in a fixed order so
    that a complete figure or analysis panel can be regenerated from a single
    command. Outputs are written by the called functions to their standard
    results directories.
    """
    delay_primitives_neural_extension(
        model_name, average=False, plot_3d=True, use_tdr=False
    )
    movement_primitives_neural_extension(
        model_name, average=False, plot_3d=True, use_tdr=False
    )
    delay_primitives_neural_extension_retraction(
        model_name, average=False, plot_3d=True, use_tdr=False
    )
    extension_primitives_neural_extension_retraction(
        model_name, average=False, plot_3d=True, use_tdr=False
    )
    retraction_primitives_neural_extension_retraction(
        model_name, average=False, plot_3d=True, use_tdr=False
    )


def run_all_neural_epoch_pcs_transfer(model_name):
    """Run the full batch of related analyses defined by this helper.

    The function calls the individual experiment wrappers in a fixed order so
    that a complete figure or analysis panel can be regenerated from a single
    command. Outputs are written by the called functions to their standard
    results directories.
    """
    delay_primitives_neural_extension(model_name, add_new_rule_inputs=True)
    movement_primitives_neural_extension(model_name, add_new_rule_inputs=True)
    delay_primitives_neural_extension_retraction(model_name, add_new_rule_inputs=True)
    extension_primitives_neural_extension_retraction(
        model_name, add_new_rule_inputs=True
    )
    retraction_primitives_neural_extension_retraction(
        model_name, add_new_rule_inputs=True
    )


def delay_primitives_muscle_extension(
    model_name, use_tdr=True, add_new_rule_inputs=False, plot_3d=False
):
    """Run the research analysis encoded by ``delay_primitives_muscle_extension``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    plot_primitive_axes(
        model_name,
        "delay",
        "extension",
        "muscle_acts",
        use_tdr=use_tdr,
        add_new_rule_inputs=add_new_rule_inputs,
        plot_3d=plot_3d,
    )


def movement_primitives_muscle_extension(
    model_name, use_tdr=True, add_new_rule_inputs=False, plot_3d=False
):
    """Run the research analysis encoded by ``movement_primitives_muscle_extension``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    plot_primitive_axes(
        model_name,
        "extension",
        "extension",
        "muscle_acts",
        use_tdr=use_tdr,
        add_new_rule_inputs=add_new_rule_inputs,
        plot_3d=plot_3d,
    )


def hold_primitives_muscle_extension(
    model_name, use_tdr=True, add_new_rule_inputs=False, plot_3d=False
):
    """Run the research analysis encoded by ``hold_primitives_muscle_extension``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    plot_primitive_axes(
        model_name,
        "hold",
        "extension",
        "muscle_acts",
        use_tdr=use_tdr,
        add_new_rule_inputs=add_new_rule_inputs,
        plot_3d=plot_3d,
    )


def delay_primitives_muscle_extension_retraction(
    model_name, use_tdr=True, add_new_rule_inputs=False, plot_3d=False
):
    """Run the research analysis encoded by ``delay_primitives_muscle_extension_retraction``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    plot_primitive_axes(
        model_name,
        "delay",
        "extension_retraction",
        "muscle_acts",
        use_tdr=use_tdr,
        add_new_rule_inputs=add_new_rule_inputs,
        plot_3d=plot_3d,
    )


def extension_primitives_muscle_extension_retraction(
    model_name, use_tdr=True, add_new_rule_inputs=False, plot_3d=False
):
    """Run the research analysis encoded by ``extension_primitives_muscle_extension_retraction``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    plot_primitive_axes(
        model_name,
        "extension",
        "extension_retraction",
        "muscle_acts",
        use_tdr=use_tdr,
        add_new_rule_inputs=add_new_rule_inputs,
        plot_3d=plot_3d,
    )


def retraction_primitives_muscle_extension_retraction(
    model_name, use_tdr=True, add_new_rule_inputs=False, plot_3d=False
):
    """Run the research analysis encoded by ``retraction_primitives_muscle_extension_retraction``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    plot_primitive_axes(
        model_name,
        "retraction",
        "extension_retraction",
        "muscle_acts",
        use_tdr=use_tdr,
        add_new_rule_inputs=add_new_rule_inputs,
        plot_3d=plot_3d,
    )


def run_all_muscle_epoch_tdr(model_name):
    """Run the full batch of related analyses defined by this helper.

    The function calls the individual experiment wrappers in a fixed order so
    that a complete figure or analysis panel can be regenerated from a single
    command. Outputs are written by the called functions to their standard
    results directories.
    """
    delay_primitives_muscle_extension(model_name)
    movement_primitives_muscle_extension(model_name)
    hold_primitives_muscle_extension(model_name)


def run_all_muscle_epoch_pcs(model_name):
    """Run the full batch of related analyses defined by this helper.

    The function calls the individual experiment wrappers in a fixed order so
    that a complete figure or analysis panel can be regenerated from a single
    command. Outputs are written by the called functions to their standard
    results directories.
    """
    delay_primitives_muscle_extension(model_name, use_tdr=False)
    movement_primitives_muscle_extension(model_name, use_tdr=False)
    delay_primitives_muscle_extension_retraction(model_name, use_tdr=False)
    extension_primitives_muscle_extension_retraction(model_name, use_tdr=False)
    retraction_primitives_muscle_extension_retraction(model_name, use_tdr=False)


#################### Composite Input Experiments ###########################


def run_composite_input_optimization(model_name):
    """Run the research analysis encoded by ``run_composite_input_optimization``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    model_path = f"checkpoints/{model_name}"
    options = {
        "batch_size": 8,
        "reach_conds": np.arange(0, 32, 4),
        "speed_cond": 1,
        "custom_delay": 150,
        "deterministic": True,
    }

    all_trial_data = {}
    for env in extension_dict:
        trial_data = composite_input_optimization(
            model_path,
            model_name,
            options,
            extension_dict[env],
            env,
            num_iters=250,
        )
        all_trial_data[env] = trial_data

    # Persist optimized rule inputs and resulting trial data for later plots.
    save_name = "composite_rule_inputs.pkl"
    fname = os.path.join(model_path, save_name)
    with open(fname, "wb") as f:
        pickle.dump(all_trial_data, f)


def plot_composite_input_loss(model_name):
    """Generate and save the plot associated with this analysis helper.

    The helper prepares the model path, loads or simulates the required trial
    data, applies the local analysis transform, and writes the resulting figure
    to the corresponding ``results`` subdirectory. It does not return analysis
    data; downstream use should read the saved figure or the cached inputs used
    to create it.
    """
    exp_path = f"results/{model_name}/compositionality/composite_rule_inputs/losses"
    load_name = f"checkpoints/{model_name}/composite_rule_inputs.pkl"
    trial_data = load_pickle(load_name)
    colors_envs = plt.cm.tab10(np.linspace(0, 1, len(env_dict)))

    _, ax = standard_2d_ax()
    for e, env in enumerate(trial_data):
        loss = trial_data[env]["test_loss"]
        ax.plot(loss, linewidth=4, color=colors_envs[e], alpha=0.75)
    save_fig(os.path.join(exp_path, "optimization_losses"), eps=True)


# Plot optimized composite rule inputs as heat maps for each extension task.
def plot_composite_input_heat_map(model_name):
    """Generate and save the plot associated with this analysis helper.

    The helper prepares the model path, loads or simulates the required trial
    data, applies the local analysis transform, and writes the resulting figure
    to the corresponding ``results`` subdirectory. It does not return analysis
    data; downstream use should read the saved figure or the cached inputs used
    to create it.
    """
    exp_path = f"results/{model_name}/compositionality/composite_rule_inputs/heat_map"
    load_name = f"checkpoints/{model_name}/composite_rule_inputs.pkl"
    trial_data = load_pickle(load_name)

    for env in extension_dict:
        fig, ax = no_ticks_2d_ax()
        rule_input = trial_data[env]["rule_input"][:, :5].numpy()
        im = ax.imshow(rule_input, cmap="RdBu", vmin=2, vmax=-2)
        _ = fig.colorbar(im, ax=ax, fraction=0.07, pad=0.04)
        fig.tight_layout()
        save_fig(os.path.join(exp_path, f"extension_heat_map_{env}"), eps=True)


# Compare standard-rule and composite-rule kinematics for each extension task.
def plot_composite_input_kinematics(model_name):
    """Generate and save the plot associated with this analysis helper.

    The helper prepares the model path, loads or simulates the required trial
    data, applies the local analysis transform, and writes the resulting figure
    to the corresponding ``results`` subdirectory. It does not return analysis
    data; downstream use should read the saved figure or the cached inputs used
    to create it.
    """

    def plot_env_kinematics(standard_xy, composite_xy):
        """Generate and save the plot associated with this analysis helper.

        The helper prepares the model path, loads or simulates the required trial
        data, applies the local analysis transform, and writes the resulting figure
        to the corresponding ``results`` subdirectory. It does not return analysis
        data; downstream use should read the saved figure or the cached inputs used
        to create it.
        """
        _, ax = empty_2d_ax()
        for i, batch in enumerate(standard_xy):
            ax.plot(
                batch[:, 0],
                batch[:, 1],
                linewidth=3,
                color=colors[i],
                alpha=0.5,
                linestyle=":",
                zorder=1,
            )

        for i, batch in enumerate(composite_xy):
            standard_batch = standard_xy[i]
            fill_len = min(len(standard_batch), len(batch))
            standard_fill = np.asarray(standard_batch[:fill_len].detach().cpu())
            composite_fill = np.asarray(batch[:fill_len].detach().cpu())
            ax.fill(
                np.concatenate(
                    [
                        standard_fill[:, 0],
                        np.flip(composite_fill[:, 0]),
                    ]
                ),
                np.concatenate(
                    [
                        standard_fill[:, 1],
                        np.flip(composite_fill[:, 1]),
                    ]
                ),
                color=colors[i],
                alpha=0.15,
                linewidth=0,
                zorder=0,
            )
            ax.plot(
                batch[:, 0],
                batch[:, 1],
                linewidth=4,
                color=colors[i],
                zorder=2,
            )
            ax.scatter(
                batch[0, 0],
                batch[0, 1],
                s=250,
                marker="^",
                color=colors[i],
                zorder=3,
            )
            ax.scatter(
                batch[-1, 0],
                batch[-1, 1],
                s=250,
                marker="X",
                color=colors[i],
                zorder=3,
            )

    exp_path = f"results/{model_name}/compositionality/composite_rule_inputs/kinematics"
    model_path = f"checkpoints/{model_name}"
    load_name = os.path.join(model_path, "composite_rule_inputs.pkl")
    trial_data = load_pickle(load_name)
    test = Test(model_path, model_name)
    colors = plt.cm.inferno(np.linspace(0, 1, 8))
    options = {
        "batch_size": 8,
        "reach_conds": np.arange(0, 32, 4),
        "speed_cond": 1,
        "deterministic": True,
        "custom_delay": 150,
    }

    for env_name, env in extension_dict.items():
        standard_trial = test.trial(options, env)
        plot_env_kinematics(standard_trial["xy"], trial_data[env_name]["xy"])
        save_fig(os.path.join(exp_path, f"extension_kinematics_{env_name}"), eps=True)


def plot_composite_input_init(model_name):
    """Plot baseline and composite delay-end states in a shared 3D PCA space.

    The baseline states come from normal extension-task trials at the final
    delay timestep, averaged across direction conditions. The composite states
    come from the optimized composite-rule-input trials at the same delay-end
    timestep. A PCA basis is fit on both baseline and composite delay-end
    states, and both point sets are transformed with that shared basis.
    """
    exp_path = f"results/{model_name}/compositionality/composite_rule_inputs/init_cond"
    load_name = f"checkpoints/{model_name}/composite_rule_inputs.pkl"
    trial_data = load_pickle(load_name)
    colors_envs = plt.cm.tab10(np.linspace(0, 1, len(env_dict)))

    env_hs, _ = get_epoch_act(
        model_name, "delay", "extension", "h", delay_cond=2, batch_size=8, speed_cond=1
    )
    env_hs = np.concatenate([env_h.detach().cpu().numpy() for env_h in env_hs], axis=0)

    composite_points = []
    for env in extension_dict:
        _, delay_end = delay_bounds(trial_data[env])
        composite_h = trial_data[env]["h"][:, delay_end - 1].mean(axis=0, keepdims=True)
        composite_points.append(composite_h.detach().cpu().numpy())
    composite_points = np.concatenate(composite_points, axis=0)

    epoch_pca = PCA(n_components=3)
    epoch_pca.fit(env_hs)
    reduced_baseline = epoch_pca.transform(env_hs)
    reduced_composites = epoch_pca.transform(composite_points)

    all_points = np.concatenate([reduced_baseline, reduced_composites], axis=0)
    z_range = np.ptp(all_points[:, 2])
    shadow_z = all_points[:, 2].min() - 0.08 * z_range

    _, ax = ax_3d_no_grid()
    for e, env in enumerate(extension_dict):
        color = colors_envs[e]
        ax.scatter(
            reduced_baseline[e, 0],
            reduced_baseline[e, 1],
            shadow_z,
            s=200,
            marker="o",
            color="0.75",
            alpha=0.35,
            depthshade=False,
        )
        ax.scatter(
            reduced_baseline[e, 0],
            reduced_baseline[e, 1],
            reduced_baseline[e, 2],
            s=200,
            marker="o",
            color=color,
            depthshade=False,
        )
        ax.scatter(
            reduced_composites[e, 0],
            reduced_composites[e, 1],
            shadow_z,
            s=200,
            marker="X",
            color="0.75",
            alpha=0.35,
            depthshade=False,
        )
        ax.scatter(
            reduced_composites[e, 0],
            reduced_composites[e, 1],
            reduced_composites[e, 2],
            s=200,
            marker="X",
            color=color,
            depthshade=False,
        )
        ax.plot(
            [reduced_baseline[e, 0], reduced_composites[e, 0]],
            [reduced_baseline[e, 1], reduced_composites[e, 1]],
            [shadow_z, shadow_z],
            linestyle=":",
            linewidth=2,
            color="0.75",
            alpha=0.35,
            zorder=0,
        )
        ax.plot(
            [reduced_baseline[e, 0], reduced_composites[e, 0]],
            [reduced_baseline[e, 1], reduced_composites[e, 1]],
            [reduced_baseline[e, 2], reduced_composites[e, 2]],
            linestyle=":",
            linewidth=2,
            color=color,
            alpha=0.8,
        )

    save_fig(os.path.join(exp_path, "extension_init_all"), eps=True)


def plot_composite_input_movement_trajs(model_name):
    """Overlay baseline and composite-rule movement trajectories in PCA space.

    For each extension task, the baseline network is run on eight direction
    conditions and averaged across conditions before dimensionality reduction.
    A shared PCA basis is fit to the condition-averaged baseline movement
    trajectories across tasks and timesteps. Baseline trajectories are plotted
    as dotted lines, while the optimized composite-rule trajectory for the same
    task is also averaged across conditions, projected with the same PCA object,
    and plotted as a solid line. The PCA keeps three dimensions for the
    reduction step, and the figure displays all three PCs.
    """

    exp_path = f"results/{model_name}/compositionality/composite_rule_inputs/trajs"
    model_path = f"checkpoints/{model_name}"
    load_name = os.path.join(model_path, "composite_rule_inputs.pkl")
    composite_input_data = load_pickle(load_name)
    test = Test(model_path, model_name)
    colors_envs = plt.cm.tab10(np.linspace(0, 1, len(env_dict)))
    options = {
        "batch_size": 8,
        "reach_conds": np.arange(0, 32, 4),
        "speed_cond": 1,
        "deterministic": True,
        "custom_delay": 150,
    }

    baseline_movements = {}
    pca_fit_data = []
    for env_name, env in extension_dict.items():
        baseline_trial = test.trial(options, env)
        mov_beg = baseline_trial["epoch_bounds"]["movement"][0]
        mov_end = baseline_trial["epoch_bounds"]["movement"][1]
        baseline_h = baseline_trial["h"][:, mov_beg + 10 : mov_end].mean(axis=0)
        baseline_h = baseline_h.detach().cpu().numpy()
        baseline_movements[env_name] = baseline_h
        pca_fit_data.append(baseline_h)

    movement_pca = PCA(n_components=3)
    movement_pca.fit(np.concatenate(pca_fit_data, axis=0))

    projected_fit_data = movement_pca.transform(np.concatenate(pca_fit_data, axis=0))
    z_range = np.ptp(projected_fit_data[:, 2])
    shadow_z = projected_fit_data[:, 2].min() - 0.08 * z_range

    _, ax = ax_3d_no_grid()
    for e, env_name in enumerate(extension_dict):
        color = colors_envs[e]
        baseline_h = baseline_movements[env_name]
        baseline_reduced = movement_pca.transform(baseline_h)
        ax.plot(
            baseline_reduced[:, 0],
            baseline_reduced[:, 1],
            np.full(baseline_reduced.shape[0], shadow_z),
            linestyle=":",
            linewidth=2,
            color="0.75",
            alpha=0.35,
            zorder=0,
        )
        ax.plot(
            baseline_reduced[:, 0],
            baseline_reduced[:, 1],
            baseline_reduced[:, 2],
            linestyle=":",
            linewidth=2,
            color=color,
            alpha=0.7,
        )
        ax.scatter(
            baseline_reduced[0, 0],
            baseline_reduced[0, 1],
            baseline_reduced[0, 2],
            marker="^",
            s=80,
            color=color,
            depthshade=False,
        )
        ax.scatter(
            baseline_reduced[-1, 0],
            baseline_reduced[-1, 1],
            baseline_reduced[-1, 2],
            marker="x",
            s=80,
            color=color,
            depthshade=False,
        )

        composite_mov_beg = composite_input_data[env_name]["epoch_bounds"]["movement"][
            0
        ]
        composite_mov_end = composite_input_data[env_name]["epoch_bounds"]["movement"][
            1
        ]
        composite_h = composite_input_data[env_name]["h"][
            :, composite_mov_beg + 10 : composite_mov_end
        ]
        composite_h = composite_h.mean(axis=0).detach().cpu().numpy()
        composite_reduced = movement_pca.transform(composite_h)
        ax.plot(
            composite_reduced[:, 0],
            composite_reduced[:, 1],
            np.full(composite_reduced.shape[0], shadow_z),
            linestyle="-",
            linewidth=4,
            color="0.75",
            alpha=0.35,
            zorder=0,
        )
        ax.plot(
            composite_reduced[:, 0],
            composite_reduced[:, 1],
            composite_reduced[:, 2],
            linestyle="-",
            linewidth=4,
            color=color,
        )
        ax.scatter(
            composite_reduced[0, 0],
            composite_reduced[0, 1],
            composite_reduced[0, 2],
            marker="^",
            s=80,
            color=color,
            depthshade=False,
        )
        ax.scatter(
            composite_reduced[-1, 0],
            composite_reduced[-1, 1],
            composite_reduced[-1, 2],
            marker="x",
            s=80,
            color=color,
            depthshade=False,
        )

    save_fig(os.path.join(exp_path, "extension_movement_trajs"), eps=True)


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


def _kinematic_l1_loss(x1, x2):
    """Internal helper for the analysis routines in this module.

    Parameters are supplied by the public experiment functions rather than the
    command line directly. The helper keeps repeated data preparation, plotting,
    or numerical logic in one place so figure-generation wrappers stay concise.
    """
    x1 = _to_numpy(x1)
    x2 = _to_numpy(x2)
    return np.mean(np.sum(np.abs(x1 - x2), axis=-1))


def composite_input_kinematic_loss_difference_models():
    """
    Compare composite-rule kinematic changes across four model variants.

    For each model, this evaluates the five extension tasks with speed_cond=1
    and eight directions. Each bar is the average L1 distance between the
    standard-rule trajectory and the composite-rule trajectory across extension
    tasks, with task-wise standard deviation error bars.
    """
    model_paths = [
        "checkpoints/rnn256_softplus",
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
    model_colors = {
        "feedback": "#4C78A8",
        "no feedback": "#7F6AAD",
        "muscle act feedback multitask": "#E45756",
        "muscle act feedback": "#72B7B2",
    }
    colors = [model_colors[model_label] for model_label in model_labels]
    options = {
        "batch_size": 8,
        "reach_conds": np.arange(0, 32, 4),
        "speed_cond": 1,
        "deterministic": True,
        "custom_delay": 150,
    }

    mean_differences = []
    std_differences = []
    model_differences = []
    per_model_results = {}

    for model_path, model_label in zip(model_paths, model_labels):
        model_name = _model_name_from_checkpoint(model_path)
        test = Test(model_path, model_name)
        composite_data = load_pickle(
            os.path.join(model_path, "composite_rule_inputs.pkl")
        )
        env_results = {}

        for env_name, env in extension_dict.items():
            standard_trial = test.trial(options, env)
            composite_rule_input = composite_data[env_name]["rule_input"]
            composite_trial = test.trial(options, env, rule_input=composite_rule_input)

            loss = _kinematic_l1_loss(standard_trial["xy"], composite_trial["xy"])
            env_results[env_name] = loss

        per_model_results[model_label] = env_results
        env_differences = np.array([env_result for env_result in env_results.values()])
        model_differences.append(env_differences)
        mean_differences.append(env_differences.mean())
        std_differences.append(env_differences.std())

    baseline_differences = model_differences[0]
    for model_label, env_differences in zip(model_labels[1:], model_differences[1:]):
        _, p_value = scipy.stats.ttest_rel(baseline_differences, env_differences)
        if p_value < 0.001:
            pvalue_str = f"***, {p_value}"
        elif p_value < 0.01:
            pvalue_str = f"**, {p_value}"
        elif p_value < 0.05:
            pvalue_str = f"*, {p_value}"
        else:
            pvalue_str = f"Not Significant, {p_value}"
        print(f"baseline vs {model_label} p-value: {pvalue_str}")

    fig, ax = standard_2d_ax(w=5, h=4)
    x = np.arange(len(model_paths))
    ax.bar(
        x,
        mean_differences,
        yerr=std_differences,
        color=colors,
        capsize=4,
    )
    ax.axhline(0, color="black", linewidth=1)
    ax.axhline(mean_differences[0], color="grey", linestyle="--", linewidth=2)
    ax.set_ylim(0, 0.04)
    ax.set_xticks([])
    ax.set_yticks([0, 0.03])
    ax.set_yticklabels(["0", "0.03"])
    ax.set_ylabel("")

    save_fig(
        os.path.join(
            "results",
            "compositionality",
            "composite_rule_inputs",
            "kinematic_loss_difference",
        ),
        eps=True,
    )

    return per_model_results


def plot_rule_input_epoch_pc_heatmap(model_name):
    """Plot rule-input alignment with delay and movement hidden-state PCA axes."""

    rule_input_epoch_pc_heatmap(model_name)


def plot_composite_rule_input_vector_alignment(model_name):
    """Plot alignment between optimized composite input drives and native rule vectors."""

    composite_rule_input_vector_alignment(model_name)


def plot_composite_rule_input_epoch_pc_heatmap(model_name):
    """Plot composite rule-drive alignment with epoch PCA axes."""

    rule_input_epoch_pc_heatmap(
        model_name, rule_input_type="composite", use_readout=True
    )


#################### Sequential input experiments ####################


def run_all_sequential_input_kinematics(model_name):
    """Run the full batch of related analyses defined by this helper.

    The function calls the individual experiment wrappers in a fixed order so
    that a complete figure or analysis panel can be regenerated from a single
    command. Outputs are written by the called functions to their standard
    results directories.
    """
    for ext in extension_dict:
        for ret in retraction_dict:
            sequential_input_kinematics(model_name, ext, ret)


if __name__ == "__main__":
    # Dispatch the experiment selected by config.config_parser().
    parser = config.config_parser()
    args = parser.parse_args()

    # Epoch PCA/TDR analyses.
    if args.experiment == "run_all_neural_epoch_pcs":
        run_all_neural_epoch_pcs(args.model_name)
    if args.experiment == "run_all_neural_epoch_tdr":
        run_all_neural_epoch_tdr(args.model_name)
    elif args.experiment == "run_all_neural_epoch_pcs_noaverage":
        run_all_neural_epoch_pcs_noaverage(args.model_name)
    elif args.experiment == "run_all_neural_epoch_pcs_noaverage_3d":
        run_all_neural_epoch_pcs_noaverage_3d(args.model_name)
    elif args.experiment == "run_all_muscle_epoch_pcs":
        run_all_muscle_epoch_pcs(args.model_name)
    elif args.experiment == "run_all_muscle_epoch_tdr":
        run_all_muscle_epoch_tdr(args.model_name)

    # Composite rule-input optimization and visualization.

    elif args.experiment == "run_composite_input_optimization":
        run_composite_input_optimization(args.model_name)
    elif args.experiment == "plot_composite_input_loss":
        plot_composite_input_loss(args.model_name)
    elif args.experiment == "plot_composite_input_heat_map":
        plot_composite_input_heat_map(args.model_name)
    elif args.experiment == "plot_composite_input_kinematics":
        plot_composite_input_kinematics(args.model_name)
    elif args.experiment == "plot_composite_input_init":
        plot_composite_input_init(args.model_name)
    elif args.experiment == "plot_composite_input_movement_trajs":
        plot_composite_input_movement_trajs(args.model_name)
    elif args.experiment == "composite_input_kinematic_loss_difference_models":
        composite_input_kinematic_loss_difference_models()
    elif args.experiment == "plot_rule_input_epoch_pc_heatmap":
        plot_rule_input_epoch_pc_heatmap(args.model_name)
    elif args.experiment == "plot_composite_rule_input_vector_alignment":
        plot_composite_rule_input_vector_alignment(args.model_name)
    elif args.experiment == "plot_composite_rule_input_epoch_pc_heatmap":
        plot_composite_rule_input_epoch_pc_heatmap(args.model_name)

    # Sequential rule-input experiments.

    elif args.experiment == "run_all_sequential_input_kinematics":
        run_all_sequential_input_kinematics(args.model_name)

    else:
        raise ValueError("Experiment not in this file")

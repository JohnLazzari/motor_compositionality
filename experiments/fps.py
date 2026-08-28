import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

import warnings

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import config
import tqdm as tqdm
from utils.fp_utils import interpolated_fps, plot_interpolated_fps

plt.rcParams.update({"font.size": 18})  # Sets default font size for all text


# ---------------------------------------------------------------- Subset Pair


# Movement period with different input interpolations
def compute_interpolated_fps_halfreach_fullreach_movement(model_name):
    """Compute and cache the analysis data for this experiment.

    This helper runs the model under the task conditions encoded in the
    function name, computes the intermediate quantities needed for downstream
    plots, and saves them under the model checkpoint directory or results tree.
    """
    interpolated_fps(
        model_name,
        "Reach",
        "ReachBack",
        task1_period="all",
        task2_period="extension",
    )


# ---------------------------------------------------------------- Extension Pair


# Movement period with different input interpolations
def compute_interpolated_fps_halfcircleclk_sinusoidinv_movement(model_name):
    """Compute and cache the analysis data for this experiment.

    This helper runs the model under the task conditions encoded in the
    function name, computes the intermediate quantities needed for downstream
    plots, and saves them under the model checkpoint directory or results tree.
    """
    interpolated_fps(
        model_name,
        "ClkCurvedReach",
        "InvSinusoid",
        task1_period="all",
        task2_period="all",
    )


# ---------------------------------------------------------------- Retraction Pair


# Movement period with different input interpolations
def compute_interpolated_fps_fullcircleclk_figure8_movement(model_name):
    """Compute and cache the analysis data for this experiment.

    This helper runs the model under the task conditions encoded in the
    function name, computes the intermediate quantities needed for downstream
    plots, and saves them under the model checkpoint directory or results tree.
    """
    interpolated_fps(
        model_name,
        "ClkCycle",
        "Figure8",
        task1_period="retraction",
        task2_period="retraction",
    )


# ---------------------------------------------------------------- Extension-Retraction Pair


# Movement period with different input interpolations
def compute_interpolated_fps_sinusoid_fullreach_movement(model_name):
    """Compute and cache the analysis data for this experiment.

    This helper runs the model under the task conditions encoded in the
    function name, computes the intermediate quantities needed for downstream
    plots, and saves them under the model checkpoint directory or results tree.
    """
    interpolated_fps(
        model_name,
        "Sinusoid",
        "ReachBack",
        task1_period="all",
        task2_period="retraction",
    )


def run_all_compute_interpolated_fps(model_name):
    """Run the full batch of related analyses defined by this helper.

    The function calls the individual experiment wrappers in a fixed order so
    that a complete figure or analysis panel can be regenerated from a single
    command. Outputs are written by the called functions to their standard
    results directories.
    """
    compute_interpolated_fps_halfreach_fullreach_movement(model_name)
    compute_interpolated_fps_halfcircleclk_sinusoidinv_movement(model_name)
    compute_interpolated_fps_fullcircleclk_figure8_movement(model_name)
    compute_interpolated_fps_sinusoid_fullreach_movement(model_name)


# ---------------------------------------------------------------- Subset Pair
def plot_interpolated_fps_halfreach_fullreach_movement(model_name, save_metrics=False):
    """Generate and save the plot associated with this analysis helper.

    The helper prepares the model path, loads or simulates the required trial
    data, applies the local analysis transform, and writes the resulting figure
    to the corresponding ``results`` subdirectory. It does not return analysis
    data; downstream use should read the saved figure or the cached inputs used
    to create it.
    """
    plot_interpolated_fps(
        model_name,
        "Reach",
        "ReachBack",
        task1_period="all",
        task2_period="extension",
        save_metrics=save_metrics,
    )


# ---------------------------------------------------------------- Extension Pair
def plot_interpolated_fps_halfcircleclk_sinusoidinv_movement(
    model_name, save_metrics=False
):
    """Generate and save the plot associated with this analysis helper.

    The helper prepares the model path, loads or simulates the required trial
    data, applies the local analysis transform, and writes the resulting figure
    to the corresponding ``results`` subdirectory. It does not return analysis
    data; downstream use should read the saved figure or the cached inputs used
    to create it.
    """
    plot_interpolated_fps(
        model_name,
        "ClkCurvedReach",
        "InvSinusoid",
        task1_period="all",
        task2_period="all",
        save_metrics=save_metrics,
    )


# ---------------------------------------------------------------- Retraction Pair
def plot_interpolated_fps_fullcircleclk_figure8_movement(
    model_name, save_metrics=False
):
    """Generate and save the plot associated with this analysis helper.

    The helper prepares the model path, loads or simulates the required trial
    data, applies the local analysis transform, and writes the resulting figure
    to the corresponding ``results`` subdirectory. It does not return analysis
    data; downstream use should read the saved figure or the cached inputs used
    to create it.
    """
    plot_interpolated_fps(
        model_name,
        "ClkCycle",
        "Figure8",
        task1_period="retraction",
        task2_period="retraction",
        save_metrics=save_metrics,
    )


# ---------------------------------------------------------------- Extension-Retraction Pair
def plot_interpolated_fps_sinusoid_fullreach_movement(model_name, save_metrics=False):
    """Generate and save the plot associated with this analysis helper.

    The helper prepares the model path, loads or simulates the required trial
    data, applies the local analysis transform, and writes the resulting figure
    to the corresponding ``results`` subdirectory. It does not return analysis
    data; downstream use should read the saved figure or the cached inputs used
    to create it.
    """
    plot_interpolated_fps(
        model_name,
        "Sinusoid",
        "ReachBack",
        task1_period="all",
        task2_period="retraction",
        save_metrics=save_metrics,
    )


def run_all_plot_interpolated_fps(model_name):
    # Add data from each task
    """Run the full batch of related analyses defined by this helper.

    The function calls the individual experiment wrappers in a fixed order so
    that a complete figure or analysis panel can be regenerated from a single
    command. Outputs are written by the called functions to their standard
    results directories.
    """
    plot_interpolated_fps_halfreach_fullreach_movement(model_name, save_metrics=False)
    plot_interpolated_fps_halfcircleclk_sinusoidinv_movement(
        model_name, save_metrics=False
    )
    plot_interpolated_fps_fullcircleclk_figure8_movement(model_name, save_metrics=False)
    plot_interpolated_fps_sinusoid_fullreach_movement(model_name, save_metrics=False)


if __name__ == "__main__":
    # Dispatch the experiment selected by config.config_parser().
    parser = config.config_parser()
    args = parser.parse_args()

    if args.experiment == "run_all_compute_interpolated_fps":
        run_all_compute_interpolated_fps(args.model_name)
    elif args.experiment == "run_all_plot_interpolated_fps":
        run_all_plot_interpolated_fps(args.model_name)
    else:
        raise ValueError("Experiment not in this file")

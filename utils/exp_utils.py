import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

import warnings

warnings.filterwarnings("ignore")

import torch
from modules.envs.reach import Reach
from modules.envs.clk_curved_reach import ClkCurvedReach
from modules.envs.cclk_curved_reach import CClkCurvedReach
from modules.envs.sinusoid import Sinusoid
from modules.envs.inv_sinusoid import InvSinusoid
from modules.envs.reach_back import ReachBack
from modules.envs.clk_cycle import ClkCycle
from modules.envs.cclk_cycle import CClkCycle
from modules.envs.figure_eight import Figure8
from modules.envs.inv_figure_eight import InvFigure8
import numpy as np
import tqdm as tqdm
import itertools
import scipy
from scipy.interpolate import interp1d
import pickle


env_dict = {
    "Reach": Reach,
    "ClkCurvedReach": ClkCurvedReach,
    "CClkCurvedReach": CClkCurvedReach,
    "Sinusoid": Sinusoid,
    "InvSinusoid": InvSinusoid,
    "ReachBack": ReachBack,
    "ClkCycle": ClkCycle,
    "CClkCycle": CClkCycle,
    "Figure8": Figure8,
    "InvFigure8": InvFigure8,
}

extension_dict = {
    "Reach": Reach,
    "ClkCurvedReach": ClkCurvedReach,
    "CClkCurvedReach": CClkCurvedReach,
    "Sinusoid": Sinusoid,
    "InvSinusoid": InvSinusoid,
}

retraction_dict = {
    "ReachBack": ReachBack,
    "ClkCycle": ClkCycle,
    "CClkCycle": CClkCycle,
    "Figure8": Figure8,
    "InvFigure8": InvFigure8,
}

extension_movements_full = [
    "ReachBack1",
    "ClkCycle1",
    "CClkCycle1",
    "Figure81",
    "InvFigure81",
]

retraction_movements_full = [
    "ReachBack2",
    "ClkCycle2",
    "CClkCycle2",
    "Figure82",
    "InvFigure82",
]

all_extensions = [*list(extension_dict.keys()), *extension_movements_full]
all_extension_combinations = list(itertools.combinations(all_extensions, 2))

# Create combination lists for extension tasks
extension_half_combinations = list(
    itertools.combinations(list(extension_dict.keys()), 2)
)
extension_full_combinations = list(itertools.combinations(extension_movements_full, 2))

subset_tasks = [
    ("ClkCurvedReach", "ClkCycle1"),
    ("Sinusoid", "Figure81"),
    ("Reach", "ReachBack1"),
    ("CClkCurvedReach", "CClkCycle1"),
    ("InvSinusoid", "InvFigure81"),
]
extension_tasks = [*extension_half_combinations, *extension_full_combinations]
retraction_tasks = list(itertools.combinations(retraction_movements_full, 2))
extension_retraction_tasks = list(
    itertools.product(list(extension_dict.keys()), retraction_movements_full)
)


def save_pickle(file, obj):
    # save hyperparameters
    """Serialize a Python object using this project's pickle cache convention.

    These helpers are used for trusted local experiment artifacts such as trial
    data, optimized rule inputs, and analysis summaries. They do not perform
    schema validation.
    """
    with open(file, "wb") as outp:
        pickle.dump(obj, outp, pickle.HIGHEST_PROTOCOL)


def load_pickle(file):
    """Load a Python object using this project's pickle cache convention.

    These helpers are used for trusted local experiment artifacts such as trial
    data, optimized rule inputs, and analysis summaries. They do not perform
    schema validation.
    """
    with open(file, "rb") as f:
        # Load the data from the file
        mult_train = pickle.load(f)
    return mult_train


def load_torch_checkpoint(file, map_location=None):
    """Load a trusted local PyTorch checkpoint saved by this project.

    Newer PyTorch versions accept ``weights_only``; older versions do not. This
    wrapper keeps checkpoint loading compatible across those versions while
    preserving the project's use of full local checkpoint objects.
    """
    try:
        return torch.load(file, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(file, map_location=map_location)


def mov_bounds(trial_data):
    """Return the start and stop indices for the movement epoch.

    Trial dictionaries store epoch boundaries under ``trial_data["epoch_bounds"]``.
    This small accessor keeps slicing code consistent across experiment modules
    and makes it explicit that returned bounds follow Python's half-open
    ``start:stop`` convention.
    """
    mov_beg = trial_data["epoch_bounds"]["movement"][0]
    mov_end = trial_data["epoch_bounds"]["movement"][1]
    return mov_beg, mov_end


def delay_bounds(trial_data):
    """Return the start and stop indices for the delay epoch.

    Trial dictionaries store epoch boundaries under ``trial_data["epoch_bounds"]``.
    This small accessor keeps slicing code consistent across experiment modules
    and makes it explicit that returned bounds follow Python's half-open
    ``start:stop`` convention.
    """
    delay_beg = trial_data["epoch_bounds"]["delay"][0]
    delay_end = trial_data["epoch_bounds"]["delay"][1]
    return delay_beg, delay_end


def unique_pairs(labels, data):
    """Resolve requested label pairs into paired activity arrays.

    ``labels`` contains two-element task or condition identifiers, and ``data``
    maps each identifier to the corresponding trajectory or activity tensor. The
    function returns a list, preserving the pair order supplied by the caller.
    """
    combinations = []
    for label in labels:
        combinations.append(
            (
                data[label[0]],
                data[label[1]],
            )
        )
    return combinations


def unique_pairs_dict(labels, data):
    """Resolve requested label pairs into paired activity arrays.

    ``labels`` contains two-element task or condition identifiers, and ``data``
    maps each identifier to the corresponding trajectory or activity tensor. The
    function returns a dictionary keyed by the label pair, preserving the pair order supplied by the caller.
    """
    combinations = {}
    for label in labels:
        combinations[label] = (
            data[label[0]],
            data[label[1]],
        )

    return combinations


def get_middle_movement(trial_data):
    """Run the research analysis encoded by ``get_middle_movement``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    return int(
        (
            trial_data["epoch_bounds"]["movement"][1]
            + trial_data["epoch_bounds"]["movement"][0]
        )
        / 2
    )


def split_movement_epoch(trial_data, task_period, system):
    """
    Extract a task epoch or movement segment from one recorded state space.

    Parameters:
    -----------
    trial_data : dict
        Trial dictionary containing ``epoch_bounds`` and the requested state
        array. The state array is expected to be indexed as
        ``[conditions, timesteps, units]``.
    task_period : str
        Period to extract. ``"delay"`` returns the full delay epoch.
        ``"first"`` and ``"extension"`` return the first half of movement,
        ``"second"`` and ``"retraction"`` return the second half of movement,
        and ``"all"`` returns the complete movement epoch.
    system : str
        Key for the trial data to slice, typically ``"h"`` for recurrent
        activity or ``"muscle_acts"`` for muscle activations.

    Returns:
    --------
    trial_data_epoch : Tensor-like
        Activity for the requested epoch with the original condition and unit
        dimensions preserved.
    """

    middle_movement = get_middle_movement(trial_data)

    if task_period == "delay":
        delay_beg, delay_end = delay_bounds(trial_data)
        trial_data_h_epoch = trial_data[system][:, delay_beg:delay_end]
    elif task_period in ("first", "extension"):
        trial_data_h_epoch = trial_data[system][
            :, trial_data["epoch_bounds"]["movement"][0] : middle_movement
        ]
    elif task_period in ("second", "retraction"):
        trial_data_h_epoch = trial_data[system][
            :, middle_movement : trial_data["epoch_bounds"]["movement"][1]
        ]
    elif task_period == "all":
        trial_data_h_epoch = trial_data[system][
            :,
            trial_data["epoch_bounds"]["movement"][0] : trial_data["epoch_bounds"][
                "movement"
            ][1],
        ]
    else:
        raise ValueError(f"Unknown task_period: {task_period}")

    return trial_data_h_epoch


def get_interpolation_input(trial_data, task_period):
    """Return observation vectors used as endpoints for input interpolation.

    ``task_period`` selects the epoch from which the model input should be
    sampled. ``"delay"`` uses the final delay timestep. Movement-period labels
    currently use the movement-end observation, preserving the existing fixed
    point analyses for extension, retraction, and full-movement inputs.
    """

    if task_period == "delay":
        inp = trial_data["obs"][:, trial_data["epoch_bounds"]["delay"][1] - 1]
    elif task_period == "extension":
        inp = trial_data["obs"][:, trial_data["epoch_bounds"]["movement"][1]]
    elif task_period == "retraction":
        inp = trial_data["obs"][:, trial_data["epoch_bounds"]["movement"][1]]
    elif task_period == "all":
        inp = trial_data["obs"][:, trial_data["epoch_bounds"]["movement"][1]]
    else:
        raise ValueError

    return inp


def distances_from_combinations(combinations, batch_size):
    """
    Computes the Euclidean (L2) distances between pairs of tensors in each combination.

    Args:
        combinations (dict): Dictionary where each key is a combination (e.g., a tuple of condition identifiers),
        and each value is a tuple of two tensors of shape [batch_size, ...].
        batch_size (int): Number of items per condition to compare.

    Returns:
        dict: Mapping from combination to a list of distances (float) per batch element.
    """
    dist = {}
    for combination in combinations:
        condition_list = []
        for c in range(batch_size):
            h1 = combinations[combination][0][c]
            h2 = combinations[combination][1][c]
            condition_dist = torch.linalg.norm(h1 - h2)
            condition_list.append(condition_dist.item())
        dist[combination] = condition_list

    return dist


def average_angular_distance(h1, h2):
    """
    Computes the average angular distance (in radians) between corresponding rows of two matrices.

    Args:
        h1 (Tensor): Tensor of shape [N, D], representing N vectors.
        h2 (Tensor): Tensor of shape [N, D], representing N vectors.

    Returns:
        Tensor: A scalar tensor representing the mean angular distance.
    """
    inner_products = torch.diagonal(h1 @ h2.T)
    norms = torch.linalg.norm(h1, dim=1) * torch.linalg.norm(h2, dim=1)
    cos_angles = inner_products / norms
    return torch.arccos(cos_angles).mean()


def angles_from_combinations(combinations, batch_size):
    """
    Computes average angular distances between tensor pairs in each combination.

    Args:
        combinations (dict): Dictionary where each key is a combination,
        and each value is a tuple of two tensors [batch_size, N, D].
        batch_size (int): Number of items per condition.

    Returns:
        dict: Mapping from combination to a list of average angular distances (float) per batch element.
    """
    angles = {}
    for combination in combinations:
        condition_list = []
        for c in range(batch_size):
            h1 = combinations[combination][0][c]
            h2 = combinations[combination][1][c]
            condition_angle = average_angular_distance(h1, h2)
            condition_list.append(condition_angle.item())
        angles[combination] = condition_list

    return angles


def shapes_from_combinations(combinations, batch_size):
    """
    Computes Procrustes shape disparity between trajectory tensor pairs in each combination.

    Args:
        combinations (dict): Dictionary where each key is a combination,
        and each value is a tuple of tensors [batch_size, T, D].
        batch_size (int): Number of trajectories per combination.

    Returns:
        dict: Mapping from combination to a list of Procrustes disparities (float) per trajectory pair.
    """
    traj_dists = {}
    for combination in combinations:
        condition_list = []
        for c in range(batch_size):
            h1 = combinations[combination][0][c]
            h2 = combinations[combination][1][c]
            _, _, disparity = scipy.spatial.procrustes(h1, h2)
            condition_list.append(disparity)
        traj_dists[combination] = condition_list

    return traj_dists


def convert_motif_dict_to_list(target_dict, data):
    """
    Flattens values in `data` corresponding to keys in `target_dict`, accounting for reversed key ordering.

    Args:
        target_dict (dict): Dictionary with keys (e.g., combinations) to look up in `data`.
        data (dict): Dictionary mapping combinations to lists of values.

    Returns:
        list: Flattened list of values corresponding to the combinations in `target_dict`.
    """
    target_data = []
    for combination in target_dict:
        if combination in data:
            target_data.extend(data[combination])
        # Accept reversed tuple ordering when the caller supplies the same pair in the opposite order.
        elif (combination[1], combination[0]) in data:
            target_data.extend(data[(combination[1], combination[0])])
    return target_data


def pvalues(label_list, data_dict, metric):
    """Run the research analysis encoded by ``pvalues``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    combination_labels = list(itertools.combinations(label_list, 2))
    print("\n")
    # Report Mann-Whitney U significance using the plotting convention used in the analyses.
    for combination in combination_labels:
        result = scipy.stats.mannwhitneyu(
            data_dict[combination[0]], data_dict[combination[1]]
        )
        pvalue = result[1]
        if pvalue < 0.001:
            pvalue_str = f"***, {pvalue}"
        elif pvalue < 0.01:
            pvalue_str = f"**, {pvalue}"
        elif pvalue < 0.05:
            pvalue_str = f"*, {pvalue}"
        else:
            pvalue_str = "Not Significant"
        print(
            f"pvalue for {combination[0]} and {combination[1]} in metric {metric} is: {pvalue_str}"
        )
    print("\n")


def interpolate_trial(ys, desired_x):
    """Interpolate a time series to ``desired_x`` evenly spaced samples.

    ``ys`` has shape [timesteps, features]. The absolute time base is not used,
    so both the source and target grids are normalized to [0, 1].
    """
    xs = torch.linspace(0, 1, ys.shape[0])
    new_xs = torch.linspace(0, 1, desired_x)

    int_neurons = []
    # Interpolate each feature independently, then restore the feature axis.
    for n in range(ys.shape[1]):
        t_series = interp1d(xs, ys[:, n])(new_xs)
        int_neurons.append(torch.tensor(t_series))
    new_t_series = torch.stack(int_neurons, dim=1)
    return new_t_series


def random_orthonormal_basis(n, seed=None):
    """
    Generate an n‑dimensional random orthonormal basis.

    Parameters
    ----------
    n : int
        Dimension of the ambient space (must be ≥ 1).
    seed : int, optional
        Random‑seed for reproducibility.

    Returns
    -------
    Q : ndarray, shape (n, n)
        Columns form an orthonormal basis (QᵀQ = I).
    """
    if n < 1:
        raise ValueError("n must be a positive integer")

    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))  # random matrix
    Q, _ = np.linalg.qr(A)  # QR factorization ⇒ Q is orthonormal

    # Fix possible sign ambiguity so the first non‑zero entry in each column is positive
    # (optional, just for consistency)
    signs = np.sign(np.diag(Q.T @ A))
    Q *= signs

    return Q

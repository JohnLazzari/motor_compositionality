import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

import warnings

warnings.filterwarnings("ignore")

import os
import matplotlib.pyplot as plt
import numpy as np
import pickle
import tqdm as tqdm
from sklearn.decomposition import PCA
import sklearn
from utils.manifold_utils import _gather_env_pairs_from_trial
from utils.exp_utils import (
    load_pickle,
)
import seaborn as sns
from DSA import DSA
import scipy
from utils.plot_utils import (
    save_fig,
    standard_2d_ax,
)

plt.rcParams.update({"font.size": 18})  # Sets default font size for all text


def dynamics_geometry_scatter(model_name, exp_path, load_file_name, save_file_name):
    """Run the research analysis encoded by ``dynamics_geometry_scatter``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    model_path = f"checkpoints/{model_name}"

    _, ax = standard_2d_ax()

    procrustes_data = load_pickle(os.path.join(model_path, load_file_name))
    similarities = procrustes_data["similarities"]
    colors = procrustes_data["colors"]

    reduced = PCA(n_components=2).fit_transform(similarities)
    ax.scatter(reduced[:, 0], reduced[:, 1], c=colors, alpha=0.75, s=250)
    ax.set_xticks([])
    ax.set_yticks([])
    save_fig(os.path.join(exp_path, save_file_name), eps=True)


def dynamics_geometry_heatmap(model_name, exp_path, load_file_name, save_file_name):
    """Run the research analysis encoded by ``dynamics_geometry_heatmap``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    model_path = f"checkpoints/{model_name}"

    fig = plt.figure(figsize=(4, 4))
    ax = fig.add_subplot(111)

    procrustes_data = load_pickle(os.path.join(model_path, load_file_name))
    similarities = procrustes_data["similarities"]

    # Reorder indices
    indices_extension = [0, 1, 2, 3, 4]
    indices_extension_long = [5, 7, 9, 11, 13]
    indices_retraction = [6, 8, 10, 12, 14]

    # full reordering index
    new_order = indices_extension + indices_extension_long + indices_retraction

    # reorder rows and columns at once
    re_similarity = similarities[np.ix_(new_order, new_order)]

    sns.heatmap(re_similarity, cmap="Purples")
    ax.set_xticks([])
    ax.set_yticks([])
    save_fig(os.path.join(exp_path, save_file_name), eps=True)


def dsa_similarity_matrix(model_name):
    """Run the research analysis encoded by ``dsa_similarity_matrix``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    model_path = f"checkpoints/{model_name}"
    exp_path = f"results/{model_name}/compositionality/dsa"

    options = {
        "batch_size": 32,
        "reach_conds": np.arange(0, 32, 1),
        "speed_cond": 5,
        "deterministic": True,
    }

    trial_data_h = []
    trial_data_colors = []

    trial_data, _, _ = _gather_env_pairs_from_trial(
        model_name, "h", options, remove_transients=False
    )

    for env in trial_data:
        pca = PCA(n_components=12)
        h_data = trial_data[env]
        h_reduced = pca.fit_transform(h_data.reshape((-1, h_data.shape[-1])))
        h_reduced = h_reduced.reshape((h_data.shape[0], h_data.shape[1], 12))

        trial_data_h.append(h_reduced)

        # 1 is for extension movements in extension-retraction tasks
        if "1" in env:
            trial_data_colors.append("pink")
        # 2 is for retraction movements in extension-retraction tasks
        elif "2" in env:
            trial_data_colors.append("purple")
        # else is just extension movements
        else:
            trial_data_colors.append("blue")

    dsa = DSA(
        trial_data_h,
        n_delays=60,
        rank=250,
        verbose=True,
        score_method="euclidean",
        device="cpu",
    )
    similarities = dsa.fit_score()

    dsa_data = {"similarities": similarities, "colors": trial_data_colors}

    with open(os.path.join(model_path, "dsa_similarity.txt"), "wb") as f:
        pickle.dump(dsa_data, f)

    dynamics_geometry_scatter(
        model_name, exp_path, "dsa_similarity.txt", "neural_dsa_scatter"
    )
    dynamics_geometry_heatmap(
        model_name, exp_path, "dsa_similarity.txt", "neural_dsa_similarity_vis"
    )


def procrustes_similarity_matrix(model_name):
    """Run the research analysis encoded by ``procrustes_similarity_matrix``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    model_path = f"checkpoints/{model_name}"
    exp_path = f"results/{model_name}/compositionality/dsa"

    options = {
        "batch_size": 32 * 4,
        "reach_conds": np.tile(np.arange(0, 32, 1), 4),
        "speed_cond": 1,
    }

    trial_data_h = []
    trial_data_colors = []

    trial_data, _, _ = _gather_env_pairs_from_trial(model_name, "h", options)

    for env in trial_data:
        pca = PCA(n_components=12)
        h_data = trial_data[env]
        h_reduced = pca.fit_transform(h_data.reshape((-1, h_data.shape[-1])))

        trial_data_h.append(h_reduced)

        # 1 is for extension movements in extension-retraction tasks
        if "1" in env:
            trial_data_colors.append("pink")
        # 2 is for retraction movements in extension-retraction tasks
        elif "2" in env:
            trial_data_colors.append("purple")
        # else is just extension movements
        else:
            trial_data_colors.append("blue")

    rows = []
    for task1 in trial_data_h:
        cols = []
        for task2 in trial_data_h:
            _, _, disparity = scipy.spatial.procrustes(task1, task2)
            cols.append(np.sqrt(disparity))
        rows.append(cols)
    similarities = np.array(rows)

    procrustes_data = {"similarities": similarities, "colors": trial_data_colors}

    with open(os.path.join(model_path, "procrustes_similarity.txt"), "wb") as f:
        pickle.dump(procrustes_data, f)

    dynamics_geometry_scatter(
        model_name, exp_path, "procrustes_similarity.txt", "neural_procrustes_scatter"
    )
    dynamics_geometry_heatmap(
        model_name,
        exp_path,
        "procrustes_similarity.txt",
        "neural_procrustes_similarity_vis",
    )


def silhouette_scores(data, labels, num_clusters=3):
    """Run the research analysis encoded by ``silhouette_scores``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    silhouette_values = sklearn.metrics.silhouette_samples(data, labels)
    means_lst = []
    for label in range(num_clusters):
        means_lst.append(silhouette_values[labels == label].mean())
    return means_lst


def task_similarity_classification(model_name, load_file_name, save_name):
    """Run the research analysis encoded by ``task_similarity_classification``.

    This function is part of the experiment/utility layer used to reproduce
    model analyses. Inputs are provided by the command-line dispatcher or by
    higher-level wrappers, and outputs are saved to the established checkpoint
    or results directories.
    """
    model_path = f"checkpoints/{model_name}"
    exp_path = f"results/{model_name}/compositionality/dsa"

    data = load_pickle(os.path.join(model_path, load_file_name))
    similarities = data["similarities"]
    pca = PCA(n_components=2)
    similarities = pca.fit_transform(similarities)
    labels = np.ones(shape=(15,))
    for i, color in enumerate(data["colors"]):
        if color == "blue":
            labels[i] = 0
        elif color == "pink":
            labels[i] = 0
        elif color == "purple":
            labels[i] = 1

    means_dsa = silhouette_scores(similarities, labels, 2)

    fig = plt.figure(figsize=(4, 4))
    ax = fig.add_subplot(111)  # or projection='3d'
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    x = ["Ext.", "Ret."]
    plt.bar(
        x,
        means_dsa,
        color=["blue", "purple"],
        capsize=10,
        edgecolor="black",
        alpha=0.75,
    )
    plt.xticks([])
    save_fig(os.path.join(exp_path, save_name), eps=True)

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

import warnings

warnings.filterwarnings("ignore")

import os
import matplotlib.pyplot as plt
import numpy as np
import tqdm as tqdm
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from utils.plot_utils import save_fig

"""
Draw direction, speed, and interpolation colorschemes
"""


def directions():
    """Run the research analysis encoded by ``directions``.

        This function is part of the experiment/utility layer used to reproduce
        model analyses. Inputs are provided by the command-line dispatcher or by
        higher-level wrappers, and outputs are saved to the established checkpoint
        or results directories.
    """
    exp_path = "results/colorschemes"

    colors = plt.cm.inferno(np.linspace(0, 1, 8))

    # Set up figure
    fig, ax = plt.subplots()
    ax.set_aspect("equal")

    # Draw 8 lines at 45° intervals (0 to 360°)
    for i in range(8):
        angle = i * (np.pi / 4)  # 45° = π/4 radians
        x = np.cos(angle)
        y = np.sin(angle)
        ax.plot([0, x], [0, y], linewidth=6, color=colors[i], alpha=0.75)

    # Set limits and grid
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.grid(False)
    ax.axis("off")  # removes ticks, labels, and spines
    save_fig(os.path.join(exp_path, "direction"), eps=True)


def speeds():
    """Run the research analysis encoded by ``speeds``.

        This function is part of the experiment/utility layer used to reproduce
        model analyses. Inputs are provided by the command-line dispatcher or by
        higher-level wrappers, and outputs are saved to the established checkpoint
        or results directories.
    """
    exp_path = "results/colorschemes"

    colors = plt.cm.plasma(np.linspace(0, 1, 5))

    # Set up figure
    fig, ax = plt.subplots()
    ax.set_aspect("equal")

    # Draw 10 horizontal lines at y = 0.1, 0.2, ..., 1.0
    for i in range(5):
        y = 0.1 * (i + 1)
        ax.plot([0, 1], [y, y], linewidth=6, color=colors[4 - i], alpha=0.75)

    # Set limits and grid
    ax.grid(False)
    ax.axis("off")  # removes ticks, labels, and spines

    save_fig(os.path.join(exp_path, "speed"), eps=True)


def interpolation():
    """Run the research analysis encoded by ``interpolation``.

        This function is part of the experiment/utility layer used to reproduce
        model analyses. Inputs are provided by the command-line dispatcher or by
        higher-level wrappers, and outputs are saved to the established checkpoint
        or results directories.
    """
    exp_path = "results/colorschemes"

    # Create figure
    fig = plt.figure(figsize=(1.5, 5))

    # Add a dedicated axis for the colorbar
    cbar_ax = fig.add_axes([0.4, 0.05, 0.2, 0.9])  # [left, bottom, width, height]

    # Create a ScalarMappable for the colorbar
    norm = Normalize(vmin=0, vmax=1)
    sm = ScalarMappable(norm=norm, cmap="magma")
    sm.set_array([])

    # Create colorbar on specified axis
    cbar = fig.colorbar(sm, cax=cbar_ax)

    # Remove ticks and outline
    cbar.ax.tick_params(left=False, right=False, labelleft=False)
    cbar.outline.set_visible(False)

    save_fig(os.path.join(exp_path, "interpolation"), eps=True)


if __name__ == "__main__":
    directions()
    speeds()
    interpolation()

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

import warnings

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import config
from utils.dynamics_utils import (
    dsa_similarity_matrix,
    procrustes_similarity_matrix,
    task_similarity_classification,
)

plt.rcParams.update({"font.size": 18})  # Sets default font size for all text


if __name__ == "__main__":
    # Dispatch the experiment selected by config.config_parser().
    parser = config.config_parser()
    args = parser.parse_args()

    if args.experiment == "dsa_similarity_matrix":
        dsa_similarity_matrix(args.model_name)
    elif args.experiment == "procrustes_similarity_matrix":
        procrustes_similarity_matrix(args.model_name)
    elif args.experiment == "dsa_task_similarity_classification":
        task_similarity_classification(
            args.model_name, "dsa_similarity.txt", "dsa_task_similarity"
        )
    elif args.experiment == "procrustes_task_similarity_classification":
        task_similarity_classification(
            args.model_name, "procrustes_similarity.txt", "procrustes_task_similarity"
        )
    else:
        raise ValueError

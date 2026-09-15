import numpy as np
import torch
import tqdm
from sklearn.decomposition import PCA

from modules.test import Test
from utils.exp_utils import env_dict, interpolate_trial


TDR_ROTATION_VALUES = {
    "Reach": 0,
    "ReachBack": 0,
    "ClkCurvedReach": 1,
    "ClkCycle": 1,
    "Sinusoid": 1,
    "Figure8": 1,
    "CClkCurvedReach": -1,
    "CClkCycle": -1,
    "InvSinusoid": -1,
    "InvFigure8": -1,
}

TDR_FREQUENCY_VALUES = {
    "Reach": -1,
    "ReachBack": -1,
    "ClkCurvedReach": 0,
    "CClkCurvedReach": 0,
    "ClkCycle": 0,
    "CClkCycle": 0,
    "Sinusoid": 1,
    "InvSinusoid": 1,
    "Figure8": 1,
    "InvFigure8": 1,
}

TDR_VARIABLE_NAMES = ["rotation", "frequency"]


class TDR:
    """
    Compute task-derived regression axes from hidden or muscle activity.

    The design matrix uses rows for rotation, frequency, and bias. Returned
    axes are orthogonalized vectors in the first `n_components`
    PCA dimensions.
    """

    VALID_SYSTEMS = ("h", "muscle_acts")

    def __init__(
        self,
        model_name,
        system="h",
        epoch="delay",
        delay_cond=2,
        n_components=12,
        movement_target_len=None,
    ):
        if system not in self.VALID_SYSTEMS:
            raise ValueError("system must be 'h' or 'muscle_acts'")

        self.model_name = model_name
        self.system = system
        self.epoch = epoch
        self.delay_cond = delay_cond
        self.n_components = n_components
        self.movement_target_len = movement_target_len

    def gather_activity(self):
        model_path = f"checkpoints/{self.model_name}"
        test = Test(model_path, self.model_name)
        trial_activity = {}

        for env_name, env in tqdm.tqdm(env_dict.items(), desc="Gathering TDR activity"):
            trial_activity[env_name] = {}
            for speed_cond in range(10):
                options = {
                    "batch_size": 32,
                    "reach_conds": np.arange(0, 32),
                    "speed_cond": speed_cond,
                    "delay_cond": self.delay_cond,
                    "deterministic": True,
                }
                trial_data = test.trial(options, env)
                trial_activity[env_name][speed_cond] = {
                    self.system: trial_data[self.system].detach().cpu(),
                    "epoch_bounds": trial_data["epoch_bounds"],
                }

        return trial_activity

    def epoch_activity(self, trial_data):
        if self.epoch not in ("delay", "movement", "hold"):
            raise ValueError("epoch must be 'delay', 'movement', or 'hold'")

        start, end = trial_data["epoch_bounds"][self.epoch]
        if self.epoch == "movement":
            start += 15
        return trial_data[self.system][:, start:end]

    def make_F(self, trial_metadata):
        F = torch.ones(size=(3, len(trial_metadata)), dtype=torch.float32)

        for col, metadata in enumerate(trial_metadata):
            env_name = metadata["env"]
            F[0, col] = TDR_ROTATION_VALUES[env_name]
            F[1, col] = TDR_FREQUENCY_VALUES[env_name]
            F[2, col] = 1

        return F

    def make_r(self, trial_activity):
        epoch_trials = []
        trial_metadata = []
        epoch_lengths = []

        for speed_data in trial_activity.values():
            for trial_data in speed_data.values():
                epoch_lengths.append(self.epoch_activity(trial_data).shape[1])

        if len(set(epoch_lengths)) == 1:
            target_len = epoch_lengths[0]
        elif self.epoch == "movement":
            target_len = (
                max(epoch_lengths)
                if self.movement_target_len is None
                else self.movement_target_len
            )
        else:
            raise ValueError(
                f"{self.epoch} activity has inconsistent lengths: "
                f"{sorted(set(epoch_lengths))}"
            )

        for env_name, speed_data in trial_activity.items():
            for speed_cond, trial_data in speed_data.items():
                epoch_activity = self.epoch_activity(trial_data)
                for direction_cond in range(epoch_activity.shape[0]):
                    trial_activity_i = epoch_activity[direction_cond]
                    if trial_activity_i.shape[0] != target_len:
                        trial_activity_i = interpolate_trial(
                            trial_activity_i, target_len
                        ).to(dtype=torch.float32)
                    else:
                        trial_activity_i = trial_activity_i.to(dtype=torch.float32)
                    epoch_trials.append(trial_activity_i)
                    trial_metadata.append(
                        {
                            "env": env_name,
                            "speed_cond": speed_cond,
                            "direction_cond": direction_cond,
                        }
                    )

        r = torch.stack(epoch_trials, dim=-1).permute(1, 0, 2).contiguous()
        return r, trial_metadata

    @staticmethod
    def fit_coefficients(F, r):
        decoder = torch.linalg.pinv(F @ F.T) @ F
        B = torch.einsum("fn,htn->htf", decoder, r)
        return B

    @staticmethod
    def reduce_coefficients(B, r, n_components=12):
        hidden_size = r.shape[0]
        pca = PCA(n_components=n_components)
        pca.fit(r.permute(2, 1, 0).reshape((-1, hidden_size)).numpy())

        # B contains direction vectors, not activity points, so project through
        # the PCA basis without subtracting the PCA data mean.
        B_hidden = B.reshape((-1, hidden_size)).detach().cpu().numpy()
        B_reduced = B_hidden @ pca.components_.T
        B_reduced = torch.as_tensor(
            B_reduced.reshape((B.shape[0], B.shape[1], n_components)),
            dtype=torch.float32,
        )
        return B_reduced, pca

    @staticmethod
    def max_norm_timepoints(B):
        return torch.linalg.vector_norm(B, dim=-1).argmax(dim=1)

    @classmethod
    def select_max_norm_vectors(cls, B):
        max_timepoints = cls.max_norm_timepoints(B)
        return torch.stack(
            [B[var_idx, time_idx] for var_idx, time_idx in enumerate(max_timepoints)]
        )

    @staticmethod
    def selected_timepoint(details, axes):
        selected_B = details["B_reduced"][list(axes)]
        selected_norms = torch.linalg.vector_norm(selected_B, dim=-1).sum(dim=0)
        return int(selected_norms.argmax().item())

    @staticmethod
    def orthogonalize(B):
        Q, _ = torch.linalg.qr(B.T, mode="reduced")
        orthogonalized = Q.T
        signs = torch.sign(torch.sum(orthogonalized * B, dim=1, keepdim=True))
        signs[signs == 0] = 1
        return orthogonalized * signs

    def compute(self, return_details=False):
        trial_activity = self.gather_activity()
        r, trial_metadata = self.make_r(trial_activity)
        F = self.make_F(trial_metadata)
        B = self.fit_coefficients(F, r)
        B_transposed = B.permute(2, 1, 0).contiguous()
        n_components = min(self.n_components, r.shape[0])
        B_reduced, pca = self.reduce_coefficients(
            B_transposed, r, n_components=n_components
        )
        tdr_timepoints = self.max_norm_timepoints(B_reduced)
        B_max = self.select_max_norm_vectors(B_reduced)
        tdr_axes = self.orthogonalize(B_max)

        if return_details:
            return {
                "tdr_axes": tdr_axes,
                "trial_activity": trial_activity,
                "trial_metadata": trial_metadata,
                "F": F,
                "r": r,
                "B": B,
                "B_transposed": B_transposed,
                "B_reduced": B_reduced,
                "B_max": B_max,
                "tdr_timepoints": tdr_timepoints,
                "pca": pca,
            }
        return tdr_axes

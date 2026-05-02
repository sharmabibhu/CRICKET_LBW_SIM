"""
GUI-compatible inference wrapper for the direct physics-shaped Transformer.
"""

import numpy as np
import torch

from learning.model import PhysicsTrajectoryPredictor
from train_direct_transformer import normalize_observations, resample_sequence


class TrajectoryPredictor_Inference:
    def __init__(self, model_path: str, model_type: str = "rayplane_transformer", device: str = None, input_len: int = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(model_path, map_location=self.device)
        self.input_size = int(checkpoint.get("input_size", 2))
        self.input_len = int(input_len or checkpoint.get("input_len", 50))
        self.output_len = int(checkpoint.get("output_len", 300))
        self.model = PhysicsTrajectoryPredictor(
            input_size=self.input_size,
            input_len=self.input_len,
            output_trajectory_size=self.output_len,
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def predict(self, observed_trajectory: np.ndarray, observed_frames: int = None):
        observed_trajectory = np.asarray(observed_trajectory, dtype=np.float32)
        if observed_trajectory.ndim != 2 or observed_trajectory.shape[1] < 2:
            raise ValueError("Observed trajectory must have shape (N, 2).")

        x = normalize_observations(observed_trajectory)
        if x.shape[1] > self.input_size:
            x = x[:, : self.input_size]
        elif x.shape[1] < self.input_size:
            pad = np.zeros((len(x), self.input_size - x.shape[1]), dtype=np.float32)
            x = np.column_stack([x, pad])
        x = resample_sequence(x, self.input_len)
        tensor = torch.tensor(x, dtype=torch.float32, device=self.device).unsqueeze(0)

        with torch.no_grad():
            xyz_gui = self.model(tensor)[0].cpu().numpy()

        stump_idx = int(np.argmin(np.abs(xyz_gui[:, 1])))
        at_stumps = xyz_gui[stump_idx]
        hit_stumps = abs(at_stumps[0]) <= 0.1143 and 0.0 <= at_stumps[2] <= 0.711
        return xyz_gui.astype(np.float32), "hitting" if hit_stumps else "missing"

    def predict_batch(self, batch_trajectories: np.ndarray, observed_frames: int = None):
        preds = []
        outcomes = []
        for traj in batch_trajectories:
            pred, outcome = self.predict(traj, observed_frames)
            preds.append(pred)
            outcomes.append(outcome)
        return np.asarray(preds), outcomes


class PredictionHelper:
    @staticmethod
    def reconstruct_full_trajectory(observed_trajectory, predicted_trajectory):
        return np.vstack([observed_trajectory, predicted_trajectory])

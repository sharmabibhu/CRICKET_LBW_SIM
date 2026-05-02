"""
Inference-time neural correction for a predicted 3D trajectory.

The direct Transformer remains the learned predictor. This module trains a
small per-delivery neural residual during inference, using the detected 2D
camera track as ground truth and the predicted trajectory as the object to
adjust.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


IMAGE_WIDTH = 1280.0
IMAGE_HEIGHT = 720.0
GUI_RELEASE_Y = 18.0
BALL_RADIUS = 0.036


class OnlineTrajectoryCorrector(nn.Module):
    def __init__(self, max_shift_m=0.12, max_tilt_m=0.04):
        super().__init__()
        self.max_shift_m = float(max_shift_m)
        self.max_tilt_m = float(max_tilt_m)
        self.raw_shift_xz = nn.Parameter(torch.zeros(2))
        self.raw_tilt_xz = nn.Parameter(torch.zeros(2))

    def forward(self, s):
        shift_xz = self.max_shift_m * torch.tanh(self.raw_shift_xz)
        tilt_xz = self.max_tilt_m * torch.tanh(self.raw_tilt_xz)
        centred_s = s - 0.5
        xz = shift_xz.view(1, 2) + centred_s * tilt_xz.view(1, 2)
        zero_y = torch.zeros_like(xz[:, :1])
        return torch.cat([xz[:, :1], zero_y, xz[:, 1:]], dim=1)


def _project_gui_to_uv_torch(traj_gui, calibration):
    device = traj_gui.device
    dtype = traj_gui.dtype
    pos = torch.tensor(calibration.position, dtype=dtype, device=device)
    rot = torch.tensor(calibration.rotation_world_to_camera, dtype=dtype, device=device)

    backend = torch.stack(
        [
            traj_gui[..., 0],
            traj_gui[..., 2],
            calibration.stump_z - traj_gui[..., 1] * (calibration.stump_z / GUI_RELEASE_Y),
        ],
        dim=-1,
    )
    cam = torch.matmul(backend - pos, rot.t())
    z_cam = cam[..., 2].clamp_min(1e-5)
    u = calibration.cx + calibration.focal_length * cam[..., 0] / z_cam
    v = calibration.cy - calibration.focal_length * cam[..., 1] / z_cam
    return torch.stack([u, v], dim=-1)


def _normalize_uv_torch(uv):
    u = (uv[..., 0] - IMAGE_WIDTH * 0.5) / (IMAGE_WIDTH * 0.5)
    v = (uv[..., 1] - IMAGE_HEIGHT * 0.5) / (IMAGE_HEIGHT * 0.5)
    return torch.stack([u, v], dim=-1)


def _observed_span_indices(predicted_3d, observed_3d, observed_count):
    if observed_3d is not None and len(observed_3d) >= 2:
        y_min = float(np.min(observed_3d[:, 1]))
        y_max = float(np.max(observed_3d[:, 1]))
        indices = np.flatnonzero((predicted_3d[:, 1] >= y_min) & (predicted_3d[:, 1] <= y_max))
        if len(indices) >= 2:
            pick = np.linspace(0, len(indices) - 1, observed_count).round().astype(int)
            return indices[pick]

    stop = max(2, min(len(predicted_3d), observed_count))
    return np.linspace(0, stop - 1, observed_count).round().astype(int)


def train_online_trajectory_corrector(
    predicted_3d,
    observed_2d,
    calibration,
    observed_3d=None,
    steps=160,
    learning_rate=0.03,
    max_shift_m=0.12,
    max_tilt_m=0.04,
):
    predicted_3d = np.asarray(predicted_3d, dtype=np.float32)
    observed_2d = np.asarray(observed_2d, dtype=np.float32)
    observed_3d = None if observed_3d is None else np.asarray(observed_3d, dtype=np.float32)

    if predicted_3d.ndim != 2 or predicted_3d.shape[1] != 3:
        return predicted_3d, {"trained": False, "reason": "bad predicted trajectory"}
    if observed_2d.ndim != 2 or observed_2d.shape[1] < 2 or len(observed_2d) < 5:
        return predicted_3d, {"trained": False, "reason": "bad observed 2D trajectory"}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    n = len(predicted_3d)
    fit_idx_np = _observed_span_indices(predicted_3d, observed_3d, len(observed_2d))

    base = torch.tensor(predicted_3d, dtype=torch.float32, device=device)
    observed_uv = torch.tensor(observed_2d[:, :2], dtype=torch.float32, device=device)
    fit_idx = torch.tensor(fit_idx_np, dtype=torch.long, device=device)
    s_all = torch.linspace(0.0, 1.0, n, dtype=torch.float32, device=device).unsqueeze(1)

    corrector = OnlineTrajectoryCorrector(max_shift_m=max_shift_m, max_tilt_m=max_tilt_m).to(device)
    optimizer = torch.optim.AdamW(corrector.parameters(), lr=learning_rate, weight_decay=1e-4)

    with torch.no_grad():
        before_uv = _project_gui_to_uv_torch(base[fit_idx], calibration)
        before_rmse = torch.sqrt(F.mse_loss(before_uv, observed_uv)).item()

    last_loss = None
    for _ in range(int(steps)):
        residual = corrector(s_all)
        corrected = base + residual
        corrected = torch.stack(
            [
                corrected[:, 0],
                corrected[:, 1],
                corrected[:, 2].clamp_min(BALL_RADIUS),
            ],
            dim=-1,
        )
        pred_uv = _project_gui_to_uv_torch(corrected[fit_idx], calibration)
        reproj_loss = F.mse_loss(_normalize_uv_torch(pred_uv), _normalize_uv_torch(observed_uv))
        residual_loss = residual[:, [0, 2]].pow(2).mean()
        tilt_loss = corrector.raw_tilt_xz.pow(2).mean()
        loss = reproj_loss + 0.03 * residual_loss + 0.05 * tilt_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        last_loss = float(loss.detach().cpu())

    with torch.no_grad():
        residual = corrector(s_all)
        corrected = base + residual
        corrected = torch.stack(
            [
                corrected[:, 0],
                corrected[:, 1],
                corrected[:, 2].clamp_min(BALL_RADIUS),
            ],
            dim=-1,
        )
        after_uv = _project_gui_to_uv_torch(corrected[fit_idx], calibration)
        after_rmse = torch.sqrt(F.mse_loss(after_uv, observed_uv)).item()
        max_residual_m = float(residual.norm(dim=1).max().detach().cpu())

    if after_rmse >= before_rmse:
        return predicted_3d, {
            "trained": True,
            "accepted": False,
            "reason": "correction did not improve observed 2D error",
            "steps": int(steps),
            "loss": last_loss,
            "before_rmse_px": before_rmse,
            "after_rmse_px": after_rmse,
            "max_residual_m": max_residual_m,
            "fit_points": int(len(fit_idx_np)),
        }

    return corrected.detach().cpu().numpy().astype(np.float32), {
        "trained": True,
        "accepted": True,
        "steps": int(steps),
        "loss": last_loss,
        "before_rmse_px": before_rmse,
        "after_rmse_px": after_rmse,
        "max_residual_m": max_residual_m,
        "fit_points": int(len(fit_idx_np)),
    }

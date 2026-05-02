"""
Train the direct physics-shaped Transformer trajectory predictor.

This is the pre-ray-plane style backend: it learns from monocular 2D ball
centre coordinates and decodes a smooth full 3D trajectory with cricket-shaped
constraints. It keeps the current synthetic cricket CSV format and converts
backend world coordinates into the GUI/MuJoCo convention:
    x = lateral, y = distance to stumps, z = height
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from learning.model import PhysicsTrajectoryPredictor
from sim.camera_geometry import default_umpire_calibration


PITCH_LENGTH = 20.12
GUI_RELEASE_Y = 18.0
IMAGE_WIDTH = 1280.0
IMAGE_HEIGHT = 720.0
RADIUS_SCALE_PX = 10.0
TIME_SCALE_S = 1.0


def resolve_dataset_root(dataset_dir):
    root = Path(dataset_dir)
    if (root / "train").exists():
        return root
    children = [p for p in root.iterdir() if p.is_dir() and (p / "train").exists()]
    if not children:
        raise RuntimeError(f"No train/val/test dataset found under {root}")
    latest = max(children, key=lambda p: p.stat().st_mtime)
    print(f"Using latest dataset directory: {latest}")
    return latest


def normalize_observations(observations):
    observations = np.asarray(observations, dtype=np.float32)
    if observations.ndim != 2 or observations.shape[1] < 2:
        raise ValueError("Observations must have at least u,v columns.")

    u = (observations[:, 0] - IMAGE_WIDTH * 0.5) / (IMAGE_WIDTH * 0.5)
    v = (observations[:, 1] - IMAGE_HEIGHT * 0.5) / (IMAGE_HEIGHT * 0.5)

    if observations.shape[1] >= 3:
        r = observations[:, 2] / RADIUS_SCALE_PX
    else:
        r = np.full(len(observations), 0.3, dtype=np.float32)

    if observations.shape[1] >= 4:
        t = observations[:, 3] / TIME_SCALE_S
    else:
        t = np.linspace(0.0, 1.0, len(observations), dtype=np.float32)

    return np.column_stack([u, v, r, t]).astype(np.float32)


def normalize_uv(uv):
    return normalize_observations(uv)


def resample_sequence(values, length):
    values = np.asarray(values, dtype=np.float32)
    if len(values) == length:
        return values
    old_t = np.linspace(0.0, 1.0, len(values), dtype=np.float32)
    new_t = np.linspace(0.0, 1.0, length, dtype=np.float32)
    out = [np.interp(new_t, old_t, values[:, i]) for i in range(values.shape[1])]
    return np.stack(out, axis=1).astype(np.float32)


def backend_xyz_to_gui(rows):
    backend = np.asarray([[float(r["x"]), float(r["y"]), float(r["z"])] for r in rows], dtype=np.float32)
    distance_to_stumps = GUI_RELEASE_Y * (PITCH_LENGTH - backend[:, 2]) / PITCH_LENGTH
    return np.column_stack([backend[:, 0], distance_to_stumps, backend[:, 1]]).astype(np.float32)


class DirectTrajectoryDataset(Dataset):
    def __init__(self, root_dir, split="train", input_len=50, output_len=300, observed_fraction=0.55):
        root = Path(root_dir)
        split_dir = root / split
        self.base_dir = split_dir if split_dir.exists() else root
        self.files = sorted(self.base_dir.glob("*.csv"))
        if not self.files:
            raise RuntimeError(f"No CSV files found in {self.base_dir}")
        self.input_len = input_len
        self.output_len = output_len
        self.observed_fraction = observed_fraction
        self.randomize_observed_fraction = split == "train"

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        rows = []
        with open(self.files[idx], "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if int(float(row.get("valid", 1))) == 0:
                    continue
                if "u" in row and "v" in row and "x" in row and "y" in row and "z" in row:
                    rows.append(row)

        if len(rows) < 8:
            raise RuntimeError(f"Too few valid rows in {self.files[idx]}")

        observations = np.asarray(
            [[float(r["u"]), float(r["v"]), float(r.get("r_px", 3.0)), float(r.get("t", i / 120.0))] for i, r in enumerate(rows)],
            dtype=np.float32,
        )
        xyz_gui = backend_xyz_to_gui(rows)

        observed_fraction = (
            float(np.random.uniform(0.35, 0.92))
            if self.randomize_observed_fraction
            else self.observed_fraction
        )
        observed_fraction = float(np.clip(observed_fraction, 0.2, 1.0))
        observed_count = max(6, min(len(rows), int(round(len(rows) * observed_fraction))))
        x_in = resample_sequence(normalize_observations(observations[:observed_count]), self.input_len)
        y_out = resample_sequence(xyz_gui, self.output_len)
        uv_out = resample_sequence(observations[:, :2], self.output_len)
        observed_target_len = max(2, int(round(self.output_len * observed_count / len(rows))))

        bounce_idx = next(
            (i for i, row in enumerate(rows) if int(float(row.get("bounce", 0))) == 1),
            int(np.argmin(xyz_gui[:, 2])),
        )
        release = xyz_gui[0]
        bounce = xyz_gui[bounce_idx]
        end = xyz_gui[-1]
        state_target = np.array(
            [
                release[0],
                release[2],
                bounce[0],
                bounce[1],
                end[0],
                end[2],
            ],
            dtype=np.float32,
        )

        return {
            "input": torch.tensor(x_in, dtype=torch.float32),
            "target": torch.tensor(y_out, dtype=torch.float32),
            "target_uv": torch.tensor(uv_out, dtype=torch.float32),
            "observed_target_len": torch.tensor(observed_target_len, dtype=torch.long),
            "state_target": torch.tensor(state_target, dtype=torch.float32),
        }


def project_gui_trajectory_torch(pred_gui, calibration):
    """Project GUI/MuJoCo coordinates [x, distance-to-stumps, height] to image uv."""
    device = pred_gui.device
    dtype = pred_gui.dtype
    pos = torch.tensor(calibration.position, dtype=dtype, device=device)
    rot = torch.tensor(calibration.rotation_world_to_camera, dtype=dtype, device=device)

    backend = torch.stack(
        [
            pred_gui[..., 0],
            pred_gui[..., 2],
            calibration.stump_z - pred_gui[..., 1] * (calibration.stump_z / GUI_RELEASE_Y),
        ],
        dim=-1,
    )
    cam = torch.matmul(backend - pos, rot.t())
    z_cam = cam[..., 2].clamp_min(1e-5)
    u = calibration.cx + calibration.focal_length * cam[..., 0] / z_cam
    v = calibration.cy - calibration.focal_length * cam[..., 1] / z_cam
    return torch.stack([u, v], dim=-1)


def normalize_uv_torch(uv):
    u = (uv[..., 0] - IMAGE_WIDTH * 0.5) / (IMAGE_WIDTH * 0.5)
    v = (uv[..., 1] - IMAGE_HEIGHT * 0.5) / (IMAGE_HEIGHT * 0.5)
    return torch.stack([u, v], dim=-1)


def trajectory_losses(
    pred,
    target,
    target_uv,
    observed_target_len,
    calibration,
    state_pred=None,
    state_target=None,
):
    l_3d = F.mse_loss(pred, target)
    velocity_pred = pred[:, 1:] - pred[:, :-1]
    velocity_target = target[:, 1:] - target[:, :-1]
    l_velocity = F.mse_loss(velocity_pred, velocity_target)
    accel_pred = velocity_pred[:, 1:] - velocity_pred[:, :-1]
    accel_target = velocity_target[:, 1:] - velocity_target[:, :-1]
    l_smooth = F.mse_loss(accel_pred, accel_target)
    l_ground = F.relu(0.036 - pred[..., 2]).pow(2).mean()
    l_start = F.mse_loss(pred[:, :20], target[:, :20])

    # Prioritize the last quarter, where LBW/stump crossing matters most.
    n = pred.shape[1]
    l_stump = F.mse_loss(pred[:, int(n * 0.75) :], target[:, int(n * 0.75) :])
    uv_pred = project_gui_trajectory_torch(pred, calibration)
    l_reproj = F.mse_loss(normalize_uv_torch(uv_pred), normalize_uv_torch(target_uv))

    prefix_losses = []
    for i, prefix_len in enumerate(observed_target_len.detach().cpu().tolist()):
        prefix_len = max(2, min(int(prefix_len), pred.shape[1]))
        prefix_losses.append(
            F.mse_loss(
                normalize_uv_torch(uv_pred[i : i + 1, :prefix_len]),
                normalize_uv_torch(target_uv[i : i + 1, :prefix_len]),
            )
        )
    l_reproj_observed = torch.stack(prefix_losses).mean() if prefix_losses else l_reproj
    if state_pred is not None and state_target is not None:
        scale = torch.tensor([0.8, 3.0, 0.8, GUI_RELEASE_Y, 0.8, 3.0], dtype=pred.dtype, device=pred.device)
        l_state = ((state_pred[:, :6] - state_target) / scale).pow(2).mean()
    else:
        l_state = torch.zeros((), dtype=pred.dtype, device=pred.device)

    return (
        l_3d
        + 0.3 * l_velocity
        + 0.15 * l_smooth
        + 0.5 * l_ground
        + 1.0 * l_start
        + 1.5 * l_stump
        + 4.0 * l_reproj
        + 12.0 * l_reproj_observed
        + 2.0 * l_state
    )


def run_epoch(model, loader, optimizer, device, calibration, train=True):
    model.train(train)
    total = 0.0
    for batch in loader:
        x = batch["input"].to(device)
        target = batch["target"].to(device)
        target_uv = batch["target_uv"].to(device)
        observed_target_len = batch["observed_target_len"].to(device)
        state_target = batch["state_target"].to(device)
        with torch.set_grad_enabled(train):
            outputs = model.forward_with_state(x)
            pred = outputs["trajectory"]
            loss = trajectory_losses(
                pred,
                target,
                target_uv,
                observed_target_len,
                calibration,
                state_pred=outputs["state"],
                state_target=state_target,
            )
            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        total += float(loss.detach().cpu())
    return total / max(1, len(loader))


def train_direct_transformer(
    dataset_dir="outputs/datasets",
    checkpoint_path="checkpoints/direct_transformer.pt",
    epochs=20,
    batch_size=32,
    learning_rate=1e-3,
    input_len=50,
    output_len=300,
):
    dataset_root = resolve_dataset_root(dataset_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    calibration = default_umpire_calibration()

    train_ds = DirectTrajectoryDataset(dataset_root, "train", input_len=input_len, output_len=output_len)
    val_dir = Path(dataset_root) / "val"
    val_ds = DirectTrajectoryDataset(dataset_root, "val", input_len=input_len, output_len=output_len) if list(val_dir.glob("*.csv")) else train_ds
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = PhysicsTrajectoryPredictor(input_size=4, input_len=input_len, output_trajectory_size=output_len).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")

    print(f"Training direct Transformer dataset: {dataset_root}")
    print(f"Device: {device}")
    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(model, train_loader, optimizer, device, calibration, train=True)
        val_loss = run_epoch(model, val_loader, optimizer, device, calibration, train=False)
        print(f"Epoch {epoch}/{epochs} | train {train_loss:.6f} | val {val_loss:.6f}")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_type": "physical_state_transformer",
                    "input_size": 4,
                    "input_len": input_len,
                    "output_len": output_len,
                    "dataset_dir": str(dataset_root),
                },
                checkpoint_path,
            )
            print(f"  saved {checkpoint_path}")

    return checkpoint_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="outputs/datasets")
    parser.add_argument("--checkpoint", default="checkpoints/direct_transformer.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    train_direct_transformer(args.dataset, args.checkpoint, args.epochs, args.batch_size, args.lr)


if __name__ == "__main__":
    main()

"""
Train the ray-plane Transformer backend for monocular cricket ball 3D reconstruction.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from models.rayplane_transformer_model import RayPlaneTransformerModel
from sim.camera_geometry import default_umpire_calibration, image_to_world_ray


class CricketSequenceDataset(Dataset):
    def __init__(self, root_dir, split="train"):
        root = Path(root_dir)
        split_dir = root / split
        self.base_dir = split_dir if split_dir.exists() else root
        self.files = sorted(self.base_dir.glob("*.csv"))
        if not self.files:
            raise RuntimeError(f"No CSV files found in {self.base_dir}")
        self.calibration = default_umpire_calibration()

    def __len__(self):
        return len(self.files)

    def _ray_arrays(self, uv):
        origins = []
        dirs = []
        for point in uv:
            origin, direction = image_to_world_ray(point, self.calibration)
            origins.append(origin)
            dirs.append(direction)
        return np.asarray(origins, dtype=np.float32), np.asarray(dirs, dtype=np.float32)

    def __getitem__(self, idx):
        rows = []
        with open(self.files[idx], "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if int(float(row.get("valid", 1))) == 0:
                    continue
                rows.append(row)

        uv = np.asarray([[float(r["u"]), float(r["v"])] for r in rows], dtype=np.float32)
        xyz = np.asarray([[float(r["x"]), float(r["y"]), float(r["z"])] for r in rows], dtype=np.float32)
        p_repr = np.asarray(
            [
                [
                    float(r["p_ground_x"]),
                    float(r["p_ground_z"]),
                    float(r["p_vertical_x"]),
                    float(r["p_vertical_y"]),
                ]
                for r in rows
            ],
            dtype=np.float32,
        ) / 20.0
        radius_px = np.asarray([[float(r.get("r_px", 2.0)) / 20.0] for r in rows], dtype=np.float32)
        bounce = np.asarray([float(r.get("bounce", 0.0)) for r in rows], dtype=np.float32)
        origins, dirs = self._ray_arrays(uv)

        return {
            "p_repr": torch.tensor(p_repr),
            "ray_origin": torch.tensor(origins),
            "ray_dir": torch.tensor(dirs),
            "uv": torch.tensor(uv),
            "radius_px": torch.tensor(radius_px),
            "xyz": torch.tensor(xyz),
            "bounce": torch.tensor(bounce),
            "length": len(rows),
        }


def collate_sequences(batch):
    max_len = max(item["length"] for item in batch)
    out = {}
    for key in ("p_repr", "ray_origin", "ray_dir", "uv", "radius_px", "xyz"):
        dim = batch[0][key].shape[-1]
        tensor = torch.zeros(len(batch), max_len, dim, dtype=torch.float32)
        for i, item in enumerate(batch):
            tensor[i, : item["length"]] = item[key]
        out[key] = tensor

    bounce = torch.zeros(len(batch), max_len, dtype=torch.float32)
    mask = torch.zeros(len(batch), max_len, dtype=torch.bool)
    for i, item in enumerate(batch):
        bounce[i, : item["length"]] = item["bounce"]
        mask[i, : item["length"]] = True
    out["bounce"] = bounce
    out["mask"] = mask
    return out


def masked_mean(value, mask):
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(-1)
    return (value * mask).sum() / mask.sum().clamp_min(1)


def project_torch(xyz, calibration):
    device = xyz.device
    pos = torch.tensor(calibration.position, dtype=torch.float32, device=device)
    rot = torch.tensor(calibration.rotation_world_to_camera, dtype=torch.float32, device=device)
    rel = xyz - pos
    cam = torch.matmul(rel, rot.t())
    z = cam[..., 2].clamp_min(1e-5)
    u = calibration.cx + calibration.focal_length * cam[..., 0] / z
    v = calibration.cy - calibration.focal_length * cam[..., 1] / z
    return torch.stack([u, v], dim=-1)


def trajectory_loss(outputs, batch, lambdas, calibration):
    pred = outputs["xyz"]
    target = batch["xyz"]
    mask = batch["mask"]

    l_3d = masked_mean((pred - target).pow(2), mask)
    uv_pred = project_torch(pred, calibration)
    l_reproj = masked_mean((uv_pred - batch["uv"]).pow(2), mask) / 1000.0
    l_ground = masked_mean(F.relu(-pred[..., 1]).pow(2), mask)

    bounce_mask = (batch["bounce"] > 0.5) & mask
    if bounce_mask.any():
        l_bounce = (pred[..., 1][bounce_mask] - 0.036).pow(2).mean()
    else:
        min_y = pred[..., 1].masked_fill(~mask, 1e6).min(dim=1).values
        l_bounce = (min_y - 0.036).pow(2).mean()

    stump_z = calibration.stump_z
    stump_weight = torch.exp(-((target[..., 2] - stump_z) / 1.0).pow(2))
    l_stump = ((pred - target).pow(2) * stump_weight.unsqueeze(-1)).sum() / stump_weight.sum().clamp_min(1)

    total = (
        lambdas["3d"] * l_3d
        + lambdas["reproj"] * l_reproj
        + lambdas["ground"] * l_ground
        + lambdas["bounce"] * l_bounce
        + lambdas["stump"] * l_stump
    )
    return total


def run_epoch(model, loader, optimizer, device, lambdas, calibration, train=True):
    model.train(train)
    total = 0.0
    for batch in loader:
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        with torch.set_grad_enabled(train):
            outputs = model(
                batch["p_repr"],
                batch["ray_origin"],
                batch["ray_dir"],
                batch["uv"],
                batch["mask"],
                batch["radius_px"],
            )
            loss = trajectory_loss(outputs, batch, lambdas, calibration)
            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        total += float(loss.detach().cpu())
    return total / max(1, len(loader))


def train_rayplane_transformer(
    dataset_dir="outputs/datasets",
    checkpoint_path="checkpoints/rayplane_transformer.pt",
    epochs=20,
    batch_size=32,
    learning_rate=1e-3,
    lambdas=None,
):
    dataset_root = resolve_dataset_root(dataset_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    calibration = default_umpire_calibration()
    lambdas = lambdas or {"3d": 1.0, "reproj": 0.1, "ground": 0.5, "bounce": 0.5, "stump": 2.0}

    train_ds = CricketSequenceDataset(dataset_root, "train")
    val_dir = Path(dataset_root) / "val"
    val_ds = CricketSequenceDataset(dataset_root, "val") if list(val_dir.glob("*.csv")) else train_ds
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_sequences)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_sequences)

    model = RayPlaneTransformerModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")

    print(f"Training dataset: {dataset_root}")
    print(f"Device: {device}")
    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(model, train_loader, optimizer, device, lambdas, calibration, train=True)
        val_loss = run_epoch(model, val_loader, optimizer, device, lambdas, calibration, train=False)
        print(f"Epoch {epoch}/{epochs} | train {train_loss:.6f} | val {val_loss:.6f}")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_type": "rayplane_transformer_trajectory",
                    "dataset_dir": str(dataset_root),
                    "lambdas": lambdas,
                },
                checkpoint_path,
            )
            print(f"  saved {checkpoint_path}")
    return checkpoint_path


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="outputs/datasets")
    parser.add_argument("--checkpoint", default="checkpoints/rayplane_transformer.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    train_rayplane_transformer(args.dataset, args.checkpoint, args.epochs, args.batch_size, args.lr)


if __name__ == "__main__":
    main()

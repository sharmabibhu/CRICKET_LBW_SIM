"""
Inference for the ray-plane Transformer model from 2D cricket ball tracks.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from models.rayplane_transformer_model import RayPlaneTransformerModel
from sim.camera_geometry import (
    default_umpire_calibration,
    image_to_world_ray,
    project_world_to_image,
    uv_to_ray_plane_representation,
)


def load_track_csv(csv_path):
    rows = []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                u = float(row["u"])
                v = float(row["v"])
            except (KeyError, ValueError):
                continue
            row["u"] = u
            row["v"] = v
            rows.append(row)
    if not rows:
        raise RuntimeError(f"No 2D points found in {csv_path}")
    return rows


def prepare_tensors(rows, calibration, device):
    uv = np.asarray([[float(r["u"]), float(r["v"])] for r in rows], dtype=np.float32)
    if all("p_ground_x" in r for r in rows):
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
        )
    else:
        p_repr = uv_to_ray_plane_representation(uv, calibration)
    p_repr = p_repr / 20.0
    radius_px = np.asarray([[float(r.get("r_px", 2.0)) / 20.0] for r in rows], dtype=np.float32)

    origins = []
    dirs = []
    for point in uv:
        origin, direction = image_to_world_ray(point, calibration)
        origins.append(origin)
        dirs.append(direction)

    return {
        "uv": torch.tensor(uv, dtype=torch.float32, device=device).unsqueeze(0),
        "p_repr": torch.tensor(p_repr, dtype=torch.float32, device=device).unsqueeze(0),
        "ray_origin": torch.tensor(np.asarray(origins), dtype=torch.float32, device=device).unsqueeze(0),
        "ray_dir": torch.tensor(np.asarray(dirs), dtype=torch.float32, device=device).unsqueeze(0),
        "radius_px": torch.tensor(radius_px, dtype=torch.float32, device=device).unsqueeze(0),
        "mask": torch.ones(1, len(rows), dtype=torch.bool, device=device),
    }


def analyze_prediction(xyz, calibration):
    z = xyz[:, 2]
    y = xyz[:, 1]
    bounce_idx = int(np.argmin(y))
    crossing_idx = int(np.argmin(np.abs(z - calibration.stump_z)))
    crossing = xyz[crossing_idx]
    hit_stumps = abs(crossing[0]) <= 0.1143 and 0.0 <= crossing[1] <= 0.711
    return bounce_idx, crossing_idx, bool(hit_stumps)


def predict_csv(input_csv, checkpoint_path="checkpoints/rayplane_transformer.pt", output_csv=None):
    calibration = default_umpire_calibration()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = load_track_csv(input_csv)
    tensors = prepare_tensors(rows, calibration, device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = RayPlaneTransformerModel().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        outputs = model(
            tensors["p_repr"],
            tensors["ray_origin"],
            tensors["ray_dir"],
            tensors["uv"],
            tensors["mask"],
            tensors["radius_px"],
        )
    xyz = outputs["xyz"][0].cpu().numpy()
    event_prob = outputs["event_prob"][0].cpu().numpy()
    uv = tensors["uv"][0].cpu().numpy()
    uv_proj = project_world_to_image(xyz, calibration)
    bounce_idx, crossing_idx, hit_stumps = analyze_prediction(xyz, calibration)

    output_csv = Path(output_csv) if output_csv else Path("outputs/predictions") / (Path(input_csv).stem + "_predicted.csv")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "t", "u", "v", "r_px", "x_pred", "y_pred", "z_pred", "event_pred", "event_prob", "u_reproj", "v_reproj"])
        for i, point in enumerate(xyz):
            event = ""
            if i == bounce_idx:
                event = "bounce"
            if i == crossing_idx:
                event = "stump_crossing" if not event else event + "|stump_crossing"
            t = float(rows[i].get("t", i / 120.0)) if i < len(rows) else i / 120.0
            r_px = float(rows[i].get("r_px", 2.0)) if i < len(rows) else 2.0
            writer.writerow([i, t, uv[i, 0], uv[i, 1], r_px, point[0], point[1], point[2], event, event_prob[i], uv_proj[i, 0], uv_proj[i, 1]])

    return {
        "xyz": xyz,
        "bounce_index": bounce_idx,
        "stump_crossing_index": crossing_idx,
        "hit_stumps": hit_stumps,
        "output_csv": str(output_csv),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv")
    parser.add_argument("--checkpoint", default="checkpoints/rayplane_transformer.pt")
    parser.add_argument("--output")
    args = parser.parse_args()
    result = predict_csv(args.input_csv, args.checkpoint, args.output)
    print(f"Saved prediction: {result['output_csv']}")
    print(f"Bounce index: {result['bounce_index']}")
    print(f"Stump crossing index: {result['stump_crossing_index']}")
    print(f"Hit stumps: {result['hit_stumps']}")


if __name__ == "__main__":
    main()

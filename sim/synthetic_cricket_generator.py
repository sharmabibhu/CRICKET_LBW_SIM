"""
Synthetic cricket trajectory generator for monocular 2D-to-3D learning.

CSV schema:
    frame,t,u,v,u_noisy,v_noisy,x,y,z,event,bounce,valid,
    r_px,p_ground_x,p_ground_z,p_vertical_x,p_vertical_y
"""

import csv
import os
from datetime import datetime
from pathlib import Path

import numpy as np

from sim.camera_geometry import (
    apparent_ball_radius_px,
    default_umpire_calibration,
    project_world_to_image,
    uv_to_ray_plane_representation,
)


BALL_RADIUS = 0.036
PITCH_LENGTH = 20.12
GRAVITY = 9.81
WIDE_HALF_WIDTH = 0.45


class SyntheticCricketTrajectoryGenerator:
    def __init__(self, output_dir="outputs/datasets", seed=None, fps=120):
        self.output_dir = Path(output_dir)
        self.rng = np.random.default_rng(seed)
        self.fps = fps
        self.dt = 1.0 / fps
        self.calibration = default_umpire_calibration()

    def _sample_delivery(self):
        speed = self.rng.uniform(80.0, 145.0) / 3.6
        release_x = self.rng.uniform(-0.35, 0.35)
        release_y = self.rng.uniform(0.5, 3.0)
        release_z = 0.0

        category = self.rng.choice(
            ["yorker", "full", "good_length", "short", "full_toss"],
            p=[0.12, 0.25, 0.35, 0.18, 0.10],
        )
        if category == "yorker":
            bounce_z = self.rng.uniform(17.0, 19.7)
        elif category == "full":
            bounce_z = self.rng.uniform(14.0, 17.0)
        elif category == "good_length":
            bounce_z = self.rng.uniform(10.5, 14.0)
        elif category == "short":
            bounce_z = self.rng.uniform(6.0, 10.5)
        else:
            bounce_z = None

        target_x = self.rng.uniform(-0.28, 0.28)
        lateral_acc = self.rng.normal(0.0, 0.045)
        restitution = self.rng.uniform(0.45, 0.72)
        friction = self.rng.uniform(0.92, 0.985)

        return {
            "speed": speed,
            "release": np.array([release_x, release_y, release_z], dtype=np.float32),
            "target_x": target_x,
            "bounce_z": bounce_z,
            "category": category,
            "lateral_acc": lateral_acc,
            "restitution": restitution,
            "friction": friction,
        }

    def _sample_segment(self, p0, p1, duration, lateral_acc, start_frame, event="", bounce_frame=None):
        rows = []
        duration = max(float(duration), self.dt)
        num_steps = max(2, int(np.ceil(duration / self.dt)) + 1)

        x0, y0, z0 = p0
        x1, y1, z1 = p1
        vz = (z1 - z0) / duration
        vx = (x1 - x0 - 0.5 * lateral_acc * duration**2) / duration
        vy = (y1 - y0 + 0.5 * GRAVITY * duration**2) / duration

        for local_i in range(num_steps):
            tau = min(local_i * self.dt, duration)
            frame = start_frame + local_i
            x = x0 + vx * tau + 0.5 * lateral_acc * tau**2
            y = y0 + vy * tau - 0.5 * GRAVITY * tau**2
            z = z0 + vz * tau
            y = max(y, BALL_RADIUS)

            row_event = event if local_i == 0 else ""
            is_bounce = bounce_frame is not None and frame == bounce_frame
            if is_bounce:
                row_event = "bounce"

            rows.append(
                {
                    "frame": frame,
                    "t": frame * self.dt,
                    "x": float(x),
                    "y": float(y),
                    "z": float(z),
                    "event": row_event,
                    "bounce": 1 if is_bounce else 0,
                    "valid": 1,
                }
            )

        return rows

    def simulate_delivery(self):
        params = self._sample_delivery()
        release = params["release"]
        speed = params["speed"]
        lateral_acc = params["lateral_acc"]

        if params["bounce_z"] is None:
            end_x = params["target_x"]
            end_y = self.rng.uniform(0.25, 1.6)
            end = np.array([end_x, end_y, PITCH_LENGTH], dtype=np.float32)
            duration = PITCH_LENGTH / max(speed * self.rng.uniform(0.82, 0.95), 1e-3)
            rows = self._sample_segment(release, end, duration, lateral_acc, 0, event="release")
        else:
            bounce_x = self.rng.uniform(-0.25, 0.25)
            bounce = np.array([bounce_x, BALL_RADIUS, params["bounce_z"]], dtype=np.float32)
            pre_duration = params["bounce_z"] / max(speed * self.rng.uniform(0.82, 0.94), 1e-3)

            post_z = PITCH_LENGTH - params["bounce_z"]
            post_speed_z = speed * params["friction"] * self.rng.uniform(0.72, 0.86)
            post_duration = post_z / max(post_speed_z, 1e-3)
            end_y = self.rng.uniform(0.15, 1.35)
            end = np.array([params["target_x"], end_y, PITCH_LENGTH], dtype=np.float32)

            pre_rows = self._sample_segment(release, bounce, pre_duration, lateral_acc, 0, event="release")
            bounce_frame = pre_rows[-1]["frame"]
            pre_rows[-1]["event"] = "bounce"
            pre_rows[-1]["bounce"] = 1

            post_rows = self._sample_segment(
                bounce,
                end,
                post_duration,
                lateral_acc * 0.55,
                bounce_frame,
            )
            rows = pre_rows + post_rows[1:]

        rows[-1]["event"] = "stump_crossing"

        # Re-index cleanly after stitching.
        for i, row in enumerate(rows):
            row["frame"] = i
            row["t"] = i * self.dt

        if not self._is_plausible(rows):
            return self.simulate_delivery()

        points = np.array([[r["x"], r["y"], r["z"]] for r in rows], dtype=np.float32)
        uv_clean = project_world_to_image(points, self.calibration)
        r_px = apparent_ball_radius_px(points, self.calibration, BALL_RADIUS)

        # Keep u/v clean for this simulator stage. Also save a separate noisy
        # track so detector-noise experiments can be enabled later without
        # making the default 2D viewer/training path look jittery.
        noise = np.zeros_like(uv_clean, dtype=np.float32)
        state = np.zeros(2, dtype=np.float32)
        for i in range(len(uv_clean)):
            state = 0.85 * state + self.rng.normal(0.0, 0.25, size=2).astype(np.float32)
            noise[i] = state
        uv_noisy = uv_clean + noise
        uv = uv_clean
        p_repr = uv_to_ray_plane_representation(uv, self.calibration)

        for i, row in enumerate(rows):
            row["u"] = float(uv[i, 0])
            row["v"] = float(uv[i, 1])
            row["u_noisy"] = float(uv_noisy[i, 0])
            row["v_noisy"] = float(uv_noisy[i, 1])
            row["r_px"] = float(r_px[i])
            row["p_ground_x"] = float(p_repr[i, 0])
            row["p_ground_z"] = float(p_repr[i, 1])
            row["p_vertical_x"] = float(p_repr[i, 2])
            row["p_vertical_y"] = float(p_repr[i, 3])

        return rows

    def _is_plausible(self, rows):
        if len(rows) < 18:
            return False
        points = np.array([[r["x"], r["y"], r["z"]] for r in rows], dtype=np.float32)
        if np.any(np.diff(points[:, 2]) < -1e-4):
            return False
        if np.max(np.abs(points[:, 0])) > 0.75:
            return False
        if np.min(points[:, 1]) < BALL_RADIUS - 1e-4:
            return False
        if points[-1, 2] < PITCH_LENGTH - 0.05:
            return False
        return True

    def save_sample(self, rows, path):
        fieldnames = [
            "frame",
            "t",
            "u",
            "v",
            "u_noisy",
            "v_noisy",
            "x",
            "y",
            "z",
            "event",
            "bounce",
            "valid",
            "r_px",
            "p_ground_x",
            "p_ground_z",
            "p_vertical_x",
            "p_vertical_y",
        ]
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    def generate_dataset(self, num_samples=1000, dataset_name=None, splits=(0.8, 0.1, 0.1)):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dataset_name = dataset_name or f"rayplane_cricket_{timestamp}"
        dataset_dir = self.output_dir / dataset_name

        split_names = ["train", "val", "test"]
        for split in split_names:
            (dataset_dir / split).mkdir(parents=True, exist_ok=True)

        counts = np.floor(np.array(splits) * num_samples).astype(int)
        counts[-1] = num_samples - int(counts[:-1].sum())

        sample_idx = 0
        for split_name, count in zip(split_names, counts):
            for local_idx in range(int(count)):
                rows = self.simulate_delivery()
                path = dataset_dir / split_name / f"sample_{local_idx:06d}.csv"
                self.save_sample(rows, path)
                sample_idx += 1
                if sample_idx % 50 == 0 or sample_idx == num_samples:
                    print(f"Generated {sample_idx}/{num_samples}")

        print(f"Dataset saved to: {dataset_dir}")
        return dataset_dir


def generate_cricket_dataset(output_dir="outputs/datasets", num_samples=1000, seed=None):
    generator = SyntheticCricketTrajectoryGenerator(output_dir=output_dir, seed=seed)
    return generator.generate_dataset(num_samples=num_samples)


if __name__ == "__main__":
    generate_cricket_dataset(num_samples=int(os.environ.get("NUM_SAMPLES", "1000")))

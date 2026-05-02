"""
Camera calibration and ray-plane utilities for monocular cricket tracking.

World coordinates follow the backend convention:
    x = lateral direction across the pitch
    y = vertical height above ground
    z = pitch length direction from bowler to batter
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class CameraCalibration:
    image_width: int = 1280
    image_height: int = 720
    focal_length: float = 1750.0
    cx: float = 640.0
    cy: float = 410.0
    position: np.ndarray = None
    rotation_world_to_camera: np.ndarray = None
    stump_z: float = 20.12

    def __post_init__(self):
        if self.position is None:
            # Synthetic bowler-end umpire camera. The batting stumps are at
            # z=20.12 and release is near z=0, so this sits just behind the
            # bowler's-end umpire position rather than behind the batter.
            self.position = np.array([0.20, 1.60, -4.0], dtype=np.float32)

        if self.rotation_world_to_camera is None:
            # Look at the batting-stump corridor from the bowler's end.
            target = np.array([0.0, 0.75, self.stump_z], dtype=np.float32)
            self.rotation_world_to_camera = look_at_rotation(self.position, target)


def look_at_rotation(camera_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return a world-to-camera rotation with camera +Z looking at target."""
    forward = target - camera_pos
    forward = forward / np.linalg.norm(forward)
    up_world = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(up_world, forward)
    right = right / np.linalg.norm(right)
    up = np.cross(forward, right)
    return np.stack([right, up, forward], axis=0).astype(np.float32)


def default_umpire_calibration() -> CameraCalibration:
    return CameraCalibration()


def project_world_to_image(points_xyz: np.ndarray, calibration: CameraCalibration) -> np.ndarray:
    points = np.asarray(points_xyz, dtype=np.float32)
    rel = points - calibration.position[None, :]
    cam = rel @ calibration.rotation_world_to_camera.T
    z_cam = np.maximum(cam[:, 2], 1e-6)
    u = calibration.cx + calibration.focal_length * cam[:, 0] / z_cam
    v = calibration.cy - calibration.focal_length * cam[:, 1] / z_cam
    return np.column_stack([u, v]).astype(np.float32)


def apparent_ball_radius_px(points_xyz: np.ndarray, calibration: CameraCalibration, ball_radius: float = 0.036) -> np.ndarray:
    points = np.asarray(points_xyz, dtype=np.float32)
    rel = points - calibration.position[None, :]
    cam = rel @ calibration.rotation_world_to_camera.T
    z_cam = np.maximum(cam[:, 2], 1e-6)
    return (calibration.focal_length * ball_radius / z_cam).astype(np.float32)


def image_to_world_ray(uv: np.ndarray, calibration: CameraCalibration):
    u, v = float(uv[0]), float(uv[1])
    direction_camera = np.array(
        [
            (u - calibration.cx) / calibration.focal_length,
            -(v - calibration.cy) / calibration.focal_length,
            1.0,
        ],
        dtype=np.float32,
    )
    direction_camera /= np.linalg.norm(direction_camera)
    direction_world = calibration.rotation_world_to_camera.T @ direction_camera
    direction_world /= np.linalg.norm(direction_world)
    return calibration.position.astype(np.float32), direction_world.astype(np.float32)


def intersect_ray_with_y(origin, direction, y_value: float):
    denom = direction[1]
    if abs(float(denom)) < 1e-6:
        return np.array([np.nan, np.nan, np.nan], dtype=np.float32)
    t = (y_value - origin[1]) / denom
    return (origin + t * direction).astype(np.float32)


def intersect_ray_with_z(origin, direction, z_value: float):
    denom = direction[2]
    if abs(float(denom)) < 1e-6:
        return np.array([np.nan, np.nan, np.nan], dtype=np.float32)
    t = (z_value - origin[2]) / denom
    return (origin + t * direction).astype(np.float32)


def uv_to_ray_plane_representation(
    uv_sequence: np.ndarray,
    calibration: CameraCalibration,
    vertical_plane_z: float = None,
) -> np.ndarray:
    """
    Convert image points to P_t = [p_ground_x, p_ground_z, p_vertical_x, p_vertical_y].
    """
    vertical_plane_z = calibration.stump_z if vertical_plane_z is None else vertical_plane_z
    reps = []
    for uv in np.asarray(uv_sequence, dtype=np.float32):
        origin, direction = image_to_world_ray(uv, calibration)
        ground = intersect_ray_with_y(origin, direction, 0.0)
        vertical = intersect_ray_with_z(origin, direction, vertical_plane_z)
        reps.append([ground[0], ground[2], vertical[0], vertical[1]])
    return np.asarray(reps, dtype=np.float32)


def lift_height_to_world(
    uv_sequence: np.ndarray,
    heights: np.ndarray,
    calibration: CameraCalibration,
) -> np.ndarray:
    """Lift a predicted height for each 2D point back onto its camera ray."""
    points = []
    for uv, height in zip(np.asarray(uv_sequence), np.asarray(heights)):
        origin, direction = image_to_world_ray(uv, calibration)
        points.append(intersect_ray_with_y(origin, direction, float(height)))
    return np.asarray(points, dtype=np.float32)

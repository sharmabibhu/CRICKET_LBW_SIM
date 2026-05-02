"""
Camera projection and trajectory tracking.
Handles 3D to 2D projection and virtual camera positioning.
"""

import numpy as np
from typing import Tuple, List


class CameraProjector:
    """Projects 3D points to 2D camera coordinates."""

    def __init__(
        self,
        image_width: int = 640,
        image_height: int = 480,
        focal_length: float = 500.0,
    ):
        """
        Initialize camera projector.
        
        Args:
            image_width: Image width in pixels
            image_height: Image height in pixels
            focal_length: Focal length in pixels
        """
        self.image_width = image_width
        self.image_height = image_height
        self.focal_length = focal_length
        self.cx = image_width / 2.0
        self.cy = image_height / 2.0
        
        # Camera extrinsics (will be randomized)
        self.camera_pos = np.array([5.0, 0.0, 2.0])
        self.camera_quat = np.array([1.0, 0.0, 0.0, 0.0])  # [w, x, y, z]

    def set_camera_pose(self, pos: np.ndarray, quat: np.ndarray) -> None:
        """
        Set camera position and orientation.
        
        Args:
            pos: Camera position [x, y, z]
            quat: Camera quaternion [w, x, y, z]
        """
        self.camera_pos = pos.copy()
        self.camera_quat = quat.copy()

    def quaternion_to_rotation_matrix(self, quat: np.ndarray) -> np.ndarray:
        """
        Convert quaternion to rotation matrix.
        
        Args:
            quat: Quaternion [w, x, y, z]
            
        Returns:
            3x3 rotation matrix
        """
        w, x, y, z = quat
        return np.array([
            [1 - 2*(y**2 + z**2), 2*(x*y - w*z), 2*(x*z + w*y)],
            [2*(x*y + w*z), 1 - 2*(x**2 + z**2), 2*(y*z - w*x)],
            [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x**2 + y**2)],
        ])

    def project_point(self, world_point: np.ndarray) -> Tuple[float, float, bool]:
        """
        Project a 3D world point to 2D camera coordinates.
        
        Args:
            world_point: 3D point [x, y, z]
            
        Returns:
            (u, v, is_visible) where u, v are pixel coordinates
        """
        # Translate to camera frame
        point_in_camera = world_point - self.camera_pos
        
        # Rotate to camera frame
        R = self.quaternion_to_rotation_matrix(self.camera_quat)
        point_cam = R @ point_in_camera
        
        # Check if point is in front of camera
        if point_cam[2] < 0.1:
            return 0, 0, False
        
        # Perspective projection
        u = self.cx + self.focal_length * point_cam[0] / point_cam[2]
        v = self.cy + self.focal_length * point_cam[1] / point_cam[2]
        
        # Check if point is within image bounds
        in_bounds = (0 <= u < self.image_width) and (0 <= v < self.image_height)
        
        return u, v, in_bounds

    def project_trajectory(self, trajectory_3d: np.ndarray) -> np.ndarray:
        """
        Project 3D trajectory to 2D.
        
        Args:
            trajectory_3d: Array of shape (N, 4) with [t, x, y, z]
            
        Returns:
            Array of shape (N, 3) with [t, u, v]
        """
        trajectory_2d = []
        
        for frame in trajectory_3d:
            t = frame[0]
            world_point = frame[1:4]
            u, v, visible = self.project_point(world_point)
            
            if visible:
                trajectory_2d.append([t, u, v])
        
        return np.array(trajectory_2d)

    def randomize_camera(
        self,
        distance_range: Tuple[float, float] = (3.0, 8.0),
        angle_range: Tuple[float, float] = (-45, 45),
        height_range: Tuple[float, float] = (0.5, 3.0),
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Randomize camera position and orientation.
        
        Args:
            distance_range: (min, max) distance from pitch center
            angle_range: (min, max) horizontal angle in degrees
            height_range: (min, max) camera height
            
        Returns:
            (camera_pos, camera_quat)
        """
        # Random distance and angle
        distance = np.random.uniform(*distance_range)
        angle_deg = np.random.uniform(*angle_range)
        angle_rad = np.radians(angle_deg)
        
        # Position
        x = distance * np.cos(angle_rad)
        y = distance * np.sin(angle_rad)
        z = np.random.uniform(*height_range)
        
        pos = np.array([x, y, z])
        
        # Orientation (look toward pitch center)
        # For simplicity, use a fixed looking direction
        quat = np.array([1.0, 0.0, 0.0, 0.0])  # Identity quaternion (forward)
        
        self.set_camera_pose(pos, quat)
        return pos, quat

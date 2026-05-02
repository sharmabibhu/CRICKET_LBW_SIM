"""
MuJoCo Cricket Ball Simulator.
Handles physics simulation and ball tracking.
"""

from typing import List, Tuple

import mujoco
import numpy as np


class CricketSimulator:
    """Simulates cricket ball deliveries in MuJoCo."""

    def __init__(self, xml_path: str):
        """
        Initialize the simulator.

        Args:
            xml_path: Path to MuJoCo XML model file.
        """
        try:
            self.model = mujoco.MjModel.from_xml_path(xml_path)
        except AttributeError:
            self.model = mujoco.MjModel.from_xml_file(xml_path)

        self.data = mujoco.MjData(self.model)
        self.timestep = self.model.opt.timestep

        # Ball must exist in XML as:
        # <joint name="ball_joint" type="free"/>
        self.ball_joint_id = self.model.joint("ball_joint").id
        self.ball_qpos_adr = self.model.jnt_qposadr[self.ball_joint_id]
        self.ball_qvel_adr = self.model.jnt_dofadr[self.ball_joint_id]

        # Stumps are fixed in the latest XML, so no stump joints are required.
        self.trajectory = []

    def set_ball_state(
        self,
        pos: np.ndarray,
        quat: np.ndarray,
        lin_vel: np.ndarray,
        ang_vel: np.ndarray,
    ) -> None:
        """Set ball position, orientation, and velocity."""
        self.data.qpos[self.ball_qpos_adr:self.ball_qpos_adr + 3] = pos
        self.data.qpos[self.ball_qpos_adr + 3:self.ball_qpos_adr + 7] = quat

        self.data.qvel[self.ball_qvel_adr:self.ball_qvel_adr + 3] = lin_vel
        self.data.qvel[self.ball_qvel_adr + 3:self.ball_qvel_adr + 6] = ang_vel

        mujoco.mj_forward(self.model, self.data)

    def get_ball_state(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ball position, quaternion, linear velocity, and angular velocity."""
        pos = self.data.qpos[self.ball_qpos_adr:self.ball_qpos_adr + 3].copy()
        quat = self.data.qpos[self.ball_qpos_adr + 3:self.ball_qpos_adr + 7].copy()

        lin_vel = self.data.qvel[self.ball_qvel_adr:self.ball_qvel_adr + 3].copy()
        ang_vel = self.data.qvel[self.ball_qvel_adr + 3:self.ball_qvel_adr + 6].copy()

        return pos, quat, lin_vel, ang_vel

    def step(self) -> None:
        """Advance simulation by one timestep."""
        mujoco.mj_step(self.model, self.data)

    def reset_stumps(self) -> None:
        """
        Stumps are fixed bodies in the current XML.

        This function is intentionally kept as a no-op so older GUI code
        can still call self.simulator.reset_stumps() safely.
        """
        return

    def simulate_delivery(
        self,
        release_pos: np.ndarray,
        release_quat: np.ndarray,
        lin_vel: np.ndarray,
        ang_vel: np.ndarray,
        max_time: float = 3.0,
    ) -> List[np.ndarray]:
        """
        Simulate a ball delivery.

        Returns:
            List of [time, x, y, z] for each step.
        """
        self.reset_stumps()
        self.set_ball_state(release_pos, release_quat, lin_vel, ang_vel)
        self.trajectory = []

        max_steps = int(max_time / self.timestep)

        for step in range(max_steps):
            t = step * self.timestep
            pos, _, _, _ = self.get_ball_state()

            self.trajectory.append(np.array([t, pos[0], pos[1], pos[2]]))

            if pos[2] < -1.0 or pos[1] < -2.0:
                break

            self.step()

        return self.trajectory

    def get_trajectory_array(self) -> np.ndarray:
        """Return trajectory as array with columns [t, x, y, z]."""
        if not self.trajectory:
            return np.array([])

        return np.array(self.trajectory)
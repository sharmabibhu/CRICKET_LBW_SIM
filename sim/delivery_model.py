# delivery_model.py

import numpy as np
from typing import Dict, Tuple


class DeliveryModel:
    """Fast-bowling-only delivery model for 2D umpire-view dataset."""

    def randomize_delivery(self) -> Dict:
        speed_kmh = np.random.uniform(80.0, 150.0)
        speed_ms = speed_kmh / 3.6

        delivery_type = np.random.choice(["short", "good_length", "full"])

        if delivery_type == "short":
            bounce_y = np.random.uniform(8.0, 11.0)
        elif delivery_type == "good_length":
            bounce_y = np.random.uniform(5.0, 8.0)
        else:
            bounce_y = np.random.uniform(2.0, 5.0)

        return {
            "release_height": np.random.uniform(1.8, 2.3),
            "release_line": np.random.uniform(-0.25, 0.25),
            "speed_kmh": speed_kmh,
            "speed_ms": speed_ms,
            "bounce_y": bounce_y,
            "delivery_type": delivery_type,
            "arm": np.random.choice(["right", "left"]),
            "wicket_type": np.random.choice(["over", "around"]),
        }

    def delivery_to_state(self, delivery: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        release_x = delivery["release_line"]
        release_y = 18.0
        release_z = delivery["release_height"]

        release_pos = np.array([release_x, release_y, release_z])
        release_quat = np.array([1.0, 0.0, 0.0, 0.0])

        speed = delivery["speed_ms"]
        g = 9.81
        ball_radius = 0.036
        bounce_y = delivery["bounce_y"]

        vy = -speed
        vx = np.random.uniform(-0.25, 0.25)

        dy = release_y - bounce_y
        travel_time = dy / speed

        vz = (ball_radius - release_z + 0.5 * g * travel_time**2) / travel_time

        lin_vel = np.array([vx, vy, vz])

        # Fast bowling only, no spin.
        ang_vel = np.array([0.0, 0.0, 0.0])

        return release_pos, release_quat, lin_vel, ang_vel
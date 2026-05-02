"""
Compatibility wrapper for the GUI's existing Generate Data button.

The old MuJoCo CSV generator is replaced by a cricket-specific projectile
generator that writes train/val/test folders and ray-plane features.
"""

from sim.synthetic_cricket_generator import (
    SyntheticCricketTrajectoryGenerator,
    generate_cricket_dataset,
)


class UmpireViewDatasetGenerator:
    def __init__(self, scene_path=None, output_dir="outputs/datasets", **kwargs):
        self.output_dir = output_dir
        self.generator = SyntheticCricketTrajectoryGenerator(output_dir=output_dir)

    def generate_dataset(self, num_samples=100):
        return self.generator.generate_dataset(num_samples=num_samples)


__all__ = [
    "SyntheticCricketTrajectoryGenerator",
    "UmpireViewDatasetGenerator",
    "generate_cricket_dataset",
]

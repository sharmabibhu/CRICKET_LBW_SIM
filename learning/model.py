"""
Physics-constrained transformer model for cricket ball trajectory reconstruction.

The network predicts a compact set of delivery parameters. A deterministic
differentiable projectile decoder then produces the full 3D trajectory. This
keeps impossible shapes such as loops out of the model output while avoiding the
over-curved look of free Bezier arcs.
"""

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Learned positional encoding for fixed-length 2D trajectory inputs."""

    def __init__(self, max_len: int, d_model: int):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.zeros(1, max_len, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pos_embedding[:, : x.size(1), :]


class PhysicsTrajectoryPredictor(nn.Module):
    """
    Transformer encoder plus explicit physical-state trajectory decoder.

    Input:
        x: (batch, input_len, 4), normalized u/v image coordinates, apparent
        ball radius, and elapsed time. Checkpoints trained with the older
        pooled-curve decoder are intentionally obsolete after this change.

    Output:
        trajectory: (batch, output_trajectory_size, 3), normalized only outside
        this class by the trainer/predictor. Internally this class emits metric
        3D coordinates before the trainer normalizes targets around it.
    """

    def __init__(
        self,
        input_size: int = 4,
        output_size: int = 3,
        hidden_size: int = 128,
        dropout: float = 0.2,
        output_trajectory_size: int = 300,
        input_len: int = 50,
        num_layers: int = 4,
        num_heads: int = 4,
        release_y: float = 18.0,
        ball_radius: float = 0.036,
    ):
        super().__init__()

        if output_size != 3:
            raise ValueError("PhysicsTrajectoryPredictor only supports 3D output.")

        self.output_trajectory_size = output_trajectory_size
        self.output_size = output_size
        self.release_y = release_y
        self.ball_radius = ball_radius

        self.input_projection = nn.Linear(input_size, hidden_size)
        self.positional_encoding = PositionalEncoding(input_len, hidden_size)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_norm = nn.LayerNorm(hidden_size)

        # Parameters:
        # x0,z0, xb,yb, xe,ze, slope_pre,slope_post,x_curve_pre,x_curve_post.
        # These are delivery state variables, not arbitrary output points.
        self.param_head = nn.Sequential(
            nn.LayerNorm(hidden_size * 4),
            nn.Linear(hidden_size * 4, hidden_size * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, 10),
        )

        s = torch.linspace(0.0, 1.0, output_trajectory_size)
        self.register_buffer("s_template", s.view(1, output_trajectory_size))

    def _decode_params(self, raw: torch.Tensor):
        # Keep all learned parameters inside plausible cricket ranges.
        x0 = 0.8 * torch.tanh(raw[:, 0])
        z0 = 0.5 + 2.5 * torch.sigmoid(raw[:, 1])

        xb = 0.8 * torch.tanh(raw[:, 2])
        yb = 0.4 + 14.5 * torch.sigmoid(raw[:, 3])

        xe = 0.8 * torch.tanh(raw[:, 4])
        ze = self.ball_radius + 2.0 * torch.sigmoid(raw[:, 5])

        slope_pre = 2.5 * torch.tanh(raw[:, 6])
        slope_post = 2.5 * torch.tanh(raw[:, 7])

        x_curve_pre = 0.25 * torch.tanh(raw[:, 8])
        x_curve_post = 0.25 * torch.tanh(raw[:, 9])

        return x0, z0, xb, yb, xe, ze, slope_pre, slope_post, x_curve_pre, x_curve_post

    def _state_tensor(self, raw: torch.Tensor) -> torch.Tensor:
        x0, z0, xb, yb, xe, ze, slope_pre, slope_post, x_curve_pre, x_curve_post = self._decode_params(raw)
        return torch.stack(
            [x0, z0, xb, yb, xe, ze, slope_pre, slope_post, x_curve_pre, x_curve_post],
            dim=-1,
        )

    def _trajectory_from_params(self, raw: torch.Tensor) -> torch.Tensor:
        (
            x0,
            z0,
            xb,
            yb,
            xe,
            ze,
            slope_pre,
            slope_post,
            x_curve_pre,
            x_curve_post,
        ) = self._decode_params(raw)

        batch = raw.shape[0]
        s = self.s_template.expand(batch, -1)
        y = self.release_y * (1.0 - s)

        yb_safe = yb.clamp(0.4, self.release_y - 0.5).unsqueeze(1)
        pre_mask = y >= yb_safe

        t_pre = ((self.release_y - y) / (self.release_y - yb_safe)).clamp(0.0, 1.0)
        t_post = ((yb_safe - y) / yb_safe).clamp(0.0, 1.0)

        # Height follows a quadratic projectile curve in distance-to-stumps.
        # We predict the endpoint heights and local slopes; the quadratic
        # coefficient is determined by the endpoint constraint. This is less
        # free than Bezier control points and therefore avoids cartoon arcs.
        z_bounce = torch.full_like(z0.unsqueeze(1), self.ball_radius)
        slope_pre = slope_pre.unsqueeze(1)
        slope_post = slope_post.unsqueeze(1)
        z0_u = z0.unsqueeze(1)
        ze_u = ze.unsqueeze(1)

        accel_pre = z_bounce - z0_u - slope_pre
        z_pre = z0_u + slope_pre * t_pre + accel_pre * t_pre.pow(2)

        accel_post = ze_u - z_bounce - slope_post
        z_post = z_bounce + slope_post * t_post + accel_post * t_post.pow(2)

        # Line is mostly straight before and after bounce, with only a small
        # smooth lateral deviation to represent swing/seam/spin.
        x_pre = (
            x0.unsqueeze(1)
            + (xb - x0).unsqueeze(1) * t_pre
            + x_curve_pre.unsqueeze(1) * t_pre * (1.0 - t_pre)
        )
        x_post = (
            xb.unsqueeze(1)
            + (xe - xb).unsqueeze(1) * t_post
            + x_curve_post.unsqueeze(1) * t_post * (1.0 - t_post)
        )

        x = torch.where(pre_mask, x_pre, x_post)
        z = torch.where(pre_mask, z_pre, z_post).clamp_min(self.ball_radius)

        return torch.stack([x, y, z], dim=-1)

    def forward_metric(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_state(x)["trajectory"]

    def forward_with_state(self, x: torch.Tensor):
        h = self.input_projection(x)
        h = self.positional_encoding(h)
        h = self.encoder(h)
        h = self.output_norm(h)
        summary = torch.cat(
            [
                h[:, 0],
                h[:, -1],
                h.mean(dim=1),
                h.amax(dim=1),
            ],
            dim=-1,
        )
        raw = self.param_head(summary)
        return {
            "trajectory": self._trajectory_from_params(raw),
            "state": self._state_tensor(raw),
            "raw_state": raw,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_metric(x)


TrajectoryPredictor = PhysicsTrajectoryPredictor
TransformerTrajectoryPredictor = PhysicsTrajectoryPredictor
TCNTrajectoryPredictor = PhysicsTrajectoryPredictor
GRUTrajectoryPredictor = PhysicsTrajectoryPredictor

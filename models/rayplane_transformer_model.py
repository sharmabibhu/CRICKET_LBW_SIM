"""
Transformer backend for 3D ball trajectory estimation from 2D monocular tracks.

Pipeline:
    [delta P_t, delta r_t] -> event probability
    [P_t, delta P_t, event, r_t, delta r_t] -> height h_t
    camera ray + h_t -> coarse 3D X_t
    [X_t, P_t, r_t] -> refined 3D trajectory
"""

import torch
import torch.nn as nn


_TRANSFORMER_NOTICE_PRINTED = False


class SequenceTransformer(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers=3):
        super().__init__()
        global _TRANSFORMER_NOTICE_PRINTED
        if not _TRANSFORMER_NOTICE_PRINTED:
            print("Using Transformer sequence backend.")
            _TRANSFORMER_NOTICE_PRINTED = True

        self.in_proj = nn.Linear(input_dim, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.layers = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x, mask=None):
        h = self.in_proj(x)
        key_padding_mask = None
        if mask is not None:
            key_padding_mask = ~mask.bool()
        h = self.layers(h, src_key_padding_mask=key_padding_mask)
        return self.norm(h)


class EventTransformer(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.backend = SequenceTransformer(5, hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, features, mask=None):
        h = self.backend(features, mask)
        return torch.sigmoid(self.head(h))


class HeightTransformer(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.backend = SequenceTransformer(11, hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features, mask=None):
        h = self.backend(features, mask)
        return 3.0 * torch.sigmoid(self.head(h))


class RefineTransformer(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.backend = SequenceTransformer(8, hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, features, mask=None):
        h = self.backend(features, mask)
        return 0.15 * torch.tanh(self.head(h))


class RayPlaneTransformerModel(nn.Module):
    def __init__(self, hidden_dim=128, pitch_length=20.12):
        super().__init__()
        self.pitch_length = pitch_length
        self.event = EventTransformer(hidden_dim=hidden_dim)
        self.height = HeightTransformer(hidden_dim=hidden_dim)
        self.refine = RefineTransformer(hidden_dim=hidden_dim)

    def forward(self, p_repr, ray_origin, ray_dir, uv=None, mask=None, radius_px=None):
        delta_p = torch.zeros_like(p_repr)
        delta_p[:, 1:] = p_repr[:, 1:] - p_repr[:, :-1]

        if radius_px is None:
            radius_px = torch.zeros((*p_repr.shape[:2], 1), dtype=p_repr.dtype, device=p_repr.device)
        delta_r = torch.zeros_like(radius_px)
        delta_r[:, 1:] = radius_px[:, 1:] - radius_px[:, :-1]

        event_features = torch.cat([delta_p, delta_r], dim=-1)
        event_prob = self.event(event_features, mask)
        height_features = torch.cat([p_repr, delta_p, event_prob, radius_px, delta_r], dim=-1)
        height = self.height(height_features, mask)

        denom = ray_dir[..., 1:2]
        denom = torch.where(denom.abs() < 1e-5, torch.full_like(denom, 1e-5), denom)
        t = (height - ray_origin[..., 1:2]) / denom
        coarse = ray_origin + t * ray_dir
        coarse = torch.cat([coarse[..., 0:1], height, coarse[..., 2:3]], dim=-1)

        refine_features = torch.cat([coarse, p_repr, radius_px], dim=-1)
        delta_x = self.refine(refine_features, mask)
        final = coarse + delta_x
        final = torch.cat(
            [
                torch.clamp(final[..., 0:1], min=-1.0, max=1.0),
                torch.clamp(final[..., 1:2], min=0.0, max=3.0),
                torch.clamp(final[..., 2:3], min=0.0, max=self.pitch_length),
            ],
            dim=-1,
        )
        return {
            "xyz": final,
            "height": height.squeeze(-1),
            "event_prob": event_prob.squeeze(-1),
            "coarse_xyz": coarse,
        }

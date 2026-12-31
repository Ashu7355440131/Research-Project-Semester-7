"""Simple frame-wise ST-GCN risk regressor; never predicts activity IDs."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import EDGES


def kinect_adjacency():
    a = np.eye(25, dtype=np.float32)
    for i, j in EDGES:
        a[i, j] = a[j, i] = 1
    degrees = a.sum(axis=1)
    a = (a / np.sqrt(degrees[:, None] * degrees[None, :])).astype(np.float32)
    return torch.from_numpy(a)


class GraphTemporalBlock(nn.Module):
    """Spatial graph propagation, temporal convolution, channel-only LayerNorm.

    LayerNorm covers channels at each frame/joint, NOT the padded time dimension.
    Masks are propagated after each block. No BatchNorm over padded frames.
    """
    def __init__(self, in_channels, out_channels, dropout=0.15):
        super().__init__()
        self.graph_projection = nn.Conv2d(in_channels, out_channels, 1)
        self.temporal = nn.Conv2d(out_channels, out_channels, (5, 1), padding=(2, 0))
        self.norm = nn.LayerNorm(out_channels)
        self.residual = (nn.Identity() if in_channels == out_channels else
                         nn.Conv2d(in_channels, out_channels, 1))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adj, frame_mask):
        # x: B,C,T,V ; frame_mask: B,T
        m = frame_mask[:, None, :, None].to(dtype=x.dtype)
        x = x * m
        graph = torch.einsum('bctv,vw->bctw', x, adj)
        h = self.graph_projection(graph)
        h = self.temporal(h)
        h = self.norm(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        h = self.dropout(F.relu(h + self.residual(x)))
        return h * m


class STGCNRiskRegressor(nn.Module):
    """Per-frame REBA score regression (B,T), 25 Kinect v2 joints, xyz features."""
    def __init__(self, width=48, dropout=0.15):
        super().__init__()
        self.register_buffer('adj', kinect_adjacency())
        self.blocks = nn.ModuleList([
            GraphTemporalBlock(3, width, dropout),
            GraphTemporalBlock(width, width, dropout),
            GraphTemporalBlock(width, width * 2, dropout),
        ])
        self.head = nn.Sequential(nn.Linear(width * 2, width), nn.ReLU(),
                                  nn.Linear(width, 1))

    def forward(self, xyz, valid_mask):
        # xyz: (B,T,25,3), valid_mask: (B,T) boolean
        if xyz.ndim != 4 or xyz.shape[-2:] != (25, 3):
            raise ValueError(f"Expected input (B,T,25,3), got {tuple(xyz.shape)}")
        h = xyz.permute(0, 3, 1, 2).contiguous()
        for block in self.blocks:
            h = block(h, self.adj, valid_mask)
        h = h.mean(dim=-1).transpose(1, 2)  # B,T,C, no temporal pooling
        return self.head(h).squeeze(-1) * valid_mask.to(h.dtype)

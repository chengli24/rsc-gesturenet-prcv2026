from __future__ import annotations

import math
from collections.abc import Iterable

import torch
import torch.nn as nn

from .model import CausalTCN, EDGES, adjacency


def _normalized(mat: torch.Tensor) -> torch.Tensor:
    mat = mat.float()
    deg = mat.sum(1, keepdim=True).clamp_min(1.0)
    return mat / deg


def _adjacency_powers(num_joints: int, powers: Iterable[int]) -> list[torch.Tensor]:
    base = adjacency(num_joints, False)
    eye = torch.eye(num_joints)
    raw = (base > 0).float()
    mats: list[torch.Tensor] = []
    for power in powers:
        cur = raw.clone()
        for _ in range(power - 1):
            cur = (cur @ raw > 0).float()
        cur = torch.maximum(cur, eye)
        mats.append(_normalized(cur))
    return mats


class MDGCN(nn.Module):
    """Literature-based MD-GCN reimplementation for the unified protocol.

    The official MD-GCN code was not publicly available when this package was
    prepared. This implementation follows the paper-level idea of multichannel
    dilated graph reasoning by using separate 1-hop, 2-hop, and 3-hop graph
    branches followed by the same causal temporal aggregation policy used by
    the other controlled baselines.
    """

    def __init__(self, num_joints: int, num_classes: int, hidden: int, dropout: float):
        super().__init__()
        branch_hidden = max(24, hidden // 2)
        for idx, mat in enumerate(_adjacency_powers(num_joints, [1, 2, 3])):
            self.register_buffer(f"adj_{idx}", mat)
        self.node = nn.Sequential(nn.Linear(5, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden, branch_hidden),
                    nn.LayerNorm(branch_hidden),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for _ in range(3)
            ]
        )
        self.tcn = CausalTCN(num_joints * branch_hidden * 3, hidden, dropout, layers=4)
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor, rgb: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        h = self.node(x)
        outs = []
        for idx, branch in enumerate(self.branches):
            adj = getattr(self, f"adj_{idx}")
            outs.append(branch(torch.einsum("ij,btjf->btif", adj, h)))
        z = self.tcn(torch.cat(outs, dim=-1).flatten(2))
        return {"logits": self.head(z[:, -1])}


class HLPGCN(nn.Module):
    """Literature-based height-layering partitioning GCN baseline.

    The original height-layering partitioning code was not publicly available
    when this package was prepared. The implementation follows the paper-level
    idea of grouping body joints by relative elevation and then applies causal
    temporal aggregation under the same CTPGesture v1 protocol.
    """

    def __init__(self, num_joints: int, num_classes: int, hidden: int, dropout: float):
        super().__init__()
        self.register_buffer("height_adj", self._height_adjacency(num_joints))
        self.register_buffer("body_adj", adjacency(num_joints, False))
        self.node = nn.Sequential(
            nn.Linear(9, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.mix = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        self.tcn = CausalTCN(num_joints * hidden, hidden, dropout, layers=4)
        self.head = nn.Linear(hidden, num_classes)

    @staticmethod
    def _height_adjacency(num_joints: int) -> torch.Tensor:
        layers = [
            [13, 14, 15, 16, 0],
            [1, 4, 7, 10],
            [2, 5, 8, 11],
            [3, 6, 9, 12],
        ]
        mat = torch.eye(num_joints)
        for layer in layers:
            for i in layer:
                for j in layer:
                    mat[i, j] = 1.0
        for upper, lower in zip(layers[:-1], layers[1:]):
            for i in upper:
                for j in lower:
                    mat[i, j] = 0.5
                    mat[j, i] = 0.5
        return _normalized(mat)

    @staticmethod
    def _bone_stream(x: torch.Tensor) -> torch.Tensor:
        bone = torch.zeros((*x.shape[:3], 2), dtype=x.dtype, device=x.device)
        count = torch.zeros((*x.shape[:3], 1), dtype=x.dtype, device=x.device)
        for i, j in EDGES:
            delta_ij = x[:, :, j, :2] - x[:, :, i, :2]
            bone[:, :, i] += delta_ij
            bone[:, :, j] -= delta_ij
            count[:, :, i] += 1
            count[:, :, j] += 1
        bone = bone / count.clamp_min(1.0)
        angle = torch.atan2(bone[..., 1:2], bone[..., 0:1]) / math.pi
        length = bone.norm(dim=-1, keepdim=True)
        return torch.cat([bone, angle, length], dim=-1)

    def forward(self, x: torch.Tensor, rgb: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        feat = torch.cat([x, self._bone_stream(x)], dim=-1)
        h = self.node(feat)
        h_height = torch.einsum("ij,btjf->btif", self.height_adj, h)
        h_body = torch.einsum("ij,btjf->btif", self.body_adj, h)
        z = self.tcn(self.mix(torch.cat([h_height, h_body], dim=-1)).flatten(2))
        return {"logits": self.head(z[:, -1])}


def build_baseline(name: str, num_joints: int, num_classes: int, hidden: int, dropout: float) -> nn.Module:
    key = name.lower().replace("-", "_")
    if key in {"md_gcn", "mdgcn"}:
        return MDGCN(num_joints, num_classes, hidden, dropout)
    if key in {"hlp_gcn", "hlpgcn", "height_layered_gcn"}:
        return HLPGCN(num_joints, num_classes, hidden, dropout)
    raise ValueError(f"unknown baseline: {name}")

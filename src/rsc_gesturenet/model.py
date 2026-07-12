from __future__ import annotations

import math

import torch
import torch.nn as nn


EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (0, 4),
    (4, 5),
    (5, 6),
    (0, 7),
    (7, 8),
    (8, 9),
    (7, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (0, 16),
]

UPPER_LIMB = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12]
DANGER_TARGETS = {1: [2, 3, 5], 2: [1], 3: [5], 5: [3], 7: [2]}


def adjacency(num_joints: int, dynamic_upper: bool = False) -> torch.Tensor:
    a = torch.eye(num_joints)
    for i, j in EDGES:
        a[i, j] = 1.0
        a[j, i] = 1.0
    if dynamic_upper:
        for i in UPPER_LIMB:
            for j in UPPER_LIMB:
                if i != j:
                    a[i, j] = max(a[i, j], 0.35)
    deg = a.sum(1, keepdim=True).clamp_min(1.0)
    return a / deg


class CausalTCN(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float, layers: int = 4):
        super().__init__()
        self.inp = nn.Conv1d(dim, hidden, 1)
        blocks = []
        for i in range(layers):
            dilation = 2**i
            blocks.append(
                nn.Sequential(
                    nn.ConstantPad1d((2 * dilation, 0), 0.0),
                    nn.Conv1d(hidden, hidden, 3, dilation=dilation),
                    nn.GroupNorm(8, hidden),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Conv1d(hidden, hidden, 1),
                )
            )
        self.blocks = nn.ModuleList(blocks)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = self.inp(z.transpose(1, 2))
        for block in self.blocks:
            z = z + block(z)
        return z.transpose(1, 2)


class RSCGestureBackbone(nn.Module):
    def __init__(
        self,
        num_joints: int,
        num_classes: int,
        hidden: int,
        dropout: float,
        use_reliability: bool = True,
        use_dynamic_graph: bool = True,
        use_boundary: bool = True,
    ):
        super().__init__()
        self.use_reliability = use_reliability
        self.use_dynamic_graph = use_dynamic_graph
        self.use_boundary = use_boundary
        self.register_buffer("base_adj", adjacency(num_joints, False))
        self.register_buffer("arm_adj", adjacency(num_joints, True) - adjacency(num_joints, False))
        self.rel = nn.Sequential(nn.Linear(4, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, 1), nn.Sigmoid())
        self.node = nn.Sequential(nn.Linear(5, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.query = nn.Linear(hidden, hidden, bias=False)
        self.key = nn.Linear(hidden, hidden, bias=False)
        self.tcn = CausalTCN(num_joints * hidden, hidden, dropout, layers=4)
        self.cls = nn.Linear(hidden, num_classes)
        self.boundary = nn.Linear(hidden, 1)

    def reliability(self, x: torch.Tensor) -> torch.Tensor:
        conf = x[..., 2:3]
        vel = x[..., 3:5].norm(dim=-1, keepdim=True)
        bone_err = torch.zeros_like(conf)
        for i, j in EDGES:
            length = (x[:, :, i, :2] - x[:, :, j, :2]).norm(dim=-1, keepdim=True)
            med = length.median(dim=1, keepdim=True).values
            bone_err[:, :, i] += (length - med).abs()
            bone_err[:, :, j] += (length - med).abs()
        bone_err = bone_err / max(1, len(EDGES))
        missing = (conf < 0.25).float()
        return self.rel(torch.cat([conf, vel, bone_err, missing], dim=-1))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        r = self.reliability(x)
        if self.use_reliability:
            gate = 0.15 + 0.85 * r
            xw = torch.cat([x[..., :2] * gate, x[..., 2:3], x[..., 3:5] * gate], dim=-1)
        else:
            xw = x
        h = self.node(xw)
        if self.use_dynamic_graph:
            q = self.query(h[:, -1])
            k = self.key(h[:, -1])
            sim = torch.softmax(torch.matmul(q, k.transpose(1, 2)) / math.sqrt(q.shape[-1]), dim=-1)
            static = self.base_adj + 0.45 * self.arm_adj
            h_static = torch.einsum("ij,btjf->btif", static, h)
            h_dyn = torch.einsum("bij,btjf->btif", sim, h)
            h = 0.72 * h_static + 0.28 * h_dyn
        else:
            h = torch.einsum("ij,btjf->btif", self.base_adj, h)
        z = self.tcn(h.flatten(2))
        out = {"logits": self.cls(z[:, -1]), "features": z[:, -1], "reliability": r}
        if self.use_boundary:
            out["boundary"] = self.boundary(z[:, -1]).squeeze(-1)
        return out


class RSCGestureNet(nn.Module):
    def __init__(self, num_joints: int, num_classes: int, hidden: int, dropout: float, rgb_dim: int):
        super().__init__()
        self.pose = RSCGestureBackbone(num_joints, num_classes, hidden, dropout)
        self.rgb_dim = rgb_dim
        self.register_buffer("static_adj", adjacency(num_joints, False))
        self.static_node = nn.Sequential(nn.Linear(5, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.static_tcn = CausalTCN(num_joints * hidden, hidden, dropout, layers=3)
        self.static_cls = nn.Linear(hidden, num_classes)
        self.raw_tcn = CausalTCN(num_joints * 5, hidden, dropout, layers=4)
        self.raw_cls = nn.Linear(hidden, num_classes)
        self.rgb = nn.GRU(max(1, rgb_dim), hidden // 2, batch_first=True)
        self.cls = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden * 3 + hidden // 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor, rgb: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        out = self.pose(x)
        h_static = self.static_node(x)
        h_static = torch.einsum("ij,btjf->btif", self.static_adj, h_static)
        z_static = self.static_tcn(h_static.flatten(2))[:, -1]
        z_raw = self.raw_tcn(x.flatten(2))[:, -1]
        if rgb is None or rgb.shape[-1] == 0:
            rgb = torch.zeros((x.shape[0], x.shape[1], max(1, self.rgb_dim)), device=x.device, dtype=x.dtype)
        z_rgb, _ = self.rgb(rgb)
        fused = torch.cat([out["features"], z_static, z_raw, z_rgb[:, -1]], dim=-1)
        out["logits"] = self.cls(fused) + 0.20 * out["logits"] + 0.15 * self.static_cls(z_static) + 0.15 * self.raw_cls(z_raw)
        return out


def danger_aware_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(logits, dim=-1)
    terms = []
    for gt, bads in DANGER_TARGETS.items():
        mask = y == gt
        if mask.any():
            terms.append(probs[mask][:, bads].sum(dim=1).mean())
    if not terms:
        return logits.new_tensor(0.0)
    return torch.stack(terms).mean()

